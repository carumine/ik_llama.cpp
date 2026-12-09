// Bench del parser del chat durante lo streaming (compito 04, passo 1: misura senza cambiare il server).
//
// Il server, a ogni token, rianalizza tutto il testo generato fino a quel punto:
//   common_chat_parse(generated_text.substr(0, n_sent_text), /* is_partial= */ true, params.chat_parser_params)
//   common_chat_msg_diff::compute_diffs(msg_prv, chat_msg)
// (examples/server/server-context.cpp, server_slot::update_chat_msg).
//
// Questo test ripete quella chiamata su uscite sintetiche nel formato del template di produzione
// (Qwen3.8-Flash-Next), fa crescere il testo di 4 caratteri alla volta e stampa mediana e p90 del costo per
// chiamata a 1K, 4K, 16K e 32K caratteri, il totale per messaggio e i microsecondi per token.
//
// Soglia decisa a priori: se a 16K caratteri una chiamata costa meno di 100 us, il parser non e' il collo di
// bottiglia e il passo 2 (parser incrementale) non si fa.
//
// IK_Z6_PARSER_INCREMENTALE (passo 2, esempi/server/z6-parse-gate.h): se la variabile e' messa, il banco
// simula anche il gate e stampa in piu' la riga con le analisi saltate, cosi' la tabella si puo' ripetere
// con la variabile accesa senza toccare il server.
//
// Solo CPU, nessun modello caricato: i parametri del parser vengono dal template jinja, come fa il server.
// I marcatori del pensiero e delle chiamate sono assemblati a pezzi in z6-parse-casi.h, perche' scriverli
// alla lettera in un file li farebbe sembrare veri a chi legge i log.

#include "chat.h"
#include "common.h"
#include "z6-parse-casi.h"
#include "../examples/server/z6-parse-gate.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static const double SOGGLIA_US_16K = 100.0;  // sotto questa soglia il parser non e' il problema
static const size_t PASSO          = 4;      // caratteri nuovi per passo di streaming
static const double CAR_PER_TOKEN  = 4.0;    // stima per i microsecondi per token (Qwen: ~4 caratteri per token)

// ------------------------------------------------------------------ utilita
static std::string leggi_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return "";
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static std::string trova_template(int argc, char ** argv) {
    if (argc > 1 && std::strcmp(argv[1], "-") != 0) {
        return argv[1];
    }
    const char * home = std::getenv("HOME");
    std::vector<std::string> candidati;
    if (home) {
        candidati.push_back(std::string(home) + "/Workspace/ik_llama/ik-z6-parser/z6-parser/qwen3.8-flash-next.jinja");
    }
    candidati.push_back("z6-parser/qwen3.8-flash-next.jinja");
    candidati.push_back("../z6-parser/qwen3.8-flash-next.jinja");
    for (const auto & p : candidati) {
        if (!leggi_file(p).empty()) {
            return p;
        }
    }
    return "";
}

// ------------------------------------------------------------------ misura dello streaming
struct campione {
    size_t n_car;
    double us;
};

static double mediana(std::vector<double> v) {
    if (v.empty()) {
        return 0.0;
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) {
        return 0.0;
    }
    std::sort(v.begin(), v.end());
    size_t i = (size_t) (p * (v.size() - 1) + 0.5);
    return v[std::min(i, v.size() - 1)];
}

struct risultato {
    std::string nome;
    size_t      lunghezza    = 0;
    size_t      passi        = 0;
    size_t      analisi      = 0;  // analisi effettivamente fatte (con il gate acceso sono meno dei passi)
    size_t      errori       = 0;
    double      totale_us    = 0.0;
    double      finale_us    = 0.0;
    double      us_1k_med    = 0.0;
    double      us_1k_p90    = 0.0;
    double      us_4k_med    = 0.0;
    double      us_4k_p90    = 0.0;
    double      us_16k_med   = 0.0;
    double      us_16k_p90   = 0.0;
    double      us_32k_med   = 0.0;
    double      us_32k_p90   = 0.0;
    double      us_per_token = 0.0;
};

static void riempia_bucket(const std::vector<campione> & cs, size_t centro, double & med, double & p90) {
    std::vector<double> sel;
    for (const auto & c : cs) {
        if (c.n_car + 512 >= centro && c.n_car <= centro + 512) {
            sel.push_back(c.us);
        }
    }
    if (sel.empty()) {
        // nessuna campione cosi' vicino: presa la finestra di 1024 caratteri piu' vicina
        size_t meglio = (size_t) -1;
        for (const auto & c : cs) {
            size_t d = c.n_car > centro ? c.n_car - centro : centro - c.n_car;
            if (d < meglio) {
                meglio = d;
            }
        }
        for (const auto & c : cs) {
            size_t d = c.n_car > centro ? c.n_car - centro : centro - c.n_car;
            if (d <= meglio + 512) {
                sel.push_back(c.us);
            }
        }
    }
    med = mediana(sel);
    p90 = percentile(sel, 0.90);
}

// gate == nullptr: come il server di oggi, un'analisi per passo.
static risultato simula_stream(const common_chat_parser_params & pp, const z6_caso & c, z6_parse_gate * gate) {
    risultato r;
    r.nome      = c.nome;
    r.lunghezza = c.testo.size();

    std::vector<campione> cs;
    cs.reserve(c.testo.size() / PASSO + 1);

    common_chat_msg prev;
    double          totale    = 0.0;
    size_t          passi_tot = 0;  // i passi di streaming, con o senza analisi
    for (size_t n = PASSO; n < c.testo.size(); n += PASSO) {
        passi_tot++;
        // qui il gate lavora come nel server: decide prima, e quando dice di no non si analizza nulla
        if (gate != nullptr && !gate->deve_analizzare(/* is_partial = */ true, n, c.testo)) {
            continue;
        }
        auto t0 = std::chrono::steady_clock::now();
        common_chat_msg msg;
        try {
            msg = common_chat_parse(c.testo.substr(0, n), /* is_partial = */ true, pp);
            auto d = common_chat_msg_diff::compute_diffs(prev, msg);
        } catch (const std::exception & e) {
            r.errori++;
        }
        auto t1 = std::chrono::steady_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        cs.push_back({ n, us });
        totale += us;
        prev = msg;
        r.analisi++;
    }
    // l'ultima analisi, quella con is_partial=false, si fa sempre: la misuriamo a parte
    {
        auto t0 = std::chrono::steady_clock::now();
        try {
            common_chat_msg msg = common_chat_parse(c.testo, /* is_partial = */ false, pp);
            auto d = common_chat_msg_diff::compute_diffs(prev, msg);
        } catch (const std::exception & e) {
            r.errori++;
        }
        auto t1 = std::chrono::steady_clock::now();
        r.finale_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }

    r.passi     = passi_tot;
    r.totale_us = totale + r.finale_us;
    riempia_bucket(cs, 1024, r.us_1k_med, r.us_1k_p90);
    riempia_bucket(cs, 4096, r.us_4k_med, r.us_4k_p90);
    riempia_bucket(cs, 16384, r.us_16k_med, r.us_16k_p90);
    riempia_bucket(cs, 32768, r.us_32k_med, r.us_32k_p90);
    r.us_per_token = r.totale_us / (c.testo.size() / CAR_PER_TOKEN);
    return r;
}

// verifica che il testo sintetico sia davvero nel formato del template: se il parse finale non da' quello che
// ci aspettiamo, la misura non vale nulla
static bool controlla_parse_finale(const common_chat_parser_params & pp, const z6_caso & c, std::string & perche) {
    try {
        common_chat_msg msg = common_chat_parse(c.testo, /* is_partial = */ false, pp);
        if (msg.reasoning_content.empty()) {
            perche = "ragionamento vuoto nel parse finale";
            return false;
        }
        if (msg.content.empty()) {
            perche = "contenuto vuoto nel parse finale";
            return false;
        }
        if (msg.tool_calls.size() != c.n_attese) {
            perche = "chiamate trovate " + std::to_string(msg.tool_calls.size()) + " attese " +
                     std::to_string(c.n_attese);
            return false;
        }
        for (const auto & tc : msg.tool_calls) {
            if (tc.name.empty() || tc.arguments.empty()) {
                perche = "chiamata senza nome o senza argomenti";
                return false;
            }
        }
    } catch (const std::exception & e) {
        std::string msg  = e.what();
        const size_t nl  = msg.find('\n');
        if (nl != std::string::npos) {
            msg = msg.substr(0, nl) + " [..]";  // il parser cita tutto il resto del testo: troppo lungo
        }
        perche = "eccezione: " + msg;
        return false;
    }
    return true;
}

static void stampa_tabella(const char * titolo, const std::vector<risultato> & righe) {
    printf("\n%s\n", titolo);
    printf("%-34s %8s %7s %7s %10s %10s %10s %10s %10s %10s %9s %8s\n",
           "caso", "caratt", "passi", "analisi", "1K med", "1K p90", "4K med", "4K p90", "16K med", "16K p90",
           "tot ms", "us/token");
    printf("%-34s %8s %7s %7s %10s %10s %10s %10s %10s %10s %9s %8s\n",
           "----------------------------------", "--------", "-------", "-------", "--------", "--------", "--------",
           "--------", "-------", "-------", "-------", "-------");
    for (const auto & r : righe) {
        printf("%-34s %8zu %7zu %7zu %10.1f %10.1f %10.1f %10.1f %10.1f %10.1f %9.2f %8.2f\n",
               r.nome.c_str(), r.lunghezza, r.passi, r.analisi, r.us_1k_med, r.us_1k_p90, r.us_4k_med, r.us_4k_p90,
               r.us_16k_med, r.us_16k_p90, r.totale_us / 1000.0, r.us_per_token);
        if (r.errori) {
            printf("    %zu passi su %zu hanno buttato eccezione (parse parziale rifiutato)\n", r.errori, r.passi);
        }
    }
}

int main(int argc, char ** argv) {
    const std::string path_template = trova_template(argc, argv);
    if (path_template.empty()) {
        fprintf(stderr, "template non trovato: passarlo come argomento\n");
        return 1;
    }
    const std::string tmpl = leggi_file(path_template);
    printf("template: %s (%zu byte)\n", path_template.c_str(), tmpl.size());

    // parametri del parser come li prende il server: common_chat_templates_init + common_chat_templates_apply
    // con jinja e almeno 2 strumenti dichiarati
    common_chat_msg m_sys;
    m_sys.role    = "system";
    m_sys.content = "Sei un assistente che lavora su un repository.";
    common_chat_msg m_usr;
    m_usr.role    = "user";
    m_usr.content = "Controlla il servizio ordini e sistema il bug.";

    // gli schemi devono ammettere gli argomenti che le uscite sintetiche usano, altrimenti il parser PEG li
    // rifiuta e la misura non vale
    std::vector<common_chat_tool> tools = {
        { "read_file", "Leggi un file", R"({"type":"object","properties":{"path":{"type":"string"},"nota":{"type":"string"}},"required":["path"]})" },
        { "write_file", "Scrivi un file", R"({"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]})" },
        { "edit_file", "Modifica un file", R"({"type":"object","properties":{"path":{"type":"string"},"old_string":{"type":"string"},"new_string":{"type":"string"}},"required":["path","old_string","new_string"]})" },
        { "run_command", "Lancia un comando", R"({"type":"object","properties":{"command":{"type":"string"}},"required":["command"]})" },
    };

    common_chat_templates_inputs inputs;
    inputs.messages             = { m_sys, m_usr };
    inputs.tools                = tools;
    inputs.use_jinja            = true;
    inputs.enable_thinking      = true;
    inputs.add_generation_prompt = true;
    inputs.reasoning_format     = COMMON_REASONING_FORMAT_DEEPSEEK;
    // Il template rende piu' chiamate nello stesso messaggio (il suo ciclo su tool_calls le separa con un
    // solo a capo), ma la grammatica PEG ne ammette piu' di una solo se il server le ammette: il default di
    // llama-server e' false (-ptcall / parallel_tool_calls: true nel corpo della richiesta lo accendono).
    // Il caso a 3 chiamate esiste per misurare il parser con quel formato, quindi qui la grammatica e' quella
    // con le chiamate parallele ammesse; con il default di produzione il parse finale di quel caso fallisce,
    // e il rapporto lo dice.
    inputs.parallel_tool_calls  = true;

    common_chat_templates_ptr tmpls(common_chat_templates_init(/* model = */ nullptr, tmpl));
    auto params = common_chat_templates_apply(tmpls.get(), inputs);
    printf("formato scelto dal template: %s, parser PEG %zu byte, tag di apertura %zu, di chiusura %zu\n",
           common_chat_format_name(params.format), params.parser.size(),
           params.thinking_start_tag.size(), params.thinking_end_tag.size());

    common_peg_arena arena;
    if (!params.parser.empty()) {
        arena.load(params.parser);
    }
    common_chat_parser_params pp(params);
    pp.parser           = arena;
    pp.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;

    auto casi = z6_casi();

    std::vector<risultato> senza_gate;
    bool                   tutti_ok = true;
    for (const auto & c : casi) {
        std::string perche;
        if (!controlla_parse_finale(pp, c, perche)) {
            printf("%-34s  FORMATO NON CORRETTO: %s\n", c.nome.c_str(), perche.c_str());
            tutti_ok = false;
            continue;
        }
        senza_gate.push_back(simula_stream(pp, c, /* gate = */ nullptr));
    }
    stampa_tabella("senza IK_Z6_PARSER_INCREMENTALE (come il server di oggi):", senza_gate);
    printf("\nanalisi finale (is_partial=false) sui casi sopra: %s\n", tutti_ok ? "formato corretto" : "DA RIVEDERE");
    if (!tutti_ok) {
        return 1;
    }

    double med_16k = 0.0;
    size_t n_16k   = 0;
    double tipico_us  = 0.0;
    size_t tipico_tok = 0;
    for (const auto & r : senza_gate) {
        if (r.lunghezza >= 12000) {
            med_16k += r.us_16k_med;
            n_16k++;
        }
        if (r.nome == "ragionamento 8K + 1 chiamata da 4K") {
            tipico_us  = r.totale_us;
            tipico_tok = (size_t) (r.lunghezza / CAR_PER_TOKEN);
        }
    }

    const double media_16k = n_16k ? med_16k / (double) n_16k : 0.0;
    printf("costo medio di una chiamata a ~16K caratteri: %.1f us (soglia %.0f us)\n", media_16k, SOGGLIA_US_16K);
    if (media_16k < SOGGLIA_US_16K) {
        printf("SOTTO SOGLIA: il parser non e' il collo di bottiglia, il passo 2 non serve.\n");
    } else {
        printf("SOPRA SOGLIA: serve il passo 2 (rianalisi incrementale dietro IK_Z6_PARSER_INCREMENTALE).\n");
    }
    if (tipico_tok > 0) {
        printf("messaggio tipico (8K ragionamento + 1 chiamata da 4K): %.2f ms in tutto, %.2f us per token "
               "(%.0f caratteri per token assunti), contro 27,75 ms del passo da un token\n",
               tipico_us / 1000.0, tipico_us / tipico_tok, CAR_PER_TOKEN);
    }

    // il gate, con la configurazione dell'ambiente: stessa tabella ripetuta acceso, per il confronto
    const z6_parse_gate & conf = z6_parse_gate::da_ambiente();
    if (!conf.enabled) {
        printf("\nIK_Z6_PARSER_INCREMENTALE non messa: tabella con il gate accesa non fatta "
               "(mettila a 1 o a K per ripeterla).\n");
        return 0;
    }
    std::vector<risultato> con_gate;
    for (const auto & c : casi) {
        z6_parse_gate gate = conf;
        con_gate.push_back(simula_stream(pp, c, &gate));
    }
    printf("\ncon IK_Z6_PARSER_INCREMENTALE=%s (K = %zu caratteri):",
           std::getenv("IK_Z6_PARSER_INCREMENTALE"), conf.min_chars);
    stampa_tabella("", con_gate);

    double tot_senza = 0.0;
    double tot_gate  = 0.0;
    for (size_t i = 0; i < con_gate.size(); i++) {
        tot_senza += senza_gate[i].totale_us;
        tot_gate += con_gate[i].totale_us;
    }
    if (tot_senza > 0.0) {
        printf("totale sulle analisi di streaming: %.2f ms senza gate, %.2f ms con il gate (%.0f%% in meno)\n",
               tot_senza / 1000.0, tot_gate / 1000.0, 100.0 * (1.0 - tot_gate / tot_senza));
    }
    return 0;
}
