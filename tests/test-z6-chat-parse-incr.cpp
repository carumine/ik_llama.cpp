// Test del gate "rianalizza o no" (compito 04, passo 2): IK_Z6_PARSER_INCREMENTALE, esempi/server/z6-parse-gate.h.
//
// Per ogni uscita sintetica del banco (z6-parse-casi.h) si percorre lo streaming due volte:
//   A) come il server di oggi: un'analisi a ogni passo;
//   B) con il gate acceso: si salta l'analisi quando deve_analizzare dice di no.
//
// Cio' che deve restare IDENTICO:
//   - il messaggio finale (is_partial=false), campo per campo;
//   - la concatenazione di tutti i diff partiti durante lo streaming: contenuto, ragionamento, nome e
//     argomenti di ogni chiamata, nello stesso ordine.
// Cio' che puo' cambiare: come il testo e' diviso fra un pezzo di streaming e l'altro, e quante analisi si
// fanno.
//
// Un caso gira anche con una stringa di stop trattenuta (n_sent_text minore della lunghezza del testo), perche'
// li' il server analizza un prefisso piu' corto di quanto abbia in mano, e il gate non deve peggiorare nulla.
//
// Solo CPU, nessun modello: la grammatica viene dal template jinja di produzione, come nel banco.

#include "chat.h"
#include "common.h"
#include "z6-parse-casi.h"
#include "../examples/server/z6-parse-gate.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static const size_t PASSO = 4;  // caratteri nuovi per passo, come nel banco

// ------------------------------------------------------------------ serializzazione a confronto
static std::string serializza_msg(const common_chat_msg & m) {
    std::ostringstream ss;
    ss << "role=[" << m.role << "]\n";
    ss << "reasoning[" << m.reasoning_content.size() << "]=[" << m.reasoning_content << "]\n";
    ss << "content[" << m.content.size() << "]=[" << m.content << "]\n";
    ss << "content_parts=" << m.content_parts.size() << "\n";
    ss << "tool_calls=" << m.tool_calls.size() << "\n";
    for (size_t i = 0; i < m.tool_calls.size(); i++) {
        const auto & tc = m.tool_calls[i];
        ss << "  tc[" << i << "] id=[" << tc.id << "] name=[" << tc.name << "] args[" << tc.arguments.size()
           << "]=[" << tc.arguments << "]\n";
    }
    return ss.str();
}

// Cio' che si confrontare e' il FLUSSO, non il numero di diff: il gate ne fa di meno e piu' grossi, quindi i
// pezzi cambiano, ma messi in coda uno dopo l'altro devono dare lo stesso testo. Un diff per volta non va
// confrontato con il suo vicino: va confrontata la concatenazione, per canale.
struct flusso {
    std::string reasoning;
    std::string content;
    struct tc {
        std::string id;
        std::string name;
        std::string args;
    };
    std::vector<tc> chiamate;

    void unisci(const common_chat_msg_diff & d) {
        reasoning += d.reasoning_content_delta;
        content += d.content_delta;
        if (d.tool_call_index == std::string::npos) {
            return;
        }
        while (chiamate.size() <= d.tool_call_index) {
            chiamate.push_back({});
        }
        chiamate[d.tool_call_index].id += d.tool_call_delta.id;
        chiamate[d.tool_call_index].name += d.tool_call_delta.name;
        chiamate[d.tool_call_index].args += d.tool_call_delta.arguments;
    }

    std::string per_il_confronto() const {
        std::ostringstream ss;
        ss << "reasoning[" << reasoning.size() << "]=[" << reasoning << "]\n";
        ss << "content[" << content.size() << "]=[" << content << "]\n";
        ss << "chiamate=" << chiamate.size() << "\n";
        for (size_t i = 0; i < chiamate.size(); i++) {
            ss << "  tc[" << i << "] id=[" << chiamate[i].id << "] name=[" << chiamate[i].name << "] args["
               << chiamate[i].args.size() << "]=[" << chiamate[i].args << "]\n";
        }
        return ss.str();
    }
};

// ------------------------------------------------------------------ un percorso di streaming
struct percorso {
    std::string finale;      // messaggio finale, serializzato
    flusso      flusso_;     // concatenazione dei diff per canale, nell'ordine in cui sono partiti
    size_t      analisi   = 0;
    size_t      saltate   = 0;
    size_t      n_diff    = 0;
    size_t      errori    = 0;
};

// ritardo_stop > 0 modella la stringa di stop trattenuta: il server analizza generated_text.substr(0,
// n_sent_text) con n_sent_text piu' corto del testo che ha in mano.
static percorso esegui(const common_chat_parser_params & pp, const std::string & testo, z6_parse_gate * gate,
                       size_t ritardo_stop) {
    percorso  p;
    common_chat_msg prev;
    for (size_t n = PASSO; n < testo.size(); n += PASSO) {
        const size_t n_sent = n > ritardo_stop ? n - ritardo_stop : 0;
        if (gate != nullptr && !gate->deve_analizzare(/* is_partial = */ true, n_sent, testo)) {
            p.saltate++;
            continue;
        }
        common_chat_msg msg;
        try {
            msg = common_chat_parse(testo.substr(0, n_sent), /* is_partial = */ true, pp);
            for (const auto & d : common_chat_msg_diff::compute_diffs(prev, msg)) {
                p.flusso_.unisci(d);
                p.n_diff++;
            }
        } catch (const std::exception & e) {
            p.errori++;
        }
        prev = msg;
        p.analisi++;
    }
    // l'analisi finale si fa sempre, con il testo tutto rilasciato
    try {
        common_chat_msg msg = common_chat_parse(testo, /* is_partial = */ false, pp);
        for (const auto & d : common_chat_msg_diff::compute_diffs(prev, msg)) {
            p.flusso_.unisci(d);
            p.n_diff++;
        }
        p.finale = serializza_msg(msg);
    } catch (const std::exception & e) {
        p.errori++;
        p.finale = std::string("ECCEZIONE: ") + e.what();
    }
    return p;
}

// ------------------------------------------------------------------ prova unitaria del gate
static int prova_gate(size_t & n_fallite) {
    int prima = (int) n_fallite;

    // spento: sempre vero, e lo stato non conta
    {
        z6_parse_gate g;
        g.enabled = false;
        std::string testo = "testo qualunque senza nulla di speciale";
        for (size_t n = 1; n <= testo.size(); n++) {
            if (!g.deve_analizzare(true, n, testo)) {
                printf("  GATE SPENTO non ha risposto vero a %zu\n", n);
                n_fallite++;
            }
        }
    }

    // acceso, testo senza caratteri strutturali: salta finche' non arrivano K caratteri
    {
        z6_parse_gate g;
        g.enabled   = true;
        g.min_chars = 64;
        std::string testo(200, 'a');
        size_t fatte = 0;
        for (size_t n = 1; n <= testo.size(); n++) {
            if (g.deve_analizzare(true, n, testo)) {
                fatte++;
            }
        }
        if (fatte != 200 / 64) {
            printf("  GATE: %zu analisi su 200 caratteri, attese %zu\n", fatte, (size_t) 200 / 64);
            n_fallite++;
        }
    }

    // acceso, un carattere strutturale forza l'analisi anche sotto K
    {
        z6_parse_gate g;
        g.enabled   = true;
        g.min_chars = 64;
        std::string testo = "parola " + std::string("<") + "tool_call" + ">";
        bool        dopo  = false;
        for (size_t n = 1; n <= testo.size(); n++) {
            if (g.deve_analizzare(true, n, testo) && n < 64) {
                dopo = true;
            }
        }
        if (!dopo) {
            printf("  GATE: il marcatore non ha forzato l'analisi sotto K\n");
            n_fallite++;
        }
    }

    // niente di nuovo dall'ultima analisi: falso
    {
        z6_parse_gate g;
        g.enabled   = true;
        g.min_chars = 64;
        std::string testo = "abc";
        g.deve_analizzare(true, 3, testo);
        if (g.deve_analizzare(true, 3, testo)) {
            printf("  GATE: ha chiesto un'analisi senza testo nuovo\n");
            n_fallite++;
        }
        g.reset();
        if (g.last_len != 0) {
            printf("  GATE: reset non ha azzero lo stato\n");
            n_fallite++;
        }
    }

    // is_partial=false: si analizza sempre, anche con il gate acceso
    {
        z6_parse_gate g;
        g.enabled   = true;
        g.min_chars = 64;
        std::string testo = "corto";
        g.deve_analizzare(true, testo.size(), testo);
        if (!g.deve_analizzare(false, testo.size(), testo)) {
            printf("  GATE: ha saltato l'analisi finale\n");
            n_fallite++;
        }
    }

    return (int) (n_fallite - prima);
}

// ------------------------------------------------------------------ main
static std::string leggi_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return "";
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static std::string trova_template() {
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

static void primo_diverso(const std::string & a, const std::string & b, const char * cosa) {
    size_t i = 0;
    while (i < a.size() && i < b.size() && a[i] == b[i]) {
        i++;
    }
    size_t da = a.rfind('\n', i);
    size_t db = b.rfind('\n', i);
    printf("  %s diverso dal byte %zu:\n    oggi: %s\n    gate: %s\n", cosa, i,
           a.substr(da == std::string::npos ? 0 : da + 1, 160).c_str(),
           b.substr(db == std::string::npos ? 0 : db + 1, 160).c_str());
}

int main() {
    const std::string path_template = trova_template();
    if (path_template.empty()) {
        fprintf(stderr, "template non trovato\n");
        return 1;
    }
    const std::string tmpl = leggi_file(path_template);

    common_chat_msg m_sys;
    m_sys.role    = "system";
    m_sys.content = "Sei un assistente che lavora su un repository.";
    common_chat_msg m_usr;
    m_usr.role    = "user";
    m_usr.content = "Controlla il servizio ordini e sistema il bug.";

    std::vector<common_chat_tool> tools = {
        { "read_file", "Leggi un file", R"({"type":"object","properties":{"path":{"type":"string"},"nota":{"type":"string"}},"required":["path"]})" },
        { "write_file", "Scrivi un file", R"({"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]})" },
        { "edit_file", "Modifica un file", R"({"type":"object","properties":{"path":{"type":"string"},"old_string":{"type":"string"},"new_string":{"type":"string"}},"required":["path","old_string","new_string"]})" },
        { "run_command", "Lancia un comando", R"({"type":"object","properties":{"command":{"type":"string"}},"required":["command"]})" },
    };

    common_chat_templates_inputs inputs;
    inputs.messages              = { m_sys, m_usr };
    inputs.tools                 = tools;
    inputs.use_jinja             = true;
    inputs.enable_thinking       = true;
    inputs.add_generation_prompt = true;
    inputs.reasoning_format      = COMMON_REASONING_FORMAT_DEEPSEEK;
    inputs.parallel_tool_calls   = true;  // il caso a 3 chiamate ha bisogno della grammatica con le parallele

    common_chat_templates_ptr tmpls(common_chat_templates_init(/* model = */ nullptr, tmpl));
    auto params = common_chat_templates_apply(tmpls.get(), inputs);
    common_peg_arena arena;
    if (!params.parser.empty()) {
        arena.load(params.parser);
    }
    common_chat_parser_params pp(params);
    pp.parser           = arena;
    pp.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;

    size_t fallite = 0;
    printf("gate, prova unitaria della decisione:\n");
    prova_gate(fallite);
    printf("  %s\n", fallite == 0 ? "ok" : "FALLITA");

    printf("\npercorsi a confronto (K = 64 caratteri):\n");
    printf("%-36s %8s %8s %8s %8s %10s %10s %s\n", "caso", "caratt", "analisi", "saltate", "diff", "flusso oggi",
           "flusso gate", "esito");
    for (const auto & c : z6_casi()) {
        // 1) streaming semplice
        percorso oggi = esegui(pp, c.testo, /* gate = */ nullptr, 0);
        z6_parse_gate gate;
        gate.enabled   = true;
        gate.min_chars = 64;
        percorso g = esegui(pp, c.testo, &gate, 0);

        const std::string fa = oggi.flusso_.per_il_confronto();
        const std::string fb = g.flusso_.per_il_confronto();
        bool              ok = oggi.finale == g.finale && fa == fb && oggi.errori == g.errori;
        printf("%-36s %8zu %8zu %8zu %8zu %10zu %10zu %s\n", c.nome.c_str(), c.testo.size(), g.analisi, g.saltate,
               g.n_diff, fa.size(), fb.size(), ok ? "identici" : "DIVERSI");
        if (!ok) {
            fallite++;
            if (oggi.finale != g.finale) {
                primo_diverso(oggi.finale, g.finale, "messaggio finale");
            }
            if (fa != fb) {
                primo_diverso(fa, fb, "flusso dei diff");
            }
        }
        if (g.analisi >= oggi.analisi) {
            printf("  attenzione: il gate non ha saltato nessuna analisi (%zu di %zu)\n", g.analisi, oggi.analisi);
        }

        // 2) stringa di stop trattenuta: n_sent_text 12 caratteri piu' corto del testo in mano
        percorso   oggi_stop = esegui(pp, c.testo, nullptr, 12);
        z6_parse_gate gate2;
        gate2.enabled   = true;
        gate2.min_chars = 64;
        percorso g_stop  = esegui(pp, c.testo, &gate2, 12);
        const std::string sa = oggi_stop.flusso_.per_il_confronto();
        const std::string sb = g_stop.flusso_.per_il_confronto();
        bool ok_stop = oggi_stop.finale == g_stop.finale && sa == sb && oggi_stop.errori == g_stop.errori;
        printf("%-36s %8zu %8zu %8zu %8zu %10zu %10zu %s\n", "  + stop trattenuta (12 caratteri)", c.testo.size(),
               g_stop.analisi, g_stop.saltate, g_stop.n_diff, sa.size(), sb.size(), ok_stop ? "identici" : "DIVERSI");
        if (!ok_stop) {
            fallite++;
            if (oggi_stop.finale != g_stop.finale) {
                primo_diverso(oggi_stop.finale, g_stop.finale, "messaggio finale (stop trattenuto)");
            }
            if (sa != sb) {
                primo_diverso(sa, sb, "flusso dei diff (stop trattenuto)");
            }
        }
    }

    printf("\n%s\n", fallite == 0 ? "TUTTO IDENTICO: il gate non cambia il risultato" : "CONFRONTO DA RIVEDERE");
    return fallite == 0 ? 0 : 1;
}
