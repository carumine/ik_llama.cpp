// Uscite sintetiche nel formato del template di produzione (Qwen3.8-Flash-Next), condivise dal banco
// (test-z6-chat-parse-bench) e dal test del gate incrementale (test-z6-chat-parse-incr): il secondo deve
// confrontare i percorsi sullo STESSO testo del primo, non su una copia riscritta.
//
// I marcatori del pensiero e delle chiamate sono assemblati a pezzi: scriverli alla lettera in un file li
// farebbe sembrare veri a chi legge i log, e il parser del server li prenderebbe per tali.

#pragma once

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

static const std::string PENS_APE = std::string("<") + "think" + ">";
static const std::string PENS_CHI = std::string("<") + "/" + "think" + ">";
static const std::string TC_APE   = std::string("<") + "tool_call" + ">";
static const std::string TC_CHI   = std::string("<") + "/" + "tool_call" + ">";
static const std::string FN_APE   = std::string("<") + "function" + "=";
static const std::string FN_CHI   = std::string("<") + "/" + "function" + ">";
static const std::string PA_APE   = std::string("<") + "parameter" + "=";
static const std::string PA_CHI   = std::string("<") + "/" + "parameter" + ">";

static std::string z6_ripeti(const std::string & pezzo, size_t n_car) {
    std::string out;
    out.reserve(n_car + pezzo.size());
    while (out.size() < n_car) {
        out += pezzo;
    }
    out.resize(n_car);
    return out;
}

struct z6_chiamata {
    std::string nome;
    std::vector<std::pair<std::string, std::string>> argomenti;  // nome, valore
};

// il template separa la prima chiamata dal contenuto con due a capo, le successive con uno solo
static std::string z6_render_chiamata(const z6_chiamata & c, bool prima = true) {
    std::string out = (prima ? std::string("\n\n") : std::string("\n")) + TC_APE + "\n" + FN_APE + c.nome + ">\n";
    for (const auto & a : c.argomenti) {
        out += PA_APE + a.first + ">\n" + a.second + "\n" + PA_CHI + "\n";
    }
    out += FN_CHI + "\n" + TC_CHI;
    return out;
}

struct z6_caso {
    std::string nome;
    std::string testo;
    size_t      n_attese = 0;  // chiamate attese nel parse finale
};

static std::string z6_corpo_file(size_t n_car) {
    // un "file" finto con a capo, per non dare al parser un'unica riga infinita
    std::string out;
    out.reserve(n_car);
    int  riga = 0;
    char buf[128];
    while (out.size() < n_car) {
        std::snprintf(buf, sizeof(buf), "  riga_%d = valore + %d;\n", riga, riga * 7);
        out += buf;
        riga++;
    }
    out.resize(n_car);
    return out;
}

static std::vector<z6_caso> z6_casi() {
    const std::string pensiero_corto = "Sto leggendo cosa c'e' nella cartella e confronto i file. ";
    const std::string contenuto      = z6_ripeti("Ecco il risultato della ricerca, con i punti principali. ", 1000);

    std::vector<z6_caso> casi;

    for (size_t n_pens : { size_t(2000), size_t(8000), size_t(16000) }) {
        z6_caso c;
        c.nome  = "ragionamento " + std::to_string(n_pens) + " caratteri";
        c.testo = PENS_APE + "\n" + z6_ripeti(pensiero_corto, n_pens) + "\n" + PENS_CHI + "\n\n" + contenuto;
        c.n_attese = 0;
        casi.push_back(std::move(c));
    }

    // ragionamento + contenuto + chiamate a strumenti con argomenti lunghi
    const std::string pensiero = z6_ripeti(pensiero_corto, 8000);
    {
        z6_caso c;
        c.nome  = "ragionamento 8K + 1 chiamata da 4K";
        c.testo = PENS_APE + "\n" + pensiero + "\n" + PENS_CHI + "\n\n" + contenuto;
        c.testo += z6_render_chiamata({ "write_file", { { "path", "src/ordine/ServizioOrdini.java" },
                                                        { "content", z6_corpo_file(4000) } } });
        c.n_attese = 1;
        casi.push_back(std::move(c));
    }
    {
        z6_caso c;
        c.nome  = "ragionamento 8K + 3 chiamate da 2K-6K";
        c.testo = PENS_APE + "\n" + pensiero + "\n" + PENS_CHI + "\n\n" + contenuto;
        c.testo += z6_render_chiamata({ "read_file", { { "path", "src/ordine/Ordine.java" },
                                                       { "nota", z6_corpo_file(2000) } } });
        c.testo += z6_render_chiamata({ "edit_file", { { "path", "src/ordine/ServizioOrdini.java" },
                                                       { "old_string", z6_corpo_file(3000) },
                                                       { "new_string", z6_corpo_file(3000) } } },
                                       false);
        c.testo += z6_render_chiamata({ "run_command", { { "command", z6_corpo_file(6000) } } }, false);
        c.n_attese = 3;
        casi.push_back(std::move(c));
    }
    return casi;
}
