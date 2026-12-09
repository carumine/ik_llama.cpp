// IK_Z6_PARSER_INCREMENTALE — decisione "rianalizza o no" durante lo streaming (compito 04, passo 2).
//
// Il server, a ogni token, rianalizza tutto il testo generato fino a n_sent_text
// (server_slot::update_chat_msg): il costo cresce con la lunghezza del messaggio, e il banco sul
// template di produzione da' ~127 us a 16K caratteri, ~180 us con tre chiamate, sopra la soglia di
// 100 us decisa a priori.
//
// Questa e' la variante piu' semplice: in streaming si rianalizza solo quando puo' cambiare
// qualcosa di visibile, cioe' quando dall'ultima analisi sono arrivati almeno min_chars caratteri,
// o quando il testo nuovo contiene un carattere che puo' aprire o chiudere una struttura del
// formato. L'ultima analisi, quella con is_partial=false, si fa sempre come oggi.
//
// Garanzia: saltare un'analisi non toglie e non aggiunge testo. Il messaggio finale e la
// concatenazione di tutti i diff restano identici a oggi; cambia solo come il testo e' diviso fra
// un pezzo di streaming e l'altro. Dimostrato da tests/test-z6-chat-parse-incr.cpp.
//
// Variabili d'ambiente lette una volta all'avvio: assente o 0 = codice di oggi, identico.
//   IK_Z6_PARSER_INCREMENTALE=1        -> acceso, K = 64 caratteri (default)
//   IK_Z6_PARSER_INCREMENTALE=<K>      -> acceso, K = K caratteri (K >= 2; "0" lascia spenti)
//   IK_Z6_PARSER_INCREMENTALE_K=<K>    -> K preciso, anche con la variabile sopra a 1
//
// Intestazione sola, senza librerie nuove: la include il server e la include il test.

#pragma once

#include <cstddef>
#include <cstdlib>
#include <string>

struct z6_parse_gate {
    bool   enabled   = false;
    size_t min_chars = 64;

    // lunghezza del testo analizzato con l'ultima analisi riuscita
    size_t last_len = 0;

    // La variabile d'ambiente si legge una volta sola per processo.
    static const z6_parse_gate & da_ambiente() {
        static const z6_parse_gate gate = [] {
            z6_parse_gate g;
            const char * v = std::getenv("IK_Z6_PARSER_INCREMENTALE");
            if (v == nullptr || v[0] == '\0') {
                return g;
            }
            const long n = std::strtol(v, nullptr, 10);
            if (n == 0 && v[0] == '0') {
                return g;  // "0" e' spento, non "K = 0" che vorrebbe dire ogni token
            }
            g.enabled = true;
            if (n >= 2) {
                g.min_chars = (size_t) n;  // il numero scritto nella variabile e' K
            }
            if (const char * k = std::getenv("IK_Z6_PARSER_INCREMENTALE_K")) {
                const long kk = std::strtol(k, nullptr, 10);
                if (kk >= 1) {
                    g.min_chars = (size_t) kk;
                }
            }
            return g;
        }();
        return gate;
    }

    void reset() { last_len = 0; }

    // Vero se il testo va rianalizzato adesso. Con il gate spento risponde sempre vero: e' il
    // comportamento di oggi, e chi chiama non deve nemmeno accorgersi che il gate esiste.
    // Aggiorna last_len quando risponde vero, cosi' chi chiama deve solo chiamare.
    bool deve_analizzare(bool is_partial, size_t n_text, const std::string & testo) {
        if (!enabled || !is_partial) {
            last_len = n_text;
            return true;
        }
        if (n_text <= last_len) {
            // niente di nuovo dall'ultima analisi: oggi ne nascerebbe un diff vuoto
            return false;
        }
        if (n_text - last_len >= min_chars) {
            last_len = n_text;
            return true;
        }
        for (size_t i = last_len; i < n_text; i++) {
            switch (testo[i]) {
                case '<':
                case '>':
                case '{':
                case '}':
                case '[':
                case ']':
                case '"':
                    last_len = n_text;
                    return true;
                default:
                    break;
            }
        }
        return false;
    }
};
