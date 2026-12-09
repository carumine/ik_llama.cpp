// Test del livello 3 di IK_Z6_CAMPIONA_VELOCE (campionatore veloce a scansione a blocchi).
//
// Il livello 3 deve dare lo stesso risultato del percorso normale (livello 0), solo piu' veloce:
//   - insieme dei candidati (pareggi compresi, in ordine di id come al livello 1) identico;
//   - token scelto e numero di estrazioni del generatore identici al livello 0, a meno
//     dell'ambiguita' dei pareggi: il livello 0 passa a std::partial_sort l'array completo,
//     il percorso veloce l'insieme «tutti i >= del k-esimo» in ordine di id, quindi l'ordine
//     dei pareggi dentro il top-k e' unspecified in entrambi i casi (differenza gia'
//     documentata nei livelli 1 e 2). Un token diverso e' ammesso solo se i due candidati
//     hanno lo stesso logit e le due cumulative del sorteggio sono bit-identiche; i casi
//     sono contati e stampati.
//   - niente copia intera dei logit: gli id modificati (bias, elb) sono registrati prima e
//     ripristinati solo se la grammatica rifiuta il token.
//
// Costruire uno stato del campionatore con la grammatica vera richiede un modello, quindi la
// parte nuova e' isolata in funzioni pure in common/z6-campiona.h (scansione a soglia,
// ripristino, flusso grammatica) e testata qui, piu' il test d'integrazione senza grammatica
// che replica il percorso normale con le llama_sample_*_impl vere (src/llama-sampling.h).
//
// Solo dati finti: nessun modello, nessuna GPU, nessun testo di conversazione.

#include "z6-campiona.h"
#include "llama-sampling.h" // llama_sample_*_impl vere, usate con smpl = nullptr dove permesso

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifdef __linux__
#include <sched.h>
#endif

static int n_errori = 0;

#define CHECK(cond, ...)                                                        \
    do {                                                                        \
        if (!(cond)) {                                                          \
            ++n_errori;                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                \
            fprintf(stderr, __VA_ARGS__);                                       \
            fprintf(stderr, "\n");                                              \
            if (n_errori > 20) { fprintf(stderr, "troppi errori, esco\n"); return; } \
        }                                                                       \
    } while (0)

static constexpr int N_VOCAB = 248320; // vocabolario di produzione (Qwen)

// ---------------------------------------------------------------------------
// dati finti
// ---------------------------------------------------------------------------

// stili di logit per coprire i casi richiesti: pareggi dentro e sul bordo del top-k, -inf
enum StileLogit {
    STILE_NORMALE = 0,   // gaussiana
    STILE_NINF,          // 20% di -inf
    STILE_PAREGGI,       // quantizzati a passi di 0.5: moltissimi pareggi esatti
    STILE_PICHI,         // quasi tutti bassissimi, pochi valori alti
    STILE_UGUALI,        // tutti uguali (caso patologico: tutto in pareggio sul bordo)
    STILE_RAMPA,         // rampa decrescente con altipiani
    N_STILI
};

static void genera_logit(std::mt19937 & rng, std::vector<float> & logits, int stile) {
    const int n = (int) logits.size();
    std::normal_distribution<float> gauss(0.0f, 3.0f);
    switch (stile) {
        case STILE_NORMALE:
            for (int i = 0; i < n; ++i) logits[i] = gauss(rng);
            break;
        case STILE_NINF: {
            std::bernoulli_distribution col(0.2);
            for (int i = 0; i < n; ++i) logits[i] = col(rng) ? -INFINITY : gauss(rng);
            break;
        }
        case STILE_PAREGGI:
            for (int i = 0; i < n; ++i) logits[i] = std::floor(gauss(rng) * 2.0f) * 0.5f;
            break;
        case STILE_PICHI: {
            std::bernoulli_distribution picco(0.0002);
            for (int i = 0; i < n; ++i) logits[i] = picco(rng) ? gauss(rng) + 20.0f : -50.0f + gauss(rng);
            break;
        }
        case STILE_UGUALI:
            std::fill(logits.begin(), logits.end(), 1.25f);
            break;
        default: // STILE_RAMPA
            for (int i = 0; i < n; ++i) logits[i] = (float) (n - i) * 0.001f + (i % 97 == 0 ? 0.5f : 0.0f);
            break;
    }
}

// id penalizzati: crescenti e unici, come z6_sovrascritti nel percorso veloce
static void genera_over(std::mt19937 & rng, std::vector<int32_t> & over, size_t quantita) {
    over.clear();
    std::uniform_int_distribution<int32_t> scelta(0, N_VOCAB - 1);
    for (size_t i = 0; i < quantita; ++i) over.push_back(scelta(rng));
    std::sort(over.begin(), over.end());
    over.erase(std::unique(over.begin(), over.end()), over.end());
}

// note: i confronti fra campi si scrivono su temporanei perche' il parser di questa
// postazione scambia «campo < campo» per l'inizio di una lista di template
static bool minore_id(const z6_camp_cand & a, const z6_camp_cand & b) {
    const int32_t x = a.id, y = b.id;
    return x < y;
}

static bool uguale_id(const z6_camp_cand & a, const z6_camp_cand & b) {
    return a.id == b.id;
}

static bool minore_id_int(const z6_camp_cand & a, int32_t b) {
    const int32_t x = a.id;
    return x < b;
}

// ---------------------------------------------------------------------------
// replica del percorso normale (livello 0), senza llama_context: usa le
// llama_sample_*_impl vere con smpl = nullptr (sicuro: aggiornano solo i tempi)
// ---------------------------------------------------------------------------

struct ParametriTest {
    float temp        = 0.8f;
    int   top_k       = 40;
    float penalty_rep = 1.1f;
    float penalty_frq = 0.0f;
    float penalty_prs = 0.0f;
    bool  penalize_nl = false;
    int   nl_id       = 198; // id del newline usato nei dati finti
};

// replica di llama_sampling_prepare_impl (senza CFG, senza grammatica): applica le bias ai
// logit in posto, costruisce i candidati con le server_biases, applica le penalita' e il
// ripristino del newline. Ritorna i candidati pronti per la catena.
static void prepara_livello_0(const std::vector<float> & logit_bias,
                              const std::vector<float> * sb,
                              const std::vector<int32_t> & prev,
                              const ParametriTest & p,
                              std::vector<float> & logits,   // modificato in posto, come la produzione
                              std::vector<llama_token_data> & cur) {
    for (size_t b = 0; b < logit_bias.size(); ++b) {
        logits[b] += logit_bias[b];
    }
    cur.resize(N_VOCAB);
    if (sb) {
        for (int i = 0; i < N_VOCAB; ++i) cur[i] = llama_token_data{ i, logits[i] + (*sb)[i], 0.0f };
    } else {
        for (int i = 0; i < N_VOCAB; ++i) cur[i] = llama_token_data{ i, logits[i], 0.0f };
    }
    llama_token_data_array cur_p = { cur.data(), cur.size(), false };
    if (!prev.empty()) {
        llama_sample_repetition_penalties_impl(nullptr, &cur_p, prev.data(), prev.size(),
                                               p.penalty_rep, p.penalty_frq, p.penalty_prs);
        if (!p.penalize_nl) {
            // prepare_impl legge il logit del newline dai logit PRIMA delle penalita': le
            // penalita' qui toccano solo l'array candidati, quindi logits[nl] e' identico
            const float nl_logit = logits[p.nl_id];
            for (size_t i = 0; i < cur_p.size; ++i) {
                if (cur_p.data[i].id == p.nl_id) { cur_p.data[i].logit = nl_logit; break; }
            }
        }
    }
}

// catena del percorso veloce/normale quando il primo sampler che cambia l'insieme e' TOP_K:
// top_k -> temperatura -> sorteggio. Ritorna il token, lascia in cur i candidati finali e in
// n_out la dimensione effettiva dopo la catena (top_k_impl riduce cur_p.size, non il vettore).
static llama_token catena_topk_temp(std::vector<llama_token_data> & cur, const ParametriTest & p,
                                    std::mt19937 & rng, llama_sampling & smpl, size_t * n_out = nullptr) {
    llama_token_data_array cur_p = { cur.data(), cur.size(), false };
    llama_sample_top_k_impl(nullptr, &cur_p, p.top_k, 1);
    if (p.temp > 0.0f) {
        llama_sample_temp_impl(nullptr, &cur_p, p.temp);
        llama_token id = llama_sample_token_with_rng_impl(&smpl, &cur_p, rng);
        if (n_out) *n_out = cur_p.size;
        return id;
    }
    llama_token id = llama_sample_token_greedy_impl(nullptr, &cur_p);
    if (n_out) *n_out = cur_p.size;
    return id;
}

// percorso veloce (replica di z6_campiona_veloce livello 3): bias con tracciatura, penalita'
// sui soli id penalizzati, scansione a soglia, catena invariata.
struct EsitoVeloce {
    llama_token token = -1;
    std::vector<z6_camp_cand> candidati;  // insieme dei candidati (id, valore pre-catena)
    float thr = 0.0f;
    size_t n_catena = 0;                  // dimensione dei candidati dopo top_k+temp
};

static EsitoVeloce campiona_veloce_L3(const std::vector<float> & logit_bias,
                                      const std::vector<float> * sb,
                                      const std::vector<int32_t> & prev,
                                      const ParametriTest & p,
                                      std::vector<float> & logits,   // modificato in posto
                                      z6_traccia_modifiche & traccia,
                                      std::mt19937 & rng,
                                      llama_sampling & smpl) {
    EsitoVeloce esito;
    // 1) registra gli id che verranno modificati (chiavi delle bias), PRIMA di modificarli
    traccia.azzera();
    for (size_t b = 0; b < logit_bias.size(); ++b) {
        if (logit_bias[b] != 0.0f) traccia.registra(logits.data(), (int32_t) b);
    }
    // 2) bias in posto, come il percorso normale
    for (size_t b = 0; b < logit_bias.size(); ++b) logits[b] += logit_bias[b];

    // 3) penalta' di ripetizione sui soli id penalizzati (replica del percorso veloce)
    std::vector<z6_camp_cand> over;
    if (!prev.empty()) {
        for (int32_t t : prev) {
            over.push_back(z6_camp_cand{ t, sb ? logits[t] + (*sb)[t] : logits[t] });
        }
        std::sort(over.begin(), over.end(), minore_id);
        over.erase(std::unique(over.begin(), over.end(), uguale_id), over.end());
        std::vector<llama_token_data> piccoli(over.size());
        for (size_t i = 0; i < over.size(); ++i) piccoli[i] = llama_token_data{ over[i].id, over[i].logit, 0.0f };
        llama_token_data_array piccoli_p = { piccoli.data(), piccoli.size(), false };
        llama_sample_repetition_penalties_impl(nullptr, &piccoli_p, prev.data(), prev.size(),
                                               p.penalty_rep, p.penalty_frq, p.penalty_prs);
        for (size_t i = 0; i < over.size(); ++i) over[i].logit = piccoli[i].logit;
        if (!p.penalize_nl) {
            auto it = std::lower_bound(over.begin(), over.end(), p.nl_id, minore_id_int);
            if (it != over.end() && it->id == p.nl_id) it->logit = logits[p.nl_id];
            else over.insert(it, z6_camp_cand{ p.nl_id, logits[p.nl_id] });
        }
    }

    // 4) scansione e sorteggio
    std::vector<float> heap;
    std::vector<llama_token_data> cur;
    if (p.temp == 0.0f) {
        float best_v = 0.0f;
        int32_t best = z6_argmax_soglia(logits.data(), sb ? sb->data() : nullptr,
                                        over.data(), over.size(), N_VOCAB, best_v);
        cur.push_back(llama_token_data{ best, best_v, 0.0f });
        esito.candidati.push_back(z6_camp_cand{ best, best_v });
    } else {
        esito.thr = z6_topk_soglia(logits.data(), sb ? sb->data() : nullptr,
                                   over.data(), over.size(), p.top_k, N_VOCAB, heap, esito.candidati);
        cur.resize(esito.candidati.size());
        for (size_t i = 0; i < esito.candidati.size(); ++i) {
            cur[i] = llama_token_data{ esito.candidati[i].id, esito.candidati[i].logit, 0.0f };
        }
    }
    esito.token = catena_topk_temp(cur, p, rng, smpl, &esito.n_catena);
    return esito;
}

// ---------------------------------------------------------------------------
// test 1: scansione a soglia contro il riferimento scalare (20.000 casi)
// ---------------------------------------------------------------------------

static void test_scansione_pura() {
    printf("== test 1: scansione a soglia vs riferimento scalare (20000 casi, %d logit) ==\n", N_VOCAB);
    std::mt19937 rng(24001);
    std::vector<float> logits(N_VOCAB), sb(N_VOCAB);
    std::vector<int32_t> over_ids;
    std::vector<z6_camp_cand> over;
    std::vector<float> heap_a, heap_b;
    std::vector<z6_camp_cand> out_a, out_b;
    const int ks[3] = { 20, 40, 64 };

    for (int caso = 0; caso < 20000; ++caso) {
        const int stile = caso % N_STILI;
        genera_logit(rng, logits, stile);
        // qualche caso con -inf anche negli altri stili
        if (caso % 7 == 3) {
            std::uniform_int_distribution<int32_t> scelta(0, N_VOCAB - 1);
            for (int q = 0; q < 50; ++q) logits[scelta(rng)] = -INFINITY;
        }
        const bool con_sb = (caso % 3) == 1;
        if (con_sb) {
            std::normal_distribution<float> g2(0.0f, 1.0f);
            for (int i = 0; i < N_VOCAB; ++i) sb[i] = g2(rng);
        }
        genera_over(rng, over_ids, (size_t) (caso % 11) * 17);
        over.clear();
        {
            std::normal_distribution<float> gv(0.0f, 2.0f);
            for (int32_t t : over_ids) over.push_back(z6_camp_cand{ t, gv(rng) });
        }
        const int k = ks[caso % 3];

        // top-k: soglia vs scalare
        float thr_a = z6_topk_soglia(logits.data(), con_sb ? sb.data() : nullptr,
                                     over.data(), over.size(), k, N_VOCAB, heap_a, out_a);
        float thr_b = z6_topk_scalare(logits.data(), con_sb ? sb.data() : nullptr,
                                      over.data(), over.size(), k, N_VOCAB, heap_b, out_b);
        CHECK(std::memcmp(&thr_a, &thr_b, sizeof(float)) == 0,
              "caso %d stile %d k %d: soglia diversa %a vs %a", caso, stile, k, thr_a, thr_b);
        CHECK(out_a.size() == out_b.size(),
              "caso %d stile %d k %d: candidati %zu vs %zu", caso, stile, k, out_a.size(), out_b.size());
        if (out_a.size() == out_b.size()) {
            bool uguali = true;
            for (size_t i = 0; i < out_a.size(); ++i) {
                if (out_a[i].id != out_b[i].id || std::memcmp(&out_a[i].logit, &out_b[i].logit, 4) != 0) { uguali = false; break; }
            }
            CHECK(uguali, "caso %d stile %d k %d: insieme candidati diverso", caso, stile, k);
        }

        // greedy: argmax a soglia vs scalare
        float va = 0.0f, vb = 0.0f;
        int32_t ia = z6_argmax_soglia(logits.data(), con_sb ? sb.data() : nullptr, over.data(), over.size(), N_VOCAB, va);
        int32_t ib = z6_argmax_scalare(logits.data(), con_sb ? sb.data() : nullptr, over.data(), over.size(), N_VOCAB, vb);
        CHECK(ia == ib && std::memcmp(&va, &vb, 4) == 0,
              "caso %d stile %d: argmax %d(%a) vs %d(%a)", caso, stile, ia, va, ib, vb);
    }
    printf("   20000 casi: %s\n", n_errori == 0 ? "ok" : "ERRORI");
}

// ---------------------------------------------------------------------------
// test 2: tracciatura e ripristino degli id modificati
// ---------------------------------------------------------------------------

static void test_traccia_ripristino() {
    printf("== test 2: tracciatura/ripristino id modificati ==\n");
    std::mt19937 rng(24002);
    std::vector<float> logits(N_VOCAB), originali(N_VOCAB);
    std::normal_distribution<float> gauss(0.0f, 3.0f);
    for (int i = 0; i < N_VOCAB; ++i) logits[i] = originali[i] = gauss(rng);

    // id modificati: bias «map» + id che una elb toccherebbe, con duplicati fra le due liste
    std::uniform_int_distribution<int32_t> scelta(0, N_VOCAB - 1);
    std::vector<int32_t> ids_bias(50), ids_elb(30);
    for (auto & v : ids_bias) v = scelta(rng);
    for (auto & v : ids_elb) v = scelta(rng);

    z6_traccia_modifiche traccia;
    traccia.azzera();
    for (int32_t id : ids_bias) traccia.registra(logits.data(), id);
    for (int32_t id : ids_elb)  traccia.registra(logits.data(), id);

    // modifica come farebbero le bias e poi l'elb
    for (int32_t id : ids_bias) logits[id] += 4.0f;
    for (int32_t id : ids_elb)  logits[id] -= 2.5f;

    // qualcosa deve essere cambiato
    int diversi = 0;
    for (int i = 0; i < N_VOCAB; ++i) diversi += (std::memcmp(&logits[i], &originali[i], 4) != 0);
    CHECK(diversi > 0, "nessuna modifica applicata, il test non prova nulla");

    traccia.ripristina(logits.data());
    CHECK(std::memcmp(logits.data(), originali.data(), sizeof(float) * N_VOCAB) == 0,
          "dopo il ripristino %d logit diversi dall'originale", diversi);

    // registro vuoto: ripristino non tocca niente
    z6_traccia_modifiche vuoto;
    vuoto.azzera();
    vuoto.ripristina(logits.data());
    CHECK(std::memcmp(logits.data(), originali.data(), sizeof(float) * N_VOCAB) == 0, "registro vuoto ha modificato i logit");
    printf("   ok\n");
}

// ---------------------------------------------------------------------------
// test 3: flusso grammatica (accetta / rifiuta) sul percorso veloce
// ---------------------------------------------------------------------------

static void test_flusso_grammatica() {
    printf("== test 3: flusso grammatica accetta/rifiuta ==\n");
    std::mt19937 rng(24003);
    std::vector<float> logits(N_VOCAB), originali(N_VOCAB), pristine_altro(N_VOCAB);
    std::vector<float> bias(N_VOCAB, 0.0f);
    std::normal_distribution<float> gauss(0.0f, 3.0f);
    for (int i = 0; i < N_VOCAB; ++i) {
        logits[i] = originali[i] = pristine_altro[i] = gauss(rng);
    }
    std::uniform_int_distribution<int32_t> scelta(0, N_VOCAB - 1);
    for (int b = 0; b < 40; ++b) bias[scelta(rng)] = gauss(rng);

    ParametriTest p;
    p.temp = 0.8f;
    p.top_k = 40;
    std::vector<int32_t> prev;
    for (int i = 0; i < 64; ++i) prev.push_back(scelta(rng));
    llama_sampling smpl(N_VOCAB);

    // caso A: la grammatica ACCETTA -> i logit restano modificati, come nel percorso normale
    {
        z6_traccia_modifiche traccia;
        std::mt19937 rng_a = rng;
        EsitoVeloce e = campiona_veloce_L3(bias, nullptr, prev, p, logits, traccia, rng_a, smpl);
        bool accetta = z6_camp_verifica_grammatica(e.token, [](llama_token) { return true; }, traccia, logits.data());
        CHECK(accetta, "flusso grammatica: accetta restituisce false");
        // il percorso normale lascia i logit con le bias applicate: confronto buffer completo
        std::vector<float> logit_norm = originali;
        std::vector<llama_token_data> cur;
        prepara_livello_0(bias, nullptr, prev, p, logit_norm, cur);
        // prepare applica le bias ai logit; le penalita' non toccano i logit
        CHECK(std::memcmp(logits.data(), logit_norm.data(), sizeof(float) * N_VOCAB) == 0,
              "dopo l'accettazione i logit del percorso veloce differiscono dal normale");
        // ripristino dei logit per il caso successivo
        logits = originali;
    }

    // caso B: la grammatica RIFIUTA -> ripristino esatto, poi il percorso normale riparte pulito
    {
        z6_traccia_modifiche traccia;
        std::mt19937 rng_b = rng;
        EsitoVeloce e = campiona_veloce_L3(bias, nullptr, prev, p, logits, traccia, rng_b, smpl);
        bool accetta = z6_camp_verifica_grammatica(e.token, [](llama_token) { return false; }, traccia, logits.data());
        CHECK(!accetta, "flusso grammatica: rifiuto restituisce true");
        CHECK(std::memcmp(logits.data(), originali.data(), sizeof(float) * N_VOCAB) == 0,
              "dopo il rifiuto i logit NON sono ripristinati esattamente (e' stato tolto il ripristino dei bias?)");
        // il risorteggio del percorso normale parte da logit puliti: identico su un buffer mai toccato
        std::mt19937 rng_r1 = rng, rng_r2 = rng;
        std::vector<float> logit_toccati = logits; // gia' ripristinati
        std::vector<llama_token_data> cur1, cur2;
        llama_sampling smpl2(N_VOCAB);
        prepara_livello_0(bias, nullptr, prev, p, logit_toccati, cur1);
        llama_token t1 = catena_topk_temp(cur1, p, rng_r1, smpl2);
        llama_sampling smpl3(N_VOCAB);
        prepara_livello_0(bias, nullptr, prev, p, pristine_altro, cur2);
        llama_token t2 = catena_topk_temp(cur2, p, rng_r2, smpl3);
        CHECK(t1 == t2, "risorteggio dopo ripristino: token %d vs %d del percorso pulito", t1, t2);
        CHECK(rng_r1 == rng_r2, "risorteggio dopo ripristino: generatore divergente");
    }
    printf("   ok\n");
}

// ---------------------------------------------------------------------------
// test 4: integrazione senza grammatica, livello 3 vs percorso normale (livello 0)
// ---------------------------------------------------------------------------

// costruisce la cumulativa del sorteggio esattamente come llama_sample_token_with_rng_impl,
// sui primi n candidati (dopo la catena il vettore puo' essere piu' lungo di cur_p.size)
static std::vector<float> cumulativa_sorteggio(const llama_token_data * cur, size_t n) {
    std::vector<float> probs(n);
    if (n == 0) return probs;
    probs[0] = cur[0].logit;
    float max = probs[0];
    for (size_t j = 1; j < n; ++j) { probs[j] = cur[j].logit; max = std::max(max, probs[j]); }
    float sump = 0;
    for (size_t j = 0; j < n; ++j) { probs[j] = expf(probs[j] - max); sump += probs[j]; probs[j] = sump; }
    probs.back() += sump;
    return probs;
}

static void test_integrazione_senza_grammatica() {
    printf("== test 4: integrazione livello 3 vs percorso normale, senza grammatica (3000 casi) ==\n");
    const int N_CASI = 3000;
    std::mt19937 rng(24004);
    std::vector<float> logits_base(N_VOCAB), sb(N_VOCAB);
    std::vector<int32_t> over_ids;
    const int ks[3] = { 20, 40, 64 };
    const float temps[6] = { 0.0f, 0.2f, 0.4f, 0.6f, 0.8f, 1.0f };

    long n_pareggi_ambui = 0;   // token diverso ma equivalente (ordine dei pareggi)
    for (int caso = 0; caso < N_CASI; ++caso) {
        genera_logit(rng, logits_base, caso % N_STILI);
        if (caso % 5 == 2) { // pareggi esatti sul bordo: forza il valore del k-esimo su molti id
            std::vector<float> copia = logits_base;
            std::nth_element(copia.begin(), copia.begin() + (ks[caso % 3] - 1), copia.end(),
                             std::greater<float>());
            const float bordo = copia[ks[caso % 3] - 1];
            std::uniform_int_distribution<int32_t> scelta(0, N_VOCAB - 1);
            for (int q = 0; q < 300; ++q) logits_base[scelta(rng)] = bordo;
        }
        const bool con_sb = (caso % 4) == 1;
        if (con_sb) {
            std::normal_distribution<float> g2(0.0f, 1.0f);
            for (int i = 0; i < N_VOCAB; ++i) sb[i] = g2(rng);
        }
        // bias: 30 id con valori non nulli
        std::vector<float> bias(N_VOCAB, 0.0f);
        {
            std::uniform_int_distribution<int32_t> scelta(0, N_VOCAB - 1);
            std::normal_distribution<float> g3(0.0f, 2.0f);
            for (int b = 0; b < 30; ++b) bias[scelta(rng)] = g3(rng);
        }
        std::vector<int32_t> prev;
        const size_t n_prev = (caso % 3 == 2) ? 0 : (size_t) (1 + caso % 64);
        genera_over(rng, prev, n_prev);

        ParametriTest p;
        p.temp = temps[caso % 6];
        p.top_k = ks[caso % 3];
        p.penalty_rep = (caso % 2 == 0) ? 1.0f : 1.1f;
        p.penalty_frq = (caso % 7 == 0) ? 0.3f : 0.0f;

        // --- livello 0 ---
        std::vector<float> logit0 = logits_base;
        std::vector<llama_token_data> cur0;
        prepara_livello_0(bias, con_sb ? &sb : nullptr, prev, p, logit0, cur0);
        std::mt19937 rng0 = rng;
        llama_sampling smpl0(N_VOCAB);
        std::vector<llama_token_data> cur0_catena = cur0;
        size_t s0 = 0;
        llama_token token0 = catena_topk_temp(cur0_catena, p, rng0, smpl0, &s0);

        // --- livello 3 ---
        std::vector<float> logit3 = logits_base;
        z6_traccia_modifiche traccia;
        std::mt19937 rng3 = rng;
        llama_sampling smpl3(N_VOCAB);
        EsitoVeloce e3 = campiona_veloce_L3(bias, con_sb ? &sb : nullptr, prev, p, logit3, traccia, rng3, smpl3);

        // insieme dei candidati: il livello 0 filtrato al k-esimo valore deve coincidere
        if (p.temp > 0.0f) {
            std::vector<float> valori(cur0.size());
            for (size_t i = 0; i < cur0.size(); ++i) valori[i] = cur0[i].logit;
            std::nth_element(valori.begin(), valori.begin() + (p.top_k - 1), valori.end(), std::greater<float>());
            const float thr0 = valori[p.top_k - 1];
            size_t n_attesi = 0;
            for (size_t i = 0; i < cur0.size(); ++i) n_attesi += (cur0[i].logit >= thr0);
            CHECK(n_attesi == e3.candidati.size(),
                  "caso %d: candidati %zu attesi %zu (thr %a)", caso, e3.candidati.size(), n_attesi, thr0);
            bool uguali = n_attesi == e3.candidati.size();
            if (uguali) {
                size_t q = 0;
                for (size_t i = 0; i < cur0.size() && uguali; ++i) {
                    if (cur0[i].logit >= thr0) {
                        if (cur0[i].id != e3.candidati[q].id ||
                            std::memcmp(&cur0[i].logit, &e3.candidati[q].logit, 4) != 0) uguali = false;
                        ++q;
                    }
                }
            }
            CHECK(uguali, "caso %d stile %d k %d: insieme candidati diverso dal normale", caso, caso % N_STILI, p.top_k);
        }

        // token e generatore
        if (token0 != e3.token) {
            // Ambiguita' da pareggio, la stessa gia' documentata per i livelli 1 e 2: con pareggi
            // esatti l'ordine in ingresso a partial_sort differisce fra i due percorsi (livello 0:
            // array completo; percorso veloce: insieme di tutti i >= del k-esimo in ordine di id),
            // quindi token a pari merito possono occupare posizioni diverse. Ammesso solo se la
            // catena ha la stessa lunghezza, la cumulativa del sorteggio e' bit-identica (stessa
            // distribuzione) e i due token hanno lo stesso logit bit a bit. Casi contati e stampati.
            std::vector<llama_token_data> cur3_catena = [&] {
                std::vector<llama_token_data> c(e3.candidati.size());
                for (size_t i = 0; i < e3.candidati.size(); ++i) c[i] = llama_token_data{ e3.candidati[i].id, e3.candidati[i].logit, 0.0f };
                llama_token_data_array cp = { c.data(), c.size(), false };
                llama_sample_top_k_impl(nullptr, &cp, p.top_k, 1);
                llama_sample_temp_impl(nullptr, &cp, p.temp);
                return c;
            }();
            std::vector<float> c0 = cumulativa_sorteggio(cur0_catena.data(), s0);
            std::vector<float> c3 = cumulativa_sorteggio(cur3_catena.data(), e3.n_catena);
            const bool stessa_cumulativa = s0 == e3.n_catena &&
                                           std::memcmp(c0.data(), c3.data(), sizeof(float) * c0.size()) == 0;
            float l0 = 0.0f, l3 = 0.0f;
            for (size_t i = 0; i < s0; ++i) if (cur0_catena[i].id == token0) l0 = cur0_catena[i].logit;
            for (size_t i = 0; i < e3.n_catena; ++i) if (cur3_catena[i].id == e3.token) l3 = cur3_catena[i].logit;
            CHECK(stessa_cumulativa && std::memcmp(&l0, &l3, 4) == 0,
                  "caso %d stile %d k %d temp %g: token %d vs %d NON spiegabile dai pareggi (cumulativa %d, logit %a vs %a)",
                  caso, caso % N_STILI, p.top_k, p.temp, token0, e3.token, (int) stessa_cumulativa, l0, l3);
            ++n_pareggi_ambui;
        }
        CHECK(rng0 == rng3, "caso %d: generatore divergente (numero di estrazioni diverso)", caso);
    }
    printf("   %d casi: %s (token ambigui per ordine dei pareggi: %ld)\n",
           N_CASI, n_errori == 0 ? "ok" : "ERRORI", n_pareggi_ambui);
}

// ---------------------------------------------------------------------------
// banco: mediana per campione, livello 3 <= 150 us e <= 0.25 x livello 0
// ---------------------------------------------------------------------------

static double mediana(std::vector<double> & v) {
    if (v.empty()) return 0.0;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}

static void test_banco() {
    printf("== banco: 300 campioni, %d logit, top_k 40, temp 0.8 ==\n", N_VOCAB);
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(8, &set); // core fiso per non migrare durante le misure
    if (sched_setaffinity(0, sizeof(set), &set) != 0) printf("   (fissaggio core non riuscito)\n");
#endif
    std::mt19937 rng(24005);
    std::vector<float> logits(N_VOCAB);
    genera_logit(rng, logits, STILE_NORMALE);

    ParametriTest p;
    p.temp = 0.8f;
    p.top_k = 40;
    std::vector<z6_camp_cand> over_vuoto;

    const int N_REP = 300;
    std::vector<double> t_l0, t_l3, t_l3_g, t_l0_g;
    std::vector<float> heap;
    std::vector<z6_camp_cand> candidati;

    using clock = std::chrono::steady_clock;
    // riscaldamento
    for (int i = 0; i < 20; ++i) {
        std::vector<llama_token_data> cur(N_VOCAB);
        for (int j = 0; j < N_VOCAB; ++j) cur[j] = llama_token_data{ j, logits[j], 0.0f };
        llama_token_data_array cp = { cur.data(), cur.size(), false };
        llama_sample_top_k_impl(nullptr, &cp, p.top_k, 1);
        std::mt19937 r2 = rng; llama_sampling sm(N_VOCAB);
        volatile llama_token t = llama_sample_token_with_rng_impl(&sm, &cp, r2); (void) t;
        z6_topk_soglia(logits.data(), nullptr, nullptr, 0, p.top_k, N_VOCAB, heap, candidati);
    }

    for (int i = 0; i < N_REP; ++i) {
        // livello 0: prepara (cur completo) + top_k + temp + sorteggio
        auto t0 = clock::now();
        std::vector<llama_token_data> cur(N_VOCAB);
        for (int j = 0; j < N_VOCAB; ++j) cur[j] = llama_token_data{ j, logits[j], 0.0f };
        std::mt19937 r0 = rng; llama_sampling sm0(N_VOCAB);
        volatile llama_token id0 = catena_topk_temp(cur, p, r0, sm0); (void) id0;
        auto t1 = clock::now();
        t_l0.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());

        // livello 3: scansione a soglia + catena
        auto t2 = clock::now();
        float thr = z6_topk_soglia(logits.data(), nullptr, over_vuoto.data(), 0, p.top_k, N_VOCAB, heap, candidati); (void) thr;
        std::vector<llama_token_data> cur3(candidati.size());
        for (size_t q = 0; q < candidati.size(); ++q) cur3[q] = llama_token_data{ candidati[q].id, candidati[q].logit, 0.0f };
        std::mt19937 r3 = rng; llama_sampling sm3(N_VOCAB);
        volatile llama_token id3 = catena_topk_temp(cur3, p, r3, sm3); (void) id3;
        auto t3 = clock::now();
        t_l3.push_back(std::chrono::duration<double, std::micro>(t3 - t2).count());

        // greedy (temp 0): livello 0 = prepara + max_element; livello 3 = argmax a soglia
        auto t4 = clock::now();
        std::vector<llama_token_data> curg(N_VOCAB);
        for (int j = 0; j < N_VOCAB; ++j) curg[j] = llama_token_data{ j, logits[j], 0.0f };
        llama_token_data_array cpg = { curg.data(), curg.size(), false };
        volatile llama_token idg0 = llama_sample_token_greedy_impl(nullptr, &cpg); (void) idg0;
        auto t5 = clock::now();
        t_l0_g.push_back(std::chrono::duration<double, std::micro>(t5 - t4).count());

        auto t6 = clock::now();
        float bv = 0.0f;
        volatile int32_t idg3 = z6_argmax_soglia(logits.data(), nullptr, nullptr, 0, N_VOCAB, bv); (void) idg3;
        auto t7 = clock::now();
        t_l3_g.push_back(std::chrono::duration<double, std::micro>(t7 - t6).count());
    }

    const double m_l0 = mediana(t_l0), m_l3 = mediana(t_l3);
    const double m_l0g = mediana(t_l0_g), m_l3g = mediana(t_l3_g);
    printf("   temp 0.8 top_k 40: livello 0 mediana %.1f us, livello 3 mediana %.1f us, rapporto %.3f\n",
           m_l0, m_l3, m_l0 > 0 ? m_l3 / m_l0 : 0.0);
    printf("   greedy temp 0:     livello 0 mediana %.1f us, livello 3 mediana %.1f us, rapporto %.3f\n",
           m_l0g, m_l3g, m_l0g > 0 ? m_l3g / m_l0g : 0.0);
    CHECK(m_l3 <= 150.0, "banco: mediana livello 3 %.1f us sopra 150 us", m_l3);
    CHECK(m_l3 <= 0.25 * m_l0, "banco: mediana livello 3 %.1f us oltre 0.25x livello 0 (%.1f us)", m_l3, m_l0);
}

int main() {
    printf("test-z6-campiona: livello 3 di IK_Z6_CAMPIONA_VELOCE\n");
    test_scansione_pura();
    test_traccia_ripristino();
    test_flusso_grammatica();
    test_integrazione_senza_grammatica();
    test_banco();
    if (n_errori == 0) {
        printf("TUTTO VERDE\n");
        return 0;
    }
    printf("ERRORI: %d\n", n_errori);
    return 1;
}
