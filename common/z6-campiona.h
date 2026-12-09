#pragma once
// Z6: funzioni pure del livello 3 di IK_Z6_CAMPIONA_VELOCE (common/sampling.cpp).
//
// Livello 3 = stesso risultato del percorso veloce dei livelli 1 e 2 (che a sua volta coincide
// col percorso normale, livello 0, a parte l'ordine dei pareggi dentro il top-k gia' documentato
// nei livelli 1 e 2), ma senza visitare i ~248k logit uno per uno e senza copia intera dei logit:
//
//   - z6_topk_soglia / z6_argmax_soglia: scansione a blocchi. Tenuto il valore del k-esimo
//     candidato corrente (soglia, non decrescente), un blocco intero sta fuori dai candidati se
//     il suo massimo e' strettamente sotto soglia: il massimo si calcola con confronti
//     vettoriali (AVX-512 o AVX2 dove il processore li supporta, verifica in avvio come fa
//     common_sampler_sample_speculative) e i blocchi sotto soglia si saltano. I blocchi che
//     possono contenere candidati si visitano scalarmente con la stessa visita dei livelli 1 e 2,
//     quindi la soglia che sale a meta' blocco e' gestita come nel codice di sempre. Il ripiego
//     scalare (massimo di blocco calcolato scalarmente) e' sempre presente.
//     Nota NaN: il test di salto e' scritto «salta solo se max < soglia», quindi un blocco con
//     NaN non viene mai saltato e viene visitato come facevano i livelli 1 e 2.
//   - z6_traccia_modifiche: al posto della copia dei ~248k logit, registra id e valore originale
//     delle sole caselle che le bias (params.logit_bias ed elb) stanno per modificare, prima di
//     modificarle; ripristina solo quelle se la grammatica rifiuta il token.
//   - z6_camp_verifica_grammatica: il controllo sul token sorteggiato: se la grammatica accetta
//     i logit restano modificati (come il percorso normale), se rifiuta ripristina e chiede il
//     risorteggio.
//
// z6_topk_scalare e z6_argmax_scalare sono la copia esatta dei cicli dei livelli 1 e 2 e
// servono al test (tests/test-z6-campiona.cpp) come riferimento da battere.
//
// I livelli 0, 1 e 2 di IK_Z6_CAMPIONA_VELOCE non usano questo file: comportamento invariato.

#include <cstddef>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <functional>

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__)) && (__GNUC__ >= 7)
#  define Z6_CAMP_X86 1
#  include <immintrin.h>
#endif

// candidato del percorso veloce: id e valore effettivo (logit + server_biases, o valore delle
// penalita' per gli id penalizzati)
struct z6_camp_cand {
    int32_t id;
    float   logit;
};

// ---------------------------------------------------------------------------
// traccia delle modifiche ai logit: niente copia intera, solo gli id toccati
// ---------------------------------------------------------------------------

struct z6_traccia_modifiche {
    std::vector<int32_t> ids;
    std::vector<float>   valori;

    void azzera() {
        ids.clear();
        valori.clear();
    }

    // da chiamare PRIMA di modificare la casella. Lo stesso id registrato piu' volte (bias ed
    // elb che toccano lo stesso token) non e' un problema: i valori salvati sono tutti
    // l'originale e il ripristino e' idempotente.
    void registra(const float * logits, int32_t id) {
        ids.push_back(id);
        valori.push_back(logits[id]);
    }

    void ripristina(float * logits) const {
        for (size_t i = 0; i < ids.size(); ++i) {
            logits[ids[i]] = valori[i];
        }
    }
};

// Il controllo della grammatica sul token sorteggiato (un solo token, come nel livello 2):
// accetta -> i logit restano modificati dalle bias, come lascia il percorso normale dopo
// llama_sampling_prepare_impl; rifiuta -> ripristino degli id modificati e risorteggio da parte
// del chiamante attraverso il percorso normale (grammar_first), che riapplica le bias da zero.
template <typename AccettaFn>
inline bool z6_camp_verifica_grammatica(int32_t id, AccettaFn accetta,
                                        const z6_traccia_modifiche & traccia, float * logits) {
    if (accetta(id)) {
        return true;
    }
    traccia.ripristina(logits);
    return false;
}

// ---------------------------------------------------------------------------
// top-k: insieme di tutti i valori >= del k-esimo, pareggi compresi, in ordine di id
// ---------------------------------------------------------------------------

// visita identica ai livelli 1 e 2: heap minimo dei k valori correnti, candidati in ordine di id
struct z6_topk_stato {
    std::vector<float> *       heap;
    std::vector<z6_camp_cand> * out;
    int                        k;

    inline void visit(int t, float v) {
        if ((int) heap->size() < k) {
            heap->push_back(v);
            std::push_heap(heap->begin(), heap->end(), std::greater<float>());
            out->push_back(z6_camp_cand{ t, v });
        } else if (v >= heap->front()) {
            if (v > heap->front()) {
                std::pop_heap(heap->begin(), heap->end(), std::greater<float>());
                heap->back() = v;
                std::push_heap(heap->begin(), heap->end(), std::greater<float>());
            }
            out->push_back(z6_camp_cand{ t, v });
        }
    }

    inline float soglia() const { return heap->front(); }
    inline bool  pieno()  const { return (int) heap->size() >= k; }
};

// chiusura comune: visita degli id penalizzati e filtro finale, identici per ogni modo
inline float z6_topk_finisce(z6_topk_stato & st, const z6_camp_cand * over, size_t n_over,
                             int n_vocab) {
    // gli id penalizzati sono gia' stati visitati dentro visita_tratto: qui solo il filtro
    (void) over; (void) n_over; (void) n_vocab;
    const float thr = st.heap->empty() ? -INFINITY : st.heap->front();
    std::vector<z6_camp_cand> & out = *st.out;
    out.erase(std::remove_if(out.begin(), out.end(),
                             [thr](const z6_camp_cand & d) { return !(d.logit >= thr); }),
              out.end());
    return thr;
}

// riferimento: ciclo di visita esatto dei livelli 1 e 2 (un logit alla volta)
inline float z6_topk_scalare(const float * logits, const float * sb,
                             const z6_camp_cand * over, size_t n_over,
                             int k, int n_vocab,
                             std::vector<float> & heap,
                             std::vector<z6_camp_cand> & out) {
    heap.clear();
    out.clear();
    z6_topk_stato st{ &heap, &out, k };
    size_t j = 0;
    int i = 0;
    while (i < n_vocab) {
        const int stop = (j < n_over) ? over[j].id : n_vocab;
        if (sb) { for (; i < stop; ++i) st.visit(i, logits[i] + sb[i]); }
        else    { for (; i < stop; ++i) st.visit(i, logits[i]); }
        if (i < n_vocab) { st.visit(i, over[j].logit); ++i; ++j; }
    }
    return z6_topk_finisce(st, over, n_over, n_vocab);
}

// massimo scalare di un blocco di n valori (con server_biases se sb). Con NaN all'interno il
// risultato puo' diventare NaN: e' voluto, perche' i chiamanti visitano sempre i blocchi il cui
// massimo non e' strettamente sotto soglia.
static inline float z6_max_blocco_scalare(const float * v, const float * sb, int n) {
    float m = sb ? v[0] + sb[0] : v[0];
    for (int q = 1; q < n; ++q) {
        const float x = sb ? v[q] + sb[q] : v[q];
        if (x > m) m = x;
        // con NaN «x > m» e' falso: m potrebbe restare un valore non-NaN. Il blocco verrebbe
        // saltato solo se tutti i non-NaN fossero sotto soglia: gli NaN non sono candidati nei
        // livelli 1 e 2 (v >= heap.front() falso), quindi il salto resta corretto.
    }
    return m;
}

// ripiego scalare sempre presente: blocchi di 8, confronto vettoriale assente
inline float z6_topk_soglia_scalare(const float * logits, const float * sb,
                                    const z6_camp_cand * over, size_t n_over,
                                    int k, int n_vocab,
                                    std::vector<float> & heap,
                                    std::vector<z6_camp_cand> & out) {
    heap.clear();
    out.clear();
    z6_topk_stato st{ &heap, &out, k };
    size_t j = 0;
    int i = 0;
    while (i < n_vocab) {
        const int stop = (j < n_over) ? over[j].id : n_vocab;
        while (i < stop) {
            if (st.pieno() && i + 8 <= stop) {
                const float bmax = z6_max_blocco_scalare(logits + i, sb ? sb + i : nullptr, 8);
                if (!(bmax < st.soglia())) {
                    for (int q = 0; q < 8; ++q) st.visit(i + q, sb ? logits[i + q] + sb[i + q] : logits[i + q]);
                }
                i += 8;
            } else {
                st.visit(i, sb ? logits[i] + sb[i] : logits[i]);
                ++i;
            }
        }
        if (i < n_vocab) { st.visit(i, over[j].logit); ++i; ++j; }
    }
    return z6_topk_finisce(st, over, n_over, n_vocab);
}

#if defined(Z6_CAMP_X86)

// blocchi di 16 con AVX-512F
__attribute__((target("avx512f"), unused))
static float z6_topk_soglia_avx512(const float * logits, const float * sb,
                                   const z6_camp_cand * over, size_t n_over,
                                   int k, int n_vocab,
                                   std::vector<float> & heap,
                                   std::vector<z6_camp_cand> & out) {
    heap.clear();
    out.clear();
    z6_topk_stato st{ &heap, &out, k };
    size_t j = 0;
    int i = 0;
    while (i < n_vocab) {
        const int stop = (j < n_over) ? over[j].id : n_vocab;
        while (i < stop) {
            if (st.pieno() && i + 16 <= stop) {
                const __m512 x = sb ? _mm512_add_ps(_mm512_loadu_ps(logits + i), _mm512_loadu_ps(sb + i))
                                    : _mm512_loadu_ps(logits + i);
                const float bmax = _mm512_reduce_max_ps(x);
                if (!(bmax < st.soglia())) { // NaN => visita, come i livelli 1 e 2
                    for (int q = 0; q < 16; ++q) st.visit(i + q, sb ? logits[i + q] + sb[i + q] : logits[i + q]);
                }
                i += 16;
            } else {
                st.visit(i, sb ? logits[i] + sb[i] : logits[i]);
                ++i;
            }
        }
        if (i < n_vocab) { st.visit(i, over[j].logit); ++i; ++j; }
    }
    return z6_topk_finisce(st, over, n_over, n_vocab);
}

// blocchi di 8 con AVX2
__attribute__((target("avx2"), unused))
static float z6_topk_soglia_avx2(const float * logits, const float * sb,
                                 const z6_camp_cand * over, size_t n_over,
                                 int k, int n_vocab,
                                 std::vector<float> & heap,
                                 std::vector<z6_camp_cand> & out) {
    heap.clear();
    out.clear();
    z6_topk_stato st{ &heap, &out, k };
    size_t j = 0;
    int i = 0;
    while (i < n_vocab) {
        const int stop = (j < n_over) ? over[j].id : n_vocab;
        while (i < stop) {
            if (st.pieno() && i + 8 <= stop) {
                __m256 x = _mm256_loadu_ps(logits + i);
                if (sb) x = _mm256_add_ps(x, _mm256_loadu_ps(sb + i));
                __m128 h = _mm_max_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
                h = _mm_max_ps(h, _mm_movehl_ps(h, h));
                h = _mm_max_ss(h, _mm_movehdup_ps(h));
                const float bmax = _mm_cvtss_f32(h);
                if (!(bmax < st.soglia())) {
                    for (int q = 0; q < 8; ++q) st.visit(i + q, sb ? logits[i + q] + sb[i + q] : logits[i + q]);
                }
                i += 8;
            } else {
                st.visit(i, sb ? logits[i] + sb[i] : logits[i]);
                ++i;
            }
        }
        if (i < n_vocab) { st.visit(i, over[j].logit); ++i; ++j; }
    }
    return z6_topk_finisce(st, over, n_over, n_vocab);
}

#endif // Z6_CAMP_X86

// ingresso unico usato da common/sampling.cpp: sceglie il modo una sola volta per processo
inline float z6_topk_soglia(const float * logits, const float * sb,
                            const z6_camp_cand * over, size_t n_over,
                            int k, int n_vocab,
                            std::vector<float> & heap,
                            std::vector<z6_camp_cand> & out) {
#if defined(Z6_CAMP_X86)
    static const int modo = [] {
        if (__builtin_cpu_supports("avx512f")) return 2;
        if (__builtin_cpu_supports("avx2"))    return 1;
        return 0;
    }();
    if (modo == 2) return z6_topk_soglia_avx512(logits, sb, over, n_over, k, n_vocab, heap, out);
    if (modo == 1) return z6_topk_soglia_avx2(logits, sb, over, n_over, k, n_vocab, heap, out);
#endif
    return z6_topk_soglia_scalare(logits, sb, over, n_over, k, n_vocab, heap, out);
}

// ---------------------------------------------------------------------------
// greedy (temp 0): primo massimo, priorita' all'id minore come std::max_element
// ---------------------------------------------------------------------------

// riferimento: ciclo esatto dei livelli 1 e 2
inline int32_t z6_argmax_scalare(const float * logits, const float * sb,
                                 const z6_camp_cand * over, size_t n_over,
                                 int n_vocab, float & best_v) {
    int32_t best = -1;
    best_v = 0.0f;
    size_t j = 0;
    int i = 0;
    while (i < n_vocab) {
        const int stop = (j < n_over) ? over[j].id : n_vocab;
        if (sb) { for (; i < stop; ++i) { const float v = logits[i] + sb[i]; if (best < 0 || v > best_v) { best = i; best_v = v; } } }
        else    { for (; i < stop; ++i) { const float v = logits[i];       if (best < 0 || v > best_v) { best = i; best_v = v; } } }
        if (i < n_vocab) { const float v = over[j].logit; if (best < 0 || v > best_v) { best = i; best_v = v; } ++i; ++j; }
    }
    return best;
}

// Un blocco si salta solo se il suo massimo e' <= del migliore corrente: con max == best_v
// nessun elemento del blocco puo' superare il migliore, che ha id minore (si scansiona in
// ordine di id), quindi il primo massimo non cambia. Con NaN il confronto <= e' falso e il
// blocco viene visitato, come nei livelli 1 e 2.

inline int32_t z6_argmax_soglia_scalare_impl(const float * logits, const float * sb,
                                             const z6_camp_cand * over, size_t n_over,
                                             int n_vocab, float & best_v) {
    int32_t best = -1;
    best_v = 0.0f;
    size_t j = 0;
    int i = 0;
    while (i < n_vocab) {
        const int stop = (j < n_over) ? over[j].id : n_vocab;
        while (i < stop) {
            if (best >= 0 && i + 8 <= stop) {
                const float bmax = z6_max_blocco_scalare(logits + i, sb ? sb + i : nullptr, 8);
                if (!(bmax <= best_v)) {
                    for (int q = 0; q < 8; ++q) {
                        const float v = sb ? logits[i + q] + sb[i + q] : logits[i + q];
                        if (v > best_v) { best_v = v; best = i + q; }
                    }
                }
                i += 8;
            } else {
                const float v = sb ? logits[i] + sb[i] : logits[i];
                if (best < 0 || v > best_v) { best = i; best_v = v; }
                ++i;
            }
        }
        if (i < n_vocab) { const float v = over[j].logit; if (best < 0 || v > best_v) { best = i; best_v = v; } ++i; ++j; }
    }
    return best;
}

#if defined(Z6_CAMP_X86)

__attribute__((target("avx512f"), unused))
static int32_t z6_argmax_soglia_avx512_impl(const float * logits, const float * sb,
                                            const z6_camp_cand * over, size_t n_over,
                                            int n_vocab, float & best_v) {
    int32_t best = -1;
    best_v = 0.0f;
    size_t j = 0;
    int i = 0;
    while (i < n_vocab) {
        const int stop = (j < n_over) ? over[j].id : n_vocab;
        while (i < stop) {
            if (best >= 0 && i + 16 <= stop) {
                const __m512 x = sb ? _mm512_add_ps(_mm512_loadu_ps(logits + i), _mm512_loadu_ps(sb + i))
                                    : _mm512_loadu_ps(logits + i);
                const float bmax = _mm512_reduce_max_ps(x);
                if (!(bmax <= best_v)) {
                    for (int q = 0; q < 16; ++q) {
                        const float v = sb ? logits[i + q] + sb[i + q] : logits[i + q];
                        if (v > best_v) { best_v = v; best = i + q; }
                    }
                }
                i += 16;
            } else {
                const float v = sb ? logits[i] + sb[i] : logits[i];
                if (best < 0 || v > best_v) { best = i; best_v = v; }
                ++i;
            }
        }
        if (i < n_vocab) { const float v = over[j].logit; if (best < 0 || v > best_v) { best = i; best_v = v; } ++i; ++j; }
    }
    return best;
}

__attribute__((target("avx2"), unused))
static int32_t z6_argmax_soglia_avx2_impl(const float * logits, const float * sb,
                                          const z6_camp_cand * over, size_t n_over,
                                          int n_vocab, float & best_v) {
    int32_t best = -1;
    best_v = 0.0f;
    size_t j = 0;
    int i = 0;
    while (i < n_vocab) {
        const int stop = (j < n_over) ? over[j].id : n_vocab;
        while (i < stop) {
            if (best >= 0 && i + 8 <= stop) {
                __m256 x = _mm256_loadu_ps(logits + i);
                if (sb) x = _mm256_add_ps(x, _mm256_loadu_ps(sb + i));
                __m128 h = _mm_max_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
                h = _mm_max_ps(h, _mm_movehl_ps(h, h));
                h = _mm_max_ss(h, _mm_movehdup_ps(h));
                const float bmax = _mm_cvtss_f32(h);
                if (!(bmax <= best_v)) {
                    for (int q = 0; q < 8; ++q) {
                        const float v = sb ? logits[i + q] + sb[i + q] : logits[i + q];
                        if (v > best_v) { best_v = v; best = i + q; }
                    }
                }
                i += 8;
            } else {
                const float v = sb ? logits[i] + sb[i] : logits[i];
                if (best < 0 || v > best_v) { best = i; best_v = v; }
                ++i;
            }
        }
        if (i < n_vocab) { const float v = over[j].logit; if (best < 0 || v > best_v) { best = i; best_v = v; } ++i; ++j; }
    }
    return best;
}

#endif // Z6_CAMP_X86

inline int32_t z6_argmax_soglia(const float * logits, const float * sb,
                                const z6_camp_cand * over, size_t n_over,
                                int n_vocab, float & best_v) {
#if defined(Z6_CAMP_X86)
    static const int modo = [] {
        if (__builtin_cpu_supports("avx512f")) return 2;
        if (__builtin_cpu_supports("avx2"))    return 1;
        return 0;
    }();
    if (modo == 2) return z6_argmax_soglia_avx512_impl(logits, sb, over, n_over, n_vocab, best_v);
    if (modo == 1) return z6_argmax_soglia_avx2_impl(logits, sb, over, n_over, n_vocab, best_v);
#endif
    return z6_argmax_soglia_scalare_impl(logits, sb, over, n_over, n_vocab, best_v);
}
