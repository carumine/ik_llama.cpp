// Z6: cancello 1 di GGML_Z6_FA_SPARSA_SCELTE (Fable 85 riga 1, decisione 41a). Senza modello, una GPU, un minuto.
//   Forma di Qwen3.8-Flash-Next nei passi con bozza (build_qwen4exp.cpp, ramo `selected`): Q [256, T, 24] f32, K e V
//   q8_0 come la cache (un tensore 1D per livello visto in 3D: celle una dopo l'altra, le 2 teste KV dentro la cella),
//   nessuna maschera, elenco src[5] I32 [2304, pad16(T)] con doppioni fra le righe, indici -1 in coda e righe di
//   riempimento a -1, come ggml_indexer_mask_to_index.
//   T = 8, 9, 16; celle 32768 (sotto soglia: la leva non agisce), 65536, 131072, 196608.
// Le variabili sono lette una volta per processo: il test rilancia se stesso per tre configurazioni (base, scelte,
// scelte + verifica) e confronta le uscite byte per byte. Passa («TUTTO IDENTICO») se:
//   - le tre uscite sono identiche in ogni caso, senza NaN, e stabili fra le ripetizioni;
//   - nel log di «verifica» ci sono righe «z6 verifica scelte K/V» con «diverse 0» e nessuna con differenze
//     (buffer f16 identico alla conversione intera su tutte le celle elencate, cella 0 compresa);
//   - la riga «GGML_Z6_FA_SPARSA_SCELTE attiva» compare nei log con la leva.
// Stampa anche i tempi medi per caso di base e scelte.
//
//   flock ~/Workspace/z6/.gpu-lock env CUDA_DEVICE_ORDER=PCI_BUS_ID test-z6-fa-sparsa-scelte [--device 0]
//       [--secondi 0.3] [--dir D]
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int   D     = 256;   // testa di Qwen
constexpr int   HQ    = 24;    // teste di Q
constexpr int   HKV   = 2;     // teste di KV
constexpr int   N_IDX = 2304;  // voci per riga (n_pad di build_qwen4exp)
constexpr float SCALA = 0.0625f;

const int TT[]  = {8, 9, 16};
const int CTX[] = {32768, 65536, 131072, 196608};

const char * const VAR   = "GGML_Z6_FA_SPARSA_SCELTE";
const char * const VAR_V = "GGML_Z6_FA_SPARSA_SCELTE_VERIFICA";

struct conf { const char * tag; bool scelte, verifica; };
const conf CONF[3] = {{"base", false, false}, {"scelte", true, false}, {"verifica", true, true}};

struct rng {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30))*0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27))*0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float u() { return (float) (next() >> 40)*(2.0f/16777216.0f) - 1.0f; }
};

uint64_t fnv(const void * p, size_t n) {
    const unsigned char * b = (const unsigned char *) p;
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 0x100000001b3ull; }
    return h;
}

double ora() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::string nome_bin(const std::string & dir, const char * tag, int T, int ctx) {
    return dir + "/" + tag + "-T" + std::to_string(T) + "-c" + std::to_string(ctx) + ".bin";
}

// elenco come quello della selezione QSA: la riga j prende un nucleo comune (celle scelte da tutte le righe, ordinate)
// più una parte propria; le ultime voci di ogni riga e le righe di riempimento valgono -1
void elenco(rng & r, int T, int righe, int ctx, std::vector<int32_t> & idx) {
    idx.assign((size_t) N_IDX*righe, -1);
    std::vector<int32_t> comune(N_IDX*3/4);
    for (auto & c : comune) c = (int32_t) (r.next() % (uint64_t) ctx);
    for (int j = 0; j < T; ++j) {
        const int n_validi = N_IDX - 1 - (int) (r.next() % 200);
        std::vector<int32_t> riga(comune.begin(), comune.end());
        while ((int) riga.size() < n_validi) riga.push_back((int32_t) (r.next() % (uint64_t) ctx));
        riga.resize(n_validi);
        std::sort(riga.begin(), riga.end());
        std::copy(riga.begin(), riga.end(), idx.begin() + (size_t) j*N_IDX);
    }
}

int figlio(const std::string & dir, const char * tag, int device, double secondi) {
    ggml_backend_t gpu = ggml_backend_cuda_init(device, nullptr, nullptr);
    if (!gpu) { printf("FAIL backend CUDA %d\n", device); return 1; }
    char descr[256] = {0};
    ggml_backend_cuda_get_device_description(device, descr, sizeof(descr));
    const char * e = getenv(VAR), * ev = getenv(VAR_V);
    printf("dispositivo %d: %s; %s=%s %s=%s\n", device, descr, VAR, e ? e : "(spenta)", VAR_V, ev ? ev : "(spenta)");
    FILE * fr = fopen((dir + "/" + tag + ".txt").c_str(), "w");
    if (!fr) { printf("FAIL file dei risultati\n"); return 1; }
    for (int T : TT) {
        for (int ctx : CTX) {
            rng r{0x5A6E15F00Dull + (uint64_t) T*7919ull + (uint64_t) ctx*104729ull};
            const int righe = GGML_PAD(T, GGML_KQ_MASK_PAD);
            std::vector<float> q((size_t) D*T*HQ);
            for (float & v : q) v = 2.0f*r.u();
            const int64_t n_el = (int64_t) D*HKV*ctx;
            std::vector<float> tmp(n_el);
            std::vector<uint8_t> kq(ggml_row_size(GGML_TYPE_Q8_0, n_el)), vq(kq.size());
            for (float & v : tmp) v = 1.7f*r.u();
            ggml_quantize_chunk(GGML_TYPE_Q8_0, tmp.data(), kq.data(), 0, 1, n_el, nullptr, nullptr);
            for (float & v : tmp) v = 1.3f*r.u();
            ggml_quantize_chunk(GGML_TYPE_Q8_0, tmp.data(), vq.data(), 0, 1, n_el, nullptr, nullptr);
            std::vector<int32_t> idx;
            elenco(r, T, righe, ctx, idx);

            ggml_init_params ip = {16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
            ggml_context * c = ggml_init(ip);
            ggml_tensor * qt = ggml_new_tensor_3d(c, GGML_TYPE_F32, D, T, HQ);
            ggml_tensor * kc = ggml_new_tensor_1d(c, GGML_TYPE_Q8_0, n_el);
            ggml_tensor * vc = ggml_new_tensor_1d(c, GGML_TYPE_Q8_0, n_el);
            ggml_tensor * it = ggml_new_tensor_2d(c, GGML_TYPE_I32, N_IDX, righe);
            // vista della cache come in build_std_attention: [D, celle, teste], celle una dopo l'altra
            ggml_tensor * k = ggml_view_3d(c, kc, D, ctx, HKV, ggml_row_size(GGML_TYPE_Q8_0, D*HKV),
                                           ggml_row_size(GGML_TYPE_Q8_0, D), 0);
            ggml_tensor * v = ggml_view_3d(c, vc, D, ctx, HKV, ggml_row_size(GGML_TYPE_Q8_0, D*HKV),
                                           ggml_row_size(GGML_TYPE_Q8_0, D), 0);
            ggml_tensor * o = ggml_flash_attn_ext(c, qt, k, v, nullptr, SCALA, 0.0f, 0.0f);
            o->src[5] = it;
            ggml_cgraph * gf = ggml_new_graph(c);
            ggml_build_forward_expand(gf, o);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, gpu);
            if (!buf) { printf("FAIL memoria GPU T %d celle %d\n", T, ctx); return 1; }
            ggml_backend_tensor_set(qt, q.data(), 0, ggml_nbytes(qt));
            ggml_backend_tensor_set(kc, kq.data(), 0, ggml_nbytes(kc));
            ggml_backend_tensor_set(vc, vq.data(), 0, ggml_nbytes(vc));
            ggml_backend_tensor_set(it, idx.data(), 0, ggml_nbytes(it));

            if (ggml_backend_graph_compute(gpu, gf) != GGML_STATUS_SUCCESS) { printf("FAIL calcolo\n"); return 1; }
            std::vector<float> u(ggml_nelements(o)), dopo(ggml_nelements(o));
            ggml_backend_tensor_get(o, u.data(), 0, ggml_nbytes(o));
            long long nan = 0;
            for (float x : u) nan += !std::isfinite(x);
            FILE * fb = fopen(nome_bin(dir, tag, T, ctx).c_str(), "wb");
            if (!fb || fwrite(u.data(), 1, ggml_nbytes(o), fb) != ggml_nbytes(o)) { printf("FAIL scrittura\n"); return 1; }
            fclose(fb);

            double t0 = ora();
            ggml_backend_graph_compute(gpu, gf);
            const double stima = (ora() - t0)*1e6;
            const int reps = std::max(3, std::min(500, (int) (secondi*1e6/std::max(stima, 1.0))));
            t0 = ora();
            for (int i = 0; i < reps; ++i) ggml_backend_graph_compute_async(gpu, gf);
            ggml_backend_synchronize(gpu);
            const double medio = (ora() - t0)*1e6/reps;
            ggml_backend_tensor_get(o, dopo.data(), 0, ggml_nbytes(o));
            const int det = memcmp(u.data(), dopo.data(), ggml_nbytes(o)) == 0;
            fprintf(fr, "%d %d %.3f %d %lld %llx\n", T, ctx, medio, det, nan,
                    (unsigned long long) fnv(u.data(), ggml_nbytes(o)));
            fflush(fr);
            printf("T %2d celle %6d: %9.1f us medi su %3d chiamate%s%s\n", T, ctx, medio, reps,
                   det ? "" : ", USCITA CAMBIATA fra le ripetizioni", nan ? ", NaN o inf" : "");
            fflush(stdout);
            ggml_backend_buffer_free(buf);
            ggml_free(c);
        }
    }
    fclose(fr);
    ggml_backend_free(gpu);
    return 0;
}

int lancia(const conf & cf, const std::vector<std::string> & argomenti, const std::string & log) {
    fflush(stdout);
    fflush(stderr);
    const pid_t pid = fork();
    if (pid < 0) { perror("fork"); return -1; }
    if (pid == 0) {
        unsetenv(VAR);
        unsetenv(VAR_V);
        if (cf.scelte) setenv(VAR, "1", 1);
        if (cf.verifica) setenv(VAR_V, "1", 1);
        const int fd = open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd >= 0) { dup2(fd, 1); dup2(fd, 2); close(fd); }
        std::vector<char *> av;
        av.push_back((char *) "test-z6-fa-sparsa-scelte");
        for (const std::string & a : argomenti) av.push_back((char *) a.c_str());
        av.push_back(nullptr);
        execv("/proc/self/exe", av.data());
        _exit(127);
    }
    int st = 0;
    if (waitpid(pid, &st, 0) < 0) { perror("waitpid"); return -1; }
    return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + (WIFSIGNALED(st) ? WTERMSIG(st) : 0);
}

std::string leggi_testo(const std::string & nome) {
    std::string s;
    FILE * f = fopen(nome.c_str(), "r");
    if (!f) return s;
    char b[4096];
    size_t n;
    while ((n = fread(b, 1, sizeof(b), f)) > 0) s.append(b, n);
    fclose(f);
    return s;
}

bool file_uguali(const std::string & a, const std::string & b) {
    const std::string x = leggi_testo(a), y = leggi_testo(b);
    return !x.empty() && x == y;
}

struct riga_ris { int T, ctx, det; double us; long long nan; unsigned long long h; };

std::vector<riga_ris> leggi_ris(const std::string & nome) {
    std::vector<riga_ris> v;
    FILE * f = fopen(nome.c_str(), "r");
    if (!f) return v;
    riga_ris r;
    while (fscanf(f, "%d %d %lf %d %lld %llx", &r.T, &r.ctx, &r.us, &r.det, &r.nan, &r.h) == 6) v.push_back(r);
    fclose(f);
    return v;
}

}  // namespace

int main(int argc, char ** argv) {
    int device = 0;
    double secondi = 0.3;
    std::string dir;
    std::string tag_figlio;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) device = atoi(argv[++i]);
        else if (a == "--secondi" && i + 1 < argc) secondi = atof(argv[++i]);
        else if (a == "--dir" && i + 1 < argc) dir = argv[++i];
        else if (a == "--figlio" && i + 1 < argc) tag_figlio = argv[++i];
        else { printf("argomento sconosciuto: %s\n", a.c_str()); return 1; }
    }
    if (dir.empty()) {
        char t[] = "/tmp/z6-fa-scelte-XXXXXX";
        if (!mkdtemp(t)) { perror("mkdtemp"); return 1; }
        dir = t;
    }
    if (!tag_figlio.empty()) return figlio(dir, tag_figlio.c_str(), device, secondi);

    mkdir(dir.c_str(), 0755);
    printf("cartella %s\n", dir.c_str());
    bool ok = true;
    for (const conf & cf : CONF) {
        const std::vector<std::string> arg = {"--device", std::to_string(device), "--secondi", std::to_string(secondi),
                                              "--dir", dir, "--figlio", cf.tag};
        const std::string log = dir + "/" + cf.tag + ".log";
        const int rc = lancia(cf, arg, log);
        printf("%-8s uscita %d, log %s\n", cf.tag, rc, log.c_str());
        if (rc != 0) ok = false;
        const std::string testo = leggi_testo(log);
        if (cf.scelte && testo.find("GGML_Z6_FA_SPARSA_SCELTE attiva") == std::string::npos) {
            printf("FAIL %s: la leva non ha preso il percorso (manca la riga «attiva»)\n", cf.tag);
            ok = false;
        }
        if (cf.verifica) {
            int righe_v = 0, righe_diverse = 0;
            size_t p = 0;
            while ((p = testo.find("z6 verifica scelte ", p)) != std::string::npos) {
                const size_t fine = testo.find('\n', p);
                const std::string riga = testo.substr(p, fine - p);
                ++righe_v;
                if (riga.find("diverse 0") == std::string::npos) { ++righe_diverse; printf("  %s\n", riga.c_str()); }
                p = fine;
            }
            printf("verifica: %d righe di confronto, %d con differenze\n", righe_v, righe_diverse);
            if (righe_v == 0 || righe_diverse != 0) ok = false;
        }
    }
    const auto base = leggi_ris(dir + "/base.txt"), sc = leggi_ris(dir + "/scelte.txt"),
               ve = leggi_ris(dir + "/verifica.txt");
    if (base.size() != sc.size() || base.size() != ve.size() || base.empty()) {
        printf("FAIL risultati incompleti\n");
        return 1;
    }
    printf("\n T  celle    base us  scelte us   delta  uscite\n");
    for (size_t i = 0; i < base.size(); ++i) {
        const auto & b = base[i];
        const bool id1 = file_uguali(nome_bin(dir, "base", b.T, b.ctx), nome_bin(dir, "scelte", b.T, b.ctx));
        const bool id2 = file_uguali(nome_bin(dir, "base", b.T, b.ctx), nome_bin(dir, "verifica", b.T, b.ctx));
        const bool sano = b.det && sc[i].det && ve[i].det && !b.nan && !sc[i].nan && !ve[i].nan;
        printf("%2d %6d %10.1f %10.1f %+6.1f%%  %s%s\n", b.T, b.ctx, b.us, sc[i].us, 100.0*(sc[i].us/b.us - 1.0),
               id1 && id2 ? "identiche" : "DIVERSE", sano ? "" : " (NaN o instabili)");
        if (!(id1 && id2 && sano)) ok = false;
    }
    printf("\n%s\n", ok ? "TUTTO IDENTICO" : "FALLITO");
    return ok ? 0 : 1;
}
