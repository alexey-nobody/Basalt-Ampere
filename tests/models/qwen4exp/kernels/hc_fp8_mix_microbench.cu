// tests/models/qwen4exp/kernels/hc_fp8_mix_microbench.cu - the 2048-wide hc read's microbench (hc_fp8_mix.cu's engine
// library): whole reads on every route against the sm_86 fast route's kernels alone, at decode windows, to show where
// a window's time goes and whether the fast route's down product pays for itself (t_467ac651, hypothesis H1).
//
// Build: the ordinary CMake target (BUILD_TESTING, -DBASALT_MODELS=qwen4exp); GPU run in its own window:
//     build/hc_fp8_mix_microbench [--reps N] [--cold K] [--ts 1,2,4,8,16]
//
// What it measures.  Per window T, mode parts, injection on, a hot weight set (set 0) and a pool of K cold sets
// cycled per read (L2 cold), us per read = the median of --reps graph replays of kN consecutive reads:
//   whole    one read per route: the dispatch (hc_fp8_mix_read), the fast route (Route::Fast, T <= 2; the encoded
//            route above sm_86), the encoded route (Route::Encoded) and the legacy stream route (Route::Stream,
//            T <= 2).
//   kernels  the routes' kernels alone on scratch slot 0 (hc_fp8_mix_internal::route_kernel), every window: the down
//            half (combine + down product + finish; the stream route's fused combine+down+SiLU kernel) and the up
//            product alone.  The stream and fast routes take a window of at most kStreamKernelColumns tokens, so
//            their rows report n/a above that; above sm_86 the up product is not a single kernel, so those rows
//            report n/a there.
//   checksums  FNV-1a of mixed / R_out / inject_out per row, and the bitwise route comparisons: dispatch-vs-encoded
//            at every window, dispatch-vs-fast, fast-vs-encoded and stream-vs-encoded at T <= 2 (the routes' bits
//            are equal by construction; a DIFF here is a bench-visible bug - full correctness is
//            hc_fp8_mix_ref_parity's job).
// a.xq is not measured (null): the bench covers the hc_fp8_mix kernels, not the q8_1 rows.  Exit 77 without an
// sm_86+ device (the repo's GPU-test convention), 1 on a refused read, a CUDA error or a checksum mismatch.

#include "../../../../src/models/qwen4exp/kernels/hc_fp8_mix_internal.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CK(x)                                                                                                      \
    do {                                                                                                           \
        const cudaError_t e_ = (x);                                                                                \
        if (e_ != cudaSuccess) {                                                                                   \
            std::printf("CUDA error %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #x);           \
            std::exit(1);                                                                                          \
        }                                                                                                          \
    } while (0)

namespace basalt::kernels::hc_mb {

namespace hi = hc_fp8_mix_internal;
using hi::kDownParts;
using hi::kStreamColumns;
using hi::kStreamKernelColumns;
constexpr int H = hi::kWidth, S4 = hi::kStreams, D = hi::kTotal, LR = hi::kRank, TM = 16, CK_PARTS = 8;
constexpr int kN = 48;   // consecutive reads a graph holds, as hc_fp8_mix_ref_parity's bench

enum class Mode { None, Block, Parts };

// ---- host rounding (hc_fp8_mix_ref_parity.cu's, for the inputs and the E4M3 weight copies) -------------------------

uint16_t bf16_bits(double x) {
    const float f = (float) x;   // inputs here are representable or only feed an RNE below
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
double bf16_val(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

double g_e4m3[127];   // the non-negative E4M3 values by code
void e4m3_init() {
    for (int c = 0; c < 127; ++c) {
        const int e = c >> 3, m = c & 7;
        g_e4m3[c] = e == 0 ? std::ldexp(m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    }
}
// RNE, saturating at 448
uint8_t e4m3_code(double x) {
    const uint8_t sign = x < 0 ? 0x80 : 0;
    const double a = std::fabs(x);
    if (a >= 448) return sign | 126;
    const int hi = (int) (std::upper_bound(g_e4m3, g_e4m3 + 127, a) - g_e4m3);   // g_e4m3[hi - 1] <= a < g_e4m3[hi]
    const int lo = hi - 1;
    const double dl = a - g_e4m3[lo], dh = g_e4m3[hi] - a;
    const int c = dl < dh ? lo : dh < dl ? hi : (lo % 2 == 0 ? lo : hi);
    return sign | (uint8_t) c;
}

void quantize_rows(std::mt19937& rng, float sd, int rows, int cols, std::vector<uint8_t>& codes,
                   std::vector<uint16_t>& scales) {
    std::normal_distribution<float> nd(0.f, sd);
    codes.resize((size_t) rows * cols);
    scales.resize(rows);
    std::vector<double> w(cols);
    for (int r = 0; r < rows; ++r) {
        double mx = 0;
        for (auto& x : w) mx = std::max(mx, std::fabs(x = nd(rng)));
        scales[r] = bf16_bits(mx / 448);
        const double s = bf16_val(scales[r]);
        for (int c = 0; c < cols; ++c) codes[(size_t) r * cols + c] = e4m3_code(w[c] / s);
    }
}

// ---- device side -----------------------------------------------------------------------------------------------------

struct DevWeights {
    uint8_t *dc, *uc;        // down [LR][D], up [D][LR], E4M3
    uint16_t *ds, *us;       // BF16 row scales
};

struct Dev {
    float *R, *bo, *parts, *cw, *shared, *inj, *wn, *Rout, *mixed, *injout;
    uint16_t* winj;          // the injection rows, BF16 (shared by every weight set)
    std::vector<DevWeights> sets;
};

template <class T>
T* upload(const std::vector<T>& v) {
    T* p = nullptr;
    CK(cudaMalloc(&p, v.size() * sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

// The read of token 0's window on weight set `set`, mode parts, injection on (the decode's real shape).
HcFusedArgs args(const Dev& d, int T, int set) {
    HcFusedArgs a;
    a.T = T;
    a.n_embd = H;
    a.R = d.R;
    a.R_out = d.Rout;
    a.apply = true;
    a.bo_prev = d.bo;
    a.c_parts = d.parts;
    a.c_w = d.cw;
    a.c_shared = d.shared;
    a.c_k = CK_PARTS;
    a.inj_prev = d.inj;
    a.w_norm = d.wn;
    a.w_down = reinterpret_cast<const uint16_t*>(d.sets[set].dc);
    a.w_up = reinterpret_cast<const uint16_t*>(d.sets[set].uc);
    a.w_inject = d.winj;
    a.eps = 1e-6f;
    a.inject_out = d.injout;
    a.mixed = d.mixed;
    return a;
}

// us per item: `body` enqueues `n` items on `st`, captured into a graph and replayed; the median of `reps` replays
template <class F>
double graph_us(cudaStream_t st, int n, int reps, F&& body) {
    cudaGraph_t g;
    cudaGraphExec_t e;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
    body();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&e, g, 0));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(e, st));
    std::vector<float> ms;
    for (int r = 0; r < reps; ++r) {
        CK(cudaEventRecord(a, st));
        CK(cudaGraphLaunch(e, st));
        CK(cudaEventRecord(b, st));
        CK(cudaEventSynchronize(b));
        float x;
        CK(cudaEventElapsedTime(&x, a, b));
        ms.push_back(x);
    }
    std::sort(ms.begin(), ms.end());
    CK(cudaGraphExecDestroy(e));
    CK(cudaGraphDestroy(g));
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    return ms[ms.size() / 2] * 1e3 / n;
}

// The read on a chosen route: 0 the dispatch's, 1 the stream route, 2 the encoded route, 3 the fast route.
void read_route(const HcFusedArgs& a, int route, cudaStream_t st) {
    bool ok;
    if (route == 0) ok = hc_fp8_mix_read(a, st);
    else if (route == 1) ok = hi::read_on(a, hi::Route::Stream, st);
    else if (route == 2) ok = hi::read_on(a, hi::Route::Encoded, st);
    else ok = hi::read_on(a, hi::Route::Fast, st);
    if (!ok) {
        std::printf("hc_fp8_mix refused the read\n");
        std::exit(1);
    }
}

uint64_t fnv1a(const void* p, size_t n) {
    const unsigned char* b = (const unsigned char*) p;
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

struct Out {
    std::vector<float> Rout, mixed, inject;
};

// One read, its outputs copied back (for the checksums).
Out run_read(const Dev& d, int T, int route, int set, cudaStream_t st) {
    CK(cudaMemset(d.Rout, 0xff, (size_t) TM * D * 4));
    CK(cudaMemset(d.mixed, 0xff, (size_t) TM * H * 4));
    CK(cudaMemset(d.injout, 0xff, (size_t) TM * S4 * 4));
    read_route(args(d, T, set), route, st);
    CK(cudaStreamSynchronize(st));
    Out o;
    o.Rout.resize((size_t) T * D);
    o.mixed.resize((size_t) T * H);
    o.inject.resize((size_t) T * S4);
    CK(cudaMemcpy(o.Rout.data(), d.Rout, o.Rout.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o.mixed.data(), d.mixed, o.mixed.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o.inject.data(), d.injout, o.inject.size() * 4, cudaMemcpyDeviceToHost));
    return o;
}

bool bitwise(const Out& a, const Out& b) {
    return a.mixed == b.mixed && a.Rout == b.Rout && a.inject == b.inject;
}

// ---- the bench -------------------------------------------------------------------------------------------------------

void bench(const Dev& d, int reps, int cold, const std::vector<int>& windows, cudaStream_t st) {
    std::printf("\n== whole reads: %d consecutive reads in a graph (the first kernel of each read a programmatic "
                "dependent of the previous), median of %d replays, us per read; cold = the reads cycle through %d "
                "weight sets ==\n", kN, reps, cold);
    std::printf("  T  route       hot      cold\n");
    for (int T : windows) {
        const char* names[4] = {"dispatch", "stream", "encoded", "fast"};
        for (int route = 0; route < 4; ++route) {
            if ((route == 1 || route == 3) && T > kStreamColumns) continue;   // the stream and fast routes take up to 2
            double v[2];
            for (int k = 0; k < 2; ++k)
                v[k] = graph_us(st, kN, reps, [&] {
                    PdlScope ps(true, true);
                    for (int i = 0; i < kN; ++i) read_route(args(d, T, k ? i % cold : 0), route, st);
                });
            std::printf("  %d  %-9s  %6.2f  %6.2f\n", T, names[route], v[0], v[1]);
        }
    }
    std::printf("\n== the routes' kernels alone (scratch slot 0), us per launch: down = combine + down product + "
                "finish (the stream route's fused combine+down+SiLU kernel), up = the up product alone; the stream and "
                "fast routes take a window of at most %d tokens, the encoded route every window ==\n",
                kStreamKernelColumns);
    std::printf("  T  route       down-hot  up-hot   down-cold  up-cold\n");
    for (int T : windows) {
        struct Row {
            const char* name;
            hi::Route route;
        };
        const Row rows[3] = {{"stream", hi::Route::Stream}, {"fast", hi::Route::Fast}, {"encoded", hi::Route::Encoded}};
        for (const Row& row : rows) {
            // the stream route's kernels and the fast route take a window of at most kStreamKernelColumns tokens
            if (row.route != hi::Route::Encoded && T > kStreamKernelColumns) {
                std::printf("  %d  %-9s       n/a      n/a        n/a      n/a\n", T, row.name);
                continue;
            }
            double v[2][2];   // [cold][down, up]
            bool ok = true;
            for (int k = 0; k < 2 && ok; ++k) {
                // fill the scratch the up kernel reads with a full down half's values
                if (!hi::route_kernel(args(d, T, 0), row.route, false, st)) {
                    ok = false;
                    break;
                }
                CK(cudaStreamSynchronize(st));
                for (int u = 0; u < 2; ++u) {
                    const bool up = u == 1;
                    if (!hi::route_kernel(args(d, T, 0), row.route, up, st)) {
                        ok = false;
                        break;
                    }
                    v[k][u] = graph_us(st, kN, reps, [&] {
                        for (int i = 0; i < kN; ++i)
                            if (!hi::route_kernel(args(d, T, k ? i % cold : 0), row.route, up, st)) std::exit(1);
                    });
                }
            }
            if (!ok)
                std::printf("  %d  %-9s       n/a      n/a        n/a      n/a\n", T, row.name);
            else
                std::printf("  %d  %-9s  %8.2f  %6.2f  %10.2f  %8.2f\n", T, row.name, v[0][0], v[0][1], v[1][0],
                            v[1][1]);
        }
    }
}

// The bitwise checksums: the routes' bits are equal by construction; a DIFF is a bench-visible bug.  Every window
// compares the dispatch against the encoded route (the dispatch's wide-window path is the encoded route's); at
// T <= 2 the stream and fast routes run too, so all four routes are compared there.
int checksums(const Dev& d, const std::vector<int>& windows, cudaStream_t st) {
    std::printf("\n== checksums (mode parts, inject on): the routes bitwise against each other, and FNV-1a "
                "of the dispatch's outputs ==\n");
    std::printf("  T  dispatch-vs-enc  dispatch-vs-fast  fast-vs-encoded  stream-vs-encoded  mixed         R_out         "
                "inject\n");
    int fails = 0;
    for (int T : windows) {
        const bool wide = T > kStreamColumns;   // only the dispatch and the encoded route take a wider window
        const Out disp = run_read(d, T, 0, 0, st);
        const Out enc = run_read(d, T, 2, 0, st);
        const bool de = bitwise(disp, enc);
        bool da = true, fe = true, se = true;
        if (!wide) {
            const Out fast = run_read(d, T, 3, 0, st);
            const Out strm = run_read(d, T, 1, 0, st);
            da = bitwise(disp, fast);
            fe = bitwise(fast, enc);
            se = bitwise(strm, enc);
        }
        if (!de || (wide ? false : !da || !fe || !se)) ++fails;
        std::printf("  %d  %-16s  %-17s  %-16s  %-17s  0x%016llx  0x%016llx  0x%016llx\n", T, de ? "OK" : "DIFF",
                    wide ? "n/a" : da ? "OK" : "DIFF", wide ? "n/a" : fe ? "OK" : "DIFF",
                    wide ? "n/a" : se ? "OK" : "DIFF",
                    (unsigned long long) fnv1a(disp.mixed.data(), disp.mixed.size() * 4),
                    (unsigned long long) fnv1a(disp.Rout.data(), disp.Rout.size() * 4),
                    (unsigned long long) fnv1a(disp.inject.data(), disp.inject.size() * 4));
    }
    return fails;
}

int main_(int argc, char** argv) {
    int reps = 21, cold = 8;
    std::vector<int> ts{1, 2, 4, 8, 16};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--reps" && i + 1 < argc) reps = std::max(1, std::atoi(argv[++i]));
        else if (a == "--cold" && i + 1 < argc) cold = std::max(1, std::atoi(argv[++i]));
        else if (a == "--ts" && i + 1 < argc) {
            ts.clear();
            std::string s = argv[++i];
            size_t p = 0;
            while (p < s.size()) {
                const size_t q = s.find(',', p);
                ts.push_back(std::max(1, std::atoi(s.substr(p, q == std::string::npos ? q : q - p).c_str())));
                if (q == std::string::npos) break;
                p = q + 1;
            }
        }
    }
    std::vector<int> windows;
    for (int T : ts)
        if (T >= 1 && T <= TM) windows.push_back(T);
    if (windows.empty()) {
        std::printf("hc_fp8_mix_microbench: no window in 1..%d\n", TM);
        return 1;
    }
    int n = 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0 || cudaGetDeviceProperties(&prop, 0) != cudaSuccess ||
        prop.major * 10 + prop.minor < 86) {
        std::printf("hc_fp8_mix_microbench: no sm_86+ device\n");
        return 77;
    }
    e4m3_init();
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    const auto fill = [&](std::vector<float>& v, size_t count, float sd, float mean = 0) {
        v.resize(count);
        for (auto& x : v) x = mean + sd * nd(rng);
    };
    std::vector<float> R, bo, parts, cw, shared, inj, wn;
    fill(R, (size_t) TM * D, 1.f);
    fill(bo, (size_t) TM * H, .5f);
    fill(parts, (size_t) TM * CK_PARTS * H, .5f);
    fill(cw, (size_t) TM * CK_PARTS, .3f, .1f);
    fill(shared, (size_t) TM * H, .3f);
    fill(inj, (size_t) TM * S4, 1.f);
    fill(wn, D, .1f, 1.f);
    std::vector<uint16_t> winj((size_t) S4 * D);
    for (auto& x : winj) x = bf16_bits(.02 * nd(rng));
    std::vector<uint8_t> dc;
    std::vector<uint16_t> ds;
    std::vector<uint8_t> uc;
    std::vector<uint16_t> us;
    quantize_rows(rng, .02f, LR, D, dc, ds);
    quantize_rows(rng, .1f, D, LR, uc, us);

    Dev d{};
    d.R = upload(R);
    d.bo = upload(bo);
    d.parts = upload(parts);
    d.cw = upload(cw);
    d.shared = upload(shared);
    d.inj = upload(inj);
    d.wn = upload(wn);
    d.winj = upload(winj);
    CK(cudaMalloc(&d.Rout, (size_t) TM * D * 4));
    CK(cudaMalloc(&d.mixed, (size_t) TM * H * 4));
    CK(cudaMalloc(&d.injout, (size_t) TM * S4 * 4));
    for (int i = 0; i < cold; ++i) {
        DevWeights s{upload(dc), upload(uc), upload(ds), upload(us)};
        hc_fp8_mix_register(s.dc, s.dc, s.ds);
        hc_fp8_mix_register(s.uc, s.uc, s.us);
        d.sets.push_back(s);
    }
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::printf("hc_fp8_mix_microbench: %s (sm_%d%d), reps %d, cold %d, windows", prop.name, prop.major, prop.minor,
                reps, cold);
    for (int T : windows) std::printf(" %d", T);
    std::printf(", mode parts, inject on, q8_1 off\n");
    bench(d, reps, cold, windows, st);
    const int fails = checksums(d, windows, st);
    CK(cudaStreamDestroy(st));
    std::printf("hc_fp8_mix_microbench: %s (%d checksum failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}

}  // namespace basalt::kernels::hc_mb

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    return basalt::kernels::hc_mb::main_(argc, argv);
}