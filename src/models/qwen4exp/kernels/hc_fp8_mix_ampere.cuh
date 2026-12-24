// src/models/qwen4exp/kernels/hc_fp8_mix_ampere.cuh - the sm_86 product path of hc_fp8_mix.cu (fork addition, not
// part of the NInfer port).  sm_86 has no FP8 tensor cores, so the FP8 MMA stage every hc_fp8_mix product runs
// through is an empty branch there - a silent zero (the defect card t_1d08c3e5 records, runtime-confirmed on an
// RTX 3060).  This file gives both routes computing kernels in the accepted sm_86 pattern of
// include/basalt/kernels/fp8_ampere/{fp8_gemm,gr_up_mix}.cuh: every E4M3 code is exactly an FP16 value (E4M3: 4
// exponent bits, bias 7, 3 mantissa bits, range 2^-9..448; FP16: 5 exponent bits, bias 15, 10 mantissa bits - the
// subnormals, zero and the NaN all land on exact FP16 values), so the tiles are converted once per chunk with
// __nv_cvt_fp8x2_to_halfraw2 - NVIDIA's software bit conversion below sm_89, exact for every code - and contracted
// as chains of m16n8k16 FP16 tensor-core MMAs with FP32 accumulation.
//
// The bits stay the v0.10 contract's:
//   - every product output is one chain of k16 MMAs in ascending k (down: 32 steps over a 512-value segment, up: 16
//     steps over the 256-value group), so a token's product does not depend on its window's width;
//   - the stream route's dot (combine_stream_down's product) and the encoded route's down kernel run the same chain
//     shape over the same segment in the same order with the same exactly-converted operands, so the two routes'
//     partials - and everything downstream of them - are bit for bit equal;
//   - the up product is one kernel for every width and route (the stream route's Latent quantization included), so
//     its bits cannot depend on the dispatch either;
//   - the combine, SiLU, inject dots, normalization and the gate/mix epilogue are the arch-neutral kernels of the
//     TU unchanged: this file replaces the products only, and A8UpEpilogue<>::finish runs on the MMA fragment layout
//     the MMAs here produce natively.
//
// Nothing here is a silent fallback: the file is included only below sm_89 (the #error below refuses any other
// build), every dispatch site carries both branches, and mma m16n8k16 needs sm_80+, so a build below that fails at
// ptxas rather than computing nothing.
#pragma once

#if BASALT_CUDA_CC >= 89
#error "hc_fp8_mix_ampere.cuh is hc_fp8_mix's sm_86 product path; it is included only below sm_89"
#endif

#include "hc_fp8_mix_encoded.cuh"
#include "hc_fp8_mix_up.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace basalt::kernels {
namespace {

// ---- the sm_86 products -------------------------------------------------------------------------------------------

// Tile geometry: the down kernel's block owns one K segment, kDownAmpereTokens tokens and kDownAmpereRows rows; the
// up kernel's block owns all four streams' kUpAmpereRows rows (kUpAmpereRows / 4 features) and, per chunk,
// kUpAmpereTokens tokens.  The shared pitch carries 8 halves of slack so a row's bytes stay 16-byte aligned and the
// fragment's 4-byte shared loads land one per bank group (as in include/basalt/kernels/fp8_ampere's kPitch).
constexpr int kDownAmpereTokens = 64, kDownAmpereRows = 32, kDownAmpereThreads = 256;
constexpr int kUpAmpereRows = 32, kUpAmpereTokens = 16, kUpAmpereThreads = 128;
constexpr int kDownAmpereK = 64, kUpAmperePitch = G::kRank + 8;
// The fast route's down product (hc_down_fast_sm86 below): one K segment and this many rank rows a block, at a
// window of at most kStreamColumns tokens.
constexpr int kFastDownRows = 32, kFastDownThreads = 128;

// Two E4M3 codes, low byte first, as one 32-bit FP16 pair (bits of __half2_raw: the conversion is exact for every
// code, normals, subnormals, zero and the NaN included - NVIDIA's software path below sm_89).
__device__ __forceinline__ std::uint32_t cvt2_e4m3_to_half(std::uint16_t codes) {
    const __half2_raw r = __nv_cvt_fp8x2_to_halfraw2(codes, __NV_E4M3);
    return static_cast<std::uint32_t>(r.x) | (static_cast<std::uint32_t>(r.y) << 16);
}

// 16 consecutive E4M3 codes as 16 FP16 words in eight 32-bit pairs, and the pair's 32 bytes to shared memory.
__device__ __forceinline__ void cvt16_e4m3_to_half16(const uint4& codes, std::uint32_t (&out)[8]) {
    const std::uint16_t* c = reinterpret_cast<const std::uint16_t*>(&codes);
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = cvt2_e4m3_to_half(c[i]);
}

__device__ __forceinline__ void store_half16(unsigned char* dst, const std::uint32_t (&v)[8]) {
    *reinterpret_cast<uint4*>(dst) = make_uint4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<uint4*>(dst + 16) = make_uint4(v[4], v[5], v[6], v[7]);
}

// One m16n8k16 FP16 MMA with FP32 accumulation (sm_80+); c keeps the FP8 MMA's fragment layout, so an epilogue
// written for the FP8 stage runs on it unchanged.
__device__ __forceinline__ void mma16816(float& c0, float& c1, float& c2, float& c3, std::uint32_t a0,
                                         std::uint32_t a1, std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                         std::uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// combine_stream_down's product on sm_86: one K segment (2 * Steps k16 steps) as an ascending-k chain of FP16 MMAs
// over the CTA's staged E4M3 weights [step][row][32] and the token's staged codes, in the order the encoded route's
// down kernel uses - so the partials' bits match that route's.  `weights` is the warp's part base, `codes` the
// segment's base of the [Columns][K] tile; the A operand is the token's codes (row g < Columns, the tile's other rows
// zero), the B operand the segment's eight weight rows; c[0..3] keep the FP8 MMA's fragment layout for the partials
// write and the reduction below it.
template <int Columns, int Rows, int Steps, int SegmentK, int K>
__device__ __forceinline__ void stream_down_dot(float (&c)[4], const std::uint8_t* weights, const std::uint8_t* codes,
                                                int g, int q) {
    static_assert(Columns >= 1 && Columns <= 8 && SegmentK == 32 * Steps);
#pragma unroll
    for (int s = 0; s < 2 * Steps; ++s) {
        const int step = s >> 1, off = (s & 1) * 16;
        const std::uint8_t* wf = weights + (step * Rows + g) * 32 + off;
        const std::uint32_t b0 = cvt2_e4m3_to_half(*reinterpret_cast<const std::uint16_t*>(wf + 2 * q));
        const std::uint32_t b1 = cvt2_e4m3_to_half(*reinterpret_cast<const std::uint16_t*>(wf + 8 + 2 * q));
        std::uint32_t a0 = 0, a2 = 0;
        if (g < Columns) {
            const std::uint8_t* xf = codes + (std::size_t) g * K + 16 * s;
            a0 = cvt2_e4m3_to_half(*reinterpret_cast<const std::uint16_t*>(xf + 2 * q));
            a2 = cvt2_e4m3_to_half(*reinterpret_cast<const std::uint16_t*>(xf + 8 + 2 * q));
        }
        mma16816(c[0], c[1], c[2], c[3], a0, 0U, a2, 0U, b0, b1);
    }
}

// The encoded route's down product on sm_86: partials[token][part][row], the raw FP32 product of one K segment's
// E4M3 codes and weights - finish_small_down's input, in its token-major layout.  A block owns one segment,
// kDownAmpereTokens tokens and kDownAmpereRows rows; every 64-k chunk converts its tiles to FP16 once (every weight
// element then serves all the block's tokens) and contracts them as the ascending-k MMA chain the stream route's dot
// runs, so the two routes' partials are bit for bit equal.
__global__ __launch_bounds__(kDownAmpereThreads) void hc_down_tiled_ampere_kernel(const std::uint8_t* __restrict__ codes,
                                                                                   const std::uint8_t* __restrict__ weights,
                                                                                   float* __restrict__ partials,
                                                                                   int columns) {
    constexpr int Parts = hi::kDownParts;
    constexpr int SegmentK = G::kTotal / Parts, Rank = G::kRank;
    constexpr int Pitch = kDownAmpereK + 8, Steps = SegmentK / kDownAmpereK;
    constexpr int kSharedBytes = (kDownAmpereTokens + kDownAmpereRows) * Pitch * 2;
    static_assert(Parts == Segment<16, 16>::kSegmentPartitions && kDownAmpereTokens % 16 == 0 &&
                  kDownAmpereRows % 16 == 0);
    auto* shared = shared_storage<kSharedBytes>();
    auto* xs = reinterpret_cast<__half*>(shared);                          // [kDownAmpereTokens][Pitch]
    auto* ws = reinterpret_cast<__half*>(shared + kDownAmpereTokens * Pitch * 2);   // [kDownAmpereRows][Pitch]
    const int part = blockIdx.x % Parts;
    const int row0 = (blockIdx.x / Parts) * kDownAmpereRows;
    const int token0 = blockIdx.y * kDownAmpereTokens;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int g = lane / 4, q = lane & 3;
    const int tg = (warp / 2) * 16, rg = (warp % 2) * 16;   // the warp's token and row group within the block
    float c[2][4]{};
#pragma unroll
    for (int chunk = 0; chunk < Steps; ++chunk) {
        const int kbase = part * SegmentK + chunk * kDownAmpereK;
        {   // the codes' tile: one 16-byte chunk a thread, zero past the window
            const int row = tid / 4, c16 = tid % 4;
            const int tok = token0 + row;
            std::uint32_t v[8]{};
            if (tok < columns)
                cvt16_e4m3_to_half16(load_vec<uint4>(codes + (std::int64_t) tok * G::kTotal + kbase + c16 * 16), v);
            store_half16(reinterpret_cast<unsigned char*>(xs) + (row * Pitch + c16 * 16) * 2, v);
        }
        if (tid < kDownAmpereRows * 4) {   // the weights' tile
            const int row = tid / 4, c16 = tid % 4;
            std::uint32_t v[8];
            cvt16_e4m3_to_half16(
                load_vec<uint4>(weights + (std::int64_t) (row0 + row) * G::kTotal + kbase + c16 * 16), v);
            store_half16(reinterpret_cast<unsigned char*>(ws) + (row * Pitch + c16 * 16) * 2, v);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kDownAmpereK / 16; ++kk) {
            const int k = kk * 16;
            const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(xs + (tg + g) * Pitch + k + 2 * q);
            const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(xs + (tg + g + 8) * Pitch + k + 2 * q);
            const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(xs + (tg + g) * Pitch + k + 8 + 2 * q);
            const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(xs + (tg + g + 8) * Pitch + k + 8 + 2 * q);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(ws + (rg + nt * 8 + g) * Pitch + k + 2 * q);
                const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(ws + (rg + nt * 8 + g) * Pitch + k + 8 + 2 * q);
                mma16816(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }
    // The partials: [token][part][row], finish_small_down's layout; the window's other tokens are not written.
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int r = rg + nt * 8 + 2 * q;
        if (token0 + tg + g < columns)
            *reinterpret_cast<float2*>(partials + ((std::int64_t) (token0 + tg + g) * Parts + part) * Rank + row0 + r) =
                make_float2(c[nt][0], c[nt][1]);
        if (token0 + tg + g + 8 < columns)
            *reinterpret_cast<float2*>(partials + ((std::int64_t) (token0 + tg + g + 8) * Parts + part) * Rank + row0 + r) =
                make_float2(c[nt][2], c[nt][3]);
    }
}

// The fast route's down product at one or two tokens on sm_86 (fork addition): the encoded route's structure at the
// stream route's bits.  The combine ran in combine_stream_encode (once per stream, not repeated in every row block's
// CTA as combine_stream_down repeats it); a block owns one K segment and kFastDownRows rank rows, stages the window's
// codes and the block's weight rows as E4M3 - one 16-byte chunk a thread - and contracts them as the ascending-k
// chain of k16 MMAs stream_down_dot runs: the same operand values (the exact FP16 image of each E4M3 code) in the
// same order, the window's other token rows zero as there.  The partials are therefore bit for bit the stream
// route's and hc_down_tiled_ampere_kernel's, and a token's bits do not depend on its window's width.  Where the
// stream route's kernel stages 64 KiB of weights a CTA at 1024 threads, this one stages one segment's rows at 128:
// the whole grid fits the device's SMs at once, which is what a one- or two-token window needs.
template <int Columns>
__global__ __launch_bounds__(kFastDownThreads) void hc_down_fast_sm86(const std::uint8_t* __restrict__ codes,
                                                                      const std::uint8_t* __restrict__ weights,
                                                                      float* __restrict__ partials) {
    constexpr int Parts = hi::kDownParts;
    constexpr int SegmentK = G::kTotal / Parts, Rank = G::kRank, Rows = kFastDownRows;
    constexpr int Pitch = SegmentK + 16;   // bytes a row takes: 16-aligned, the fragment's loads land bank-spread
    static_assert(Columns >= 1 && Columns <= 8 && Rows == kFastDownThreads / 32 * 8 && SegmentK % 16 == 0);
    __shared__ __align__(16) unsigned char storage[(Columns + Rows) * Pitch];
    auto* xs = storage;                 // [Columns][Pitch] the window's codes, E4M3
    auto* ws = storage + Columns * Pitch;   // [Rows][Pitch] the block's weight rows, E4M3
    const int part = blockIdx.x % Parts;
    const int row0 = (blockIdx.x / Parts) * Rows;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int g = lane / 4, q = lane & 3;
    constexpr int Seg16 = SegmentK / 16;
    for (int c = tid; c < Columns * Seg16; c += kFastDownThreads) {
        const int t = c / Seg16, c16 = c % Seg16;
        store_vec(xs + t * Pitch + c16 * 16,
                  load_vec<uint4>(codes + (std::int64_t) t * G::kTotal + part * SegmentK + c16 * 16));
    }
    for (int c = tid; c < Rows * Seg16; c += kFastDownThreads) {
        const int r = c / Seg16, c16 = c % Seg16;
        store_vec(ws + r * Pitch + c16 * 16,
                  load_vec<uint4>(weights + (std::int64_t) (row0 + r) * G::kTotal + part * SegmentK + c16 * 16));
    }
    __syncthreads();
    // The product: one ascending-k chain of k16 MMAs over the segment, stream_down_dot's order and operands; c keeps
    // the FP8 MMA's fragment layout (rows g and g + 8 of the window, the latter past a two-token window).
    float c[4]{};
    const int wr = warp * 8;
#pragma unroll
    for (int s = 0; s < SegmentK / 16; ++s) {
        const int k = s * 16;
        const std::uint32_t b0 =
            cvt2_e4m3_to_half(*reinterpret_cast<const std::uint16_t*>(ws + (wr + g) * Pitch + k + 2 * q));
        const std::uint32_t b1 =
            cvt2_e4m3_to_half(*reinterpret_cast<const std::uint16_t*>(ws + (wr + g) * Pitch + k + 8 + 2 * q));
        std::uint32_t a0 = 0, a2 = 0;
        if (g < Columns) {
            a0 = cvt2_e4m3_to_half(*reinterpret_cast<const std::uint16_t*>(xs + g * Pitch + k + 2 * q));
            a2 = cvt2_e4m3_to_half(*reinterpret_cast<const std::uint16_t*>(xs + g * Pitch + k + 8 + 2 * q));
        }
        mma16816(c[0], c[1], c[2], c[3], a0, 0U, a2, 0U, b0, b1);
    }
    // The partials: [token][part][row], finish_small_down's token-major layout; the window's other tokens are not
    // written (their chain rows are the zero rows above).
    if (g < Columns)
        *reinterpret_cast<float2*>(partials + ((std::int64_t) g * Parts + part) * Rank + row0 + wr + 2 * q) =
            make_float2(c[0], c[1]);
}

// The up products of hc_fp8_mix on sm_86, both routes: the rank product against w_up's kUpAmpereRows rows (eight
// features of all four streams) with the gate and mix epilogue.  Latent (the stream route): the rank vector arrives
// as FP32 values and is quantized here as finish_small_down quantizes it, and the staged rows are copied to
// `updated`.  Chunks: weight-cached sub-tiles of kUpAmpereTokens tokens, grouped_up_wide_kernel's structure.  The
// product is one ascending-k chain of k16 MMAs over the whole 256-value group in one kernel for every width and
// route, so a token's bits cannot depend on its window or on the dispatch; the MMAs' fragment layout is what
// A8UpEpilogue<>::finish reads natively.
template <bool Latent, int Chunks>
__global__ __launch_bounds__(kUpAmpereThreads, 2) void hc_up_tiled_ampere_kernel(
    const std::uint8_t* input, const float* input_scales, const std::uint8_t* weights, const Bf* weight_scales,
    UpOutput output, const float* latent, const float* staged, float* updated) {
    using S = GroupedUpSchedule<Segment<16, 16>, 16>;   // the epilogue's schedule: 32 rows, 16 tokens, 4 warps
    constexpr int Rows = S::kBlockRows, Tokens = S::kBlockTokens, Group = G::kRank, Threads = S::kThreads;
    constexpr int Pitch = kUpAmperePitch;
    static_assert(Rows == kUpAmpereRows && Tokens == kUpAmpereTokens && Threads == kUpAmpereThreads &&
                  Group == Segment<16, 16>::kUpGroup && (!Latent || Chunks == 1));
    constexpr int kEpiBytes = A8UpEpilogue<>::template kSharedBytes<S>;
    constexpr int kSharedBytes = (Rows + Tokens) * Pitch * 2 + kEpiBytes + Tokens * Rows * 2 + Tokens * 4 + Rows * 2;
    auto* shared = shared_storage<kSharedBytes>();
    auto* ws = reinterpret_cast<__half*>(shared);                                   // [Rows][Pitch]
    auto* xs = reinterpret_cast<__half*>(shared + Rows * Pitch * 2);                // [Tokens][Pitch]
    auto* epi = shared + (Rows + Tokens) * Pitch * 2;
    auto* normalized = reinterpret_cast<Bf*>(epi + kEpiBytes);
    auto* scales = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(normalized) + Tokens * Rows * 2);
    auto* row_scales = reinterpret_cast<Bf*>(reinterpret_cast<unsigned char*>(scales) + Tokens * 4);
    __shared__ float maxima[Threads / 32];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int row_begin = blockIdx.x * Rows;
    // The weights are constant across the chunks and across every read: staged once, as FP16.
#pragma unroll
    for (int c = tid; c < Rows * (Group / 16); c += Threads) {
        const int row = c / (Group / 16), c16 = c % (Group / 16);
        const int parent = row / (Rows / 4) * G::kWidth + row_begin / 4 + row % (Rows / 4);
        std::uint32_t v[8];
        cvt16_e4m3_to_half16(load_vec<uint4>(weights + (std::int64_t) parent * Group + c16 * 16), v);
        store_half16(reinterpret_cast<unsigned char*>(ws) + (row * Pitch + c16 * 16) * 2, v);
    }
    if (tid < Rows) row_scales[tid] = weight_scales[(tid / 8) * G::kWidth + row_begin / 4 + tid % 8];
    if (tid == 0) trigger_dependents();
    wait_for_dependencies();
    const int total_columns = output.columns;
    const auto load = [&](int row, int token, int) {
        const auto z = load_vec<Pair>(normalized + A8UpEpilogue<>::template at<Tokens>(row, token));
        return typename A8UpEpilogue<>::GateInput{__bfloat1622float2(z),
                                                  __bfloat1622float2(*reinterpret_cast<const Pair*>(row_scales + row))};
    };
#pragma unroll 1
    for (int ch = 0; ch < Chunks; ++ch) {
        const int c0 = ((int) blockIdx.y * Chunks + ch) * Tokens;
        if (c0 >= total_columns) break;
        const int cols = min(Tokens, total_columns - c0);
        UpOutput sub_out{output.z + (std::int64_t) c0 * G::kTotal, output.x + (std::int64_t) c0 * G::kWidth, cols};
        if (ch > 0) __syncthreads();
        if constexpr (Latent) {
            // the rank vector as FP32 values: quantized per token as finish_small_down quantizes it, stored as the
            // FP16 image of its E4M3 code (the conversion is exact, so the product sees the codes' values)
            for (int i = tid; i < (Tokens - cols) * Pitch; i += Threads)   // the rows past the window stay defined
                reinterpret_cast<unsigned short*>(xs)[(cols + i / Pitch) * Pitch + i % Pitch] = 0;
            for (int t = 0; t < cols; ++t) {
                const float v0 = latent[t * Group + tid], v1 = latent[t * Group + Threads + tid];
                const float m = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
                if (lane == 0) maxima[warp] = m;
                __syncthreads();
                float maximum = maxima[0];
#pragma unroll
                for (int i = 1; i < Threads / 32; ++i) maximum = fmaxf(maximum, maxima[i]);
                const float scale = maximum > 0 ? maximum / 448.F : 0.F;
                const float inverse = scale > 0 ? 1.F / scale : 0.F;
                reinterpret_cast<unsigned short*>(xs)[t * Pitch + tid] =
                    __nv_cvt_fp8_to_halfraw(__nv_cvt_float_to_fp8(v0 * inverse, __NV_SATFINITE, __NV_E4M3),
                                            __NV_E4M3)
                        .x;
                reinterpret_cast<unsigned short*>(xs)[t * Pitch + Threads + tid] =
                    __nv_cvt_fp8_to_halfraw(__nv_cvt_float_to_fp8(v1 * inverse, __NV_SATFINITE, __NV_E4M3),
                                            __NV_E4M3)
                        .x;
                if (tid == 0) scales[t] = scale;
                __syncthreads();
            }
            if (staged != nullptr && tid < Rows * cols) {
                const int t = tid / Rows, stream = tid % Rows / 8, f = tid % 8;
                const std::int64_t at = std::int64_t(t) * G::kTotal + stream * G::kWidth + row_begin / 4 + f;
                updated[at] = staged[at];
            }
        } else {
            // the tile's codes: [cols][Group] E4M3 as FP16, the rows past the window zero
#pragma unroll
            for (int c = tid; c < Tokens * (Group / 16); c += Threads) {
                const int row = c / (Group / 16), c16 = c % (Group / 16);
                std::uint32_t v[8]{};
                if (row < cols)
                    cvt16_e4m3_to_half16(
                        load_vec<uint4>(input + (std::int64_t) c0 * Group + row * Group + c16 * 16), v);
                store_half16(reinterpret_cast<unsigned char*>(xs) + (row * Pitch + c16 * 16) * 2, v);
            }
            if (tid < Tokens) scales[tid] = tid < cols ? input_scales[(std::int64_t) c0 + tid] : 0.F;
        }
        // the normalized rows and the gate scales the epilogue reads
        for (int i = tid; i < Tokens * G::kStreams; i += Threads) {
            const int token = i / G::kStreams, stream = i % G::kStreams;
            uint4 bits{};
            if (token < cols)
                bits = load_vec<uint4>(sub_out.z + (std::int64_t) token * G::kTotal + stream * G::kWidth +
                                            row_begin / 4);
            store_vec(normalized + A8UpEpilogue<>::template at<Tokens>(stream * (Rows / G::kStreams), token), bits);
        }
        __syncthreads();
        // the product: one ascending-k MMA chain over the whole group, then the per-token scale
        float sum[S::kMmaTokens][S::kMmaRows][4]{};
        {
            const int g = lane / 4, q = lane & 3;
            float c[4]{};
#pragma unroll
            for (int kk = 0; kk < Group / 16; ++kk) {
                const int k = kk * 16;
                const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(xs + g * Pitch + k + 2 * q);
                const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(xs + (g + 8) * Pitch + k + 2 * q);
                const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(xs + g * Pitch + k + 8 + 2 * q);
                const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(xs + (g + 8) * Pitch + k + 8 + 2 * q);
                const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(ws + (warp * 8 + g) * Pitch + k + 2 * q);
                const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(ws + (warp * 8 + g) * Pitch + k + 8 + 2 * q);
                mma16816(c[0], c[1], c[2], c[3], a0, a1, a2, a3, b0, b1);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float s = i < 2 ? scales[g] : scales[g + 8];
                sum[0][0][i] = fmaf(c[i], s, sum[0][0][i]);
            }
        }
        A8UpEpilogue<>::template finish<S, true>(sub_out, epi, sum, row_begin, 0, load);
    }
}

}  // namespace
}  // namespace basalt::kernels