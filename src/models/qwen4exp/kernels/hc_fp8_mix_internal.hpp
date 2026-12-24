// src/models/qwen4exp/kernels/hc_fp8_mix_internal.hpp - the 2048-wide hc read's geometry and its routes past the
// dispatch (hc_fp8_mix.cu), for hc_fp8_mix_parity: a read forced onto one route, and the stream route's kernels alone.
#pragma once

#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"

namespace basalt::kernels::hc_fp8_mix_internal {

constexpr int kWidth = 2048, kRank = 256, kStreams = 4, kTotal = kWidth * kStreams;
constexpr int kDownParts = 16;            // the down product's K segments, an E4M3 activation scale each
constexpr int kStreamColumns = kHcFp8StreamColumns;   // the widest window the dispatch sends to the stream route
constexpr int kStreamKernelColumns = 2;   // the widest window the stream route's kernels take

enum class Route {
    Stream,         // up to kStreamKernelColumns tokens
    Encoded,        // the dispatch's encoded route: down_small a programmatic dependent of the combine
    EncodedPlain,   // down_small a plain launch after the combine
    Fast,           // sm_86: the fast route (hc_down_fast_sm86) at up to kStreamColumns tokens, the encoded route
                    // beyond; above sm_86 there is no fast route and the encoded route takes every window
};

/// The read with hc_fp8_mix_read's arguments on `route` (a.xq is not written); false when w_down or w_up has no copy.
bool read_on(const HcFusedArgs& a, Route route, void* stream);

/// The read's kernels alone on scratch slot 0, plain launches: `up` false everything before the up product, `up`
/// true the up product alone over what an earlier call left in slot 0.  False when w_down or w_up has no copy, the
/// stream route a window beyond kStreamKernelColumns, or (kernel-level timings) above sm_86.
bool route_kernel(const HcFusedArgs& a, Route route, bool up, void* stream);

/// The stream route's down kernel, or (`up`) its up kernel, alone as a plain launch on the first scratch slot: the up
/// kernel reads what the down kernel last wrote there. False when w_down or w_up has no copy.
bool stream_kernel(const HcFusedArgs& a, bool up, void* stream);

}  // namespace basalt::kernels::hc_fp8_mix_internal
