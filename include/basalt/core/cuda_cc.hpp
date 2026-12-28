// include/basalt/core/cuda_cc.hpp - the one compute capability this build's kernels are compiled for.
//
// This fork builds for 8.6, an Ampere card; cmake/target_arch.cmake also accepts 8.9 (Ada Lovelace), 12.0 (a discrete
// Blackwell card) and 12.1 (the integrated Blackwell GPU of a system-on-chip). The build sets BASALT_CUDA_CC
// (cmake/target_arch.cmake) from CMAKE_CUDA_ARCHITECTURES; every "is this card ours" check reads these names, so no
// file spells the number.
#pragma once

#include <string>

#ifndef BASALT_CUDA_CC
#define BASALT_CUDA_CC 120
#endif

namespace basalt::core {

inline constexpr int kCudaCC = BASALT_CUDA_CC;          ///< 86, 89, 120 or 121
inline constexpr int kCudaCCMajor = kCudaCC / 10;
inline constexpr int kCudaCCMinor = kCudaCC % 10;

/// Whether a card of compute capability major.minor runs this build's main kernels.
inline constexpr bool cuda_cc_is_ours(int major, int minor) { return major == kCudaCCMajor && minor == kCudaCCMinor; }

/// Whether this build carries peer cubins for a card of compute capability major.minor.
inline constexpr bool cuda_cc_peer_compiled(int major, int minor) {
    if (cuda_cc_is_ours(major, minor)) return true;
#if defined(BASALT_PEER_ADA)
    if (major == 8 && minor == 9) return true;
#endif
#if defined(BASALT_PEER_AMPERE)
    if (major == 8 && (minor == 6 || minor == 0)) return true;
#endif
    return false;
}

/// The build's "sm_86" (or "sm_89" / "sm_120" / "sm_121"), for messages.
inline std::string cuda_cc_name() { return "sm_" + std::to_string(kCudaCC); }
/// The build's "8.6" (or "8.9" / "12.0" / "12.1"), for messages.
inline std::string cuda_cc_dotted() { return std::to_string(kCudaCCMajor) + "." + std::to_string(kCudaCCMinor); }

/// Only the two Blackwell builds point the other one's card at the package that runs it (12.1 under a 12.0 build,
/// 12.0 under a 12.1 build), as the rest of "<card> is ..."; this fork's sm_86 build refuses every card of another
/// architecture with no package hint. build_cc is kCudaCC; the tests pass both.
inline std::string cuda_cc_package_hint(int major, int minor, int build_cc) {
    const int cc = major * 10 + minor;
    if (build_cc == 120 && cc == 121)
        return "sm_121, an integrated Blackwell: this build is for sm_120 (discrete cards); the arm64 package "
               "(basalt-vX.Y.Z-linux-arm64 or -windows-arm64) runs it";
    if (build_cc == 121 && cc == 120)
        return "sm_120, a discrete Blackwell: this build is for sm_121 (integrated Blackwell); the x64 package "
               "(basalt-vX.Y.Z-linux-x64 or -windows-x64) runs it";
    return {};
}

}  // namespace basalt::core
