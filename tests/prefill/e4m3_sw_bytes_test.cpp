// tests/prefill/e4m3_sw_bytes_test.cpp - the software E4M3 -> f16 scale conversions of the sm_86 fp4 prefill
// fallbacks (src/prefill/fp4_dense_ada.cuh's ada_e4m3_byte_f16_sw and src/prefill/moe_fp4_ada.cuh's
// ue4m3_byte_f16_sw) over all 256 bytes.
//
//     e4m3_sw_bytes_test <source-root>
//
// The conversions are device code (the headers carry PTX kernels), so the test carries, per function, the
// expected body as a raw string and a mirror function written from the same text. Two checks:
// 1. exhaustive: every byte 0x00..0xFF of both mirrors against the exact f16 bits of the sm_89 hw path's
//    semantics - the E4M3 magnitude (bit 7 dropped, abs) with 0x7F's NaN as 0 (`and 0x7FFF7FFF; max.f16x2`
//    with 0, max taking the other operand of a NaN), as expert_tile.cuh's ue4m3_f16x2 fallback does;
// 2. fidelity: each expected body's text, comments and whitespace stripped, equals the body of the real
//    function in the header under <source-root>, so a header change the test has not followed fails here.
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

/// CUDA's __clz: the leading zero count, portable to every host compiler the test builds with.
uint32_t __clz(uint32_t v) {
    uint32_t n = 0;
    while (v != 0u && (v & 0x80000000u) == 0u) {
        v <<= 1;
        ++n;
    }
    return v == 0u ? 32u : n;
}

// The two function bodies, as in the headers minus their comments (the fidelity check below strips the
// headers' comments and whitespace and compares token by token). UE4M3 scale bytes: bit 7 dropped (abs, as
// the hw path masks the f16 sign), and 0x7F's E4M3 NaN decoded as 0, as the hw path's max.f16x2 with 0 does.
// Keep K_ADA_SW_TEXT / K_MOE_SW_TEXT and the two mirror bodies in sync; any drift fails fidelity or the
// exhaustive check.
#define K_ADA_SW_TEXT R"BODY(
    const uint32_t a = b & 0x7Fu;
    if (a == 0u || a == 0x7Fu) return 0u;
    const uint32_t e = a >> 3, m = a & 7u;
    if (e == 0u) {
        const uint32_t p = 31u - __clz(m);
        return ((6u + p) << 10) | ((m - (1u << p)) << (10 - p));
    }
    return ((e + 8u) << 10) | (m << 7);
)BODY"

#define K_MOE_SW_TEXT R"BODY(
    const uint32_t a = b & 0x7Fu;
    if (a == 0u || a == 0x7Fu) return 0u;
    const uint32_t e = a >> 3, m = a & 7u;
    if (e == 0u) {
        const uint32_t p = 31u - __clz(m);
        return ((6u + p) << 10) | ((m - (1u << p)) << (10 - p));
    }
    return ((e + 8u) << 10) | (m << 7);
)BODY"

uint32_t mirror_ada_e4m3_byte_f16_sw(uint32_t b) {
    const uint32_t a = b & 0x7Fu;
    if (a == 0u || a == 0x7Fu) return 0u;
    const uint32_t e = a >> 3, m = a & 7u;
    if (e == 0u) {
        const uint32_t p = 31u - __clz(m);
        return ((6u + p) << 10) | ((m - (1u << p)) << (10 - p));
    }
    return ((e + 8u) << 10) | (m << 7);
}

uint32_t mirror_moe_ue4m3_byte_f16_sw(uint32_t b) {
    const uint32_t a = b & 0x7Fu;
    if (a == 0u || a == 0x7Fu) return 0u;
    const uint32_t e = a >> 3, m = a & 7u;
    if (e == 0u) {
        const uint32_t p = 31u - __clz(m);
        return ((6u + p) << 10) | ((m - (1u << p)) << (10 - p));
    }
    return ((e + 8u) << 10) | (m << 7);
}

// The sm_89 hw path in double precision: cvt.rn.f16x2.e4m3x2 converts the byte as signed E4M3 (bias 7),
// `and 0x7FFF7FFF` drops the f16 sign (abs), `max.f16x2` with 0 turns a NaN into the other operand, 0.
// Every E4M3 magnitude is exact in f16: the largest (448) and the smallest subnormal (2^-9) both fit.
double spec_e4m3_magnitude(uint32_t b) {
    const uint32_t a = b & 0x7Fu;
    if (a == 0x7Fu) return NAN;
    const uint32_t e = a >> 3, m = a & 7u;
    return e == 0u ? (double) m / 8.0 * std::ldexp(1.0, -6)
                   : (1.0 + (double) m / 8.0) * std::ldexp(1.0, (int) e - 7);
}

/// The exact f16 bits of byte b under the hw path's semantics; 0 for 0 and for the NaN.
uint32_t spec_f16_bits(uint32_t b) {
    const double v = spec_e4m3_magnitude(b);
    if (std::isnan(v) || v == 0.0) return 0x0000u;
    int e2 = 0;
    const double f = std::frexp(v, &e2);  // v = f * 2^e2, 0.5 <= f < 1
    const int E = e2 - 1 + 15;            // f16: (1 + m/1024) * 2^(E - 15)
    const int m = (int) std::lround((2.0 * f - 1.0) * 1024.0);
    char msg[128];
    if (E < 1 || E > 30 || m < 0 || m > 1023 || (1.0 + m / 1024.0) * std::ldexp(1.0, E - 15) != v) {
        std::snprintf(msg, sizeof msg, "the spec value of byte %02X is not an exact f16 normal", b);
        check(false, msg);
        return 0xFFFFFFFFu;
    }
    return ((uint32_t) E << 10) | (uint32_t) m;
}

void exhaustive() {
    int bad_ada = 0, bad_moe = 0;
    for (uint32_t b = 0; b < 256; ++b) {
        const uint32_t want = spec_f16_bits(b);
        const uint32_t got_ada = mirror_ada_e4m3_byte_f16_sw(b);
        const uint32_t got_moe = mirror_moe_ue4m3_byte_f16_sw(b);
        if (got_ada != want) {
            ++bad_ada;
            std::fprintf(stderr, "ada_e4m3_byte_f16_sw(0x%02X) = 0x%04X, want 0x%04X\n", b, got_ada, want);
        }
        if (got_moe != want) {
            ++bad_moe;
            std::fprintf(stderr, "ue4m3_byte_f16_sw(0x%02X) = 0x%04X, want 0x%04X\n", b, got_moe, want);
        }
    }
    check(bad_ada == 0, "fp4_dense_ada.cuh's ada_e4m3_byte_f16_sw mirror differs from the hw path");
    check(bad_moe == 0, "moe_fp4_ada.cuh's ue4m3_byte_f16_sw mirror differs from the hw path");
    // The two cases QA-1 named, spelled out.
    check(mirror_ada_e4m3_byte_f16_sw(0x7Fu) == 0x0000u, "0x7F must decode as 0, not the f16 NaN 0x7E00");
    check(mirror_moe_ue4m3_byte_f16_sw(0x7Fu) == 0x0000u, "0x7F must decode as 0, not the f16 NaN 0x7E00");
    check(mirror_ada_e4m3_byte_f16_sw(0xFFu) == 0x0000u, "0xFF (the signed E4M3 NaN) must decode as 0");
    check(mirror_ada_e4m3_byte_f16_sw(0x81u) == 0x1800u, "0x81 must decode as the magnitude 0x1800 (abs)");
    std::printf("exhaustive: 256 bytes x 2 conversions ok (0x7F and 0xFF as 0, sign dropped)\n");
}

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "FAIL: cannot open %s\n", path.c_str());
        ++failures;
        return {};
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

/// The text of one function's body, from its opening brace to the matching one, with // and /* */ comments
/// removed. The two bodies hold no string or char literals, so the scanner only needs to skip comments.
std::string extract_body(const std::string& src, const char* name) {
    const size_t at = src.find(name);
    if (at == std::string::npos) {
        std::fprintf(stderr, "FAIL: %s not found in the header\n", name);
        ++failures;
        return {};
    }
    const size_t open = src.find('{', at);
    if (open == std::string::npos) return {};
    std::string body;
    int depth = 0;
    for (size_t i = open; i < src.size(); ++i) {
        const char c = src[i];
        if (c == '/' && i + 1 < src.size() && src[i + 1] == '/') {
            while (i < src.size() && src[i] != '\n') ++i;
            continue;
        }
        if (c == '/' && i + 1 < src.size() && src[i + 1] == '*') {
            const size_t end = src.find("*/", i + 2);
            if (end == std::string::npos) return {};
            i = end + 1;
            continue;
        }
        if (c == '{') {
            if (++depth > 1) body += c;  // the function's own opening brace is not part of the body
        } else if (c == '}') {
            if (--depth == 0) return body;
            body += c;
        } else {
            body += c;
        }
    }
    return {};
}

std::string strip_ws(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s)
        if (std::isspace(static_cast<unsigned char>(c)) == 0) out += c;
    return out;
}

void fidelity(const std::string& root) {
    const std::string dense = read_file(root + "/src/prefill/fp4_dense_ada.cuh");
    const std::string moe = read_file(root + "/src/prefill/moe_fp4_ada.cuh");
    check(strip_ws(extract_body(dense, "ada_e4m3_byte_f16_sw")) == strip_ws(K_ADA_SW_TEXT),
          "the test's expected body no longer matches ada_e4m3_byte_f16_sw in src/prefill/fp4_dense_ada.cuh");
    check(strip_ws(extract_body(moe, "ue4m3_byte_f16_sw")) == strip_ws(K_MOE_SW_TEXT),
          "the test's expected body no longer matches ue4m3_byte_f16_sw in src/prefill/moe_fp4_ada.cuh");
    if (failures == 0) std::printf("fidelity: both headers' bodies are the test's expected text\n");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: e4m3_sw_bytes_test <source-root>\n");
        return 1;
    }
    exhaustive();
    fidelity(argv[1]);
    if (failures) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("e4m3_sw_bytes_test: ok\n");
    return 0;
}