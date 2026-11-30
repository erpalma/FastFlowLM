// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
#pragma once
// DIAG (pressure branch only): INKLING2_NAN_CHECK=1 logs the first non-finite value of each prefill stage.
// Bit tests, so -ffast-math cannot fold them away.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>

#include <immintrin.h>

namespace inkling2_nan {

inline bool on() {
    static const bool v = [] {
        const char* e = std::getenv("INKLING2_NAN_CHECK");
        return e && e[0] == '1';
    }();
    return v;
}

inline std::atomic<int>& hits() {
    static std::atomic<int> n{0};
    return n;
}

inline bool bad32(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (u & 0x7F800000u) == 0x7F800000u;
}

inline bool bad16(uint16_t u) { return (u & 0x7F80u) == 0x7F80u; }

inline bool row32(const float* p, int cols) {
    const __m512i m = _mm512_set1_epi32(0x7F800000);
    __mmask16 k = 0;
    int j = 0;
    for (; j + 16 <= cols; j += 16) k |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_loadu_si512(p + j), m), m);
    if (k) return true;
    for (; j < cols; j++)
        if (bad32(p[j])) return true;
    return false;
}

inline bool row16(const uint16_t* p, int cols) {
    const __m512i m = _mm512_set1_epi16(0x7F80);
    __mmask32 k = 0;
    int j = 0;
    for (; j + 32 <= cols; j += 32) k |= _mm512_cmpeq_epi16_mask(_mm512_and_si512(_mm512_loadu_si512(p + j), m), m);
    if (k) return true;
    for (; j < cols; j++)
        if (bad16(p[j])) return true;
    return false;
}

/// \brief first non-finite of rows [0, n) x cols of a float matrix with row stride ld: row, col
inline bool find32(const float* p, int n, int cols, size_t ld, int& r, int& c) {
    for (int i = 0; i < n; i++)
        if (row32(p + (size_t)i * ld, cols))
            for (int j = 0; j < cols; j++)
                if (bad32(p[(size_t)i * ld + j])) {
                    r = i, c = j;
                    return true;
                }
    return false;
}

inline bool find16(const uint16_t* p, int n, int cols, size_t ld, int& r, int& c) {
    for (int i = 0; i < n; i++)
        if (row16(p + (size_t)i * ld, cols))
            for (int j = 0; j < cols; j++)
                if (bad16(p[(size_t)i * ld + j])) {
                    r = i, c = j;
                    return true;
                }
    return false;
}

inline unsigned tid() { return (unsigned)(std::hash<std::thread::id>{}(std::this_thread::get_id()) & 0xffff); }

inline void report(const char* stage, int il, int T, int t0, int r, int c, const char* extra = "") {
    const int k = hits()++;
    if (k >= 400) return;
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    std::fprintf(stderr, "NANCHK %s layer %d T %d t0 %d row %d col %d thr %04x ms %lld %s\n", stage, il, T, t0, r, c, tid(),
                 (long long)ms, extra);
    std::fflush(stderr);
}

/// \brief rows of a float matrix; true (and a log line) if any value is not finite
inline bool f32(const char* stage, int il, int T, int t0, const float* p, int n, int cols, size_t ld) {
    int r, c;
    if (!find32(p, n, cols, ld, r, c)) return false;
    report(stage, il, T, t0, r, c);
    return true;
}

inline bool b16(const char* stage, int il, int T, int t0, const uint16_t* p, int n, int cols, size_t ld) {
    int r, c;
    if (!find16(p, n, cols, ld, r, c)) return false;
    report(stage, il, T, t0, r, c);
    return true;
}

/// \brief an NPU output already synced: if non-finite, sync again after 5 ms and say whether it persists
inline void npu16(const char* stage, int il, int T, int t0, const uint16_t* p, int n, int cols, size_t ld,
                  const std::function<void()>& resync) {
    int r, c;
    if (!find16(p, n, cols, ld, r, c)) return;
    char buf[160];
    std::snprintf(buf, sizeof buf, "first (value %04x)", (unsigned)p[(size_t)r * ld + c]);
    report(stage, il, T, t0, r, c, buf);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    resync();
    int r2, c2;
    if (find16(p, n, cols, ld, r2, c2)) {
        std::snprintf(buf, sizeof buf, "PERSISTS after resync (value %04x)", (unsigned)p[(size_t)r2 * ld + c2]);
        report(stage, il, T, t0, r2, c2, buf);
    } else
        report(stage, il, T, t0, r, c, "CLEARED after resync");
}

}  // namespace inkling2_nan
