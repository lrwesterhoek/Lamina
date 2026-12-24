// Rows of floats taken W at a time, W the lines BatchFft (batch_fft.h) transforms in one call: shuffles, rows to lanes and
// back, and large arrays on 2 MB pages. Shared by the transforms that keep a whole mesh (pm_force.cc, nexus_scales.cc).
#pragma once

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <utility>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#include "batch_fft.h"

namespace lamina::simd {

constexpr int W = BatchFft::W;
typedef float V __attribute__((vector_size(4 * W)));
typedef float Vu __attribute__((vector_size(4 * W), aligned(4)));   // (anywhere in a row)
#define LANES_INLINE static inline __attribute__((always_inline))

// ---- shuffles: a's and b's elements in turn (low, high halves), and back; an axis turned round
#if defined(__has_builtin)
#if __has_builtin(__builtin_shufflevector)
#define LANES_SHUFFLE 1
#endif
#endif
template <int... I>
LANES_INLINE void zip(const V& a, const V& b, V& lo, V& hi, std::integer_sequence<int, I...>) {
#ifdef LANES_SHUFFLE
    const V l = __builtin_shufflevector(a, b, (I / 2 + (I % 2) * W)...);
    const V h = __builtin_shufflevector(a, b, (W / 2 + I / 2 + (I % 2) * W)...);
#else
    const V l = {(I % 2 ? b[I / 2] : a[I / 2])...}, h = {(I % 2 ? b[W / 2 + I / 2] : a[W / 2 + I / 2])...};
#endif
    lo = l, hi = h;
}
template <int... I>
LANES_INLINE void unzip(const V& a, const V& b, V& even, V& odd, std::integer_sequence<int, I...>) {
#ifdef LANES_SHUFFLE
    const V e = __builtin_shufflevector(a, b, (2 * I)...), o = __builtin_shufflevector(a, b, (2 * I + 1)...);
#else
    const V e = {(I < W / 2 ? a[(2 * I) % W] : b[(2 * I) % W])...}, o = {(I < W / 2 ? a[(2 * I) % W + 1] : b[(2 * I) % W + 1])...};
#endif
    even = e, odd = o;
}
template <int... I>
LANES_INLINE V turned(const V& a, std::integer_sequence<int, I...>) {
#ifdef LANES_SHUFFLE
    return __builtin_shufflevector(a, a, (W - 1 - I)...);
#else
    return V{a[W - 1 - I]...};
#endif
}
using Lanes = std::make_integer_sequence<int, W>;

LANES_INLINE V load(const float* p) { return *reinterpret_cast<const Vu*>(p); }
LANES_INLINE void store(float* p, const V& v) { *reinterpret_cast<Vu*>(p) = v; }

// W rows of W floats: rows and columns trade places
LANES_INLINE void transpose(V* r) {
    V t[W];
    for (int half = 1; half < W; half *= 2) {
        for (int i = 0; i < W / 2; ++i) zip(r[i], r[i + W / 2], t[2 * i], t[2 * i + 1], Lanes());
        for (int i = 0; i < W; ++i) r[i] = t[i];
    }
}
// out[step c] = element c of each of the W rows, c < count; and back
LANES_INLINE void rows_to_lanes(const float* const* row, int count, V* out, int step) {
    V t[W];
    for (int c = 0; c < count; c += W) {
        const int m = std::min(W, count - c);
        if (m == W)
            for (int l = 0; l < W; ++l) t[l] = load(row[l] + c);
        else
            for (int l = 0; l < W; ++l) {
                t[l] = V{};
                std::copy(row[l] + c, row[l] + c + m, reinterpret_cast<float*>(t + l));
            }
        transpose(t);
        for (int i = 0; i < m; ++i) out[step * (c + i)] = t[i];
    }
}
LANES_INLINE void lanes_to_rows(const V* in, int step, int count, float* const* row) {
    V t[W];
    for (int c = 0; c < count; c += W) {
        const int m = std::min(W, count - c);
        for (int i = 0; i < W; ++i) t[i] = i < m ? in[step * (c + i)] : V{};
        transpose(t);
        if (m == W)
            for (int l = 0; l < W; ++l) store(row[l] + c, t[l]);
        else
            for (int l = 0; l < W; ++l) std::copy(reinterpret_cast<float*>(t + l), reinterpret_cast<float*>(t + l) + m, row[l] + c);
    }
}
// m <= W complex numbers side by side: their real and imaginary parts (0 beyond them); and back
LANES_INLINE void load_complex(const float* p, int m, V& re, V& im) {
    if (m >= W) {
        unzip(load(p), load(p + W), re, im, Lanes());
        return;
    }
    re = im = V{};
    for (int l = 0; l < m; ++l) re[l] = p[2 * l], im[l] = p[2 * l + 1];
}
LANES_INLINE void store_complex(float* p, int m, const V& re, const V& im) {
    if (m >= W) {
        V lo, hi;
        zip(re, im, lo, hi, Lanes());
        store(p, lo);
        store(p + W, hi);
        return;
    }
    for (int l = 0; l < m; ++l) p[2 * l] = re[l], p[2 * l + 1] = im[l];
}

struct FreeFloats {
    void operator()(float* p) const { std::free(p); }
};
using Floats = std::unique_ptr<float[], FreeFloats>;
// 'count' floats, not set; huge: on 2 MB pages where the system has them. Null: no memory
inline Floats floats(size_t count, bool huge = false) {
    const size_t align = huge ? size_t(1) << 21 : 64, bytes = (count * 4 + align - 1) / align * align;
    void* p = nullptr;
#if defined(_WIN32)
    p = std::malloc(bytes);
#else
    if (posix_memalign(&p, align, bytes)) p = nullptr;
#endif
    if (!p) return nullptr;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (huge) madvise(p, bytes, MADV_HUGEPAGE);   // (2 MB pages: the passes along x step over a whole plane at a time)
#endif
    return Floats(static_cast<float*>(p));
}

}  // namespace lamina::simd
