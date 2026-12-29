// Circular filters of many real lines at once by their Fourier transforms (batch_fft.h): a real kernel given by its
// spectrum. A real kernel leaves the real and the imaginary part of a complex line apart, so two real lines ride in each
// complex one and a call filters P of them.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

#include "batch_fft.h"

namespace lamina {

// 'n' values aligned to 64 bytes, not set
template <class Real>
class AlignedArray {
public:
    AlignedArray() = default;
    explicit AlignedArray(size_t n)
        : p_(static_cast<Real*>(::operator new(n * sizeof(Real) + 64, std::align_val_t(64)))) {}
    ~AlignedArray() { free_(); }
    AlignedArray(AlignedArray&& o) noexcept : p_(o.p_) { o.p_ = nullptr; }
    AlignedArray& operator=(AlignedArray&& o) noexcept {
        std::swap(p_, o.p_);
        return *this;
    }
    AlignedArray(const AlignedArray&) = delete;
    AlignedArray& operator=(const AlignedArray&) = delete;
    Real* data() { return p_; }

private:
    void free_() {
        if (p_) ::operator delete(p_, std::align_val_t(64));
    }
    Real* p_ = nullptr;
};

namespace detail {
#if defined(__has_builtin)
#if __has_builtin(__builtin_shufflevector) && __has_builtin(__builtin_convertvector) && !defined(_WIN32)   // (batch_fft.h: why)
#define LAMINA_LINE_SHUFFLE 1
#endif
#endif
#ifdef LAMINA_LINE_SHUFFLE
typedef float LineF4 __attribute__((vector_size(16)));
template <class T>
struct LineV4;
template <>
struct LineV4<float> { typedef LineF4 type; };
template <>
struct LineV4<double> { typedef double type __attribute__((vector_size(32))); };
template <class V>
inline void transpose4(V& a, V& b, V& c, V& d) {
    const V p = __builtin_shufflevector(a, b, 0, 4, 1, 5), q = __builtin_shufflevector(c, d, 0, 4, 1, 5),
                 r = __builtin_shufflevector(a, b, 2, 6, 3, 7), s = __builtin_shufflevector(c, d, 2, 6, 3, 7);
    a = __builtin_shufflevector(p, q, 0, 1, 4, 5), b = __builtin_shufflevector(p, q, 2, 3, 6, 7);
    c = __builtin_shufflevector(r, s, 0, 1, 4, 5), d = __builtin_shufflevector(r, s, 2, 3, 6, 7);
}
#endif
}  // namespace detail

// 'P' lines of n values, line l at rows + l stride, side by side as LineFilter takes them: x[P j + l]; and back.
// Lines from 'have' on: zeros, not written back.
template <int64_t P, class In, class Real>
void lines_in(const In* rows, int64_t stride, int64_t n, int64_t have, Real* x) {
    int64_t l = 0;
#ifdef LAMINA_LINE_SHUFFLE
    using I4 = typename detail::LineV4<In>::type;
    using R4 = typename detail::LineV4<Real>::type;
    // (8 lines at a time: rows of 1024 values fall on the same few places of a core's first cache, 16 are too many)
    for (; l + 4 <= std::min(P, have); l += 8) {
        const int64_t l1 = std::min({l + 8, P, have / 4 * 4});
        int64_t j = 0;
        for (; j + 4 <= n; j += 4)
            for (int64_t m = l; m < l1; m += 4) {
                const In* r = rows + m * stride + j;
                I4 v[4];
                for (int q = 0; q < 4; q++) std::memcpy(&v[q], r + q * stride, sizeof v[q]);
                detail::transpose4(v[0], v[1], v[2], v[3]);
                for (int q = 0; q < 4; q++) {
                    const R4 y = __builtin_convertvector(v[q], R4);
                    std::memcpy(x + P * (j + q) + m, &y, sizeof y);
                }
            }
        for (; j < n; j++)
            for (int64_t m = l; m < l1; m++) x[P * j + m] = Real(rows[m * stride + j]);
    }
    l = std::min(P, have) / 4 * 4;
#endif
    for (; l < P; l++)
        for (int64_t j = 0; j < n; j++) x[P * j + l] = l < have ? Real(rows[l * stride + j]) : Real(0);
}
template <int64_t P, class Real, class Out>
void lines_out(const Real* x, int64_t n, int64_t have, Out* rows, int64_t stride) {
    int64_t l = 0;
#ifdef LAMINA_LINE_SHUFFLE
    using R4 = typename detail::LineV4<Real>::type;
    using O4 = typename detail::LineV4<Out>::type;
    for (; l + 4 <= std::min(P, have); l += 4) {
        Out* r = rows + l * stride;
        int64_t j = 0;
        for (; j + 4 <= n; j += 4) {
            O4 v[4];
            for (int q = 0; q < 4; q++) {
                R4 y;
                std::memcpy(&y, x + P * (j + q) + l, sizeof y);
                v[q] = __builtin_convertvector(y, O4);
            }
            detail::transpose4(v[0], v[1], v[2], v[3]);
            for (int q = 0; q < 4; q++) std::memcpy(r + q * stride + j, &v[q], sizeof v[q]);
        }
        for (; j < n; j++)
            for (int q = 0; q < 4; q++) r[q * stride + j] = Out(x[P * j + l + q]);
    }
#endif
    for (; l < std::min(P, have); l++)
        for (int64_t j = 0; j < n; j++) rows[l * stride + j] = Out(x[P * j + l]);
}

template <class Real>
class LineFilter {
public:
    static constexpr int W = BatchFftOf<Real>::W;
    static constexpr int64_t P = 2 * W;                // real lines a call filters
    // Lines of n values. spectrum[k], k = 0 .. n / 2: the kernel's spectrum, real (an even kernel), or with 'odd' its
    // imaginary part (a derivative: the wave numbers); an even n's last one counts once.
    LineFilter(int64_t n, const std::vector<double>& spectrum, bool odd = false) : fft_(int(n)), n_(n), odd_(odd) {
        if (int64_t(spectrum.size()) < n / 2 + 1) throw std::invalid_argument("LineFilter: a short spectrum");
        mult_.resize(size_t(n));
        for (int64_t j = 0; j < n; j++) {
            const int64_t k = j <= n / 2 ? j : n - j;
            const double m = spectrum[size_t(k)] / double(n);
            mult_[size_t(j)] = Real(odd && 2 * j >= n ? (2 * j == n ? 0.0 : -m) : m);
        }
    }
    int64_t size() const { return n_; }
    size_t buffer() const { return size_t(P * n_); }    // values in each of 'x' and 'work'
    // x[P j + l]: value j of line l (aligned to 64 bytes); 'work' as long. Returns where the filtered lines are, laid
    // out alike: x or work.
    Real* apply(Real* x, Real* work) const {
        Real* f = fft_.forward(x, work);
        Real* other = f == x ? work : x;
        for (int64_t j = 0; j < n_; j++) {
            Real* v = f + P * j;
            const Real m = mult_[size_t(j)];
            if (odd_) {
                for (int l = 0; l < W; l++) {           // (re + i im) i m
                    const Real re = v[l], im = v[W + l];
                    v[l] = -im * m;
                    v[W + l] = re * m;
                }
            } else {
                for (int l = 0; l < P; l++) v[l] *= m;
            }
        }
        return fft_.backward(f, other);
    }

private:
    BatchFftOf<Real> fft_;
    int64_t n_;
    bool odd_;
    std::vector<Real> mult_;
};

}  // namespace lamina
