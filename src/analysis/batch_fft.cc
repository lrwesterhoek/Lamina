// Batched Fourier transforms (batch_fft.h). Compiled with fused multiply-adds (-ffp-contract=fast, Makefile).
#include "batch_fft.h"

#include <cmath>
#include <utility>

namespace lamina {

namespace {

template <class Real>
struct VecOf;                          // the lanes of a transform
template <>
struct VecOf<float> {
    typedef float type __attribute__((vector_size(4 * kLanes)));
};
template <>
struct VecOf<double> {
    typedef double type __attribute__((vector_size(4 * kLanes)));
};
template <class Real>
struct Cx {
    typename VecOf<Real>::type re, im;
};
#define FFT_INLINE inline __attribute__((always_inline))

template <class T>
FFT_INLINE Cx<T> operator+(const Cx<T>& a, const Cx<T>& b) { return {a.re + b.re, a.im + b.im}; }
template <class T>
FFT_INLINE Cx<T> operator-(const Cx<T>& a, const Cx<T>& b) { return {a.re - b.re, a.im - b.im}; }
template <class T>
FFT_INLINE Cx<T> mul(const Cx<T>& a, T c, T s) { return {a.re * c - a.im * s, a.re * s + a.im * c}; }   // a (c + i s)
template <class T>
FFT_INLINE Cx<T> mul_mi(const Cx<T>& a) { return {a.im, -a.re}; }                                       // -i a

// cos and sin of 2 pi j / r at compile time
constexpr double kTau = 6.283185307179586476925286766559;
constexpr double series(double x, double term, int k) {   // the Taylor series from x^k / k! = term on
    double sum = 0.;
    for (int i = 0; i < 16; ++i) {
        sum += term;
        term *= -x * x / ((k + 1) * (k + 2));
        k += 2;
    }
    return sum;
}
constexpr double sin_eighth(int j, int r) {   // of 2 pi j / r in [0, pi / 2]
    if (8 * j > r) return series(kTau * (r - 4 * j) / (4 * r), 1., 0);
    return series(kTau * j / r, kTau * j / r, 1);
}
constexpr double cos_eighth(int j, int r) {
    if (8 * j > r) return series(kTau * (r - 4 * j) / (4 * r), kTau * (r - 4 * j) / (4 * r), 1);
    return series(kTau * j / r, 1., 0);
}
// (from the angle's distance to the nearest multiple of pi / 2, at most pi / 4: right to double's last bit or so)
constexpr double sin_double(int j, int r) {
    j %= r;
    if (2 * j > r) return -sin_double(r - j, r);
    if (4 * j > r) return sin_eighth(r - 2 * j, 2 * r);
    return sin_eighth(2 * j, 2 * r);
}
constexpr double cos_double(int j, int r) {
    j %= r;
    if (2 * j > r) j = r - j;
    if (4 * j > r) return -cos_eighth(r - 2 * j, 2 * r);
    return cos_eighth(2 * j, 2 * r);
}

template <class T, int J, int R>
inline constexpr T kCos = T(cos_double(J, R));
template <class T, int J, int R>
inline constexpr T kSin = T(sin_double(J, R));

// A_k = sum_j a_j exp(-2 pi i j k / R), in place
template <int R>
struct Dft {   // odd R: the terms j and R - j together
    static constexpr int H = (R - 1) / 2;
    template <int K, class T, int... J>
    static FFT_INLINE void pair(Cx<T>* a, const Cx<T>& a0, const Cx<T>* t, const Cx<T>* u, std::integer_sequence<int, J...>) {
        Cx<T> m = a0;
        ((m.re += kCos<T, (J + 1) * K, R> * t[J].re, m.im += kCos<T, (J + 1) * K, R> * t[J].im), ...);
        Cx<T> s = {kSin<T, K, R> * u[0].re, kSin<T, K, R> * u[0].im};
        ((J > 0 ? (s.re += kSin<T, (J + 1) * K, R> * u[J].re, s.im += kSin<T, (J + 1) * K, R> * u[J].im, 0) : 0), ...);
        a[K] = {m.re + s.im, m.im - s.re};
        a[R - K] = {m.re - s.im, m.im + s.re};
    }
    template <class T, int... K>
    static FFT_INLINE void all(Cx<T>* a, std::integer_sequence<int, K...> ks) {
        const Cx<T> a0 = a[0];
        Cx<T> t[H], u[H];
        ((t[K] = a[K + 1] + a[R - 1 - K], u[K] = a[K + 1] - a[R - 1 - K]), ...);
        ((a[0] = a[0] + t[K]), ...);
        (pair<K + 1>(a, a0, t, u, ks), ...);
    }
    template <class T>
    static FFT_INLINE void run(Cx<T>* a) { all(a, std::make_integer_sequence<int, H>()); }
};
template <>
struct Dft<2> {
    template <class T>
    static FFT_INLINE void run(Cx<T>* a) {
        const Cx<T> d = a[0] - a[1];
        a[0] = a[0] + a[1];
        a[1] = d;
    }
};
template <>
struct Dft<4> {
    template <class T>
    static FFT_INLINE void run(Cx<T>* a) {
        const Cx<T> p = a[0] + a[2], q = a[0] - a[2], r = a[1] + a[3], s = mul_mi(a[1] - a[3]);
        a[0] = p + r;
        a[1] = q + s;
        a[2] = p - r;
        a[3] = q - s;
    }
};
// R = A B: transforms of length A, the products exp(-2 pi i j k / R), transforms of length B
template <int A, int B>
struct Product {
    template <int J, class T, int... K>
    static FFT_INLINE void first(const Cx<T>* a, Cx<T>* t, std::integer_sequence<int, K...>) {
        Cx<T> c[A] = {a[B * K + J]...};
        Dft<A>::run(c);
        ((t[J + B * K] = J * K == 0 ? c[K] : mul(c[K], kCos<T, J * K, A * B>, -kSin<T, J * K, A * B>)), ...);
    }
    template <class T, int... J>
    static FFT_INLINE void firsts(const Cx<T>* a, Cx<T>* t, std::integer_sequence<int, J...>) {
        (first<J>(a, t, std::make_integer_sequence<int, A>()), ...);
    }
    template <int K, class T, int... I>
    static FFT_INLINE void second(Cx<T>* a, Cx<T>* t, std::integer_sequence<int, I...>) {
        Dft<B>::run(t + B * K);
        ((a[K + A * I] = t[B * K + I]), ...);
    }
    template <class T, int... K>
    static FFT_INLINE void seconds(Cx<T>* a, Cx<T>* t, std::integer_sequence<int, K...>) {
        (second<K>(a, t, std::make_integer_sequence<int, B>()), ...);
    }
    template <class T>
    static FFT_INLINE void run(Cx<T>* a) {
        Cx<T> t[A * B];
        firsts(a, t, std::make_integer_sequence<int, B>());
        seconds(a, t, std::make_integer_sequence<int, A>());
    }
};
template <> struct Dft<6> : Product<2, 3> {};
template <> struct Dft<8> : Product<4, 2> {};
template <> struct Dft<9> : Product<3, 3> {};
template <> struct Dft<12> : Product<4, 3> {};
template <> struct Dft<16> : Product<4, 4> {};

// One pass of Stockham's autosort transform: sub-transforms of length n = r m, s of them side by side
template <int R, bool Back, class T, class V>
void pass(int n, int s, const T* tw, const V* __restrict x, V* __restrict y) {
    constexpr int kRe = Back ? 1 : 0, kIm = 1 - kRe;   // (the backward transform: real and imaginary parts trade places)
    const int m = n / R;
    for (int p = 0; p < m; ++p) {
        const V* xp = x + 2l * s * p;
        V* yp = y + 2l * s * R * p;
        const T* w = tw + 2l * (R - 1) * p;
        const long step = 2l * s * m;
        for (int q = 0; q < s; ++q) {
            Cx<T> a[R];
            for (int j = 0; j < R; ++j) a[j] = {xp[step * j + 2 * q + kRe], xp[step * j + 2 * q + kIm]};
            Dft<R>::run(a);
            yp[2 * q + kRe] = a[0].re;
            yp[2 * q + kIm] = a[0].im;
            if (p == 0) {
                for (int k = 1; k < R; ++k) {
                    yp[2l * s * k + 2 * q + kRe] = a[k].re;
                    yp[2l * s * k + 2 * q + kIm] = a[k].im;
                }
            } else {
                for (int k = 1; k < R; ++k) {
                    const Cx<T> b = mul(a[k], w[2 * k - 2], w[2 * k - 1]);
                    yp[2l * s * k + 2 * q + kRe] = b.re;
                    yp[2l * s * k + 2 * q + kIm] = b.im;
                }
            }
        }
    }
}

// the same for an odd radix without a kernel
template <bool Back, class T, class V>
void pass_any(int r, const T* cs, int n, int s, const T* tw, const V* __restrict x, V* __restrict y) {
    using C = Cx<T>;
    constexpr int kRe = Back ? 1 : 0, kIm = 1 - kRe;
    const int m = n / r, h = (r - 1) / 2;
    std::vector<C> t(h), u(h);
    for (int p = 0; p < m; ++p)
        for (int q = 0; q < s; ++q) {
            auto in = [&](int j) -> C { return {x[2l * (q + long(s) * (p + long(m) * j)) + kRe], x[2l * (q + long(s) * (p + long(m) * j)) + kIm]}; };
            auto out = [&](int k, const C& a) {
                const T* w = tw + 2l * (r - 1) * p + 2 * (k - 1);
                const C b = k == 0 ? a : mul(a, w[0], w[1]);
                y[2l * (q + long(s) * (long(r) * p + k)) + kRe] = b.re;
                y[2l * (q + long(s) * (long(r) * p + k)) + kIm] = b.im;
            };
            const C a0 = in(0);
            C sum = a0;
            for (int j = 0; j < h; ++j) {
                const C a = in(j + 1), b = in(r - 1 - j);
                t[j] = a + b;
                u[j] = a - b;
                sum = sum + t[j];
            }
            out(0, sum);
            for (int k = 1; k <= h; ++k) {
                C c = a0, d = {V{}, V{}};
                for (int j = 0, jk = k; j < h; ++j, jk = jk + k >= r ? jk + k - r : jk + k) {
                    c.re += cs[2 * jk] * t[j].re, c.im += cs[2 * jk] * t[j].im;
                    d.re += cs[2 * jk + 1] * u[j].re, d.im += cs[2 * jk + 1] * u[j].im;
                }
                out(k, {c.re + d.im, c.im - d.re});
                out(r - k, {c.re - d.im, c.im + d.re});
            }
        }
}

}  // namespace

template <class Real>
BatchFftOf<Real>::BatchFftOf(int n) : n_(n) {
    int left = n, twos = 0, threes = 0;
    while (left % 2 == 0) ++twos, left /= 2;
    while (left % 3 == 0) ++threes, left /= 3;
    auto take = [&](int r) {
        while (left % r == 0) radix_.push_back(r), left /= r;
    };
    for (int r : {13, 11, 7, 5}) take(r);
    for (int r = 17; r * r <= left; r += 2) take(r);
    if (left > 1) radix_.push_back(left);
    while (threes >= 2) radix_.push_back(9), threes -= 2;
    if (threes) {
        const int spare = twos % 4 < 3 ? twos % 4 : 0;   // (the rest in 16s: one pass less)
        radix_.push_back(3 << spare), twos -= spare;
    }
    while (twos >= 4 && twos != 5 && twos != 6) radix_.push_back(16), twos -= 4;
    while (twos >= 3 && twos != 4) radix_.push_back(8), twos -= 3;
    if (twos) radix_.push_back(1 << twos);
    int len = n;
    for (int r : radix_) {
        std::vector<Real> w;
        for (int p = 0; p < len / r; ++p)
            for (int k = 1; k < r; ++k) {
                const double t = -kTau * double((long(p) * k) % len) / len;
                w.push_back(Real(std::cos(t)));
                w.push_back(Real(std::sin(t)));
            }
        tw_.push_back(std::move(w));
        std::vector<Real> cs;
        if (r > 16)
            for (int j = 0; j < r; ++j) {
                cs.push_back(Real(std::cos(kTau * j / r)));
                cs.push_back(Real(std::sin(kTau * j / r)));
            }
        dft_.push_back(std::move(cs));
        len /= r;
    }
}

template <class Real>
template <bool Back>
Real* BatchFftOf<Real>::run(Real* x, Real* work) const {
    using V = typename VecOf<Real>::type;
    int len = n_, s = 1;
    for (size_t i = 0; i < radix_.size(); ++i) {
        const V* a = reinterpret_cast<const V*>(x);
        V* b = reinterpret_cast<V*>(work);
        const Real* w = tw_[i].data();
        switch (radix_[i]) {
            case 2: pass<2, Back, Real, V>(len, s, w, a, b); break;
            case 3: pass<3, Back, Real, V>(len, s, w, a, b); break;
            case 4: pass<4, Back, Real, V>(len, s, w, a, b); break;
            case 5: pass<5, Back, Real, V>(len, s, w, a, b); break;
            case 6: pass<6, Back, Real, V>(len, s, w, a, b); break;
            case 7: pass<7, Back, Real, V>(len, s, w, a, b); break;
            case 8: pass<8, Back, Real, V>(len, s, w, a, b); break;
            case 9: pass<9, Back, Real, V>(len, s, w, a, b); break;
            case 11: pass<11, Back, Real, V>(len, s, w, a, b); break;
            case 12: pass<12, Back, Real, V>(len, s, w, a, b); break;
            case 13: pass<13, Back, Real, V>(len, s, w, a, b); break;
            case 16: pass<16, Back, Real, V>(len, s, w, a, b); break;
            default: pass_any<Back, Real, V>(radix_[i], dft_[i].data(), len, s, w, a, b);
        }
        len /= radix_[i];
        s *= radix_[i];
        std::swap(x, work);
    }
    return x;
}

template class BatchFftOf<float>;
template class BatchFftOf<double>;
template float* BatchFftOf<float>::run<false>(float*, float*) const;
template float* BatchFftOf<float>::run<true>(float*, float*) const;
template double* BatchFftOf<double>::run<false>(double*, double*) const;
template double* BatchFftOf<double>::run<true>(double*, double*) const;

}  // namespace lamina
