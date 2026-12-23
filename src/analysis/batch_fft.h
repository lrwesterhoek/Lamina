// Complex Fourier transforms of many lines at once, one line per SIMD lane: a mixed-radix Stockham transform in single
// or double precision, vectorised on whatever the compiler targets (NEON, AVX2, AVX-512). FFTW's codelets are as fast
// where it is built with them, but Homebrew's FFTW for Apple Silicon has none (3.3.10 and 3.3.11 pass SIMD flags for
// Intel only).
#pragma once

#include <vector>

namespace lamina {

// The lanes are part of the names that are linked: objects built for different CPUs (an update made on another node) do not
// lie the lines out alike. An 'undefined reference to lamina::lanes...' means: rm -r o_lamina, and make again.
#if defined(__AVX512F__) && !defined(_WIN32)   // (GCC keeps Windows' stack to 16 bytes, too little for wider vectors)
inline namespace lanes16 {
constexpr int kLanes = 16;
#elif defined(__AVX__) && !defined(_WIN32)
inline namespace lanes8 {
constexpr int kLanes = 8;
#else
inline namespace lanes4 {
constexpr int kLanes = 4;
#endif

template <class Real>
class BatchFftOf {
public:
    static constexpr int W = kLanes * 4 / int(sizeof(Real));   // lines a call transforms
    // any n; quick for the primes up to 13 (a larger prime factor p costs p^2 products)
    explicit BatchFftOf(int n);
    int size() const { return n_; }
    const std::vector<int>& radices() const { return radix_; }

    // x holds element j of line l at x[2 W j + l] (real part) and x[2 W j + W + l] (imaginary part), aligned to 64
    // bytes; 'work' is as long. Unnormalised, sum over j of x_j exp(-+ 2 pi i j k / n). Returns where the result is: x
    // or work (the other one is overwritten).
    Real* forward(Real* x, Real* work) const { return run<false>(x, work); }
    Real* backward(Real* x, Real* work) const { return run<true>(x, work); }

private:
    template <bool Back>
    Real* run(Real* x, Real* work) const;

    int n_;
    std::vector<int> radix_;
    std::vector<std::vector<Real>> tw_;   // per pass: exp(-2 pi i p k / n), k = 1 .. r - 1 for each p
    std::vector<std::vector<Real>> dft_;  // per pass of a radix without a kernel of its own: cos, sin of 2 pi j / r
};

using BatchFft = BatchFftOf<float>;
using BatchFftD = BatchFftOf<double>;

}  // inline namespace lanes...
}  // namespace lamina
