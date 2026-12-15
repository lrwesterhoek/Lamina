// Arithmetic in the order numpy and Python do it, where the catalogue's numbers must come out identical to the
// Python pipeline's: numpy's pairwise sum, Python's round(x, ndigits), numpy's float modulo.
#pragma once
#include <cmath>
#include <string>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace lamina {

// numpy's pairwise summation (umath loops_utils): blocks of 128 summed in 8 lanes, halves above that.
template <class T, class S = T>
S pairwise_sum(const T* a, int64_t n, int64_t stride = 1) {
    if (n < 8) {
        S r = 0;
        for (int64_t i = 0; i < n; i++) r += S(a[i * stride]);
        return r;
    }
    if (n <= 128) {
        S r[8];
        for (int j = 0; j < 8; j++) r[j] = S(a[j * stride]);
        int64_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += S(a[(i + j) * stride]);
        S res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += S(a[i * stride]);
        return res;
    }
    int64_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum<T, S>(a, n2, stride) + pairwise_sum<T, S>(a + n2 * stride, n - n2, stride);
}

// Python's round(x, ndigits): the correctly rounded decimal, ties to even (as printf rounds the exact binary value).
inline double py_round(double x, int ndigits) {
    if (!std::isfinite(x)) return x;
    if (ndigits > 340) return x;                       // finer than any double: unchanged (as Python's round)
    char small[64];
    const int need = std::snprintf(small, sizeof small, "%.*f", ndigits, x);
    if (need < int(sizeof small)) return std::strtod(small, nullptr);
    std::string big(size_t(need) + 1, '\0');         // a tiny value at many digits, or a huge one
    std::snprintf(big.data(), big.size(), "%.*f", ndigits, x);
    return std::strtod(big.c_str(), nullptr);
}

// Python's round(x) to an integer: ties to even.
inline int64_t py_round_int(double x) { return int64_t(std::nearbyint(x)); }

// numpy's float modulo (npy_divmod): the result takes the divisor's sign.
inline double np_mod(double a, double b) {
    double mod = std::fmod(a, b);
    if (mod != 0.0) {
        if ((b < 0) != (mod < 0)) mod += b;
    } else {
        mod = std::copysign(0.0, b);
    }
    return mod;
}

// Python's integer modulo for a positive divisor.
inline int64_t py_mod(int64_t a, int64_t n) {
    int64_t m = a % n;
    return m < 0 ? m + n : m;
}

}  // namespace lamina
