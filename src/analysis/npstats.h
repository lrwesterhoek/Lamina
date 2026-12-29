// numpy's random numbers and statistics, where an analysis number must come out as the Python analysis gives it:
// np.random.default_rng(seed) (SeedSequence + PCG64), Generator.integers(0, n) (Lemire's bounded draw on 32-bit
// halves of the 64-bit outputs), np.percentile's linear rule and np.nanmean's NaN handling.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "numpy_ops.h"

namespace lamina {

// np.random.default_rng(seed) for a non-negative integer seed: the same stream of draws, bit for bit.
class NumpyRng {
public:
    explicit NumpyRng(uint64_t seed);
    uint64_t next64();
    uint32_t next32();
    // Generator.random() / uniform(0, 1): the top 53 bits of next64() over 2^53.
    double next_double() { return double(next64() >> 11) * (1.0 / 9007199254740992.0); }
    double uniform(double low, double high) { return low + (high - low) * next_double(); }
    // Generator.integers(0, n) for 1 <= n <= 2^32 (one draw; successive calls continue one stream, as successive
    // elements of one call do).
    int64_t below(int64_t n);
    // Generator.integers(0, n, size=count), appended to 'out'.
    void below(int64_t n, int64_t count, std::vector<int64_t>& out);
    // random_interval(max) of numpy's distributions.c: a draw in [0, max] by masked rejection (Generator.shuffle).
    uint64_t interval(uint64_t max);
    // Generator.permutation(n): arange(n) shuffled in place (Fisher-Yates from the last element down, interval(i)).
    std::vector<int64_t> permutation(int64_t n);
    // random_bounded_uint64(0, max) as Generator.choice and its integer shuffle draw it: Lemire's bounded draw, on
    // 32-bit halves up to 2^32 - 1, else on whole 64-bit outputs.
    uint64_t bounded(uint64_t max);
    // Generator.choice(pop, size, replace=False) (shuffle=True): the tail of a partial shuffle of arange(pop) when
    // pop > 10000 and size > pop // 50, else Floyd's algorithm, its draws then shuffled.
    std::vector<int64_t> choice(int64_t pop, int64_t size);

private:
    unsigned __int128 state_ = 0, inc_ = 0;
    bool has32_ = false;
    uint32_t buf32_ = 0;
};

// np.percentile(v, q) with the linear rule (q in percent); 'v' is reordered. NaN for an empty sample; a sample holding
// NaN gives NaN (numpy's rule).
std::vector<double> np_percentiles(std::vector<double>& v, const std::vector<double>& q);
double np_percentile(std::vector<double> v, double q);

// np.percentile of the finite values of v[0 .. n) (NaN and infinities left out; NaN where none), v unchanged: the
// same numbers; a large sample by a parallel selection (the values near each needed place found from a sample of
// them, then only those ordered), not a copy of it all reordered.
// 'positive': only the values above 0 taken, and 'f' (increasing, as log10) applied to the places' values before the
// interpolation: the percentiles of f of them, without f made for every value.
std::vector<double> finite_percentiles(const double* v, int64_t n, const std::vector<double>& q, bool positive = false,
                                       double (*f)(double) = nullptr);

// np.nanpercentile: the finite values' percentiles (NaN where none).
std::vector<double> np_nanpercentiles(const std::vector<double>& v, const std::vector<double>& q);

// np.mean of a contiguous run (numpy's pairwise sum over n), NaN for n = 0.
inline double np_mean(const double* a, int64_t n) {
    return n ? pairwise_sum<double>(a, n) / double(n) : std::numeric_limits<double>::quiet_NaN();
}

// np.median (the mean of the two middle values for an even count); 'v' is reordered.
double np_median(std::vector<double>& v);

// np.std(v, ddof) of the values (numpy's two-pass rule: the mean, then the pairwise sum of squared deviations).
double np_std(const std::vector<double>& v, int ddof);
// np.var(v, ddof), the same two passes without the square root.
double np_var(const std::vector<double>& v, int ddof);

// np.linspace(a, b, num) as numpy computes it (the last value exactly b).
std::vector<double> np_linspace(double a, double b, int64_t num);
// np.interp(x, xp, fp) for increasing xp (numpy's own arithmetic, including its edge rules).
std::vector<double> np_interp(const std::vector<double>& x, const std::vector<double>& xp, const std::vector<double>& fp);

// The eigen-decomposition of a symmetric 3x3 matrix given as (00, 01, 02, 11, 12, 22): eigenvalues descending, unit
// eigenvectors (vec[k] = eigenvector k) with the sign that makes the largest component positive.
void sym3_eigen(const double* h6, double ev[3], double vec[3][3]);

// The solution x of the 3x3 system M x = b (M row by row): np.linalg.solve's elimination with partial pivoting; false when
// M is singular or x is not finite.
bool solve3(std::array<double, 9> M, std::array<double, 3> b, double x[3]);

}  // namespace lamina
