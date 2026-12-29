#include "npstats.h"

#include "cancel.h"

#include <unordered_set>

#include <algorithm>
#include <array>
#include <map>
#include <stdexcept>

#include <gsl/gsl_eigen.h>
#include <gsl/gsl_matrix.h>

namespace lamina {

namespace {

// numpy/random/bit_generator.pyx: SeedSequence's hash and mix constants
constexpr uint32_t kInitA = 0x43b0d7e5u, kMultA = 0x931e8875u, kInitB = 0x8b51f9ddu, kMultB = 0x58f38dedu;
constexpr uint32_t kMixL = 0xca01f9ddu, kMixR = 0x4973f715u;
constexpr int kXShift = 16;
constexpr int kPoolSize = 4;

uint32_t hashmix(uint32_t value, uint32_t& hash_const) {
    value ^= hash_const;
    hash_const *= kMultA;
    value *= hash_const;
    value ^= value >> kXShift;
    return value;
}

uint32_t mix(uint32_t x, uint32_t y) {
    uint32_t r = kMixL * x - kMixR * y;
    r ^= r >> kXShift;
    return r;
}

// SeedSequence(seed).generate_state(4, np.uint64)
std::array<uint64_t, 4> seed_state(uint64_t seed) {
    std::vector<uint32_t> entropy;                      // _int_to_uint32_array: 32-bit words, least significant first
    if (seed == 0) entropy.push_back(0);
    for (uint64_t n = seed; n > 0; n >>= 32) entropy.push_back(uint32_t(n & 0xffffffffu));
    std::array<uint32_t, kPoolSize> pool{};
    uint32_t hc = kInitA;
    for (int i = 0; i < kPoolSize; i++)
        pool[size_t(i)] = hashmix(i < int(entropy.size()) ? entropy[size_t(i)] : 0u, hc);
    for (int s = 0; s < kPoolSize; s++)
        for (int d = 0; d < kPoolSize; d++)
            if (s != d) pool[size_t(d)] = mix(pool[size_t(d)], hashmix(pool[size_t(s)], hc));
    for (size_t s = kPoolSize; s < entropy.size(); s++)
        for (int d = 0; d < kPoolSize; d++) pool[size_t(d)] = mix(pool[size_t(d)], hashmix(entropy[s], hc));
    std::array<uint32_t, 8> words{};
    uint32_t hb = kInitB;
    for (int i = 0; i < 8; i++) {
        uint32_t v = pool[size_t(i % kPoolSize)];
        v ^= hb;
        hb *= kMultB;
        v *= hb;
        v ^= v >> kXShift;
        words[size_t(i)] = v;
    }
    std::array<uint64_t, 4> out{};
    for (int i = 0; i < 4; i++) out[size_t(i)] = uint64_t(words[size_t(2 * i)]) | (uint64_t(words[size_t(2 * i + 1)]) << 32);
    return out;
}

constexpr unsigned __int128 kPcgMult =
    (static_cast<unsigned __int128>(2549297995355413924ULL) << 64) | 4865540595714422341ULL;

// slope * (x - x0) + y0 as numpy's interp writes it (contracted to a multiply-add on arm64, where its build does).
inline double interp_step(double slope, double dx, double y0) {
#if defined(__aarch64__)
    return std::fma(slope, dx, y0);
#else
    return slope * dx + y0;
#endif
}

}  // namespace

NumpyRng::NumpyRng(uint64_t seed) {
    const auto v = seed_state(seed);
    const unsigned __int128 s = (static_cast<unsigned __int128>(v[0]) << 64) | v[1];
    const unsigned __int128 i = (static_cast<unsigned __int128>(v[2]) << 64) | v[3];
    state_ = 0;
    inc_ = (i << 1u) | 1u;
    state_ = state_ * kPcgMult + inc_;
    state_ += s;
    state_ = state_ * kPcgMult + inc_;
}

uint64_t NumpyRng::next64() {
    state_ = state_ * kPcgMult + inc_;
    const uint64_t x = uint64_t(state_ >> 64) ^ uint64_t(state_);
    const unsigned rot = unsigned(state_ >> 122);
    return (x >> rot) | (x << ((64u - rot) & 63u));
}

uint32_t NumpyRng::next32() {
    if (has32_) {
        has32_ = false;
        return buf32_;
    }
    const uint64_t n = next64();
    has32_ = true;
    buf32_ = uint32_t(n >> 32);
    return uint32_t(n & 0xffffffffu);
}

int64_t NumpyRng::below(int64_t n) {
    const uint64_t rng = uint64_t(n - 1);               // the inclusive range numpy draws from
    if (rng == 0) return 0;
    if (rng == 0xffffffffull) return int64_t(next32());
    const uint32_t excl = uint32_t(rng) + 1u;
    uint64_t m = uint64_t(next32()) * excl;
    uint32_t left = uint32_t(m & 0xffffffffu);
    if (left < excl) {
        const uint32_t threshold = (0xffffffffu - uint32_t(rng)) % excl;
        while (left < threshold) {
            m = uint64_t(next32()) * excl;
            left = uint32_t(m & 0xffffffffu);
        }
    }
    return int64_t(m >> 32);
}

void NumpyRng::below(int64_t n, int64_t count, std::vector<int64_t>& out) {
    out.reserve(out.size() + size_t(count));
    for (int64_t i = 0; i < count; i++) out.push_back(below(n));
}

uint64_t NumpyRng::interval(uint64_t max) {
    if (max == 0) return 0;
    uint64_t mask = max;
    mask |= mask >> 1;
    mask |= mask >> 2;
    mask |= mask >> 4;
    mask |= mask >> 8;
    mask |= mask >> 16;
    mask |= mask >> 32;
    uint64_t value;
    if (max <= 0xffffffffull) {
        while ((value = (uint64_t(next32()) & mask)) > max) {
        }
    } else {
        while ((value = (next64() & mask)) > max) {
        }
    }
    return value;
}

uint64_t NumpyRng::bounded(uint64_t max) {
    if (max == 0) return 0;
    if (max <= 0xffffffffull) return uint64_t(below(int64_t(max) + 1));
    if (max == ~0ull) return next64();
    const uint64_t excl = max + 1;
    unsigned __int128 m = static_cast<unsigned __int128>(next64()) * excl;
    uint64_t left = uint64_t(m);
    if (left < excl) {
        const uint64_t threshold = (~0ull - max) % excl;
        while (left < threshold) {
            m = static_cast<unsigned __int128>(next64()) * excl;
            left = uint64_t(m);
        }
    }
    return uint64_t(m >> 64);
}

std::vector<int64_t> NumpyRng::choice(int64_t pop, int64_t size) {
    // _shuffle_int(n, first, data): data[n-1] .. data[first] each swapped with a draw in [0, i]
    auto shuffle_int = [this](int64_t n, int64_t first, int64_t* data) {
        for (int64_t i = n - 1; i >= first; i--) std::swap(data[bounded(uint64_t(i))], data[i]);
    };
    std::vector<int64_t> idx;
    if (pop > 10000 && size > pop / 50) {
        std::vector<int64_t> all(static_cast<size_t>(pop));
        for (int64_t i = 0; i < pop; i++) all[size_t(i)] = i;
        shuffle_int(pop, std::max<int64_t>(pop - size, 1), all.data());
        idx.assign(all.end() - size, all.end());
        return idx;
    }
    idx.resize(static_cast<size_t>(size));
    std::unordered_set<int64_t> taken;              // membership only: numpy's hash table layout never shows
    taken.reserve(static_cast<size_t>(size) * 2);
    for (int64_t j = pop - size; j < pop; j++) {
        const int64_t val = int64_t(bounded(uint64_t(j)));
        const int64_t v = taken.count(val) ? j : val;
        taken.insert(v);
        idx[size_t(j - pop + size)] = v;
    }
    shuffle_int(size, 1, idx.data());
    return idx;
}

std::vector<int64_t> NumpyRng::permutation(int64_t n) {
    std::vector<int64_t> a(size_t(std::max<int64_t>(n, 0)));
    for (int64_t i = 0; i < n; i++) a[size_t(i)] = i;
    for (int64_t i = n - 1; i >= 1; i--) std::swap(a[size_t(interval(uint64_t(i)))], a[size_t(i)]);
    return a;
}

std::vector<double> np_percentiles(std::vector<double>& v, const std::vector<double>& q) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> out;
    if (v.empty()) return std::vector<double>(q.size(), nan);
    for (double x : v)
        if (std::isnan(x)) return std::vector<double>(q.size(), nan);
    const int64_t n = int64_t(v.size());
    // only the sorted places the percentiles read are put in place (selection: the same values as a whole sort, in
    // linear time -- a 4096^2 map's colour range sorted 16 million values)
    std::vector<int64_t> need;
    for (double qq : q) {
        const double vi = double(n - 1) * (qq / 100.0);
        if (vi >= double(n - 1)) need.push_back(n - 1);
        else if (vi < 0) need.push_back(0);
        else need.push_back(int64_t(std::floor(vi))), need.push_back(int64_t(std::floor(vi)) + 1);
    }
    std::sort(need.begin(), need.end());
    need.erase(std::unique(need.begin(), need.end()), need.end());
    int64_t from = 0;                       // everything before 'from' is in place and no larger than what follows
    for (int64_t k : need) {
        std::nth_element(v.begin() + from, v.begin() + k, v.end());
        from = k + 1;
    }
    for (double qq : q) {
        const double vi = double(n - 1) * (qq / 100.0);   // (n - 1) * quantiles
        if (vi >= double(n - 1)) {
            out.push_back(v.back());
            continue;
        }
        if (vi < 0) {
            out.push_back(v.front());
            continue;
        }
        const double lo = std::floor(vi);
        const double t = vi - lo;
        const double a = v[size_t(lo)], b = v[size_t(lo) + 1];
        const double diff = b - a;
        out.push_back(t >= 0.5 ? b - diff * (1.0 - t) : a + diff * t);   // numpy's _lerp
    }
    return out;
}

double np_percentile(std::vector<double> v, double q) { return np_percentiles(v, {q})[0]; }

std::vector<double> finite_percentiles(const double* v, int64_t n, const std::vector<double>& q, bool positive,
                                       double (*f)(double)) {
    // (f increasing and finite on the values kept, as log10 on the positive finite ones: the k-th of f of them is f of
    // their k-th, so the places are found among the values themselves)
    constexpr int64_t kSmall = int64_t(1) << 20;
    auto keep = [positive](double x) { return std::isfinite(x) && (!positive || x > 0); };
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::map<int64_t, double> at;              // place -> its value (before f)
    int64_t nf = 0;
    std::vector<int64_t> need;
    auto places = [&] {
        for (double qq : q) {
            const double vi = double(nf - 1) * (qq / 100.0);
            if (vi >= double(nf - 1)) need.push_back(nf - 1);
            else if (vi < 0) need.push_back(0);
            else need.push_back(int64_t(std::floor(vi))), need.push_back(int64_t(std::floor(vi)) + 1);
        }
        std::sort(need.begin(), need.end());
        need.erase(std::unique(need.begin(), need.end()), need.end());
    };
    auto plain = [&] {                         // every kept value copied and the places put in order
        std::vector<double> w;
        w.reserve(size_t(n));
        for (int64_t i = 0; i < n; i++)
            if (keep(v[i])) w.push_back(v[i]);
        nf = int64_t(w.size());
        need.clear();
        at.clear();
        if (!nf) return;
        places();
        int64_t from = 0;
        for (int64_t k : need) {
            std::nth_element(w.begin() + from, w.begin() + k, w.end());
            at[k] = w[size_t(k)];
            from = k + 1;
        }
    };
    auto selected = [&]() -> bool {            // false: the sample misled (then plain)
        // a sample of the kept values at scattered places (a fixed stride could follow a pattern in the values, as a
        // tiled field's), sorted: each percentile's places lie between two of them, found from the sample alone (the
        // share q of the kept values), so one pass over the values counts them, the values below each bracket and
        // keeps those inside it
        constexpr uint64_t kSample = 65536;
        std::vector<double> sample;
        for (uint64_t j = 0; j < kSample; j++) {
            const double x = v[(j * 0x9E3779B97F4A7C15ull) % uint64_t(n)];
            if (keep(x)) sample.push_back(x);
        }
        std::sort(sample.begin(), sample.end());
        const int64_t m = int64_t(sample.size());
        const double inf = std::numeric_limits<double>::infinity();
        const size_t nb = q.size();
        std::vector<double> lo_of(nb), hi_of(nb);
        for (size_t g = 0; g < nb; g++) {
            // (the sample's place of a share s strays by about sqrt(m s (1 - s)) places: 8 of those either side)
            const double share = std::min(1.0, std::max(0.0, q[g] / 100.0));
            const int64_t margin = int64_t(8.0 * std::sqrt(double(std::max<int64_t>(m, 1)) * share * (1.0 - share))) + 32;
            const int64_t p = m > 0 ? int64_t(share * double(m - 1)) : 0;
            lo_of[g] = p - margin <= 0 || m == 0 ? -inf : sample[size_t(p - margin)];
            hi_of[g] = p + margin >= m - 1 || m == 0 ? inf : sample[size_t(p + margin)];
        }
        std::vector<int64_t> below(nb, 0);
        std::vector<std::vector<double>> mid(nb);
        int64_t kept = 0;
#pragma omp parallel
        {
            std::vector<std::vector<double>> mine(nb);
            std::vector<int64_t> lt(nb, 0);
            int64_t k_mine = 0;
#pragma omp for schedule(static) nowait
            for (int64_t i = 0; i < n; i++) {
                const double x = v[i];
                if (!keep(x)) continue;
                k_mine++;
                for (size_t g = 0; g < nb; g++) {
                    if (x < lo_of[g]) lt[g]++;
                    else if (x <= hi_of[g]) mine[g].push_back(x);
                }
            }
#pragma omp critical
            {
                kept += k_mine;
                for (size_t g = 0; g < nb; g++) {
                    below[g] += lt[g];
                    mid[g].insert(mid[g].end(), mine[g].begin(), mine[g].end());
                }
            }
        }
        stop_if_cancelled();
        nf = kept;
        if (!nf) return true;
        places();
        for (size_t g = 0; g < nb; g++) {      // the places inside each bracket put in order, the lowest first
            int64_t from = 0;
            for (int64_t k : need) {
                const int64_t kk = k - below[g];
                if (at.count(k) || kk < from || kk >= int64_t(mid[g].size())) continue;
                std::nth_element(mid[g].begin() + from, mid[g].begin() + kk, mid[g].end());
                at[k] = mid[g][size_t(kk)];
                from = kk + 1;
            }
        }
        for (int64_t k : need)
            if (!at.count(k)) return false;
        return true;
    };
    stop_if_cancelled();
    if (n < kSmall || !selected()) plain();
    if (!nf) return std::vector<double>(q.size(), nan);
    auto val = [&](int64_t k) { return f ? f(at[k]) : at[k]; };
    std::vector<double> out;
    for (double qq : q) {
        const double vi = double(nf - 1) * (qq / 100.0);   // (n - 1) * quantiles, np_percentiles' rule
        if (vi >= double(nf - 1)) {
            out.push_back(val(nf - 1));
            continue;
        }
        if (vi < 0) {
            out.push_back(val(0));
            continue;
        }
        const double lo = std::floor(vi);
        const double t = vi - lo;
        const double aa = val(int64_t(lo)), bb = val(int64_t(lo) + 1);
        const double diff = bb - aa;
        out.push_back(t >= 0.5 ? bb - diff * (1.0 - t) : aa + diff * t);   // numpy's _lerp
    }
    return out;
}

std::vector<double> np_nanpercentiles(const std::vector<double>& v, const std::vector<double>& q) {
    std::vector<double> f;
    f.reserve(v.size());
    for (double x : v)
        if (!std::isnan(x)) f.push_back(x);
    return np_percentiles(f, q);
}

double np_median(std::vector<double>& v) {
    if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
    for (double x : v)
        if (std::isnan(x)) return std::numeric_limits<double>::quiet_NaN();
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n % 2) return v[n / 2];
    const double a[2] = {v[n / 2 - 1], v[n / 2]};
    return pairwise_sum<double>(a, 2) / 2.0;
}

double np_var(const std::vector<double>& v, int ddof) {
    const int64_t n = int64_t(v.size());
    if (n - ddof <= 0) return std::numeric_limits<double>::quiet_NaN();
    const double mean = np_mean(v.data(), n);
    std::vector<double> d(v.size());
    for (size_t i = 0; i < v.size(); i++) {
        const double x = v[i] - mean;
        d[i] = x * x;
    }
    return pairwise_sum<double>(d.data(), n) / double(n - ddof);
}

double np_std(const std::vector<double>& v, int ddof) { return std::sqrt(np_var(v, ddof)); }

std::vector<double> np_linspace(double a, double b, int64_t num) {
    std::vector<double> y(size_t(std::max<int64_t>(num, 0)));
    if (num <= 0) return y;
    if (num == 1) {
        y[0] = a;
        return y;
    }
    const double div = double(num - 1);
    const double delta = b - a;
    const double step = delta / div;
    for (int64_t i = 0; i < num; i++) y[size_t(i)] = step == 0 ? (double(i) / div) * delta + a : double(i) * step + a;
    y.back() = b;
    return y;
}

std::vector<double> np_interp(const std::vector<double>& x, const std::vector<double>& xp, const std::vector<double>& fp) {
    const size_t n = xp.size();
    std::vector<double> out(x.size());
    if (n == 0) throw std::invalid_argument("np_interp: empty xp");
    const double left = fp.front(), right = fp.back();
    if (n == 1) {
        for (size_t i = 0; i < x.size(); i++)
            out[i] = std::isnan(x[i]) ? x[i] : x[i] < xp[0] ? left : x[i] > xp[0] ? right : fp[0];
        return out;
    }
    for (size_t i = 0; i < x.size(); i++) {
        const double v = x[i];
        if (std::isnan(v)) {
            out[i] = v;
            continue;
        }
        if (v < xp[0]) {
            out[i] = left;
            continue;
        }
        if (v > xp[n - 1]) {
            out[i] = right;
            continue;
        }
        // j with xp[j] <= v < xp[j + 1] (j = n - 1 at the last point)
        const size_t j = size_t(std::upper_bound(xp.begin(), xp.end(), v) - xp.begin()) - 1;
        if (j == n - 1 || xp[j] == v) {
            out[i] = fp[j];
            continue;
        }
        const double slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
        double r = interp_step(slope, v - xp[j], fp[j]);
        if (std::isnan(r)) {
            r = interp_step(slope, v - xp[j + 1], fp[j + 1]);
            if (std::isnan(r) && fp[j] == fp[j + 1]) r = fp[j];
        }
        out[i] = r;
    }
    return out;
}

bool solve3(std::array<double, 9> M, std::array<double, 3> b, double x[3]) {
    for (size_t c = 0; c < 3; c++) {
        size_t piv = c;
        for (size_t r = c + 1; r < 3; r++)
            if (std::fabs(M[r * 3 + c]) > std::fabs(M[piv * 3 + c])) piv = r;
        if (!(std::fabs(M[piv * 3 + c]) > 0)) return false;
        if (piv != c) {
            for (size_t k = 0; k < 3; k++) std::swap(M[c * 3 + k], M[piv * 3 + k]);
            std::swap(b[c], b[piv]);
        }
        for (size_t r = c + 1; r < 3; r++) {
            const double f = M[r * 3 + c] / M[c * 3 + c];
            for (size_t k = c; k < 3; k++) M[r * 3 + k] -= f * M[c * 3 + k];
            b[r] -= f * b[c];
        }
    }
    for (size_t r = 3; r-- > 0;) {
        double s = b[r];
        for (size_t k = r + 1; k < 3; k++) s -= M[r * 3 + k] * x[k];
        x[r] = s / M[r * 3 + r];
    }
    return std::isfinite(x[0]) && std::isfinite(x[1]) && std::isfinite(x[2]);
}

void sym3_eigen(const double* h, double ev[3], double vec[3][3]) {
    double a[9] = {h[0], h[1], h[2], h[1], h[3], h[4], h[2], h[4], h[5]};
    bool finite = true;
    for (double q : a) finite = finite && std::isfinite(q);
    if (!finite) {
        for (int k = 0; k < 3; k++) {
            ev[k] = std::nan("");
            for (int c = 0; c < 3; c++) vec[k][c] = std::nan("");
        }
        return;
    }
    gsl_matrix_view m = gsl_matrix_view_array(a, 3, 3);
    gsl_vector* eval = gsl_vector_alloc(3);
    gsl_matrix* evec = gsl_matrix_alloc(3, 3);
    gsl_eigen_symmv_workspace* w = gsl_eigen_symmv_alloc(3);
    gsl_eigen_symmv(&m.matrix, eval, evec, w);
    gsl_eigen_symmv_sort(eval, evec, GSL_EIGEN_SORT_VAL_DESC);
    for (int k = 0; k < 3; k++) {
        ev[k] = gsl_vector_get(eval, size_t(k));
        int big = 0;
        for (int c = 0; c < 3; c++) {
            vec[k][c] = gsl_matrix_get(evec, size_t(c), size_t(k));
            if (std::fabs(vec[k][c]) > std::fabs(vec[k][big])) big = c;
        }
        if (vec[k][big] < 0)
            for (int c = 0; c < 3; c++) vec[k][c] = -vec[k][c];
    }
    gsl_eigen_symmv_free(w);
    gsl_matrix_free(evec);
    gsl_vector_free(eval);
}

}  // namespace lamina
