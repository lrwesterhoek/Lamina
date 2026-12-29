// See smooth3d.h. A pass takes each line in double, multiplies its transform by the transform of gaussian_weights' own
// (truncated) kernel and rounds the result to float32. That is the direct sum's float32 unless the double lies within
// the two methods' rounding errors of the middle between two float32 values: those cells (about one in 10^4 or fewer)
// are worked with the direct sum, so the grid has the direct sums' bits everywhere.
#include "smooth3d.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <memory>

#include "../base/line_filter.h"

namespace lamina {

namespace {

using Filter = LineFilter<double>;
constexpr int64_t P = Filter::P;                 // lines a transform takes
constexpr int64_t kPad = 16;                     // (rows a little longer than a power of two: a column's values would
                                                 // fall on the same few places of the cache)
constexpr int64_t kBlock = 256;                  // columns of axis 0 copied together
constexpr double kDirectBelow = 5.0;             // sigma (cells) below which the direct sums are the faster way

std::atomic<int64_t> g_direct{0};

// the kernel along one axis of m values
struct Axis {
    int64_t m, M;                                // M: the transform's length (2 m with a reflecting edge)
    Edge edge;
    const std::vector<double>& w;
    int64_t s1;
    bool fma = scipy_fma();
    double slack = 0;                            // the methods' largest difference, per unit of a line pair's norm
    std::unique_ptr<Filter> fft;

    Axis(int64_t n, Edge e, const std::vector<double>& weights, bool direct)
        : m(n), M(e == Edge::wrap ? n : 2 * n), edge(e), w(weights), s1(int64_t(weights.size()) / 2) {
        if (direct) return;
        // the kernel's transform: sum_t w_t cos(2 pi k t / M), each phase reduced exactly
        std::vector<double> h(size_t(M / 2 + 1));
        for (int64_t k = 0; k <= M / 2; k++) {
            double s = w[size_t(s1)];
            for (int64_t t = 1; t <= s1; t++)
                s += (w[size_t(s1 + t)] + w[size_t(s1 - t)]) * std::cos(2.0 * M_PI * double((k * t) % M) / double(M));
            h[size_t(k)] = s;
        }
        fft = std::make_unique<Filter>(M, h);
        // a transform's error is at most log2(M) eta of its input's 2-norm, eta = u + 4 u (sqrt 2 + u) (Higham,
        // Accuracy and Stability, theorem 24.2); there and back, the products and the direct sum's own error
        // (s1 + 2 roundings against weights of 2-norm below 1): bounds, a hundred times the errors met
        const double u = 0.5 * std::numeric_limits<double>::epsilon();
        slack = u * (2.0 * 6.7 * std::ceil(std::log2(double(M))) + 8.0 + double(s1 + 2) * norm(w));
    }
    static double norm(const std::vector<double>& v) {
        double s = 0;
        for (double x : v) s += x * x;
        return std::sqrt(s);
    }
};

// one thread's arrays
struct Work {
    AlignedArray<double> x, work;                // P lines, laid out as LineFilter takes them
    AlignedArray<float> y;                       // the filtered lines, the same way
    std::vector<double> line;                    // a line with its edges, or a bundle of them
    std::vector<float> part;
    std::vector<int64_t> open;
    int64_t direct = 0;
};

// P lines filtered by the direct sums: at(j, l) their values, 'have' of them set
template <class At>
void direct_lines(const Axis& a, const At& at, int64_t have, Work& own) {
    own.line.resize(size_t((a.m + 2 * a.s1) * P));
    double* const buf = own.line.data();
    for (int64_t j = -a.s1; j < a.m + a.s1; j++) {
        const int64_t from = extend_index(j, a.m, a.edge);
        double* to = buf + (j + a.s1) * P;
        for (int64_t l = 0; l < P; l++) to[l] = l < have ? double(at(from, l)) : 0.0;
    }
    double* const out = own.x.data();
    if (a.fma) detail::corr_sym_rows<true>(buf + a.s1 * P, P, a.m, a.w.data(), a.s1, out);
    else detail::corr_sym_rows<false>(buf + a.s1 * P, P, a.m, a.w.data(), a.s1, out);
    float* const y = own.y.data();
    for (int64_t i = 0; i < a.m * P; i++) y[i] = float(out[i]);
}

// P lines filtered: own.x holds them in double (its first m rows), at(j, l) the same values, 'have' of them set. The
// result in own.y[P j + l].
template <class At>
void filter_lines(const Axis& a, const At& at, int64_t have, Work& own) {
    const int64_t m = a.m;
    double* const x = own.x.data();
    float* const y = own.y.data();
    double sum[P] = {};
    for (int64_t j = 0; j < m; j++)
        for (int64_t l = 0; l < P; l++) sum[l] += x[P * j + l] * x[P * j + l];
    // (two lines are the real and the imaginary part of one transform: the errors of both go by their common norm)
    double err[P];
    for (int64_t l = 0; l < P / 2; l++)
        err[l] = err[P / 2 + l] = a.slack * std::sqrt((a.M == m ? 1.0 : 2.0) * (sum[l] + sum[P / 2 + l]));
    for (int64_t j = m; j < a.M; j++) std::copy_n(x + P * (a.M - 1 - j), P, x + P * j);
    const double* const r = a.fft->apply(x, own.work.data());
    own.open.clear();
    for (int64_t j = 0; j < m; j++) {
        const double* const v = r + P * j;
        float* const to = y + P * j;
        int same = 1;
        for (int64_t l = 0; l < P; l++) {
            const float lo = float(v[l] - err[l]), hi = float(v[l] + err[l]);
            to[l] = lo;
            same &= lo == hi;
        }
        if (same) continue;
        for (int64_t l = 0; l < have; l++)
            if (!(float(v[l] - err[l]) == float(v[l] + err[l]))) own.open.push_back(P * j + l);
    }
    if (own.open.empty()) return;
    own.direct += int64_t(own.open.size());
    if (int64_t(own.open.size()) > m * P / 16) return direct_lines(a, at, have, own);
    own.line.resize(size_t(2 * a.s1 + 1));
    for (const int64_t q : own.open) {
        const int64_t j = q / P, l = q % P;
        for (int64_t t = -a.s1; t <= a.s1; t++) own.line[size_t(t + a.s1)] = double(at(extend_index(j + t, m, a.edge), l));
        const double* const c = own.line.data() + a.s1;
        y[q] = float(a.fma ? detail::corr_sym<true>(c, 1, a.w.data(), a.s1) : detail::corr_sym<false>(c, 1, a.w.data(), a.s1));
    }
}

// The direct sums of 'lines' lines side by side, as across() takes them, as many at a time as a core's cache holds
void direct_across(const Axis& a, const float* from, int64_t s, float* to, int64_t t, int64_t lines, Work& own) {
    constexpr int64_t kLanes = 64;
    own.line.resize(size_t((2 * a.m + 2 * a.s1) * kLanes));
    for (int64_t l0 = 0; l0 < lines; l0 += kLanes) {
        const int64_t w = std::min(kLanes, lines - l0);
        double* const buf = own.line.data();
        double* const out = buf + (a.m + 2 * a.s1) * w;
        for (int64_t j = -a.s1; j < a.m + a.s1; j++) {
            const float* const row = from + extend_index(j, a.m, a.edge) * s + l0;
            double* const x = buf + (j + a.s1) * w;
            for (int64_t l = 0; l < w; l++) x[l] = double(row[l]);
        }
        if (a.fma) detail::corr_sym_rows<true>(buf + a.s1 * w, w, a.m, a.w.data(), a.s1, out);
        else detail::corr_sym_rows<false>(buf + a.s1 * w, w, a.m, a.w.data(), a.s1, out);
        for (int64_t j = 0; j < a.m; j++) {
            float* const row = to + j * t + l0;
            for (int64_t l = 0; l < w; l++) row[l] = float(out[j * w + l]);
        }
    }
}
// ... of one line whose values are neighbours
void direct_along(const Axis& a, const float* from, float* to, Work& own) {
    own.line.resize(size_t(2 * a.m + 2 * a.s1));
    double* const buf = own.line.data();
    double* const out = buf + a.m + 2 * a.s1;
    for (int64_t j = 0; j < a.m; j++) buf[j + a.s1] = double(from[j]);
    for (int64_t j = 1; j <= a.s1; j++) {
        buf[a.s1 - j] = double(from[extend_index(-j, a.m, a.edge)]);
        buf[a.s1 + a.m - 1 + j] = double(from[extend_index(a.m - 1 + j, a.m, a.edge)]);
    }
    if (a.fma) detail::corr_sym_rows<true>(buf + a.s1, 1, a.m, a.w.data(), a.s1, out);
    else detail::corr_sym_rows<false>(buf + a.s1, 1, a.m, a.w.data(), a.s1, out);
    for (int64_t j = 0; j < a.m; j++) to[j] = float(out[j]);
}

// 'lines' lines side by side (line l at from + l, its values s apart) filtered into 'to' (likewise, step t; 'from' itself
// allowed)
void across(const Axis& a, const float* from, int64_t s, float* to, int64_t t, int64_t lines, Work& own) {
    if (!a.fft) return direct_across(a, from, s, to, t, lines, own);
    for (int64_t l0 = 0; l0 < lines; l0 += P) {
        const int64_t have = std::min(P, lines - l0);
        double* const x = own.x.data();
        for (int64_t j = 0; j < a.m; j++) {
            const float* const row = from + j * s + l0;
            for (int64_t l = 0; l < have; l++) x[P * j + l] = double(row[l]);
            for (int64_t l = have; l < P; l++) x[P * j + l] = 0.0;
        }
        filter_lines(a, [&](int64_t j, int64_t l) { return from[j * s + l0 + l]; }, have, own);
        const float* const y = own.y.data();
        for (int64_t j = 0; j < a.m; j++) std::copy_n(y + P * j, have, to + j * t + l0);
    }
}

}  // namespace

int64_t gaussian_smooth_direct_cells() { return g_direct; }

void gaussian_smooth(Grid<float>& g, double sigma, Edge edge) {
    g_direct = 0;
    if (!(sigma > 0) || !g.size()) return;
    if (g.dim != 3) return gaussian_filter(g, sigma, edge);
    const std::vector<double> w = gaussian_weights(sigma);
    const int64_t n0 = g.n0, n1 = g.n1, n2 = g.n2, s2 = n2 + kPad;
    const bool direct = sigma < kDirectBelow;
    const Axis a0(n0, edge, w, direct), a1(n1, edge, w, direct), a2(n2, edge, w, direct);
    const int64_t blocks = (n2 + kBlock - 1) / kBlock, longest = std::max({a0.M, a1.M, a2.M});
    float* const v = g.v.data();
    // along axis 0, a block of columns copied together; then each layer along axis 1 and 2 in the core's cache: the
    // order of gaussian_filter's passes, in two sweeps over the grid
#pragma omp parallel
    {
        Work own;
        own.x = AlignedArray<double>(size_t(longest * P));
        own.work = AlignedArray<double>(size_t(longest * P));
        own.y = AlignedArray<float>(size_t(longest * P));
        own.part.resize(size_t(std::max(n0 * (kBlock + kPad), n1 * s2)));
        float* const part = own.part.data();
#pragma omp for schedule(dynamic, 4)
        for (int64_t q = 0; q < n1 * blocks; q++) {
            const int64_t j = q / blocks, k0 = (q % blocks) * kBlock, lines = std::min(kBlock, n2 - k0), s = kBlock + kPad;
            for (int64_t i = 0; i < n0; i++) std::copy_n(v + (i * n1 + j) * n2 + k0, lines, part + i * s);
            across(a0, part, s, part, s, lines, own);
            for (int64_t i = 0; i < n0; i++) std::copy_n(part + i * s, lines, v + (i * n1 + j) * n2 + k0);
        }
#pragma omp for schedule(dynamic, 1)
        for (int64_t i = 0; i < n0; i++) {
            float* const layer = v + i * n1 * n2;
            across(a1, layer, n2, part, s2, n2, own);
            if (!a2.fft) {
                for (int64_t j = 0; j < n1; j++) direct_along(a2, part + j * s2, layer + j * n2, own);
                continue;
            }
            for (int64_t j0 = 0; j0 < n1; j0 += P) {
                const int64_t have = std::min(P, n1 - j0);
                const float* const rows = part + j0 * s2;
                lines_in<P>(rows, s2, n2, have, own.x.data());
                filter_lines(a2, [&](int64_t j, int64_t l) { return rows[l * s2 + j]; }, have, own);
                lines_out<P>(own.y.data(), n2, have, layer + j0 * n2, n2);
            }
        }
        g_direct += own.direct;
    }
}

}  // namespace lamina
