// A Gaussian over a whole cube, in place: see gauss3d.h.
#include "gauss3d.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

#include "../../env_knobs.h"
#include "../base/line_filter.h"
#include "../base/line_sums.h"
#include "../base/numpy_ops.h"
#include "../base/util.h"
#include "work_turns.h"

namespace lamina::explore {

using namespace grids;

namespace {
// A width of some cells: the Gaussian's own sums over its neighbours in single precision (gauss_rows), the kernel cut
// where it is 10^-15 of its middle. From 2.5 cells its values and the inverse transform of exp(-k^2 sigma^2 / 2) are the
// same to 10^-13; the transforms' time does not grow with the width: with NEON the sums are the faster way up to seven
// cells, else up to a few. false: not such a width, or a cell that is not finite (the transforms spread it over the
// whole cube at every width)
bool gauss3d_direct(float* v, int64_t n0, int64_t n1, int64_t n2, double sigma, bool wrap, double least = 2.5) {
    const int R = int(std::ceil(sigma * std::sqrt(2.0 * std::log(1e15))));
#ifdef __aarch64__
    constexpr double kMost = 7.0;
#else
    constexpr double kMost = 3.5;
#endif
    const double most = Env::real("LAMINA_DIRECT_SMOOTH", kMost);     // (checks: 0 never, else up to this many cells)
    if (!(sigma >= least) || sigma > (least < 2.5 ? std::max(most, 2.5) : most) || 2 * R + 1 > (wrap ? 1 : 2) * std::min({n0, n1, n2})) return false;
    std::atomic<bool> finite{true};
    parallel_for(n0, 1, [&](int64_t i) {
        const float* p = v + i * n1 * n2;
        int64_t bad = 0;
        for (int64_t k = 0; k < n1 * n2; k++) bad += !(std::abs(p[k]) <= std::numeric_limits<float>::max());
        if (bad) finite = false;
    });
    if (!finite) return false;
    std::vector<float> w(static_cast<size_t>(R) + 1);
    for (int m = 0; m <= R; m++) w[size_t(m)] = float(std::exp(-0.5 * (m / sigma) * (m / sigma)) / (sigma * std::sqrt(2.0 * M_PI)));
    // line j of the m there are: past the ends the other side's, or (an open box) mirrored
    auto inside = [wrap](int64_t j, int64_t m) {
        if (wrap) return ((j % m) + m) % m;
        const int64_t q = ((j % (2 * m)) + 2 * m) % (2 * m);
        return q < m ? q : 2 * m - 1 - q;
    };
    struct Work {
        std::vector<float> part, line;
        std::vector<const float*> rows;
    };
    constexpr int64_t kPad = 16, kBlock = 256;
    const int64_t s2 = n2 + kPad;
    const auto work = [] { return std::make_unique<Work>(); };
    // each x-layer along z (a copy with longer rows, as below), then along y back into its place
    parallel_for_with(n0, 1, work, [&](int64_t i, Work& own) {
        float* const layer = v + i * n1 * n2;
        own.part.resize(size_t(n1 * s2));
        own.line.resize(size_t(n2 + 2 * R));
        own.rows.resize(size_t(std::max<int64_t>(2 * R + 1, n1 + 2 * R)));
        for (int m = 0; m <= 2 * R; m++) own.rows[size_t(m)] = own.line.data() + m;
        for (int64_t j = 0; j < n1; j++) {
            const float* from = layer + j * n2;
            std::copy_n(from, n2, own.line.data() + R);
            for (int64_t k = 0; k < R; k++) {
                own.line[size_t(k)] = from[inside(k - R, n2)];
                own.line[size_t(R + n2 + k)] = from[inside(n2 + k, n2)];
            }
            gauss_rows(own.rows.data(), w.data(), R, 1, n2, own.part.data() + j * s2, s2);
        }
        for (int64_t j = -R; j < n1 + R; j++) own.rows[size_t(j + R)] = own.part.data() + inside(j, n1) * s2;
        gauss_rows(own.rows.data(), w.data(), R, n1, n2, layer, n2);
    });
    // ... then along x, a block of z at a time
    const int64_t blocks = (n2 + kBlock - 1) / kBlock, s = kBlock + kPad;
    parallel_for_with(n1 * blocks, 1, work, [&](int64_t q, Work& own) {
        const int64_t j = q / blocks, k0 = (q % blocks) * kBlock, m = std::min(kBlock, n2 - k0);
        own.part.resize(size_t(n0 * s));
        own.rows.resize(size_t(n0 + 2 * R));
        for (int64_t i = 0; i < n0; i++) std::copy_n(v + (i * n1 + j) * n2 + k0, m, own.part.data() + i * s);
        for (int64_t i = -R; i < n0 + R; i++) own.rows[size_t(i + R)] = own.part.data() + inside(i, n0) * s;
        gauss_rows(own.rows.data(), w.data(), R, n0, m, v + j * n2 + k0, n1 * n2);
    });
    return true;
}
}  // namespace

void gauss3d(float* v, int64_t n0, int64_t n1, int64_t n2, double sigma, bool wrap) {
    if (!(sigma > 0) || n0 < 1 || n1 < 1 || n2 < 1) return;
    if (gauss3d_direct(v, n0, n1, n2, sigma, wrap)) return;
    using Filter = LineFilter<double>;
    constexpr int64_t P = Filter::P;
    // a line of m values; mirrored (an open box) it is transformed as m values and their mirror image: 2m. Double
    // precision: a void's cells on a line through a cluster keep their digits (single precision leaves 1e-7 of the
    // cluster's in them), at the cost of single, as the lines are transformed side by side (batch_fft.h)
    auto filter_of = [&](int64_t m) {
        const int64_t M = wrap ? m : 2 * m;
        std::vector<double> g(static_cast<size_t>(M / 2 + 1));
        for (int64_t k = 0; k <= M / 2; k++) {
            const double x = sigma * 2.0 * M_PI * (double(k) * (1.0 / double(M)));   // numpy rfftfreq: k * (1/M)
            g[size_t(k)] = std::exp(-0.5 * (x * x));
        }
        return Filter(M, g);
    };
    const Filter f0 = filter_of(n0), f1 = filter_of(n1), f2 = filter_of(n2);
    // 'lines' lines of m values side by side (line l at base + l, its values 'stride' apart), P at a time
    auto across = [&](const Filter& f, double* x, double* work, float* base, int64_t m, int64_t stride, int64_t lines) {
        const int64_t M = f.size();
        for (int64_t l0 = 0; l0 < lines; l0 += P) {
            const int64_t w = std::min(P, lines - l0);
            for (int64_t j = 0; j < m; j++) {
                const float* row = base + j * stride + l0;
                double* to = x + P * j;
                for (int64_t l = 0; l < w; l++) to[l] = double(row[l]);
                for (int64_t l = w; l < P; l++) to[l] = 0.0;
            }
            for (int64_t j = m; j < M; j++) std::copy_n(x + P * (M - 1 - j), P, x + P * j);
            const double* r = f.apply(x, work);
            for (int64_t j = 0; j < m; j++) {
                float* row = base + j * stride + l0;
                for (int64_t l = 0; l < w; l++) row[l] = float(r[P * j + l]);
            }
        }
    };
    // each x-layer along z and y, in the core's cache; then along x, a block of z at a time copied together, so a pass
    // over the cube reads it in order. (Both work in a copy whose rows are a little longer than a power of two: the
    // values of a column would fall on the same few places of the cache)
    struct Work {
        AlignedArray<double> x, work;
        std::vector<float> part;
        Work(size_t n, size_t p) : x(n), work(n), part(p) {}
    };
    constexpr int64_t kPad = 16, kBlock = 256;
    const int64_t s2 = n2 + kPad;
    const auto layer_work = [&] {
        return std::make_unique<Work>(std::max(f1.buffer(), f2.buffer()), size_t(n1 * s2));
    };
    parallel_for_with(n0, 1, layer_work, [&](int64_t i, Work& own) {
        float* const layer = v + i * n1 * n2;
        float* const part = own.part.data();
        double* const x = own.x.data();
        const int64_t M = f2.size();
        for (int64_t j0 = 0; j0 < n1; j0 += P) {
            lines_in<P>(layer + j0 * n2, n2, n2, n1 - j0, x);
            for (int64_t k = n2; k < M; k++) std::copy_n(x + P * (M - 1 - k), P, x + P * k);
            lines_out<P>(f2.apply(x, own.work.data()), n2, n1 - j0, part + j0 * s2, s2);
        }
        across(f1, x, own.work.data(), part, n1, s2, n2);
        for (int64_t j = 0; j < n1; j++) std::copy_n(part + j * s2, n2, layer + j * n2);
    });
    const int64_t blocks = (n2 + kBlock - 1) / kBlock;
    const auto block_work = [&] { return std::make_unique<Work>(f0.buffer(), size_t(n0 * (kBlock + kPad))); };
    parallel_for_with(n1 * blocks, 1, block_work, [&](int64_t q, Work& own) {
        const int64_t j = q / blocks, k0 = (q % blocks) * kBlock, w = std::min(kBlock, n2 - k0), s = kBlock + kPad;
        float* const part = own.part.data();
        for (int64_t i = 0; i < n0; i++) std::copy_n(v + (i * n1 + j) * n2 + k0, w, part + i * s);
        across(f0, own.x.data(), own.work.data(), part, n0, s, w);
        for (int64_t i = 0; i < n0; i++) std::copy_n(part + i * s, w, v + (i * n1 + j) * n2 + k0);
    });
}

void gauss3d_corners(float* v, int64_t n, double sigma, bool wrap) {
    if (sigma < 2.5 && gauss3d_direct(v, n, n, n, sigma, wrap, 0.5)) return;
    gauss3d(v, n, n, n, sigma, wrap);
}

}  // namespace lamina::explore
