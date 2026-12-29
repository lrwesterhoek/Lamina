#include "half_smooth.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>

#include "../base/cancel.h"
#include "gauss3d.h"
#include "../base/line_sums.h"

namespace lamina::explore {
namespace {
constexpr double kLeast = 3.3;                    // cells: the narrowest width (the error above)
constexpr double kVariance = 3.6;                 // v of each step where there are three
constexpr double kThree = 4.5;                    // cells: from this width on there are three
constexpr int64_t kPad = 16;                      // (rows a little longer than a power of two: gauss3d.cc)

struct Steps {
    double first = 0, middle = 0;                 // widths in cells of the full grid; the last is the first's
    explicit Steps(double sigma) {
        const double s2 = sigma * sigma;
        const double a2 = sigma < kThree ? s2 / 2 : (s2 - std::sqrt(s2 * s2 - 4 * kVariance * s2)) / 2;
        first = std::sqrt(a2);
        middle = sigma < kThree ? 0.0 : std::sqrt(s2 - 2 * a2);
        // what a cluster 6 widths away sends to a cell passes a step's grid at 6 a^2 / sigma from it on average, give or
        // take the root of v; beyond 5.3 of those is a ten-millionth of it
        reach = int(std::ceil(6 * a2 / sigma + 5.3 * std::sqrt(a2 * (1 - a2 / s2)) + 0.5));
    }
    int reach = 0;                                // the first's cells a side
};

// line j of the m there are: past the ends the other side's, or (an open box) mirrored
int64_t inside(int64_t j, int64_t m, bool wrap) {
    if (wrap) return ((j % m) + m) % m;
    const int64_t q = ((j % (2 * m)) + 2 * m) % (2 * m);
    return q < m ? q : 2 * m - 1 - q;
}

// body(i, own) for i in [0, n) on every core; the first exception is thrown again here (Cancelled among them, once the
// caller's work is given up)
template <class Own, class F>
void on_cores(int64_t n, const F& body) {
    std::exception_ptr err;
    std::atomic<bool> failed{false};
    const std::atomic<bool>* flag = cancel_flag();
#pragma omp parallel
    {
        Own own;
#pragma omp for schedule(dynamic, 1)
        for (int64_t i = 0; i < n; i++) {
            if (failed.load(std::memory_order_relaxed)) continue;
            try {
                if (is_cancelled(flag)) throw Cancelled();
                body(i, own);
            } catch (...) {
#pragma omp critical(lamina_half_smooth)
                if (!err) err = std::current_exception();
                failed.store(true);
            }
        }
    }
    if (err) std::rethrow_exception(err);
}

struct Own {
    std::vector<float> layer, part, even, odd;
    std::vector<char> raw;
    std::vector<const float*> lo, hi;
};
}  // namespace

bool HalfSmoothed::fits(int64_t n, double sigma) {
    if (!(sigma >= kLeast) || n % 2 || n < 96) return false;
    const Steps s(sigma);
    return 2 * s.reach + 2 <= n && 8.5 * s.middle < double(n) / 2;
}

double HalfSmoothed::need(int64_t n, int threads) {
    const double m = double(n), h = double(n / 2);
    return (m * h * h + h * h * h + threads * m * (m + h + double(kPad))) * double(sizeof(float));
}

std::shared_ptr<const HalfSmoothed> HalfSmoothed::make(int64_t n, double sigma, bool wrap, double factor,
                                                       const Layer& layer) {
    const Steps steps(sigma);
    const int R = steps.reach;
    const int64_t h = n / 2, s = h + kPad;
    auto out = std::make_shared<HalfSmoothed>();
    out->n_ = n, out->wrap_ = wrap;
    std::vector<double> g(static_cast<size_t>(R));
    double both = 0, even = 0;                    // (the last step's weights: a cell has a corner 1/2 away on one side, 3/2
    for (int m = 0; m < R; m++) {                 // on the other, and so on: each distance once)
        g[size_t(m)] = std::exp(-0.5 * (m + 0.5) * (m + 0.5) / (steps.first * steps.first));
        both += 2 * g[size_t(m)], even += g[size_t(m)];
    }
    std::vector<float> w(static_cast<size_t>(R));
    out->back_.resize(size_t(R));
    for (int m = 0; m < R; m++) w[size_t(m)] = float(g[size_t(m)] / both), out->back_[size_t(m)] = float(g[size_t(m)] / even);

    // each x-layer to half its rows and columns: a row's even and odd cells side by side, so that its corners are sums of
    // shifted rows; then along y
    auto mid = std::make_unique_for_overwrite<float[]>(size_t(n * h * h));       // (first written on every core)
    std::atomic<bool> finite{true};
    on_cores<Own>(n, [&](int64_t i, Own& own) {
        if (!finite.load(std::memory_order_relaxed)) return;
        const float* const from = layer(i, own.layer, own.raw);
        int64_t bad = 0;
        for (int64_t q = 0; q < n * n; q++) bad += !(std::abs(from[q]) <= std::numeric_limits<float>::max());
        if (bad) {
            finite = false;
            return;
        }
        const int64_t r = R / 2 + 1;                                        // the corners' reach past the ends
        own.part.resize(size_t(n * s)), own.even.resize(size_t(h + 2 * r)), own.odd.resize(size_t(h + 2 * r));
        own.lo.resize(size_t(R)), own.hi.resize(size_t(R));
        float *const e = own.even.data() + r, *const o = own.odd.data() + r;
        for (int m = 0; m < R; m++) {                                       // cells 2 l - m and 2 l + 1 + m
            own.lo[size_t(m)] = m % 2 ? o - (m + 1) / 2 : e - m / 2;
            own.hi[size_t(m)] = m % 2 ? e + (m + 1) / 2 : o + m / 2;
        }
        for (int64_t j = 0; j < n; j++) {
            const float* const row = from + j * n;
            for (int64_t l = 0; l < h; l++) e[l] = row[2 * l], o[l] = row[2 * l + 1];
            for (int64_t l = 1; l <= r; l++) {
                e[-l] = row[inside(-2 * l, n, wrap)], o[-l] = row[inside(-2 * l + 1, n, wrap)];
                e[h - 1 + l] = row[inside(n - 2 + 2 * l, n, wrap)], o[h - 1 + l] = row[inside(n - 1 + 2 * l, n, wrap)];
            }
            pair_rows(own.lo.data(), own.hi.data(), w.data(), R, h, own.part.data() + j * s);
        }
        for (int64_t l = 0; l < h; l++) {
            for (int m = 0; m < R; m++) {
                own.lo[size_t(m)] = own.part.data() + inside(2 * l - m, n, wrap) * s;
                own.hi[size_t(m)] = own.part.data() + inside(2 * l + 1 + m, n, wrap) * s;
            }
            pair_rows(own.lo.data(), own.hi.data(), w.data(), R, h, mid.get() + (i * h + l) * h);
        }
    });
    if (!finite) return nullptr;
    // ... then along x, the rows of one y copied together
    out->v_ = std::make_unique_for_overwrite<float[]>(size_t(h * h * h));
    float* const v = out->v_.get();
    on_cores<Own>(h, [&](int64_t j, Own& own) {
        own.part.resize(size_t(n * s)), own.lo.resize(size_t(R)), own.hi.resize(size_t(R));
        for (int64_t i = 0; i < n; i++) std::copy_n(mid.get() + (i * h + j) * h, h, own.part.data() + i * s);
        for (int64_t l = 0; l < h; l++) {
            for (int m = 0; m < R; m++) {
                own.lo[size_t(m)] = own.part.data() + inside(2 * l - m, n, wrap) * s;
                own.hi[size_t(m)] = own.part.data() + inside(2 * l + 1 + m, n, wrap) * s;
            }
            pair_rows(own.lo.data(), own.hi.data(), w.data(), R, h, v + (l * h + j) * h);
        }
    });
    mid.reset();
    if (steps.middle > 0) gauss3d_corners(v, h, steps.middle / 2, wrap);
    if (factor != 1.0) {
        const float ff = float(factor);
#pragma omp parallel for schedule(static)
        for (int64_t q = 0; q < h * h * h; q++) v[q] *= ff;
    }
    return out;
}

void HalfSmoothed::plane(int axis, int64_t index, std::vector<double>& out) const {
    if (axis < 0 || axis > 2 || index < 0 || index >= n_)
        throw std::runtime_error("plane " + std::to_string(index) + " outside 0.." + std::to_string(n_ - 1));
    const int64_t n = n_, h = n / 2;
    const int R = int(back_.size());
    // the corner m steps out from cell i: 1/2, 3/2, 5/2 .. cells away, on one side and the other by turns
    auto corner = [&](int64_t i, int m) {
        const int64_t l = i / 2, d = (m + 1) / 2;
        return inside((i % 2 == 0) == (m % 2 == 0) ? l + d : l - d, h, wrap_);
    };
    // along 'axis' to one plane of corners
    std::vector<float> p(static_cast<size_t>(h * h)), q(static_cast<size_t>(n * h));
#pragma omp parallel for schedule(static)
    for (int64_t a = 0; a < h; a++) {
        float* const to = p.data() + a * h;
        for (int m = R - 1; m >= 0; m--) {
            const int64_t c = corner(index, m);
            const float b = back_[size_t(m)];
            if (axis == 2) {
                const float* const from = v_.get() + a * h * h + c;
                for (int64_t t = 0; t < h; t++) to[t] += b * from[t * h];
            } else {
                const float* const from = v_.get() + (axis == 0 ? c * h + a : a * h + c) * h;
                for (int64_t t = 0; t < h; t++) to[t] += b * from[t];
            }
        }
    }
    // along its rows' axis, then along the rows
    out.resize(size_t(n * n));
#pragma omp parallel
    {
        std::vector<float> line(static_cast<size_t>(h)), ends(static_cast<size_t>(h + 2 * R)), side(static_cast<size_t>(h));
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; i++) {
            std::fill(line.begin(), line.end(), 0.f);
            for (int m = R - 1; m >= 0; m--) {
                const float* const from = p.data() + corner(i, m) * h;
                const float b = back_[size_t(m)];
                for (int64_t t = 0; t < h; t++) line[size_t(t)] += b * from[t];
            }
            for (int64_t t = -R; t < h + R; t++) ends[size_t(t + R)] = line[size_t(inside(t, h, wrap_))];
            double* const to = out.data() + i * n;
            for (int odd = 0; odd < 2; odd++) {
                std::fill(side.begin(), side.end(), 0.f);
                for (int m = R - 1; m >= 0; m--) {
                    const int64_t d = (m + 1) / 2;
                    const float* const from = ends.data() + R + ((odd == 0) == (m % 2 == 0) ? d : -d);
                    const float b = back_[size_t(m)];
                    for (int64_t t = 0; t < h; t++) side[size_t(t)] += b * from[t];
                }
                for (int64_t t = 0; t < h; t++) to[2 * t + odd] = double(side[size_t(t)]);
            }
        }
    }
}

}  // namespace lamina::explore
