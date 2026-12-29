// See spectrum3d.h.
#include "spectrum3d.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "../base/ndfilter.h"

namespace lamina {

namespace {

constexpr int W = BatchFftD::W;                  // complex lines a transform takes
constexpr int64_t P = 2 * W;                     // real lines
constexpr int64_t kModes = 64;                   // modes of the last axis copied together for axis 0

int64_t kept(int64_t n, double keep) { return std::min(n / 2, int64_t(std::ceil(keep * double(n / 2)))); }

std::vector<int64_t> kept_modes(int64_t n, double keep) {
    const int64_t reach = kept(n, keep);
    std::vector<int64_t> k;
    for (int64_t i = 0; i < n; i++)
        if (i <= reach || n - i <= reach) k.push_back(i);
    return k;
}

}  // namespace

Fourier3D::Fourier3D(const Grid<float>& g, double keep)
    : n0_(g.n0), n1_(g.n1), n2_(g.n2), h_(kept(g.n2, keep) + 1), reach0_(kept(g.n0, keep)), k1_(kept_modes(g.n1, keep)),
      f0_(int(g.n0)), f1_(int(g.n1)), f2_(int(g.n2)) {
    if (g.dim != 3) throw std::invalid_argument("Fourier3D takes a 3D grid");
    const int64_t nk1 = int64_t(k1_.size());
    spec_ = AlignedArray<double>(size_t(n0_ * nk1 * 2 * h_));
    double* const spec = spec_.data();
    const size_t len = size_t(std::max({n0_, n1_, n2_}) * P);
    const int64_t blocks = (h_ + kModes - 1) / kModes;
    // the squares of the grid and of its kept modes, a part each: one sum in order at the end, whatever the threads
    const bool all = h_ == n2_ / 2 + 1 && nk1 == n1_ && reach0_ == n0_ / 2;
    std::vector<double> cells(static_cast<size_t>(n0_), 0.0), modes(size_t(nk1 * blocks), 0.0);
#pragma omp parallel
    {
        AlignedArray<double> xa(len), wa(len), layer(size_t(2 * h_ * n1_)), part(size_t(n0_ * 2 * kModes));
        double* const re = layer.data();             // the layer's modes: [k2][j], real and imaginary parts
        double* const im = re + h_ * n1_;
#pragma omp for schedule(dynamic, 1)
        for (int64_t i = 0; i < n0_; i++) {
            if (!all) {
                const float* const v = g.v.data() + i * n1_ * n2_;
                double s[8] = {};
                for (int64_t c = 0; c + 8 <= n1_ * n2_; c += 8)
                    for (int64_t t = 0; t < 8; t++) s[t] += double(v[c + t]) * double(v[c + t]);
                for (int64_t c = n1_ * n2_ / 8 * 8; c < n1_ * n2_; c++) s[0] += double(v[c]) * double(v[c]);
                for (const double x : s) cells[size_t(i)] += x;
            }
            // two real lines as the real and the imaginary part of one complex line
            for (int64_t j0 = 0; j0 < n1_; j0 += P) {
                const int64_t have = std::min(P, n1_ - j0);
                lines_in<P>(g.v.data() + (i * n1_ + j0) * n2_, n2_, n2_, have, xa.data());
                const double* const r = f2_.forward(xa.data(), wa.data());
                for (int64_t k = 0; k < h_; k++) {
                    const double* const a = r + P * k;
                    const double* const b = r + P * (k ? n2_ - k : 0);
                    double* const tr = re + k * n1_ + j0;
                    double* const ti = im + k * n1_ + j0;
                    double one[P], two[P];
                    for (int l = 0; l < W; l++) {
                        one[l] = 0.5 * (a[l] + b[l]), two[l] = 0.5 * (a[W + l] - b[W + l]);
                        one[W + l] = 0.5 * (a[W + l] + b[W + l]), two[W + l] = 0.5 * (b[l] - a[l]);
                    }
                    std::copy_n(one, have, tr);
                    std::copy_n(two, have, ti);
                }
            }
            for (int64_t k = 0; k < h_; k += W) {
                const int w = int(std::min<int64_t>(W, h_ - k));
                double* const x = xa.data();
                std::fill_n(x, w < W ? P * n1_ : 0, 0.0);
                for (int l = 0; l < w; l++)
                    for (int64_t j = 0; j < n1_; j++) {
                        x[P * j + l] = re[(k + l) * n1_ + j];
                        x[P * j + W + l] = im[(k + l) * n1_ + j];
                    }
                const double* const r = f1_.forward(x, wa.data());
                for (int64_t q = 0; q < nk1; q++) {
                    double* const to = row(spec, i, q);
                    std::copy_n(r + P * k1_[size_t(q)], w, to + k);
                    std::copy_n(r + P * k1_[size_t(q)] + W, w, to + h_ + k);
                }
            }
        }
#pragma omp for schedule(dynamic, 1)
        for (int64_t t = 0; t < nk1 * blocks; t++) {
            const int64_t q = t / blocks, k0 = (t % blocks) * kModes, m = std::min(kModes, h_ - k0);
            double* const p = part.data();
            for (int64_t i = 0; i < n0_; i++) {
                std::copy_n(row(spec, i, q) + k0, m, p + i * 2 * kModes);
                std::copy_n(row(spec, i, q) + h_ + k0, m, p + (2 * i + 1) * kModes);
            }
            for (int64_t k = 0; k < m; k += W) {
                const int w = int(std::min<int64_t>(W, m - k));
                double* const x = xa.data();
                std::fill_n(x, w < W ? P * n0_ : 0, 0.0);
                for (int64_t i = 0; i < n0_; i++) {
                    std::copy_n(p + i * 2 * kModes + k, w, x + P * i);
                    std::copy_n(p + (2 * i + 1) * kModes + k, w, x + P * i + W);
                }
                const double* const r = f0_.forward(x, wa.data());
                for (int64_t i = 0; i < n0_; i++) {
                    std::copy_n(r + P * i, w, p + i * 2 * kModes + k);
                    std::copy_n(r + P * i + W, w, p + (2 * i + 1) * kModes + k);
                }
            }
            for (int64_t i = 0; i < n0_; i++) {
                std::copy_n(p + i * 2 * kModes, m, row(spec, i, q) + k0);
                std::copy_n(p + (2 * i + 1) * kModes, m, row(spec, i, q) + h_ + k0);
            }
            if (all) continue;
            double s[kModes] = {};
            for (int64_t i = 0; i < n0_; i++) {
                if (std::min(i, n0_ - i) > reach0_) continue;
                const double* const a = p + i * 2 * kModes;
                for (int64_t k = 0; k < m; k++) s[k] += a[k] * a[k] + a[kModes + k] * a[kModes + k];
            }
            for (int64_t k = 0; k < m; k++) modes[size_t(t)] += (k0 + k == 0 || 2 * (k0 + k) == n2_ ? 1.0 : 2.0) * s[k];
        }
    }
    if (all) return;
    double of_cells = 0, of_modes = 0;
    for (const double x : cells) of_cells += x;
    for (const double x : modes) of_modes += x;
    const double total = double(n0_) * double(n1_) * double(n2_);
    left_out_ = std::sqrt(std::max(0.0, of_cells - of_modes / total) / total);
    first_left_out_ = M_PI;
    for (const auto& [n, reach] : {std::pair{n0_, reach0_}, std::pair{n1_, kept(n1_, keep)}, std::pair{n2_, h_ - 1}})
        if (reach < n / 2) first_left_out_ = std::min(first_left_out_, 2.0 * M_PI * double(reach + 1) / double(n));
}

template <class Need, class Rows>
void Fourier3D::rows_of(const RowFactor& factor, bool imaginary, bool last, int64_t reach, const Need& need, const Rows& rows) {
    const int64_t nk1 = int64_t(k1_.size()), h = std::min(h_ - 1, reach) + 1, reach0 = std::min(reach0_, reach);
    if (!spec_.data()) throw std::logic_error("Fourier3D: the spectrum was used up");
    if (!last && !work_.data()) work_ = AlignedArray<double>(size_t(n0_ * nk1 * 2 * h_));
    double* const from = spec_.data();
    double* const to = last ? from : work_.data();
    const size_t len = size_t(std::max({n0_, n1_, n2_}) * P);
    const double scale = 1.0 / (double(n0_) * double(n1_) * double(n2_));
    const int64_t blocks = (h_ + kModes - 1) / kModes;
    // (a row of the middle axis's mode that 'reach' leaves out)
    const auto beyond = [&](int64_t q) { return std::min(k1_[size_t(q)], n1_ - k1_[size_t(q)]) > reach; };
#pragma omp parallel
    {
        AlignedArray<double> xa(len), wa(len), layer(size_t(2 * h_ * n1_)), part(size_t(n0_ * 2 * kModes));
        double* const re = layer.data();
        double* const im = re + h_ * n1_;
#pragma omp for schedule(dynamic, 1)
        for (int64_t t = 0; t < nk1 * blocks; t++) {
            const int64_t q = t / blocks, k0 = (t % blocks) * kModes, m = std::min(kModes, h - k0);
            if (m <= 0 || beyond(q)) continue;
            double* const p = part.data();
            for (int64_t i = 0; i < n0_; i++) {
                double* const pr = p + i * 2 * kModes;
                double* const pi = pr + kModes;
                if (std::min(i, n0_ - i) > reach0) {
                    std::fill_n(pr, 2 * kModes, 0.0);
                    continue;
                }
                const double* const a = row(from, i, q) + k0;
                double f[kModes];
                factor(i, k1_[size_t(q)], k0, m, f);
                for (int64_t k = 0; k < m; k++) {
                    const double s = f[k] * scale;
                    pr[k] = imaginary ? -(a[h_ + k] * s) : a[k] * s;
                    pi[k] = imaginary ? a[k] * s : a[h_ + k] * s;
                }
            }
            for (int64_t k = 0; k < m; k += W) {
                const int w = int(std::min<int64_t>(W, m - k));
                double* const x = xa.data();
                std::fill_n(x, w < W ? P * n0_ : 0, 0.0);
                for (int64_t i = 0; i < n0_; i++) {
                    std::copy_n(p + i * 2 * kModes + k, w, x + P * i);
                    std::copy_n(p + (2 * i + 1) * kModes + k, w, x + P * i + W);
                }
                const double* const r = f0_.backward(x, wa.data());
                for (int64_t i = 0; i < n0_; i++) {
                    std::copy_n(r + P * i, w, p + i * 2 * kModes + k);
                    std::copy_n(r + P * i + W, w, p + (2 * i + 1) * kModes + k);
                }
            }
            for (int64_t i = 0; i < n0_; i++) {
                std::copy_n(p + i * 2 * kModes, m, row(to, i, q) + k0);
                std::copy_n(p + (2 * i + 1) * kModes, m, row(to, i, q) + h_ + k0);
            }
        }
#pragma omp for schedule(dynamic, 1)
        for (int64_t i = 0; i < n0_; i++) {
            if (!need(i, int64_t(0), n1_)) continue;
            for (int64_t k = 0; k < h; k += W) {
                const int w = int(std::min<int64_t>(W, h - k));
                double* const x = xa.data();
                std::fill_n(x, P * n1_, 0.0);
                for (int64_t q = 0; q < nk1; q++) {
                    if (beyond(q)) continue;
                    const double* const a = row(to, i, q);
                    std::copy_n(a + k, w, x + P * k1_[size_t(q)]);
                    std::copy_n(a + h_ + k, w, x + P * k1_[size_t(q)] + W);
                }
                const double* const r = f1_.backward(x, wa.data());
                for (int l = 0; l < w; l++)
                    for (int64_t j = 0; j < n1_; j++) {
                        re[(k + l) * n1_ + j] = r[P * j + l];
                        im[(k + l) * n1_ + j] = r[P * j + W + l];
                    }
            }
            // two half spectra as one complex line's: a + i b
            for (int64_t j0 = 0; j0 < n1_; j0 += P) {
                const int64_t have = std::min(P, n1_ - j0);
                if (!need(i, j0, have)) continue;
                double* const x = xa.data();
                std::fill_n(x, P * n2_, 0.0);
                for (int64_t k = 0; k < h; k++) {
                    double r[P] = {}, s[P] = {};
                    std::copy_n(re + k * n1_ + j0, have, r);
                    std::copy_n(im + k * n1_ + j0, have, s);
                    double* const a = x + P * k;
                    if (k == 0 || 2 * k == n2_) {             // (its own conjugate: a real number)
                        std::copy_n(r, P, a);
                        continue;
                    }
                    double* const b = x + P * (n2_ - k);
                    for (int l = 0; l < W; l++) {
                        a[l] = r[l] - s[W + l], a[W + l] = s[l] + r[W + l];
                        b[l] = r[l] + s[W + l], b[W + l] = r[W + l] - s[l];
                    }
                }
                rows(i, j0, have, f2_.backward(x, wa.data()));
            }
        }
    }
    if (last) spec_ = AlignedArray<double>();
}

void Fourier3D::inverse(const RowFactor& factor, float* out, bool imaginary, bool last) {
    const auto all = [](int64_t, int64_t, int64_t) { return true; };
    rows_of(factor, imaginary, last, kEveryMode, all, [&](int64_t i, int64_t j0, int64_t have, const double* r) {
        lines_out<P>(r, n2_, have, out + (i * n1_ + j0) * n2_, n2_);
    });
}

std::vector<double> Fourier3D::at_cells(const RowFactor& factor, const std::vector<Cell>& cells, int64_t reach) {
    // the cells of each row (i, j)
    std::vector<int64_t> start(size_t(n0_ * n1_) + 1, 0), list(cells.size());
    for (const Cell& c : cells) start[size_t(c[0] * n1_ + c[1]) + 1]++;
    for (size_t r = 1; r < start.size(); r++) start[r] += start[r - 1];
    std::vector<int64_t> at(start.begin(), start.end() - 1);
    for (size_t c = 0; c < cells.size(); c++) list[size_t(at[size_t(cells[c][0] * n1_ + cells[c][1])]++)] = int64_t(c);
    std::vector<double> out(cells.size());
    const auto any = [&](int64_t i, int64_t j0, int64_t have) {
        return start[size_t(i * n1_ + j0 + have)] > start[size_t(i * n1_ + j0)];
    };
    rows_of(factor, false, false, reach, any, [&](int64_t i, int64_t j0, int64_t have, const double* r) {
        for (int64_t l = 0; l < have; l++)
            for (int64_t q = start[size_t(i * n1_ + j0 + l)]; q < start[size_t(i * n1_ + j0 + l) + 1]; q++) {
                const size_t c = size_t(list[size_t(q)]);
                out[c] = r[P * cells[c][2] + l];
            }
    });
    return out;
}

std::vector<double> Fourier3D::square_by_reach() {
    if (!spec_.data()) throw std::logic_error("Fourier3D: the spectrum was used up");
    const int64_t nk1 = int64_t(k1_.size()), len = std::max({n0_, n1_, n2_}) / 2 + 1;
    std::vector<double> layer(size_t(n0_ * len), 0.0), out(static_cast<size_t>(len), 0.0);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n0_; i++) {
        double* const s = &layer[size_t(i * len)];
        for (int64_t q = 0; q < nk1; q++) {
            const int64_t j = k1_[size_t(q)], least = std::max(std::min(i, n0_ - i), std::min(j, n1_ - j));
            const double* const a = spec_.data() + (i * nk1 + q) * 2 * h_;
            for (int64_t k = 0; k < h_; k++)
                s[std::max(least, k)] += (k == 0 || 2 * k == n2_ ? 1.0 : 2.0) * (a[k] * a[k] + a[h_ + k] * a[h_ + k]);
        }
    }
    const double total = double(n0_) * double(n1_) * double(n2_);
    for (int64_t i = 0; i < n0_; i++)
        for (int64_t m = 0; m < len; m++) out[size_t(m)] += layer[size_t(i * len + m)] / total / total;
    return out;
}

std::vector<double> Fourier3D::hessian_at(const std::vector<Cell>& cells) {
    // (the mode n/2 of an even axis: -pi on the first two, +pi on the last, as SpectrumD takes it)
    auto number = [](int64_t i, int64_t n) { return 2.0 * M_PI * (double(2 * i < n ? i : i - n) / double(n)); };
    std::vector<double> out(cells.size() * 6);
    int c = 0;
    for (int a = 0; a < 3; a++)
        for (int b = a; b < 3; b++, c++) {
            const std::vector<double> v = at_cells(
                [&](int64_t i, int64_t j, int64_t l, int64_t count, double* f) {
                    double k[3] = {number(i, n0_), number(j, n1_), 0.0};
                    for (int64_t q = 0; q < count; q++) {
                        k[2] = 2.0 * M_PI * (double(l + q) / double(n2_));
                        f[q] = -(k[a] * k[b]);
                    }
                },
                cells);
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < int64_t(cells.size()); i++) out[size_t(i * 6 + c)] = v[size_t(i)];
        }
    return out;
}

void Fourier3D::slope(int axis, float* out) {
    auto number = [](int64_t i, int64_t n) { return 2.0 * M_PI * (double(2 * i < n ? i : i - n) / double(n)); };
    inverse(
        [&](int64_t i, int64_t j, int64_t l, int64_t count, double* f) {
            const double k = axis == 0 ? number(i, n0_) : number(j, n1_);
            for (int64_t q = 0; q < count; q++) f[q] = axis == 2 ? 2.0 * M_PI * (double(l + q) / double(n2_)) : k;
        },
        out, true);
}

double potential_of_smoothed(const Grid<float>& delta, double sigma, double cell_mpc, double rho_bar, float* out) {
    // Beyond k = 20 / sigma the smoothing leaves only the ripple of the kernel's cut at 4 sigma, about 1e-4 / (k sigma) of
    // a mode, which the potential takes 1 / k^2 of
    Fourier3D spec(delta, sigma > 0 ? std::min(1.0, 20.0 / (sigma * M_PI)) : 1.0);
    return potential_of(spec, delta.n0, delta.n1, delta.n2, cell_mpc, rho_bar, out, true);
}

double potential_of(Fourier3D& spec, int64_t n0, int64_t n1, int64_t n2, double cell_mpc, double rho_bar, float* out, bool last) {
    auto numbers = [&](int64_t n) {                       // numpy's 2 pi fftfreq(n, d)
        std::vector<double> k(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; i++) k[size_t(i)] = 2.0 * M_PI * (double(i < (n - 1) / 2 + 1 ? i : i - n) * (1.0 / (double(n) * cell_mpc)));
        return k;
    };
    const std::vector<double> k0 = numbers(n0), k1 = numbers(n1), k2 = numbers(n2);
    const double c = -4.0 * M_PI * 1.0 * rho_bar;
    spec.inverse(
        [&](int64_t i, int64_t j, int64_t l, int64_t count, double* f) {
            const double a = k0[size_t(i)] * k0[size_t(i)] + k1[size_t(j)] * k1[size_t(j)];
            for (int64_t q = 0; q < count; q++) {
                const double s = a + k2[size_t(l + q)] * k2[size_t(l + q)];
                f[q] = s == 0.0 ? 0.0 : c / s;
            }
        },
        out, false, last);
    const double k = spec.first_left_out() / cell_mpc;
    return k > 0 ? std::fabs(c) / (k * k) * spec.left_out() : 0.0;
}

// ------------------------------------------------------------------------------------------------ the Hessian at cells
namespace {

// The weights that give an axis's spectral derivatives as sums over its cells: value at x = sum_y f(y) w[x - y]. SpectrumD
// takes the wave numbers K = 2 pi k / n for k = -n/2 .. n/2 - 1 on the first two axes and the half spectrum k = 0 .. n/2 on
// the last, the mode n/2 of an even axis (its sign is open) as -pi there and +pi here; the parts it adds to the mixed
// derivatives are kept, so the sums give SpectrumD's own numbers.
struct Kernels {
    int64_t n;
    bool even;
    // each twice over and turned round: sum over y of f[y] at(w, x)[y]
    std::vector<double> second;     // sum_k -K^2 e^{iKm} / n
    std::vector<double> slope;      // sum_{0 < k < n/2} 2 K sin(Km) / n    (of i K: -slope)
    std::vector<double> cosine;     // (sum_{0 < k < n/2} 2 K cos(Km) + pi (-1)^m) / n    (the last: n even)
    std::vector<double> sine;       // sum_{0 < k < n/2} 2 sin(Km) / n
    std::vector<double> sign;       // (-1)^m
    explicit Kernels(int64_t len) : n(len), even(len % 2 == 0) {
        std::vector<double> c(static_cast<size_t>(n)), s(static_cast<size_t>(n));
        for (int64_t q = 0; q < n; q++) {
            const double a = 2.0 * M_PI * double(q) / double(n);
            c[size_t(q)] = std::cos(a), s[size_t(q)] = std::sin(a);
        }
        for (auto* v : {&second, &slope, &cosine, &sine, &sign}) v->resize(size_t(2 * n));
#pragma omp parallel for schedule(static)
        for (int64_t m = 0; m < n; m++) {
            double w[5] = {};
            for (int64_t k = 1; 2 * k < n; k++) {
                const double K = 2.0 * M_PI * double(k) / double(n);
                const size_t q = size_t((k * m) % n);
                w[0] -= 2.0 * (K * K) * c[q];
                w[1] += 2.0 * K * s[q];
                w[2] += 2.0 * K * c[q];
                w[3] += 2.0 * s[q];
            }
            w[4] = m % 2 ? -1.0 : 1.0;
            if (even) w[0] -= M_PI * M_PI * w[4], w[2] += M_PI * w[4];
            for (int t = 0; t < 4; t++) w[t] /= double(n);
            // place y - x + n of the turned table: m = x - y, and y - x + 2 n where that is still inside
            std::vector<double>* const to[5] = {&second, &slope, &cosine, &sine, &sign};
            for (int t = 0; t < 5; t++) {
                (*to[t])[size_t(n - m)] = w[t];
                if (m > 0) (*to[t])[size_t(2 * n - m)] = w[t];
                else (*to[t])[0] = w[t];
            }
        }
    }
    const double* at(const std::vector<double>& w, int64_t x) const { return w.data() + n - x; }
};

constexpr int kSums = 16;
double total(const double* s) {
    double t = 0;
    for (int j = 0; j < kSums; j++) t += s[j];
    return t;
}
template <class T>
double dot(const T* x, const double* w, int64_t n) {
    double s[kSums] = {};
    int64_t i = 0;
    for (; i + kSums <= n; i += kSums)
        for (int j = 0; j < kSums; j++) s[j] += double(x[i + j]) * w[i + j];
    for (; i < n; i++) s[i % kSums] += double(x[i]) * w[i];
    return total(s);
}
// two at once
void dots(const float* x, const double* w, const double* v, int64_t n, double* out) {
    double s[kSums] = {}, t[kSums] = {};
    int64_t i = 0;
    for (; i + kSums <= n; i += kSums)
        for (int j = 0; j < kSums; j++) {
            const double a = double(x[i + j]);
            s[j] += a * w[i + j];
            t[j] += a * v[i + j];
        }
    for (; i < n; i++) s[i % kSums] += double(x[i]) * w[i], t[i % kSums] += double(x[i]) * v[i];
    out[0] = total(s), out[1] = total(t);
}

}  // namespace

std::vector<double> hessian_at_cells(const Grid<float>& f, const std::vector<Cell>& cells, std::unique_ptr<Fourier3D>* spec) {
    if (int64_t(cells.size()) <= 40 * std::max({f.n0, f.n1, f.n2})) return hessian_at_points(f, cells);
    auto own = std::make_unique<Fourier3D>(f);
    std::vector<double> out = own->hessian_at(cells);
    if (spec) *spec = std::move(own);
    return out;
}

std::vector<double> hessian_at_points(const Grid<float>& f, const std::vector<Cell>& cells) {
    if (f.dim != 3) throw std::invalid_argument("hessian_at_points takes a 3D grid");
    const int64_t n0 = f.n0, n1 = f.n1, n2 = f.n2, total_cells = int64_t(cells.size());
    std::vector<double> out(cells.size() * 6, 0.0);
    if (cells.empty()) return out;
    const Kernels K0(n0), K1(n1), K2(n2);
    // an even first (middle) axis: the grid summed along it with alternating signs, the mode n/2 (-pi) there
    std::vector<double> alt0, alt1;
    if (K0.even) {
        alt0.assign(size_t(n1 * n2), 0.0);
#pragma omp parallel for schedule(static)
        for (int64_t j = 0; j < n1; j++)
            for (int64_t i = 0; i < n0; i++) {
                const float* const v = &f.v[size_t(f.idx(i, j, 0))];
                double* const a = &alt0[size_t(j * n2)];
                if (i % 2) for (int64_t k = 0; k < n2; k++) a[k] -= double(v[k]);
                else for (int64_t k = 0; k < n2; k++) a[k] += double(v[k]);
            }
    }
    if (K1.even) alt1.assign(size_t(n0 * n2), 0.0);
    constexpr int64_t kCells = 4096;                       // cells a pass over the grid takes (4 n0 sums each)
    for (int64_t c0 = 0; c0 < total_cells; c0 += kCells) {
        const int64_t nc = std::min(kCells, total_cells - c0);
        const Cell* const cell = &cells[size_t(c0)];
        // the columns the cells lie on
        std::vector<int64_t> column(static_cast<size_t>(nc)), place;
        for (int64_t c = 0; c < nc; c++) place.push_back(cell[c][2]);
        std::sort(place.begin(), place.end());
        place.erase(std::unique(place.begin(), place.end()), place.end());
        const int64_t np = int64_t(place.size());
        for (int64_t c = 0; c < nc; c++)
            column[size_t(c)] = std::lower_bound(place.begin(), place.end(), cell[c][2]) - place.begin();
        // of each layer i and cell: the layer's sums that axis 0's weights then take
        std::vector<double> value(size_t(nc * n0)), along1(size_t(nc * n0)), along2(size_t(nc * n0)), even2(size_t(nc * n0));
#pragma omp parallel
        {
            std::vector<double> col(size_t(np * n1)), a(static_cast<size_t>(n1)), b(static_cast<size_t>(n1));
#pragma omp for schedule(dynamic, 1)
            for (int64_t i = 0; i < n0; i++) {
                const float* const layer = &f.v[size_t(f.idx(i, 0, 0))];
                for (int64_t j0 = 0; j0 < n1; j0 += 16)
                    for (int64_t p = 0; p < np; p++)
                        for (int64_t j = j0; j < std::min(n1, j0 + 16); j++) col[size_t(p * n1 + j)] = double(layer[j * n2 + place[size_t(p)]]);
                if (K1.even && c0 == 0) {
                    double* const s = &alt1[size_t(i * n2)];
                    for (int64_t j = 0; j < n1; j++) {
                        const float* const v = layer + j * n2;
                        if (j % 2) for (int64_t k = 0; k < n2; k++) s[k] -= double(v[k]);
                        else for (int64_t k = 0; k < n2; k++) s[k] += double(v[k]);
                    }
                }
                for (int64_t c = 0; c < nc; c++) {
                    const int64_t x0 = cell[c][0], x1 = cell[c][1], x2 = cell[c][2];
                    const double* const line = &col[size_t(column[size_t(c)] * n1)];
                    const double* const w2 = K2.at(K2.slope, x2);
                    const double* const e2 = K2.at(K2.cosine, x2);
                    const size_t at = size_t(c * n0 + i);
                    value[at] = line[x1];
                    along1[at] = dot(line, K1.at(K1.slope, x1), n1);
                    double t[2];
                    dots(layer + x1 * n2, w2, e2, n2, t);
                    along2[at] = t[0], even2[at] = t[1];
                    if (i != x0) continue;
                    // the derivatives within the cell's own layer
                    double* const h = &out[size_t((c0 + c) * 6)];
                    h[3] = dot(line, K1.at(K1.second, x1), n1);
                    h[5] = dot(layer + x1 * n2, K2.at(K2.second, x2), n2);
                    for (int64_t j = 0; j < n1; j++) {
                        dots(layer + j * n2, w2, e2, n2, t);
                        a[size_t(j)] = t[0], b[size_t(j)] = t[1];
                    }
                    h[4] = dot(a.data(), K1.at(K1.slope, x1), n1);
                    if (K1.even) h[4] += M_PI / double(n1) * dot(b.data(), K1.at(K1.sign, x1), n1);
                }
            }
            // the first axis's sums
#pragma omp for schedule(dynamic, 16)
            for (int64_t c = 0; c < nc; c++) {
                const int64_t x0 = cell[c][0], x1 = cell[c][1], x2 = cell[c][2];
                double* const h = &out[size_t((c0 + c) * 6)];
                const double* const w0 = K0.at(K0.slope, x0);
                h[0] = dot(&value[size_t(c * n0)], K0.at(K0.second, x0), n0);
                h[1] = dot(&along1[size_t(c * n0)], w0, n0);
                h[2] = dot(&along2[size_t(c * n0)], w0, n0);
                const double s0 = x0 % 2 ? -1.0 : 1.0, s1 = x1 % 2 ? -1.0 : 1.0;
                const double* const h2 = K2.at(K2.sine, x2);
                if (K0.even) {
                    h[2] += M_PI / double(n0) * dot(&even2[size_t(c * n0)], K0.at(K0.sign, x0), n0);
                    a.assign(size_t(n1), 0.0);
                    double own = 0;
                    for (int64_t j = 0; j < n1; j++) {
                        const double* const v = &alt0[size_t(j * n2)];
                        a[size_t(j)] = dot(v, h2, n2);
                        own += j % 2 ? -v[x2] : v[x2];
                    }
                    const double part = -dot(a.data(), K1.at(K1.slope, x1), n1) - (K1.even ? M_PI / double(n1) * s1 * own : 0.0);
                    h[1] += M_PI * s0 / double(n0) * part;
                }
                if (K1.even) {
                    a.assign(size_t(std::max(n0, n1)), 0.0);
                    for (int64_t i = 0; i < n0; i++) a[size_t(i)] = dot(&alt1[size_t(i * n2)], h2, n2);
                    h[1] -= M_PI * s1 / double(n1) * dot(a.data(), w0, n0);
                }
            }
        }
    }
    return out;
}

// ------------------------------------------------------------------------------------- derivatives by lines and planes
namespace {

using Lines = LineFilter<double>;

// The spectra, for LineFilter, of an axis's derivatives per cell
enum class Wave { slope, second, turned, size };
Lines line_filter(int64_t n, Wave what) {
    std::vector<double> m(size_t(n / 2 + 1));
    for (int64_t k = 0; k <= n / 2; k++) {
        const double K = 2.0 * M_PI * double(k) / double(n);
        m[size_t(k)] = what == Wave::slope ? K : what == Wave::second ? -(K * K) : what == Wave::turned ? -1.0 : K;
    }
    m[0] = 0.0;
    // (slope: i K. turned: -i, twice the imaginary part of the positive half's sum; size: |K|. An even axis's mode n/2
    // is out of the odd ones)
    return Lines(n, m, what == Wave::slope || what == Wave::turned);
}

// rows x cols values
struct Sheet {
    int64_t rows, cols;
    std::vector<double> v;
    Sheet(int64_t r, int64_t c) : rows(r), cols(c), v(size_t(r * c), 0.0) {}
    double* row(int64_t r) { return v.data() + r * cols; }
    const double* row(int64_t r) const { return v.data() + r * cols; }
    double operator()(int64_t r, int64_t c) const { return v[size_t(r * cols + c)]; }
};

// The sheet with its rows (axis 1) or its columns (axis 0) filtered
Sheet filtered(const Lines& d, const Sheet& s, int axis) {
    Sheet out(s.rows, s.cols);
    const int64_t lines = axis == 1 ? s.rows : s.cols;
#pragma omp parallel
    {
        AlignedArray<double> x(d.buffer()), work(d.buffer());
#pragma omp for schedule(static)
        for (int64_t l0 = 0; l0 < lines; l0 += P) {
            const int64_t have = std::min(P, lines - l0);
            if (axis == 1) {
                lines_in<P>(s.row(l0), s.cols, s.cols, have, x.data());
                lines_out<P>(d.apply(x.data(), work.data()), s.cols, have, out.row(l0), s.cols);
                continue;
            }
            for (int64_t i = 0; i < s.rows; i++)
                for (int64_t l = 0; l < P; l++) x.data()[P * i + l] = l < have ? s(i, l0 + l) : 0.0;
            const double* const r = d.apply(x.data(), work.data());
            for (int64_t i = 0; i < s.rows; i++) std::copy_n(r + P * i, have, out.row(i) + l0);
        }
    }
    return out;
}

inline double sign_of(int64_t i) { return i % 2 ? -1.0 : 1.0; }

// The grid summed along axis 0 with alternating signs, (n1, n2): its mode n0 / 2 there (n0 even)
Sheet alternating0(const Grid<float>& f) {
    Sheet s(f.n1, f.n2);
#pragma omp parallel for schedule(static)
    for (int64_t j = 0; j < f.n1; j++)
        for (int64_t i = 0; i < f.n0; i++) {
            const float* const v = &f.v[size_t(f.idx(i, j, 0))];
            double* const a = s.row(j);
            const double w = sign_of(i);
            for (int64_t k = 0; k < f.n2; k++) a[k] += w * double(v[k]);
        }
    return s;
}
// ... along axis 1, (n0, n2)
Sheet alternating1(const Grid<float>& f) {
    Sheet s(f.n0, f.n2);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < f.n0; i++)
        for (int64_t j = 0; j < f.n1; j++) {
            const float* const v = &f.v[size_t(f.idx(i, j, 0))];
            double* const a = s.row(i);
            const double w = sign_of(j);
            for (int64_t k = 0; k < f.n2; k++) a[k] += w * double(v[k]);
        }
    return s;
}

}  // namespace

void slope_of(const Grid<float>& f, int axis, float* out) {
    if (f.dim != 3) throw std::invalid_argument("slope_of takes a 3D grid");
    const int64_t n0 = f.n0, n1 = f.n1, n2 = f.n2;
    const int64_t n = axis == 0 ? n0 : axis == 1 ? n1 : n2;
    const Lines d = line_filter(n, Wave::slope);
    const float* const v = f.v.data();
    // SpectrumD's mode n/2 (-pi) of the first two axes, which its half spectrum leaves a real part of: the last axis's
    // imaginary part of the alternating sum
    Sheet half(0, 0);
    if (axis < 2 && n % 2 == 0) {
        half = filtered(line_filter(n2, Wave::turned), axis == 0 ? alternating0(f) : alternating1(f), 1);
        for (double& x : half.v) x *= M_PI / double(n);
    }
    constexpr int64_t kBlock = 256;                      // columns copied together
    static_assert(kBlock % P == 0);
    const int64_t blocks = (n2 + kBlock - 1) / kBlock;
#pragma omp parallel
    {
        AlignedArray<double> x(d.buffer()), work(d.buffer());
        std::vector<float> part(axis == 2 ? 0 : size_t(n * kBlock));
        // the lines of a block of columns, 'step' values from one of a line to its next
        auto block = [&](const float* from, float* to, int64_t step, int64_t cols, const double* add) {
            for (int64_t i = 0; i < n; i++) std::copy_n(from + i * step, cols, part.data() + i * kBlock);
            for (int64_t l0 = 0; l0 < cols; l0 += P) {
                const int64_t have = std::min(P, cols - l0);
                for (int64_t i = 0; i < n; i++)
                    for (int64_t l = 0; l < P; l++) x.data()[P * i + l] = l < have ? double(part[size_t(i * kBlock + l0 + l)]) : 0.0;
                const double* const r = d.apply(x.data(), work.data());
                for (int64_t i = 0; i < n; i++)
                    for (int64_t l = 0; l < have; l++)
                        part[size_t(i * kBlock + l0 + l)] = float(add ? r[P * i + l] + sign_of(i) * add[l0 + l] : r[P * i + l]);
            }
            for (int64_t i = 0; i < n; i++) std::copy_n(part.data() + i * kBlock, cols, to + i * step);
        };
        if (axis == 0) {
#pragma omp for collapse(2) schedule(static)
            for (int64_t j = 0; j < n1; j++)
                for (int64_t b = 0; b < blocks; b++) {
                    const int64_t at = j * n2 + b * kBlock;
                    block(v + at, out + at, n1 * n2, std::min(kBlock, n2 - b * kBlock), half.rows ? half.row(j) + b * kBlock : nullptr);
                }
        } else if (axis == 1) {
#pragma omp for collapse(2) schedule(static)
            for (int64_t i = 0; i < n0; i++)
                for (int64_t b = 0; b < blocks; b++) {
                    const int64_t at = i * n1 * n2 + b * kBlock;
                    block(v + at, out + at, n2, std::min(kBlock, n2 - b * kBlock), half.rows ? half.row(i) + b * kBlock : nullptr);
                }
        } else {
#pragma omp for collapse(2) schedule(static)
            for (int64_t i = 0; i < n0; i++)
                for (int64_t j0 = 0; j0 < n1; j0 += P) {
                    const int64_t have = std::min(P, n1 - j0), at = (i * n1 + j0) * n2;
                    lines_in<P>(v + at, n2, n2, have, x.data());
                    lines_out<P>(d.apply(x.data(), work.data()), n2, have, out + at, n2);
                }
        }
    }
}

std::vector<double> hessian_on_middle_layers(const Grid<float>& f) {
    if (f.dim != 3) throw std::invalid_argument("hessian_on_middle_layers takes a 3D grid");
    const int64_t n0 = f.n0, n1 = f.n1, n2 = f.n2, m0 = n0 / 2, m1 = n1 / 2, m2 = n2 / 2;
    // the layers, and along the axis they cut the grid's first (without the mode n/2) and second derivative there
    Sheet s0(n1, n2), a0(n1, n2), b0(n1, n2), s1(n0, n2), a1(n0, n2), b1(n0, n2), s2(n0, n1), a2(n0, n1), b2(n0, n1);
    // on the last axis also the sum with |K|: what the mode n/2 (-pi) of another axis leaves of the mixed derivatives
    {
        const Kernels K0(n0), K1(n1), K2(n2);
        const double *const p0 = K0.at(K0.slope, m0), *const q0 = K0.at(K0.second, m0), *const p1 = K1.at(K1.slope, m1),
                     *const q1 = K1.at(K1.second, m1), *const p2 = K2.at(K2.slope, m2), *const q2 = K2.at(K2.second, m2);
#pragma omp parallel
        {
#pragma omp for schedule(static)
            for (int64_t j = 0; j < n1; j++)
                for (int64_t i = 0; i < n0; i++) {
                    const float* const v = &f.v[size_t(f.idx(i, j, 0))];
                    double *const s = s0.row(j), *const a = a0.row(j), *const b = b0.row(j);
                    for (int64_t k = 0; k < n2; k++) a[k] -= p0[i] * double(v[k]), b[k] += q0[i] * double(v[k]);
                    if (i == m0) for (int64_t k = 0; k < n2; k++) s[k] = double(v[k]);
                }
#pragma omp for schedule(static)
            for (int64_t i = 0; i < n0; i++) {
                double *const s = s1.row(i), *const a = a1.row(i), *const b = b1.row(i);
                for (int64_t j = 0; j < n1; j++) {
                    const float* const v = &f.v[size_t(f.idx(i, j, 0))];
                    for (int64_t k = 0; k < n2; k++) a[k] -= p1[j] * double(v[k]), b[k] += q1[j] * double(v[k]);
                    if (j == m1) for (int64_t k = 0; k < n2; k++) s[k] = double(v[k]);
                    double t[2];
                    dots(v, p2, q2, n2, t);
                    s2.row(i)[j] = double(v[m2]), a2.row(i)[j] = -t[0], b2.row(i)[j] = t[1];
                }
            }
        }
    }
    const Lines d0 = line_filter(n0, Wave::slope), d1 = line_filter(n1, Wave::slope), d2 = line_filter(n2, Wave::slope);
    const Lines e0 = line_filter(n0, Wave::second), e1 = line_filter(n1, Wave::second), e2 = line_filter(n2, Wave::second);
    // the parts of the modes n/2 of the first two axes in the mixed derivatives (hessian_at's conventions): of 01 and
    // 02 with axis 0's, over (x1, x2); of 01 and 12 with axis 1's, over (x0, x2); of 01 with both, over x2
    Sheet z01(n1, n2), z02(n1, n2), y01(n0, n2), y12(n0, n2);
    std::vector<double> both(static_cast<size_t>(n2), 0.0);
    {
        const Lines turned = line_filter(n2, Wave::turned), size = line_filter(n2, Wave::size);
        if (n0 % 2 == 0) {
            const Sheet a = alternating0(f);
            z01 = filtered(turned, filtered(d1, a, 0), 1);
            z02 = filtered(size, a, 1);
            for (double& x : z01.v) x *= M_PI / double(n0);
            for (double& x : z02.v) x *= M_PI / double(n0);
        }
        if (n1 % 2 == 0) {
            const Sheet a = alternating1(f);
            y01 = filtered(turned, filtered(d0, a, 0), 1);
            y12 = filtered(size, a, 1);
            for (double& x : y01.v) x *= M_PI / double(n1);
            for (double& x : y12.v) x *= M_PI / double(n1);
            if (n0 % 2 == 0)
                for (int64_t i = 0; i < n0; i++)
                    for (int64_t k = 0; k < n2; k++) both[size_t(k)] -= M_PI * M_PI / (double(n0) * double(n1)) * sign_of(i) * a(i, k);
        }
    }
    // sum of a component's parts from the modes n/2, at (x0, x1, x2)
    auto rest01 = [&](int64_t i, int64_t j, int64_t k) {
        return sign_of(i) * z01(j, k) + sign_of(j) * y01(i, k) + sign_of(i + j) * both[size_t(k)];
    };
    auto rest02 = [&](int64_t i, int64_t j, int64_t k) { return sign_of(i) * z02(j, k); };
    auto rest12 = [&](int64_t i, int64_t j, int64_t k) { return sign_of(j) * y12(i, k); };
    std::vector<double> out(size_t((n1 * n2 + n0 * n2 + n0 * n1) * 6));
    // layer 0: (x1, x2)
    {
        const Sheet h01 = filtered(d1, a0, 0), h02 = filtered(d2, a0, 1), h11 = filtered(e1, s0, 0),
                    h12 = filtered(d2, filtered(d1, s0, 0), 1), h22 = filtered(e2, s0, 1);
        double* const to = out.data();
#pragma omp parallel for schedule(static)
        for (int64_t j = 0; j < n1; j++)
            for (int64_t k = 0; k < n2; k++) {
                double* const h = to + (j * n2 + k) * 6;
                h[0] = b0(j, k), h[1] = h01(j, k) + rest01(m0, j, k), h[2] = h02(j, k) + rest02(m0, j, k);
                h[3] = h11(j, k), h[4] = h12(j, k) + rest12(m0, j, k), h[5] = h22(j, k);
            }
    }
    // layer 1: (x0, x2)
    {
        const Sheet h00 = filtered(e0, s1, 0), h01 = filtered(d0, a1, 0), h02 = filtered(d2, filtered(d0, s1, 0), 1),
                    h12 = filtered(d2, a1, 1), h22 = filtered(e2, s1, 1);
        double* const to = out.data() + n1 * n2 * 6;
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n0; i++)
            for (int64_t k = 0; k < n2; k++) {
                double* const h = to + (i * n2 + k) * 6;
                h[0] = h00(i, k), h[1] = h01(i, k) + rest01(i, m1, k), h[2] = h02(i, k) + rest02(i, m1, k);
                h[3] = b1(i, k), h[4] = h12(i, k) + rest12(i, m1, k), h[5] = h22(i, k);
            }
    }
    // layer 2: (x0, x1)
    {
        const Sheet h00 = filtered(e0, s2, 0), h01 = filtered(d1, filtered(d0, s2, 0), 1), h02 = filtered(d0, a2, 0),
                    h11 = filtered(e1, s2, 1), h12 = filtered(d1, a2, 1);
        double* const to = out.data() + (n1 * n2 + n0 * n2) * 6;
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n0; i++)
            for (int64_t j = 0; j < n1; j++) {
                double* const h = to + (i * n1 + j) * 6;
                h[0] = h00(i, j), h[1] = h01(i, j) + rest01(i, j, m2), h[2] = h02(i, j) + rest02(i, j, m2);
                h[3] = h11(i, j), h[4] = h12(i, j) + rest12(i, j, m2), h[5] = b2(i, j);
            }
    }
    return out;
}

}  // namespace lamina
