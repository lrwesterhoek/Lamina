// The environment at points in one pass over a grid (point_env.h). Compiled with fused multiply-adds (-ffp-contract=fast,
// Makefile).
#include "point_env.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include <omp.h>

#include "../base/ndfilter.h"

namespace lamina {

namespace {

constexpr int64_t kTile = 64;            // columns worked side by side
constexpr double kCut = 9.1;             // k sigma where the tidal filter ends: exp(-kCut^2 / 2) = 1e-18
constexpr double kMaxModeBytes = 2e9;

// t_q[k] += sum_j c[q][j] x_j[k] for four rows of four, 'cols' columns
inline void add4x4(double* __restrict t0, double* __restrict t1, double* __restrict t2, double* __restrict t3,
                   const double* __restrict x0, const double* __restrict x1, const double* __restrict x2,
                   const double* __restrict x3, const double* __restrict c, int64_t cols) {
    const double c00 = c[0], c01 = c[1], c02 = c[2], c03 = c[3], c10 = c[4], c11 = c[5], c12 = c[6], c13 = c[7],
                 c20 = c[8], c21 = c[9], c22 = c[10], c23 = c[11], c30 = c[12], c31 = c[13], c32 = c[14], c33 = c[15];
#pragma omp simd
    for (int64_t k = 0; k < cols; k++) {
        const double a = x0[k], b = x1[k], d = x2[k], e = x3[k];
        double s0 = t0[k], s1 = t1[k], s2 = t2[k], s3 = t3[k];
        s0 += c00 * a, s1 += c10 * a, s2 += c20 * a, s3 += c30 * a;
        s0 += c01 * b, s1 += c11 * b, s2 += c21 * b, s3 += c31 * b;
        s0 += c02 * d, s1 += c12 * d, s2 += c22 * d, s3 += c32 * d;
        s0 += c03 * e, s1 += c13 * e, s2 += c23 * e, s3 += c33 * e;
        t0[k] = s0, t1[k] = s1, t2[k] = s2, t3[k] = s3;
    }
}

// Up to four output rows from the rows [4 b, 4 b + 4) of x (row stride kTile) for the blocks b listed: out[q] += sum_j
// coef[q][j] x[j]. Rows past 'rows' are padding the caller keeps zero.
void add_rows(double* const out[4], const double* const coef[4], const double* x, const int32_t* blocks, size_t nb, int64_t cols) {
    double c[16];
    for (size_t t = 0; t < nb; t++) {
        const int64_t j = 4 * int64_t(blocks[t]);
        for (int q = 0; q < 4; q++)
            for (int p = 0; p < 4; p++) c[4 * q + p] = coef[q][j + p];
        const double* r = x + j * kTile;
        add4x4(out[0], out[1], out[2], out[3], r, r + kTile, r + 2 * kTile, r + 3 * kTile, c, cols);
    }
}

int64_t pad4(int64_t n) { return (n + 3) / 4 * 4; }

// ------------------------------------------------------------------ the smoothed density
// One Gaussian: its weights by grid row for every centre a point needs, and the smoothed values wanted (the corners of
// the points' cells).
struct Smoother {
    int64_t n = 0, rows = 0;                          // rows: n padded to a multiple of 4
    std::vector<double> kernel;                       // by offset modulo n
    std::vector<int32_t> at;                          // centre -> its row in 'coef' (-1: not needed)
    std::vector<double> coef;                         // (centres, rows)
    std::vector<std::vector<int32_t>> blocks;         // per centre: the blocks of 4 rows with a weight
    std::vector<uint8_t> hit;                         // (centres, n): the weight is within the kernel

    struct Pair {                                     // cells with one (x1, x2): the values summed over the plane
        int32_t x1, x2;
    };
    std::vector<Pair> pairs;                          // by x1, then x2
    struct Want {
        int32_t x0, pair;
    };
    std::vector<Want> cells;                          // the smoothed values wanted
    std::vector<double> sum;                          // per cell
    std::vector<double> part;                         // (planes of a batch, pairs)
    std::vector<uint8_t> active;                      // as part: the pair is within a cell's reach there

    Smoother(int64_t n_, double sigma_cells, const std::vector<Cell>& corners) : n(n_), rows(pad4(n_)) {
        std::vector<double> w{1.0};                   // (no smoothing: the value itself)
        if (sigma_cells > 1e-15) w = gaussian_weights(sigma_cells);
        const int64_t r = int64_t(w.size()) / 2;
        kernel.assign(size_t(n), 0.0);
        std::vector<uint8_t> in(size_t(n), 0);
        for (int64_t t = -r; t <= r; t++) {
            kernel[size_t(py_mod(t, n))] += w[size_t(t + r)];
            in[size_t(py_mod(t, n))] = 1;
        }
        std::vector<uint8_t> need(size_t(n), 0);
        std::map<std::pair<int32_t, int32_t>, int32_t> ids;
        for (const Cell& c : corners) {
            for (int a = 0; a < 3; a++) need[size_t(c[size_t(a)])] = 1;
            ids.emplace(std::pair<int32_t, int32_t>(int32_t(c[1]), int32_t(c[2])), 0);
        }
        for (auto& [p, id] : ids) {
            id = int32_t(pairs.size());
            pairs.push_back({p.first, p.second});
        }
        for (const Cell& c : corners) cells.push_back({int32_t(c[0]), ids.at({int32_t(c[1]), int32_t(c[2])})});
        sum.assign(cells.size(), 0.0);
        at.assign(size_t(n), -1);
        int32_t nc = 0;
        for (int64_t x = 0; x < n; x++)
            if (need[size_t(x)]) at[size_t(x)] = nc++;
        coef.assign(size_t(nc) * size_t(rows), 0.0);
        hit.assign(size_t(nc) * size_t(n), 0);
        blocks.resize(size_t(nc));
        for (int64_t x = 0; x < n; x++) {
            const int64_t q = at[size_t(x)];
            if (q < 0) continue;
            for (int64_t i = 0; i < n; i++) {
                const size_t d = size_t(i >= x ? i - x : i - x + n);
                coef[size_t(q * rows + i)] = kernel[d];
                hit[size_t(q * n + i)] = in[d];
                if (in[d] && (blocks[size_t(q)].empty() || blocks[size_t(q)].back() != int32_t(i / 4)))
                    blocks[size_t(q)].push_back(int32_t(i / 4));
            }
        }
    }
    void begin_batch(int64_t planes) {
        part.assign(size_t(planes) * pairs.size(), 0.0);
        active.assign(size_t(planes) * pairs.size(), 0);
    }
    // the cells' sums over the batch's planes i0 .. i0 + planes - 1, each cell's in the order of the planes
    void end_batch(int64_t i0, int64_t planes) {
#pragma omp parallel for schedule(static)
        for (size_t c = 0; c < cells.size(); c++) {
            const double* w = &coef[size_t(at[size_t(cells[c].x0)]) * size_t(rows)];
            const uint8_t* h = &hit[size_t(at[size_t(cells[c].x0)]) * size_t(n)];
            double s = sum[c];
            for (int64_t p = 0; p < planes; p++)
                if (h[i0 + p]) s += w[i0 + p] * part[size_t(p) * pairs.size() + size_t(cells[c].pair)];
            sum[c] = s;
        }
    }
};

// What a thread needs to smooth one plane at a time.
struct SmoothWork {
    std::vector<int32_t> rows;                        // the x1 with an active pair
    std::vector<size_t> first;                        // their first pair (pairs are by x1)
    std::vector<uint8_t> tiles;                       // (rows, tiles): the columns needed
    std::vector<double> out;                          // (rows, n padded to tiles)
    size_t of[4] = {}, n_of = 0;                      // the rows 'blocks' was made for
    std::vector<int32_t> blocks, two;                 // the union of their blocks
    double trash[4 * kTile];

    // the rows and columns of plane i (the p-th of its batch) this kernel needs; false: none
    bool plan(Smoother& s, int64_t i, int64_t p, int64_t ntile) {
        uint8_t* act = s.active.data() + size_t(p) * s.pairs.size();
        bool any = false;
        for (const Smoother::Want& c : s.cells)
            if (s.hit[size_t(s.at[size_t(c.x0)]) * size_t(s.n) + size_t(i)]) act[size_t(c.pair)] = 1, any = true;
        rows.clear();
        first.clear();
        n_of = 0;
        if (!any) return false;
        for (size_t q = 0; q < s.pairs.size(); q++)
            if (act[q] && (rows.empty() || rows.back() != s.pairs[q].x1)) {
                rows.push_back(s.pairs[q].x1);
                first.push_back(q);
            }
        tiles.assign(rows.size() * size_t(ntile), 0);
        for (size_t r = 0; r < rows.size(); r++)
            for (size_t q = first[r]; q < s.pairs.size() && s.pairs[q].x1 == rows[r]; q++) {
                if (!act[q]) continue;
                for (int32_t b : s.blocks[size_t(s.at[size_t(s.pairs[q].x2)])])
                    tiles[r * size_t(ntile) + size_t(int64_t(b) * 4 / kTile)] = 1;
            }
        out.assign(rows.size() * size_t(ntile * kTile), 0.0);
        return true;
    }
    // the sums along the middle axis in tile t, whose columns 'x' holds (row stride kTile)
    void tile(const Smoother& s, const double* x, int64_t t, int64_t ntile, int64_t cols) {
        for (size_t k = 0; k < rows.size();) {
            size_t pick[4], m = 0;
            for (; k < rows.size() && m < 4; k++)
                if (tiles[k * size_t(ntile) + size_t(t)]) pick[m++] = k;
            if (!m) break;
            double* o[4];
            const double* c[4];
            for (size_t q = 0; q < 4; q++) {          // (fewer than four: the last one again, that sum thrown away)
                const size_t r = pick[std::min(q, m - 1)];
                o[q] = q < m ? &out[r * size_t(ntile * kTile) + size_t(t * kTile)] : trash + q * size_t(kTile);
                c[q] = &s.coef[size_t(s.at[size_t(rows[r])]) * size_t(s.rows)];
            }
            if (m < 4) std::fill(trash, trash + 4 * kTile, 0.0);
            if (m != n_of || !std::equal(pick, pick + m, of)) {
                n_of = m;
                std::copy(pick, pick + m, of);
                blocks.clear();
                for (size_t q = 0; q < m; q++) {
                    const auto& b = s.blocks[size_t(s.at[size_t(rows[pick[q]])])];
                    two.clear();
                    std::set_union(blocks.begin(), blocks.end(), b.begin(), b.end(), std::back_inserter(two));
                    blocks.swap(two);
                }
            }
            add_rows(o, c, x, blocks.data(), blocks.size(), cols);
        }
    }
    // the sums along the last axis at the pairs
    void finish(Smoother& s, int64_t p, int64_t ntile) {
        const uint8_t* act = s.active.data() + size_t(p) * s.pairs.size();
        double* dst = s.part.data() + size_t(p) * s.pairs.size();
        for (size_t r = 0; r < rows.size(); r++) {
            const double* y = &out[r * size_t(ntile * kTile)];
            for (size_t q = first[r]; q < s.pairs.size() && s.pairs[q].x1 == rows[r]; q++) {
                if (!act[q]) continue;
                const size_t a = size_t(s.at[size_t(s.pairs[q].x2)]);
                const double* w = &s.coef[a * size_t(s.rows)];
                double acc[4] = {};
                for (int32_t b : s.blocks[a])
                    for (int l = 0; l < 4; l++) acc[l] += w[4 * b + l] * y[4 * b + l];
                dst[q] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
            }
        }
    }
};

// ------------------------------------------------------------------ the low modes
// sum_j x_j cos(2 pi m j / n) and sum_j x_j sin(2 pi m j / n) for m = 0 .. M of many columns at once: the rows folded about
// 0 (cosines even, sines odd) and, for an even n, about n / 4 (by the parity of m), so n (M + 1) / 2 products a column.
class LowModes {
public:
    LowModes(int64_t n, int64_t M) : n_(n) {
        const bool even = n % 2 == 0;
        const int64_t half = n / 2;
        const int64_t top = even ? half / 2 : half;           // the folded rows: 0 .. top
        rows_ = pad4(top + 1);
        for (int64_t b = 0; b < rows_ / 4; b++) blocks_.push_back(int32_t(b));
        const int np = even ? 4 : 2;
        parts_.resize(size_t(np));
        for (int p = 0; p < np; p++) {
            Part& t = parts_[size_t(p)];
            t.sine = p % 2 == 1;
            for (int64_t m = even ? p / 2 : 0; m <= M; m += even ? 2 : 1) t.modes.push_back(m);
            t.coef.assign(t.modes.size() * size_t(rows_), 0.0);
            for (size_t q = 0; q < t.modes.size(); q++)
                for (int64_t j = 0; j <= top; j++) {
                    const double a = 2.0 * M_PI * double((t.modes[q] * j) % n) / double(n);
                    t.coef[q * size_t(rows_) + size_t(j)] = t.sine ? std::sin(a) : std::cos(a);
                }
        }
    }
    size_t work_size() const { return parts_.size() * size_t(rows_ * kTile); }
    // x: n rows of stride kTile, 'cols' columns used; c, s: (M + 1) rows of stride 'stride'; work: work_size() values, 0
    // before the first call (the padding rows stay so)
    void run(const double* x, int64_t cols, double* c, double* s, int64_t stride, double* work) const {
        const bool even = n_ % 2 == 0;
        const int64_t half = n_ / 2, top = even ? half / 2 : half, block = rows_ * kTile;
        auto row = [&](int64_t j) { return x + (j % n_) * kTile; };
        for (int64_t j = 0; j <= top; j++) {
            double* e0 = work + j * kTile;                    // for the cosines and the sines (of the even m)
            double* o0 = e0 + block;
            const double* a = row(j);
            const double* b = row(n_ - j);
            const bool self = j == 0 || 2 * j == n_;          // a row that is its own mirror
            if (!even) {
#pragma omp simd
                for (int64_t k = 0; k < cols; k++) {
                    e0[k] = self ? a[k] : a[k] + b[k];
                    o0[k] = self ? 0.0 : a[k] - b[k];
                }
                continue;
            }
            double* e1 = o0 + block;                          // (of the odd m)
            double* o1 = e1 + block;
            const int64_t i = half - j;                       // the mirror about n / 4
            const double* f = row(i);
            const double* g = row(n_ - i);
            const bool mid = i == j, zero = j == 0;           // (row n / 4 once; row 0 with row n / 2, each its own mirror)
            if (zero) {
#pragma omp simd
                for (int64_t k = 0; k < cols; k++) {
                    e0[k] = mid ? a[k] : a[k] + f[k];
                    e1[k] = mid ? 0.0 : a[k] - f[k];
                    o0[k] = o1[k] = 0.0;
                }
            } else if (mid) {
#pragma omp simd
                for (int64_t k = 0; k < cols; k++) {
                    e0[k] = a[k] + b[k];                      // cos(m pi / 2) is 0 for the odd m, sin for the even
                    e1[k] = 0.0;
                    o0[k] = 0.0;
                    o1[k] = a[k] - b[k];
                }
            } else {
#pragma omp simd
                for (int64_t k = 0; k < cols; k++) {
                    const double ep = a[k] + b[k], eq = f[k] + g[k], op = a[k] - b[k], oq = f[k] - g[k];
                    e0[k] = ep + eq;
                    e1[k] = ep - eq;
                    o0[k] = op - oq;
                    o1[k] = op + oq;
                }
            }
        }
        for (size_t p = 0; p < parts_.size(); p++) {
            const Part& t = parts_[p];
            double* dst = t.sine ? s : c;
            for (size_t q = 0; q < t.modes.size(); q += 4) {
                double* o[4];
                const double* w[4];
                for (size_t u = 0; u < 4; u++) {
                    const size_t v = std::min(q + u, t.modes.size() - 1);
                    w[u] = &t.coef[v * size_t(rows_)];
                    o[u] = q + u < t.modes.size() ? dst + t.modes[v] * stride : nullptr;
                }
                double spare[4 * kTile];
                for (size_t u = 0; u < 4; u++) {
                    if (!o[u]) o[u] = spare + u * size_t(kTile);
                    std::memset(o[u], 0, size_t(cols) * sizeof(double));
                }
                add_rows(o, w, work + int64_t(p) * block, blocks_.data(), blocks_.size(), cols);
            }
        }
    }

private:
    struct Part {
        bool sine = false;
        std::vector<int64_t> modes;
        std::vector<double> coef;                             // (modes, rows)
    };
    int64_t n_, rows_ = 0;
    std::vector<Part> parts_;
    std::vector<int32_t> blocks_;
};

int64_t tidal_modes(double box, double smooth) { return int64_t(std::ceil(kCut * box / (2.0 * M_PI * smooth))); }

// The modes |m| <= M of the density's transform along every axis (k2 >= 0), plane by plane, then the tidal tensor there.
class TidalModes {
public:
    TidalModes(int64_t n, double box, double smooth)
        : n_(n), M_(tidal_modes(box, smooth)), box_(box), smooth_(smooth), low_(n, M_), cols_(2 * (2 * M_ + 1) * (M_ + 1)),
          a_(size_t(n * cols_)) {}
    struct Work {
        std::vector<double> c, s, t, u, v, w;
    };
    void begin_plane(Work& w, int64_t ntile) const {
        w.w.resize(low_.work_size());
        w.c.resize(size_t((M_ + 1) * ntile * kTile));
        w.s.resize(w.c.size());
    }
    // the middle axis, a tile of columns
    void tile(Work& w, const double* x, int64_t t, int64_t ntile, int64_t cols) const {
        low_.run(x, cols, &w.c[size_t(t * kTile)], &w.s[size_t(t * kTile)], ntile * kTile, w.w.data());
    }
    // the last axis of plane i
    void finish(Work& w, int64_t i, int64_t ntile) {
        const int64_t H = M_ + 1, nc = 2 * H;                 // columns: the cosine sums of k1 = 0 .. M, then the sines'
        const int64_t row = ntile * kTile;
        w.t.resize(size_t(n_ * kTile));
        w.u.resize(size_t(H * pad(nc)));
        w.v.resize(w.u.size());
        for (int64_t c0 = 0; c0 < nc; c0 += kTile) {
            const int64_t cols = std::min(kTile, nc - c0);
            for (int64_t q = 0; q < cols; q++) {
                const int64_t c = c0 + q;
                const double* src = c < H ? &w.c[size_t(c * row)] : &w.s[size_t((c - H) * row)];
                for (int64_t k = 0; k < n_; k++) w.t[size_t(k * kTile + q)] = src[k];
            }
            low_.run(w.t.data(), cols, &w.u[size_t(c0)], &w.v[size_t(c0)], pad(nc), w.w.data());
        }
        double* out = &a_[size_t(i * cols_)];
        for (int64_t k1 = 0; k1 <= M_; k1++)
            for (int64_t k2 = 0; k2 <= M_; k2++) {
                const double* uc = &w.u[size_t(k2 * pad(nc))];
                const double* us = &w.v[size_t(k2 * pad(nc))];
                const double rc = uc[k1], rs = us[k1], ic = -uc[H + k1], is = -us[H + k1];
                double* p = out + 2 * ((M_ + k1) * H + k2);
                double* m = out + 2 * ((M_ - k1) * H + k2);
                p[0] = rc + is, p[1] = ic - rs;
                if (k1) m[0] = rc - is, m[1] = -ic - rs;
            }
    }
    // the first axis, then d_a d_b phi = sum of k_a k_b / k^2 exp(-k^2 sigma^2 / 2) delta_k e^(i k x) at the cells
    std::vector<double> at(const std::vector<Cell>& cells) {
        const int64_t H = M_ + 1, K = 2 * M_ + 1;
        std::vector<double> f(size_t(K * cols_));             // [k0][k1][k2], re and im
#pragma omp parallel
        {
            std::vector<double> x(size_t(n_ * kTile)), c(size_t(H * kTile)), s(size_t(H * kTile)), w(low_.work_size());
#pragma omp for schedule(dynamic, 1)
            for (int64_t c0 = 0; c0 < cols_; c0 += kTile) {
                const int64_t cols = std::min(kTile, cols_ - c0);
                for (int64_t i = 0; i < n_; i++) std::memcpy(&x[size_t(i * kTile)], &a_[size_t(i * cols_ + c0)], size_t(cols) * sizeof(double));
                low_.run(x.data(), cols, c.data(), s.data(), kTile, w.data());
                for (int64_t k0 = 0; k0 <= M_; k0++)
                    for (int64_t q = 0; q < cols; q += 2) {
                        const double uc = c[size_t(k0 * kTile + q)], vc = c[size_t(k0 * kTile + q + 1)],
                                     us = s[size_t(k0 * kTile + q)], vs = s[size_t(k0 * kTile + q + 1)];
                        double* p = &f[size_t((M_ + k0) * cols_ + c0 + q)];
                        double* m = &f[size_t((M_ - k0) * cols_ + c0 + q)];
                        p[0] = uc + vs, p[1] = vc - us;
                        if (k0) m[0] = uc - vs, m[1] = vc + us;
                    }
            }
        }
        std::vector<double>().swap(a_);
        std::vector<double> kv(static_cast<size_t>(K));
        const double val = 1.0 / (double(n_) * (box_ / double(n_)));
        for (int64_t k = 0; k < K; k++) kv[size_t(k)] = 2.0 * M_PI * (double(k - M_) * val);
        const double ncells = double(n_) * double(n_) * double(n_), s2 = smooth_ * smooth_;
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < K; i++)
            for (int64_t j = 0; j < K; j++)
                for (int64_t l = 0; l < H; l++) {
                    const double k0 = kv[size_t(i)], k1 = kv[size_t(j)], k2 = kv[size_t(M_ + l)];
                    const double kk = k0 * k0 + k1 * k1 + k2 * k2;
                    // (the half spectrum: a mode with k2 > 0 stands for its conjugate too)
                    const double g = kk > 0 ? std::exp(-0.5 * kk * s2) / kk * (l ? 2.0 : 1.0) / ncells : 0.0;
                    double* p = &f[size_t(i * cols_ + 2 * (j * H + l))];
                    p[0] *= g, p[1] *= g;
                }
        // e^(2 pi i m x / n) for m = -M .. M
        auto phase = [&](int64_t m, int64_t x, double& re, double& im) {
            const double a = 2.0 * M_PI * double(py_mod(m * x, n_)) / double(n_);
            re = std::cos(a), im = std::sin(a);
        };
        // the modes k2 = 0 .. of each (k0, k1) or (k1, k0) before the filter ends
        std::vector<int32_t> reach(size_t(K * K));
        for (int64_t i = 0; i < K; i++)
            for (int64_t j = 0; j < K; j++) {
                const double left = kCut * kCut / s2 - kv[size_t(i)] * kv[size_t(i)] - kv[size_t(j)] * kv[size_t(j)];
                reach[size_t(i * K + j)] = left < 0 ? 0 : int32_t(std::min(double(H), std::floor(std::sqrt(left) / kv[size_t(M_ + 1)]) + 1.0));
            }
        // the cells by their first index: the sums over k0 once for those that share it
        std::vector<size_t> order(cells.size());
        for (size_t c = 0; c < cells.size(); c++) order[c] = c;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return cells[a] != cells[b] ? cells[a] < cells[b] : a < b; });
        std::vector<size_t> start;
        for (size_t c = 0; c < order.size(); c++)
            if (!c || cells[order[c]][0] != cells[order[c - 1]][0]) start.push_back(c);
        const size_t firsts = start.size();
        start.push_back(order.size());
        std::vector<double> out(cells.size() * 6);
#pragma omp parallel
        {
            std::vector<double> g(size_t(3 * cols_)), h(size_t(12 * H)), wave(size_t(6 * K));
#pragma omp for schedule(dynamic, 1)
            for (size_t b = 0; b < firsts; b++) {
                const int64_t x0 = cells[order[start[b]]][0];
                for (int64_t i = 0; i < K; i++) {
                    double* w = &wave[size_t(6 * i)];         // e^(i k0 x0) times 1, k0 and k0^2
                    const double k = kv[size_t(i)];
                    phase(i - M_, x0, w[0], w[1]);
                    for (int c = 2; c < 6; c++) w[c] = w[c - 2] * k;
                }
                std::fill(g.begin(), g.end(), 0.0);           // sum over k0 of k0^j F e^(i k0 x0), j = 0, 1, 2
                for (int64_t j = 0; j < K; j++) {             // (a row of k2 at a time, in the first cache)
                    double* __restrict g0 = &g[size_t(2 * j * H)];
                    double* __restrict g1 = g0 + cols_;
                    double* __restrict g2 = g1 + cols_;
                    for (int64_t i = 0; i < K; i++) {
                        const int64_t top = 2 * reach[size_t(i * K + j)];
                        const double* w = &wave[size_t(6 * i)];
                        const double re = w[0], im = w[1], re1 = w[2], im1 = w[3], re2 = w[4], im2 = w[5];
                        const double* __restrict p = &f[size_t(i * cols_ + 2 * j * H)];
#pragma omp simd
                        for (int64_t q = 0; q < top; q += 2) {
                            const double a = p[q], d = p[q + 1];
                            g0[q] += a * re - d * im, g0[q + 1] += a * im + d * re;
                            g1[q] += a * re1 - d * im1, g1[q + 1] += a * im1 + d * re1;
                            g2[q] += a * re2 - d * im2, g2[q + 1] += a * im2 + d * re2;
                        }
                    }
                }
                int64_t have = -1;
                for (size_t o = start[b]; o < start[b + 1]; o++) {
                    const Cell& x = cells[order[o]];
                    if (x[1] != have) {                       // the sums over k1 for this x1
                        have = x[1];
                        std::fill(h.begin(), h.end(), 0.0);
                        for (int64_t j = 0; j < K; j++) {
                            double re, im;
                            phase(j - M_, x[1], re, im);
                            const double k = kv[size_t(j)];
                            const int64_t top = 2 * reach[size_t(M_ * K + j)];
                            // (g's power of k0, k1's power) of 00, 01, 02, 11, 12, 22
                            static constexpr int from[6] = {2, 1, 1, 0, 0, 0}, pow1[6] = {0, 1, 0, 2, 1, 0};
                            for (int c = 0; c < 6; c++) {
                                const double kp = pow1[c] == 0 ? 1.0 : pow1[c] == 1 ? k : k * k, r = re * kp, m = im * kp;
                                const double* __restrict p = &g[size_t(from[c] * cols_ + 2 * j * H)];
                                double* __restrict q = &h[size_t(2 * c * H)];
#pragma omp simd
                                for (int64_t l = 0; l < top; l += 2) {
                                    q[l] += p[l] * r - p[l + 1] * m;
                                    q[l + 1] += p[l] * m + p[l + 1] * r;
                                }
                            }
                        }
                    }
                    double* t = &out[order[o] * 6];
                    for (int c = 0; c < 6; c++) t[c] = 0.0;
                    static constexpr int pow2[6] = {0, 0, 1, 0, 1, 2};
                    for (int64_t l = 0; l < H; l++) {
                        double re, im;
                        phase(l, x[2], re, im);
                        const double k = kv[size_t(M_ + l)];
                        for (int c = 0; c < 6; c++) {
                            const double* q = &h[size_t(2 * (c * H + l))];
                            const double r = q[0] * re - q[1] * im;
                            t[c] += pow2[c] == 0 ? r : pow2[c] == 1 ? k * r : (k * k) * r;
                        }
                    }
                }
            }
        }
        return out;
    }

private:
    static int64_t pad(int64_t n) { return (n + kTile - 1) / kTile * kTile; }
    int64_t n_, M_;
    double box_, smooth_;
    LowModes low_;
    int64_t cols_;                                            // doubles a plane keeps: k1, k2, re and im
    std::vector<double> a_;                                   // (planes, cols_)
};

}  // namespace

GridPlanes planes_of(const Grid<float>& g) {
    if (g.dim != 3 || g.n0 != g.n1 || g.n0 != g.n2) throw std::invalid_argument("planes_of takes a cubic 3D grid");
    return {g.n0, [&g](int64_t i, float*) { return &g.v[size_t(i * g.n1 * g.n2)]; }};
}

bool tidal_modes_fit(int64_t n, double box_mpc, double tidal_mpc) {
    if (!(tidal_mpc > 0) || !(kCut * box_mpc / (2.0 * M_PI * tidal_mpc) < double(n / 2 - 1))) return false;
    const double M = double(tidal_modes(box_mpc, tidal_mpc));
    return 16.0 * double(n) * (2 * M + 1) * (M + 1) <= kMaxModeBytes;
}

CellEnvironment environment_at(const GridPlanes& g, double box_mpc, const std::vector<double>& smooth_mpc,
                               const std::vector<Cell>& smooth_cells, double tidal_mpc, const std::vector<Cell>& tidal_cells) {
    const int64_t n = g.n;
    const double cell = box_mpc / double(n);
    CellEnvironment res;
    std::vector<Cell> wanted(smooth_cells);                   // each cell once
    std::sort(wanted.begin(), wanted.end());
    wanted.erase(std::unique(wanted.begin(), wanted.end()), wanted.end());
    std::vector<Smoother> sm;
    for (double r : smooth_mpc) sm.emplace_back(n, r > 0 ? r / cell : 0.0, wanted);
    std::unique_ptr<TidalModes> tm;
    if (tidal_mpc > 0) {
        if (!tidal_modes_fit(n, box_mpc, tidal_mpc)) throw std::invalid_argument("environment_at: the tidal filter reaches the grid's Nyquist mode");
        tm = std::make_unique<TidalModes>(n, box_mpc, tidal_mpc);
    }
    const int64_t ntile = (n + kTile - 1) / kTile;
    size_t most = 1;
    for (const Smoother& s : sm) most = std::max(most, s.pairs.size());
    const int64_t batch = std::clamp<int64_t>(int64_t(3e7 / double(most)), 64, std::max<int64_t>(64, n));   // 0.3 GB of sums a kernel
    std::string error;
    for (int64_t i0 = 0; i0 < n && error.empty(); i0 += batch) {
        const int64_t planes = std::min(batch, n - i0);
        for (Smoother& s : sm) s.begin_batch(planes);
#pragma omp parallel
        {
            std::vector<float> buf(size_t(n * n));
            std::vector<double> x(size_t(pad4(n) * kTile), 0.0);
            std::vector<SmoothWork> sw(sm.size());
            std::vector<uint8_t> on(sm.size());
            TidalModes::Work tw;
#pragma omp for schedule(dynamic, 1)
            for (int64_t p = 0; p < planes; p++) {
                try {
                    const int64_t i = i0 + p;
                    bool any = tm != nullptr;
                    for (size_t s = 0; s < sm.size(); s++) {
                        on[s] = sw[s].plan(sm[s], i, p, ntile);
                        any = any || on[s];
                    }
                    const float* v = g.plane(i, buf.data());
                    if (!any) continue;
                    if (tm) tm->begin_plane(tw, ntile);
                    for (int64_t t = 0; t < ntile; t++) {
                        const int64_t k0 = t * kTile, cols = std::min(kTile, n - k0);
                        bool need = tm != nullptr;
                        for (size_t s = 0; s < sm.size() && !need; s++)
                            for (size_t r = 0; on[s] && r < sw[s].rows.size() && !need; r++) need = sw[s].tiles[r * size_t(ntile) + size_t(t)];
                        if (!need) continue;
                        for (int64_t j = 0; j < n; j++) {
                            const float* src = v + j * n + k0;
                            double* dst = &x[size_t(j * kTile)];
                            for (int64_t k = 0; k < cols; k++) dst[k] = double(src[k]);
                        }
                        for (size_t s = 0; s < sm.size(); s++)
                            if (on[s]) sw[s].tile(sm[s], x.data(), t, ntile, cols);
                        if (tm) tm->tile(tw, x.data(), t, ntile, cols);
                    }
                    for (size_t s = 0; s < sm.size(); s++)
                        if (on[s]) sw[s].finish(sm[s], p, ntile);
                    if (tm) tm->finish(tw, i, ntile);
                } catch (const std::exception& e) {
#pragma omp critical(lamina_point_env)
                    if (error.empty()) error = e.what();
                }
            }
        }
        for (Smoother& s : sm) s.end_batch(i0, planes);
    }
    if (!error.empty()) throw std::runtime_error(error);
    for (const Smoother& s : sm) {
        std::vector<float> v(smooth_cells.size());
        for (size_t q = 0; q < v.size(); q++)
            v[q] = float(s.sum[size_t(std::lower_bound(wanted.begin(), wanted.end(), smooth_cells[q]) - wanted.begin())]);
        res.smooth.push_back(std::move(v));
    }
    if (tm) res.tidal = tm->at(tidal_cells);
    return res;
}

}  // namespace lamina
