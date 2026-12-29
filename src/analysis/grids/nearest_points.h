// The points in the box's cells, and the nearest of them to each sample of a regular grid (periodic). The samples a point is
// nearest to are its Voronoi cell: TNG's gas cells are the Voronoi cells of their points, so a gas cell's share of a grid
// cell is the share of that cell's samples (lamina tng-fields).
#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include <omp.h>

#include "../base/counting_order.h"
#include "nearest_grid.h"

namespace lamina {

class NearestPoints {
public:
    // x: (n, 3) positions in [0, box); not needed afterwards
    NearestPoints(const float* x, int64_t n, double box)
        : box_(box), nc_(std::max<int64_t>(4, int64_t(std::cbrt(double(n))))), cs_(box / double(nc_)), inv_(1. / cs_), eps_(1e-9 * cs_) {      // about one point a cell
        const int64_t nc = nc_;
        auto c1 = [&](float v) { return std::min(nc - 1, int64_t(double(v) / cs_)); };
        ps_.reset(new Point[size_t(n)]);
        start_.reset(new uint32_t[size_t(nc * nc * nc) + 1]);
        // the points in cell order, their positions beside them: by x plane, then each plane by its (y, z) cells
        const std::unique_ptr<uint32_t[]> by_x(new uint32_t[size_t(n)]);
        std::vector<int64_t> plane;
        counting_order(n, nc, plane, [&](int64_t i) { return c1(x[size_t(3 * i)]); }, [](int64_t) {},
                       [&](int64_t at, int64_t i) { by_x[size_t(at)] = uint32_t(i); });
#pragma omp parallel
        {
            std::vector<uint32_t> at(size_t(nc * nc)), cell;
#pragma omp for schedule(dynamic, 1)
            for (int64_t ix = 0; ix < nc; ix++) {
                const size_t lo = size_t(plane[size_t(ix)]), m = size_t(plane[size_t(ix) + 1]) - lo;
                cell.resize(m);
                std::fill(at.begin(), at.end(), 0u);
                for (size_t t = 0; t < m; t++) {
                    const float* p = &x[3 * size_t(by_x[lo + t])];
                    at[cell[t] = uint32_t(c1(p[1]) * nc + c1(p[2]))]++;
                }
                uint32_t* first = &start_[size_t(ix * nc * nc)];
                uint32_t sum = uint32_t(lo);
                for (size_t c = 0; c < at.size(); c++) {
                    const uint32_t here = at[c];
                    first[c] = at[c] = sum;
                    sum += here;
                }
                for (size_t t = 0; t < m; t++) {
                    const uint32_t i = by_x[lo + t];
                    ps_[at[cell[t]]++] = {{x[3 * size_t(i)], x[3 * size_t(i) + 1], x[3 * size_t(i) + 2]}, i};
                }
            }
        }
        start_[size_t(nc * nc * nc)] = uint32_t(n);
    }

    // The points in the order of their places: neighbours in the box are near one another in memory
    uint32_t size() const { return start_[size_t(nc_ * nc_ * nc_)]; }
    uint32_t point(uint32_t place) const { return ps_[place].i; }             // its number in x
    const float* position(uint32_t place) const { return ps_[place].x; }

    // take(i, j, k, place): where the point nearest to the sample in cell (i, j, k) of a g^3 grid is, for the cells with
    // i0 <= i < i1. On many threads at once; the cells of one block of 'whole'^3 (counted from i0, 0, 0) on one of them.
    template <class Take>
    void each(int64_t g, int64_t i0, int64_t i1, int64_t whole, Take&& take) const {
        // Samples of a block of cells share their candidates, the points within a few cells of the block: quick where these
        // are few. A dense block is halved once; what is still dense, blocks at the box's edge and samples with nothing that
        // near go one by one.
        int64_t side = std::max<int64_t>(2, 4 * g / nc_);
        side = (side + whole - 1) / whole * whole;
        const int64_t nb = (g + side - 1) / side, nx = (i1 - i0 + side - 1) / side;
        const double step = box_ / double(g);
#pragma omp parallel
        {
            const std::unique_ptr<Near> near(new Near);
            uint32_t last = 0;                    // the last sample's point: a first guess for the next one
            auto one_by_one = [&](const int64_t* b0, const int64_t* b1) {
                for (int64_t i = b0[0]; i < b1[0]; i++)
                    for (int64_t j = b0[1]; j < b1[1]; j++)
                        for (int64_t k = b0[2]; k < b1[2]; k++) {
                            double p[3];
                            sample_point((i * g + j) * g + k, g, step, p);
                            last = nearest(p, Found{std::numeric_limits<double>::max(), last}).at;
                            take(i, j, k, last);
                        }
            };
            // the samples of a block from the candidates of one of 'level' above it
            auto among = [&](auto&& self, int level, const int64_t* b0, const int64_t* b1) -> void {
                const Few& from = near->few[level];
                Few& kept = near->few[level + 1];
                double lo[3], hi[3];
                for (int d = 0; d < 3; d++) lo[d] = double(b0[d]) * step, hi[d] = double(b1[d]) * step;
                const double most = keep(from, lo, hi, kept);
                const bool all = near->inside(lo, hi, most);                 // (none beyond the candidates is nearer)
                const int64_t samples = (b1[0] - b0[0]) * (b1[1] - b0[1]) * (b1[2] - b0[2]);
                if (kept.n == 1 && all) {
                    last = kept.at[0];
                    for (int64_t i = b0[0]; i < b1[0]; i++)
                        for (int64_t j = b0[1]; j < b1[1]; j++)
                            for (int64_t k = b0[2]; k < b1[2]; k++) take(i, j, k, last);
                } else if (samples > 27 && level + 2 < kLevels) {
                    halves(b0, b1, [&](const int64_t* h0, const int64_t* h1) { self(self, level + 1, h0, h1); });
                } else {
                    for (int64_t i = b0[0]; i < b1[0]; i++)
                        for (int64_t j = b0[1]; j < b1[1]; j++)
                            for (int64_t k = b0[2]; k < b1[2]; k++) {
                                double p[3];
                                sample_point((i * g + j) * g + k, g, step, p);
                                Found best = nearest_of(kept, p);
                                if (!all && !near->inside(p, p, best.d2)) best = nearest(p, best);
                                take(i, j, k, last = best.at);
                            }
                }
            };
#pragma omp for collapse(2) schedule(dynamic, 16)
            for (int64_t bi = 0; bi < nx; bi++)
                for (int64_t bj = 0; bj < nb; bj++)
                    for (int64_t bk = 0; bk < nb; bk++) {
                        const int64_t b0[3] = {i0 + bi * side, bj * side, bk * side};
                        const int64_t b1[3] = {std::min(i1, b0[0] + side), std::min(g, b0[1] + side), std::min(g, b0[2] + side)};
                        if (gather(*near, b0, b1, 2, step)) among(among, 0, b0, b1);
                        else
                            halves(b0, b1, [&](const int64_t* h0, const int64_t* h1) {
                                if (gather(*near, h0, h1, 1, step)) among(among, 0, h0, h1);
                                else one_by_one(h0, h1);
                            });
                    }
        }
    }

private:
    struct Point {
        float x[3];
        uint32_t i;
    };
    struct Found {
        double d2 = std::numeric_limits<double>::max();
        uint32_t at = 0;                          // its place in ps_
    };
    static constexpr int64_t kFew = 320;
    static constexpr int kLevels = 8;
    struct Few {
        alignas(64) double x[3][kFew];
        uint32_t at[kFew];
        int64_t n;
    };
    struct Near {
        Few few[kLevels];                         // the candidates of a block, of an eighth of it, ...
        double face[3][2];                        // the box of cells the first ones fill
        // whether a block lies further than the root of d2 inside it
        bool inside(const double* lo, const double* hi, double d2) const {
            double r = std::numeric_limits<double>::max();
            for (int d = 0; d < 3; d++) r = std::min({r, lo[d] - face[d][0], face[d][1] - hi[d]});
            return r > 0. && d2 < r * r;
        }
    };

    template <class Each>
    static void halves(const int64_t* b0, const int64_t* b1, Each&& each) {
        for (int h = 0; h < 8; h++) {
            int64_t h0[3], h1[3];
            for (int d = 0; d < 3; d++) {
                const int64_t mid = (b0[d] + b1[d] + 1) / 2;
                h0[d] = h >> (2 - d) & 1 ? mid : b0[d];
                h1[d] = h >> (2 - d) & 1 ? b1[d] : mid;
            }
            if (h0[0] < h1[0] && h0[1] < h1[1] && h0[2] < h1[2]) each(h0, h1);
        }
    }

    // Of 'from' those that can be nearest to a point of the box lo .. hi: none is farther from its nearest point than the
    // least of their farthest ones, which is given back (squared)
    static double keep(const Few& from, const double* lo, const double* hi, Few& kept) {
        alignas(64) double nearest2[kFew];
        const double cx = 0.5 * (lo[0] + hi[0]), cy = 0.5 * (lo[1] + hi[1]), cz = 0.5 * (lo[2] + hi[2]);
        const double hx = 0.5 * (hi[0] - lo[0]), hy = 0.5 * (hi[1] - lo[1]), hz = 0.5 * (hi[2] - lo[2]);
        const int64_t n = from.n;
        // (the least of numbers >= 0 as the least of their bits: clang takes no minimum of doubles into a vector)
        int64_t bits = std::bit_cast<int64_t>(std::numeric_limits<double>::max());
#pragma omp simd reduction(min : bits)
        for (int64_t t = 0; t < n; t++) {
            const double ex = std::fabs(from.x[0][t] - cx), ey = std::fabs(from.x[1][t] - cy), ez = std::fabs(from.x[2][t] - cz);
            const double fx = ex + hx, fy = ey + hy, fz = ez + hz;
            const double nx = ex > hx ? ex - hx : 0., ny = ey > hy ? ey - hy : 0., nz = ez > hz ? ez - hz : 0.;
            nearest2[t] = nx * nx + ny * ny + nz * nz;
            bits = std::min(bits, std::bit_cast<int64_t>(fx * fx + fy * fy + fz * fz));
        }
        const double most = std::bit_cast<double>(bits) * (1. + 1e-12);
        kept.n = 0;
        for (int64_t t = 0; t < n; t++) {
            const int64_t m = kept.n;
            kept.x[0][m] = from.x[0][t], kept.x[1][m] = from.x[1][t], kept.x[2][m] = from.x[2][t], kept.at[m] = from.at[t];
            kept.n += nearest2[t] <= most;
        }
        return most;
    }

    // the nearest of a few to p
    Found nearest_of(const Few& c, const double* p) const {
        alignas(64) double d2[kFew];
        const double px = p[0], py = p[1], pz = p[2];
        const int64_t n = c.n;
        int64_t bits = std::bit_cast<int64_t>(std::numeric_limits<double>::max());      // (as in keep)
#pragma omp simd reduction(min : bits)
        for (int64_t t = 0; t < n; t++) {
            const double ex = c.x[0][t] - px, ey = c.x[1][t] - py, ez = c.x[2][t] - pz;
            d2[t] = ex * ex + ey * ey + ez * ez;
            bits = std::min(bits, std::bit_cast<int64_t>(d2[t]));
        }
        const double least = std::bit_cast<double>(bits);
        int64_t first = 0, ties = 0;
#pragma omp simd reduction(+ : ties, first)
        for (int64_t t = 0; t < n; t++) {
            const int64_t is = d2[t] == least;
            ties += is, first += is * t;
        }
        if (ties == 1) return {least, c.at[first]};
        Found best{least, 0};
        bool any = false;
        for (int64_t t = 0; t < n; t++)
            if (d2[t] == least && (!any || ps_[c.at[t]].i < ps_[best.at].i)) best.at = c.at[t], any = true;
        return best;
    }

    static int64_t wrap_index(int64_t i, int64_t n) { return i < 0 ? i + n : i >= n ? i - n : i; }

    // the point nearest to p, cell by cell about it; best: one to start from
    Found nearest(const double* p, Found best) const {
        const int64_t nc = nc_;
        const double half_box = 0.5 * box_;
        int64_t c[2];
        double fr[2];
        for (int d = 0; d < 2; d++) {
            c[d] = std::min(nc - 1, int64_t(p[d] / cs_));
            fr[d] = p[d] - double(c[d]) * cs_;
        }
        auto look = [&](uint32_t lo, uint32_t hi) {
            for (uint32_t t = lo; t < hi; t++) {
                double d2 = 0.;
                for (int d = 0; d < 3; d++) {
                    double e = double(ps_[t].x[d]) - p[d];
                    e = e > half_box ? e - box_ : e < -half_box ? e + box_ : e;
                    d2 += e * e;
                }
                if (d2 < best.d2 || (d2 == best.d2 && ps_[t].i < ps_[best.at].i)) best = {d2, t};
            }
        };
        look(best.at, best.at + 1);
        // the distance from the sample to a column of cells this many cells away along x or y
        auto gap = [&](int64_t s, double f) { return s == 0 ? 0. : std::max(0., (s > 0 ? double(s) * cs_ - f : f - double(s + 1) * cs_) - eps_); };
        const double side = std::min({fr[0], cs_ - fr[0], fr[1], cs_ - fr[1]}) - eps_;
        for (int64_t s = 0; s <= nc / 2; s++) {   // rings of columns until no nearer point can be left
            if (s > 0) {
                const double safe = double(s - 1) * cs_ + side;
                if (safe > 0 && best.d2 <= safe * safe) break;
            }
            for (int64_t dx = -s; dx <= s; dx++) {
                const double gx = gap(dx, fr[0]), gx2 = gx * gx;
                if (gx2 > best.d2) continue;
                for (int64_t dy = -s; dy <= s; dy += std::abs(dx) == s || s == 0 ? 1 : 2 * s) {
                    const double gy = gap(dy, fr[1]), left = best.d2 - gx2 - gy * gy;
                    if (left < 0) continue;
                    // the column's cells within reach
                    const double reach = std::sqrt(left) + eps_;
                    const int64_t zlo = int64_t(std::floor((p[2] - reach) * inv_)), zhi = int64_t(std::floor((p[2] + reach) * inv_));
                    const uint32_t* col = &start_[size_t((wrap_index(c[0] + dx, nc) * nc + wrap_index(c[1] + dy, nc)) * nc)];
                    if (zhi - zlo >= nc - 1) look(col[0], col[nc]);
                    else {
                        look(col[std::max<int64_t>(zlo, 0)], col[std::min(zhi + 1, nc)]);
                        if (zlo < 0) look(col[zlo + nc], col[nc]);
                        if (zhi >= nc) look(col[0], col[zhi + 1 - nc]);
                    }
                }
            }
        }
        return best;
    }

    // the points within 'margin' cells of a block of samples; false: too many, none, or over the box's edge
    bool gather(Near& near, const int64_t* b0, const int64_t* b1, int64_t margin, double step) const {
        int64_t lo[3], hi[3];
        Few& c = near.few[0];
        c.n = 0;
        for (int d = 0; d < 3; d++) {
            lo[d] = int64_t(std::floor(double(b0[d]) * step * inv_)) - margin;
            hi[d] = int64_t(std::floor(double(b1[d]) * step * inv_ - 1e-6)) + margin;
            if (lo[d] < 0 || hi[d] >= nc_ || 2 * (hi[d] - lo[d] + 1) >= nc_) return false;
            near.face[d][0] = double(lo[d]) * cs_ + eps_;
            near.face[d][1] = double(hi[d] + 1) * cs_ - eps_;
        }
        for (int64_t x0 = lo[0]; x0 <= hi[0]; x0++)
            for (int64_t y0 = lo[1]; y0 <= hi[1]; y0++) {
                const uint32_t* col = &start_[size_t((x0 * nc_ + y0) * nc_)];
                const uint32_t from = col[lo[2]], to = col[hi[2] + 1];
                if (c.n + int64_t(to - from) > kFew) return false;
                for (uint32_t t = from; t < to; t++, c.n++) {
                    for (int d = 0; d < 3; d++) c.x[d][c.n] = double(ps_[t].x[d]);
                    c.at[c.n] = t;
                }
            }
        return c.n > 0;
    }

    double box_;
    int64_t nc_;                                  // cells a side
    double cs_, inv_, eps_;                       // eps: a cell's faces are not exact
    std::unique_ptr<Point[]> ps_;                 // the points cell by cell
    std::unique_ptr<uint32_t[]> start_;           // ... each cell's first
};

}  // namespace lamina
