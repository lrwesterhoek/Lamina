// The mean of a grid within spheres (circles in 2D) about a cell's centre, from every cell the sphere reaches: each counts by
// the part of it that lies inside, the mean over how a cell can be turned (the volume is right to 1 % from 2 cells on, to 0.1 %
// from 5). Shells sampled in a number of directions miss some dense cells of an unsmoothed density
// and count others for too much; here nothing is left to where the samples fall.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "grid.h"
#include "spectral.h"

namespace lamina {

class BallMean {
public:
    static constexpr int kBins = 64;           // distance bins a cell
    // spheres wider than this many cells are summed over blocks of 2, 4, ... cells
    double wide() const { return dim_ == 3 ? 64 : 512; }

    // periodic: spheres go on across the faces; else the cells outside count for nothing. The grid must stay as it is.
    BallMean(const Grid<float>& g, bool periodic) : g_(&g), dim_(g.dim), periodic_(periodic) {}

    // The blocks that spheres of up to 'reach' cells need; not from several threads at once. A side that they do not divide ends
    // with a thinner block, which counts for the cells it has.
    void prepare(double reach) {
        while (wide() * double(int64_t(1) << half_.size()) < reach) half_.push_back(halved(int(half_.size())));
    }

    float at(const Cell& c) const { return (*g_)(c[0], c[1], dim_ == 3 ? c[2] : 0); }

    struct Slot {                                 // one plane of blocks (all of 'width', in blocks): its index, and how far it is
        int64_t at;
        double off, width;
    };
    // One sphere's cells, by distance from the centre.
    struct Work {
        std::vector<std::array<double, 2>> bin;   // sum and number of cells; after gather: of all nearer bins
        std::vector<int32_t> to;                  // the bins of a row's cells
        std::array<std::vector<Slot>, 2> slot;
        double side = 1;                          // of a block, in cells
    };

    // Gathers the cells of the sphere of 'reach' cells about cell c's centre; mean() then gives any radius up to it.
    void gather(const Cell& c, double reach, Work& w) const {
        int lv = 0;
        while (lv < int(half_.size()) && wide() * double(int64_t(1) << lv) < reach) lv++;
        const Grid<float>& f = level(lv);
        w.side = double(int64_t(1) << lv);
        const double r = reach / w.side + kCorner + 1. / kBins, r2 = r * r;
        w.bin.assign(size_t(r * kBins) + 2, {0., 0.});
        std::array<Side, 3> side;
        std::array<double, 3> at{0, 0, 0};        // the centre, in blocks from the first block's centre
        for (int a = 0; a < dim_; a++) {
            side[size_t(a)] = Side(g_->extent(a), f.extent(a), w.side);
            at[size_t(a)] = (double(c[size_t(a)]) + .5) / w.side - .5;
        }
        const size_t last = size_t(dim_ - 1);
        for (size_t a = 0; a < 2; a++) {
            w.slot[a].clear();
            if (a < last) slots(side[a], at[a], r, w.slot[a]);
            else w.slot[a].push_back({0, 0., 1.});
        }
        w.to.resize(size_t(f.extent(int(last))));
        for (const Slot& i : w.slot[0])
            for (const Slot& j : w.slot[1]) {
                const double q = i.off * i.off + j.off * j.off;
                if (q > r2) continue;
                const float* const row = f.v.data() + (dim_ == 3 ? (i.at * f.n1 + j.at) * f.n2 : i.at * f.n1);
                add_row(row, side[last], at[last], std::sqrt(r2 - q), float(q), i.width * j.width, w);
            }
        for (size_t b = 1; b < w.bin.size(); b++)
            for (int k = 0; k < 2; k++) w.bin[b][size_t(k)] += w.bin[b - 1][size_t(k)];
    }

    // The mean within r cells (0 < r <= the reach gathered).
    double mean(const Work& w, double r) const {
        const std::array<double, 2> s = sums(w, r);
        return s[1] > 0 ? s[0] / s[1] : w.bin[0][0] / w.bin[0][1];   // (far inside the centre's cell)
    }
    // The sum over the cells and their number, both by the part inside r, in blocks.
    std::array<double, 2> sums(const Work& w, double r) const {
        r /= w.side;
        const auto& bin = w.bin;
        const int64_t top = int64_t(bin.size()) - 1;
        const int64_t from = std::clamp<int64_t>(int64_t(std::floor((r - kCorner) * kBins)) - 1, -1, top);
        const int64_t to = std::min<int64_t>(int64_t(std::ceil((r + kCorner) * kBins)) + 1, top);
        std::array<double, 2> out = from >= 0 ? bin[size_t(from)] : std::array<double, 2>{0., 0.};   // wholly inside
        for (int64_t b = std::max<int64_t>(from + 1, 0); b <= to; b++) {
            const double part = inside(r, double(b) / kBins);
            if (part <= 0) continue;
            for (int k = 0; k < 2; k++) out[size_t(k)] += part * (bin[size_t(b)][size_t(k)] - (b ? bin[size_t(b - 1)][size_t(k)] : 0.));
        }
        return out;
    }

    // The part of a cell, its centre d cells from the sphere's, within r cells: the mean over the cell's orientations.
    double inside(double r, double d) const { return dim_ == 3 ? part_inside<3>(r, d) : part_inside<2>(r, d); }

private:
    static constexpr double kCorner = 0.8660254037844387;   // a cell's centre to its corner

    const Grid<float>* g_;
    int dim_;
    bool periodic_;
    std::vector<Grid<float>> half_;   // means over blocks of 2, 4, ... cells a side

    const Grid<float>& level(int lv) const { return lv ? half_[size_t(lv - 1)] : *g_; }
    // One side of the box in blocks: 'full' of them whole, then one of 'thin' (0: none), 'length' together.
    struct Side {
        int64_t full = 1;
        double thin = 0, length = 1;
        Side() = default;
        Side(int64_t cells, int64_t blocks, double block) : full(blocks), length(double(cells) / block) {
            if (length < double(blocks)) full--, thin = length - double(full);
        }
        double thin_at() const { return double(full) + .5 * (thin - 1); }   // its centre
    };
    // The boxes along a side that a sphere of r about 'at' reaches: the first and the last, 0 being its own.
    std::array<int64_t, 2> boxes(const Side& s, double at, double r) const {
        if (!periodic_) return {0, 0};
        return {int64_t(std::floor((at - r) / s.length)) - 1, int64_t(std::floor((at + r) / s.length)) + 1};
    }
    // The whole blocks of one box within r of 'at' (measured in that box): the first and the last.
    static std::array<int64_t, 2> within(const Side& s, double at, double r) {
        return {std::max<int64_t>(int64_t(std::ceil(at - r)), 0), std::min(int64_t(std::floor(at + r)), s.full - 1)};
    }

    void slots(const Side& s, double at, double r, std::vector<Slot>& out) const {
        const std::array<int64_t, 2> box = boxes(s, at, r);
        for (int64_t b = box[0]; b <= box[1]; b++) {
            const double here = at - double(b) * s.length;
            const std::array<int64_t, 2> i = within(s, here, r);
            for (int64_t k = i[0]; k <= i[1]; k++) out.push_back({k, double(k) - here, 1.});
            if (s.thin > 0 && std::fabs(s.thin_at() - here) <= r) out.push_back({s.full, s.thin_at() - here, s.thin});
        }
    }

    // the blocks of one row within r of 'at' along it, q the square of the row's own distance
    void add_row(const float* row, const Side& s, double at, double r, float q, double width, Work& w) const {
        const auto most = int32_t(w.bin.size() - 1);
        const auto add = [&](size_t bin, double value, double weight) {
            std::array<double, 2>& b = w.bin[bin];
            b[0] += weight * value;
            b[1] += weight;
        };
        const std::array<int64_t, 2> box = boxes(s, at, r);
        for (int64_t b = box[0]; b <= box[1]; b++) {
            const double here = at - double(b) * s.length;
            const std::array<int64_t, 2> i = within(s, here, r);
            if (const int64_t count = i[1] - i[0] + 1; count > 0) {
                const auto z = float(double(i[0]) - here);
                int32_t* const to = w.to.data();
                for (int32_t k = 0; k < int32_t(count); k++) {
                    const float zk = z + float(k);
                    to[k] = std::min(int32_t(std::sqrt(q + zk * zk) * float(kBins) + .5f), most);
                }
                for (int64_t k = 0; k < count; k++) add(size_t(to[k]), double(row[i[0] + k]), width);
            }
            const double z = s.thin_at() - here;
            if (s.thin > 0 && std::fabs(z) <= r)
                add(size_t(std::min(int32_t(std::sqrt(double(q) + z * z) * kBins + .5), most)), double(row[s.full]), width * s.thin);
        }
    }

    // the means over 2 blocks a side of level lv, each by the cells it has
    Grid<float> halved(int lv) const {
        const Grid<float>& f = level(lv);
        const auto up = [](int64_t n) { return (n + 1) / 2; };
        Grid<float> h = large_grid<float>(dim_, up(f.n0), up(f.n1), dim_ == 3 ? up(f.n2) : 1);
        const double block = double(int64_t(1) << lv);
        std::array<Side, 3> side;
        for (int a = 0; a < dim_; a++) side[size_t(a)] = Side(g_->extent(a), f.extent(a), block);
        const auto width = [&](int a, int64_t i) { return a >= dim_ ? double(i == 0) : i < side[size_t(a)].full ? 1. : i == side[size_t(a)].full ? side[size_t(a)].thin : 0.; };
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < h.n0; i++)
            for (int64_t j = 0; j < h.n1; j++)
                for (int64_t k = 0; k < h.n2; k++) {
                    double sum = 0, cells = 0;
                    for (int64_t x = 2 * i; x < 2 * i + 2; x++)
                        for (int64_t y = 2 * j; y < 2 * j + 2; y++)
                            for (int64_t z = 2 * k; z < 2 * k + 2; z++) {
                                const double weight = width(0, x) * width(1, y) * width(2, z);
                                if (weight > 0) sum += weight * double(f(x, y, z)), cells += weight;
                            }
                    h(i, j, k) = float(sum / cells);
                }
        return h;
    }

    // A point of the cell, u from its centre, is inside when |d + u| <= r, i.e. the cosine of the angle between them is at most
    // (r^2 - d^2 - u^2) / (2 d u). Its share over all orientations, then the mean over the points of the cell.
    template <int D>
    static double share(double cosine) {
        if (cosine >= 1) return 1;
        if (cosine <= -1) return 0;
        return D == 3 ? .5 * (1 + cosine) : 1 - std::acos(cosine) / M_PI;
    }
    template <int D>
    static const std::vector<std::array<double, 2>>& points() {   // the distance u of a cell's points, and the share of points there
        static const std::vector<std::array<double, 2>> all = [] {
            constexpr int m = 16;                                 // an eighth (a quarter) of the cell
            std::vector<std::array<double, 2>> p;
            for (int i = 0; i < m; i++)
                for (int j = i; j < m; j++)
                    for (int k = j; k < (D == 3 ? m : j + 1); k++) {
                        const double x = (i + .5) / (2 * m), y = (j + .5) / (2 * m), z = (k + .5) / (2 * m);
                        const bool ij = i == j, jk = j == k;
                        const double ways = D == 3 ? (ij && jk ? 1. : ij || jk ? 3. : 6.) : (ij ? 1. : 2.);
                        p.push_back({std::sqrt(x * x + y * y + (D == 3 ? z * z : 0.)), ways / std::pow(double(m), D)});
                    }
            return p;
        }();
        return all;
    }
    template <int D>
    static double part_near(double r, double d) {
        double sum = 0;
        for (const auto& [u, weight] : points<D>())
            sum += weight * (d > 0 ? share<D>((r * r - d * d - u * u) / (2 * d * u)) : u <= r ? 1. : 0.);
        return sum;
    }
    // Beyond a few cells the sphere is nearly flat over a cell: the part depends on t = (r^2 - d^2 - <u^2>) / 2d alone.
    template <int D>
    static double part_inside(double r, double d) {
        constexpr double near = 6, u2 = D / 12.;
        constexpr int per_cell = 512, half = 480;                 // t from -480/512 to 480/512
        if (d < near) return part_near<D>(r, d);
        static const std::vector<double> flat = [] {
            std::vector<double> t(size_t(2 * half) + 1);
            for (int i = -half; i <= half; i++) {
                double sum = 0;
                for (const auto& [u, weight] : points<D>()) sum += weight * share<D>(double(i) / per_cell / u);
                t[size_t(i + half)] = sum;
            }
            return t;
        }();
        const double x = (r * r - d * d - u2) / (2 * d) * per_cell + half;
        if (x <= 0) return 0;
        if (x >= 2 * half) return 1;
        const auto i = size_t(x);
        return flat[i] + (x - double(i)) * (flat[i + 1] - flat[i]);
    }
};

}  // namespace lamina
