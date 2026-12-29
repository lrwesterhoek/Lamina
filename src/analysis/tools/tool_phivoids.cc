// lamina phi-voids: how the potential's maxima sit among the voids of one output, which plot_phi_delta draws. The
// potential of the smoothed contrast and its maxima over the footprint box are those of 'lamina fields'; the voids are
// the output's catalogue. It measures the fraction of maxima that fall in a void: within --match-rv (default 1) times a
// void's own radius R_v of its centre, the void being the one with the smallest distance / R_v (voids without an R_v
// take no part), or with --match-cells the nearest void centre within a fixed number of cells (a different physical
// distance at each grid size); the median separation from the nearest void centre (periodic, as scipy's cKDTree
// measures it); the band of both over uniformly random
// positions, the contrast at the maxima (its mean, the fraction below zero and
// the Spearman rank correlation with the potential's height), and the stacked shell profile of the contrast around the
// maxima (top-hat filtered in Fourier space at each radius, shells by differencing the spheres) with the band of the
// same stack over random cells. The random draws are numpy's default_rng(seed), draw for draw: first the uniform
// positions, then the cells. The potential and the spheres come from one transform of the contrast in double
// (spectrum3d.h), the spheres without the modes that have nothing left at their radius; with a forward transform in
// float32 the profile agrees to about 1e-7 of the contrast's spread. Everything else is numpy's
// arithmetic. With --slices, the contrast and the potential on the plane of each maximum (what the script draws). One
// HDF5 table.
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include <gsl/gsl_cdf.h>
#include <omp.h>

#include "../base/cli.h"
#include "../grids/grid_input.h"
#include "../base/npstats.h"
#include "../base/numpy_ops.h"
#include "../grids/smooth3d.h"
#include "../grids/spectral.h"
#include "../grids/spectrum3d.h"
#include "../base/table_io.h"
#include "../grids/theory.h"
#include "tools.h"
#include "../base/util.h"
#include "../voids/void_source.h"
#include "../voids/voids.h"

namespace lamina {

namespace {

constexpr const char* kFormat = "lamina-phi-voids-1";
constexpr double kPerCell = 25.0;        // bytes a cell at the most: the contrast, the potential, the transform and its work copy
const double kNaN = std::numeric_limits<double>::quiet_NaN();

void say(const std::string& s) { std::cerr << s << std::endl; }

using P3 = std::array<double, 3>;

// cKDTree's periodic distance (BoxDist1D, p = 2): per axis the difference wrapped once into [-box/2, box/2], its
// absolute value squared and summed in axis order, then the root. scipy's arm64 wheels (macOS, Linux) are compiled
// with fused multiply-adds, so there the sum is r = fma(d, d, r); the x86-64 ones add the rounded square.
inline double periodic_d2(const P3& a, const P3& b, double box, double half) {
    double r = 0;
    for (int k = 0; k < 3; k++) {
        double d = a[size_t(k)] - b[size_t(k)];
        if (d < -half) d = box + d;
        else if (d > half) d = d - box;
        d = std::fabs(d);
#if defined(__aarch64__)
        r = std::fma(d, d, r);
#else
        r += d * d;
#endif
    }
    return r;
}

// The nearest of a set of points in a periodic box (cKDTree(points, boxsize=box).query(q, k=1)): buckets of about two
// points, searched in growing shells until no unsearched bucket can hold a nearer point. Of equally near points the
// lowest index (cKDTree may name another; only the index can differ, never the distance).
class Nearest {
public:
    Nearest(const std::vector<P3>& pts, double box) : p_(pts), box_(box), half_(box * 0.5) {
        g_ = std::max<int64_t>(1, int64_t(std::cbrt(double(pts.size()) / 2.0)));
        bs_ = box / double(g_);
        std::vector<int64_t> b(pts.size());
        start_.assign(size_t(g_ * g_ * g_ + 1), 0);
        for (size_t i = 0; i < pts.size(); i++) {
            b[i] = bucket(pts[i]);
            start_[size_t(b[i]) + 1]++;
        }
        for (size_t i = 1; i < start_.size(); i++) start_[i] += start_[i - 1];
        items_.resize(pts.size());
        std::vector<int64_t> fill(start_.begin(), start_.end() - 1);
        for (size_t i = 0; i < pts.size(); i++) items_[size_t(fill[size_t(b[i])]++)] = int64_t(i);
    }

    std::pair<double, int64_t> query(const P3& q) const {
        double best = std::numeric_limits<double>::infinity();
        int64_t at = -1;
        auto take = [&](int64_t i) {
            const double d2 = periodic_d2(p_[size_t(i)], q, box_, half_);
            if (d2 < best || (d2 == best && i < at)) {
                best = d2;
                at = i;
            }
        };
        std::array<int64_t, 3> c{};
        for (int k = 0; k < 3; k++) c[size_t(k)] = axis_bucket(q[size_t(k)]);
        for (int64_t r = 0;; r++) {
            if (2 * r + 1 > g_) {                 // the shells now wrap onto themselves: every point
                for (int64_t i = 0; i < int64_t(p_.size()); i++) take(i);
                break;
            }
            for (int64_t dx = -r; dx <= r; dx++)
                for (int64_t dy = -r; dy <= r; dy++)
                    for (int64_t dz = -r; dz <= r; dz++) {
                        if (std::max({std::abs(dx), std::abs(dy), std::abs(dz)}) != r) continue;
                        const int64_t bx = (c[0] + dx + g_) % g_, by = (c[1] + dy + g_) % g_, bz = (c[2] + dz + g_) % g_;
                        const int64_t bi = (bx * g_ + by) * g_ + bz;
                        for (int64_t s = start_[size_t(bi)]; s < start_[size_t(bi) + 1]; s++) take(items_[size_t(s)]);
                    }
            // every point outside the searched block is at least r bucket widths away
            const double reach = double(r) * bs_ * (1.0 - 1e-12) - 1e-9;
            if (at >= 0 && reach > 0 && best < reach * reach) break;
        }
        return {std::sqrt(best), at};
    }

private:
    int64_t axis_bucket(double x) const {
        return std::clamp<int64_t>(int64_t(std::floor(x / bs_)), 0, g_ - 1);
    }
    int64_t bucket(const P3& p) const {
        return (axis_bucket(p[0]) * g_ + axis_bucket(p[1])) * g_ + axis_bucket(p[2]);
    }
    std::vector<P3> p_;
    double box_, half_, bs_ = 1;
    int64_t g_ = 1;
    std::vector<int64_t> start_, items_;
};

// The void whose radius a point lies deepest in: of the voids with d <= f R (periodic distance d to the centre, R the
// void's radius, both in cells), the one with the smallest d / R (the lowest index on a tie); -1 and +inf when none.
// Buckets at least f R_max wide, so the 27 around a point hold every void that can reach it.
class Within {
public:
    Within(const std::vector<P3>& pts, const std::vector<double>& radius, double f, double box)
        : p_(pts), r_(radius), f_(f), box_(box), half_(box * 0.5) {
        double rmax = 0;
        for (double r : radius)
            if (std::isfinite(r) && r > 0) rmax = std::max(rmax, r);
        reach_ = f * rmax;
        g_ = reach_ > 0 ? std::clamp<int64_t>(int64_t(std::floor(box / reach_)), 1, 64) : 1;
        bs_ = box / double(g_);
        start_.assign(size_t(g_ * g_ * g_ + 1), 0);
        std::vector<int64_t> b(pts.size(), -1);
        for (size_t i = 0; i < pts.size(); i++) {
            if (!(std::isfinite(radius[i]) && radius[i] > 0)) continue;
            b[i] = bucket(pts[i]);
            start_[size_t(b[i]) + 1]++;
        }
        for (size_t i = 1; i < start_.size(); i++) start_[i] += start_[i - 1];
        items_.resize(size_t(start_.back()));
        std::vector<int64_t> fill(start_.begin(), start_.end() - 1);
        for (size_t i = 0; i < pts.size(); i++)
            if (b[i] >= 0) items_[size_t(fill[size_t(b[i])]++)] = int64_t(i);
    }

    std::pair<double, int64_t> query(const P3& q) const {
        double best = std::numeric_limits<double>::infinity();
        int64_t at = -1;
        auto take = [&](int64_t i) {
            const double d = std::sqrt(periodic_d2(p_[size_t(i)], q, box_, half_));
            const double u = d / r_[size_t(i)];
            if (u <= f_ && (u < best || (u == best && i < at))) {
                best = u;
                at = i;
            }
        };
        if (g_ < 3) {
            for (int64_t i : items_) take(i);
            return {best, at};
        }
        std::array<int64_t, 3> c{};
        for (int k = 0; k < 3; k++) c[size_t(k)] = axis_bucket(q[size_t(k)]);
        for (int64_t dx = -1; dx <= 1; dx++)
            for (int64_t dy = -1; dy <= 1; dy++)
                for (int64_t dz = -1; dz <= 1; dz++) {
                    const int64_t bx = (c[0] + dx + g_) % g_, by = (c[1] + dy + g_) % g_, bz = (c[2] + dz + g_) % g_;
                    const int64_t bi = (bx * g_ + by) * g_ + bz;
                    for (int64_t s = start_[size_t(bi)]; s < start_[size_t(bi) + 1]; s++) take(items_[size_t(s)]);
                }
        return {best, at};
    }

private:
    int64_t axis_bucket(double x) const { return std::clamp<int64_t>(int64_t(std::floor(x / bs_)), 0, g_ - 1); }
    int64_t bucket(const P3& p) const { return (axis_bucket(p[0]) * g_ + axis_bucket(p[1])) * g_ + axis_bucket(p[2]); }
    std::vector<P3> p_;
    std::vector<double> r_;
    double f_, box_, half_, reach_ = 0, bs_ = 1;
    int64_t g_ = 1;
    std::vector<int64_t> start_, items_;
};

// scipy.stats.rankdata(method='average'): 1-based ranks, ties given their mean rank.
std::vector<double> average_ranks(const std::vector<double>& x) {
    const size_t n = x.size();
    std::vector<size_t> j(n);
    std::iota(j.begin(), j.end(), size_t(0));
    std::stable_sort(j.begin(), j.end(), [&](size_t a, size_t b) { return x[a] < x[b]; });
    std::vector<double> r(n);
    for (size_t s = 0; s < n;) {
        size_t e = s + 1;
        while (e < n && x[j[e]] == x[j[s]]) e++;
        const double rank = double(s + 1) + double(e - s - 1) / 2.0;
        for (size_t t = s; t < e; t++) r[j[t]] = rank;
        s = e;
    }
    return r;
}

// scipy.stats.spearmanr(a, b) of two samples of three or more: the Pearson coefficient of the average ranks
// (np.corrcoef's operations; the ranks' sums are exact, so the coefficient is too) and the two-sided p-value of
// Student's t with n - 2 degrees of freedom (GSL's; scipy's agrees to its rounding). NaN for a constant sample.
std::pair<double, double> spearman(const std::vector<double>& a, const std::vector<double>& b) {
    const int64_t n = int64_t(a.size());
    std::vector<double> x = average_ranks(a), y = average_ranks(b);
    const double mx = pairwise_sum<double>(x.data(), n) / double(n), my = pairwise_sum<double>(y.data(), n) / double(n);
    double sxx = 0, syy = 0, sxy = 0;
    for (int64_t i = 0; i < n; i++) {
        x[size_t(i)] -= mx;
        y[size_t(i)] -= my;
        sxx += x[size_t(i)] * x[size_t(i)];
        syy += y[size_t(i)] * y[size_t(i)];
        sxy += x[size_t(i)] * y[size_t(i)];
    }
    const double f = 1.0 / double(n - 1);
    sxx *= f;
    syy *= f;
    sxy *= f;
    if (!(sxx > 0) || !(syy > 0)) return {kNaN, kNaN};
    double r = (sxy / std::sqrt(syy)) / std::sqrt(sxx);
    r = std::clamp(r, -1.0, 1.0);
    const double dof = double(n - 2);
    const double t = r * std::sqrt(std::max(0.0, dof / ((r + 1.0) * (1.0 - r))));
    const double p = std::isfinite(t) ? 2.0 * gsl_cdf_tdist_Q(std::fabs(t), dof) : 0.0;
    return {r, p};
}

// The largest index along an axis that a sphere of R cells needs of the contrast's modes ('square': its mean square by the
// modes' largest index). The smoothing empties the high modes and a wide sphere leaves little of them: |W(x)| is at most
// 3 (1 + x) / x^3. The modes beyond hold less than 3e-8 of the contrast's rms after the window, which also at a dense
// core, where they add up, is about a float32's rounding; and less than 1e-6 of what the window leaves of the whole
// contrast (at least about 1 / (2 x^4) of a mode's square), which for a sphere wider than the box is far below that rms.
int64_t reach_of(const std::vector<double>& square, int64_t n, double R) {
    const auto x_of = [&](size_t m) { return 2.0 * M_PI * double(m) / double(n) * R; };
    double all = 0, left = 0;
    for (size_t m = 0; m < square.size(); m++) {
        all += square[m];
        left += square[m] * std::min(1.0, 0.5 / std::pow(x_of(m), 4.0));
    }
    const double most = std::min(1e-15 * all, 1e-12 * left);
    int64_t reach = int64_t(square.size()) - 1;
    for (double out = 0; reach > 0; reach--) {
        const double x = x_of(size_t(reach)), w = std::min(1.0, 3.0 * (1.0 + x) / (x * x * x));
        out += w * w * square[size_t(reach)];
        if (!(out <= most)) break;
    }
    return reach;
}

// The catalogue's maxima of the potential, where it was built on this very field (the same cells, scipy's smoothing, the
// same sigma and footprint) and lists them; nullptr otherwise
const std::vector<Cell>* maxima_of(const CatalogueResult& cr, int64_t n, double sigma, int footprint) {
    const VoidSettings& s = cr.cat.settings;
    if (cr.cat.frame.n != n || s.smoothing != "real" || s.sigma_cells != sigma || s.footprint != footprint) return nullptr;
    for (const Extrema& x : cr.extrema) {
        if (x.field != "potential" || x.kind != "maxima" || x.coords.empty()) continue;
        for (const Cell& c : x.coords)
            for (const int64_t i : c)
                if (i < 0 || i >= n) return nullptr;
        return &x.coords;
    }
    return nullptr;
}

// what a person asks for
struct Options {
    std::string path, out, estimator;
    double box_mpc = 0, match_cells = 0.0, match_rv = 1.0, rmax_mpc = 20.0;
    int64_t null_draws = 1000, shells = 30;
    uint64_t seed = 42;
    int threads = 0;
    bool slices = false, by_cells = false;       // by_cells: --match-cells was given
    CatalogueOptions cat;
    InputOverrides ov;
};

po::options_description options_of(Options& o) {
    po::options_description opts(
        "lamina phi-voids <output> -o <table.h5> [options]\n\n"
        "How the potential's maxima sit among the voids: how many lie in one, how far away the nearest is and the density "
        "around them, each beside random positions.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&o.out), "the table to write (HDF5)")
        ("seed", po::value(&o.seed), "the random draws' seed (default 42; the script adds the snapshot number)")
        ("match-rv", po::value(&o.match_rv), "a maximum is in a void within this many R_v of its centre (default 1)")
        ("match-cells", po::value(&o.match_cells), "instead: the nearest void centre within this many cells of the output's grid")
        ("null-draws", po::value(&o.null_draws), "random samples for the bands (default 1000)")
        ("rmax-mpc", po::value(&o.rmax_mpc), "the profile's outer radius, Mpc (default 20)")
        ("shells", po::value(&o.shells), "the profile's shells (default 30)")
        ("slices", po::bool_switch(&o.slices), "also the contrast and the potential on each maximum's z plane")
        ("threads", po::value(&o.threads), "threads (default: all cores)");
    add_catalogue_options(opts, o.cat, o.ov, o.estimator, o.box_mpc);
    return opts;
}

// why the options cannot be taken; "" when they can
std::string problem_of(const Options& o, bool rv_given) {
    if (o.path.empty() || o.out.empty()) return "give the output and -o <table.h5> ('lamina phi-voids --help')";
    if (o.cat.smooth_mpc > 0 && o.cat.smooth_cells > 0) return "give --smooth-mpc or --smooth-cells, not both";
    if (o.by_cells && rv_given) return "give --match-rv or --match-cells, not both";
    if (o.by_cells && !(o.match_cells > 0)) return "--match-cells must be positive";
    if (!o.by_cells && !(o.match_rv > 0)) return "--match-rv must be positive";
    if (o.null_draws < 1) return "--null-draws must be at least 1";
    if (o.shells < 2) return "--shells must be at least 2";
    if (!(o.rmax_mpc > 0)) return "--rmax-mpc must be positive";
    return "";
}

// the output with its voids, and the grid both are taken on
struct Source {
    OutputInput in;
    CatalogueResult cr;
    int k = 1;                                   // averages over k^3 stored cells
    int64_t n = 0;
    double cell = 0;                             // box / grid, Mpc
    double sigma = 0;                            // the smoothing, cells
    int footprint = 0;
};

Source source_of(const Options& o) {
    Source s;
    s.in = find_output(o.path, o.ov);
    if (s.in.dim != 3 || !s.in.frame.periodic || s.in.kind != "grids")
        throw Refused(s.in.root + ": the potential's maxima need a periodic 3D grid set");
    // the voids in the cells of the potential: both of the same block average where the grid does not fit in memory
    CatalogueOptions co = with_blocks(s.in, o.cat);
    co.out.clear();
    co.force = false;
    s.cr = catalogue_for(s.in, co, "lamina phi-voids, catalogue", say);
    need_whole_grid(s.in, co, "the potential's maxima need", kPerCell);
    s.k = s.cr.k;
    s.n = s.in.n / s.k;
    s.cell = s.in.full_box_mpc / double(s.n);
    // the smoothing of 'lamina fields'
    s.sigma = sigma_cells_at(s.in, o.cat, smoothing_mpc(s.in, o.cat), s.k);
    s.footprint = o.cat.footprint > 0 ? o.cat.footprint : (o.cat.smooth_cells > 0 ? 11 : footprint_for(s.sigma));
    return s;
}

std::vector<double> values_at(const Grid<float>& g, const std::vector<Cell>& cells) {
    std::vector<double> v;
    for (const Cell& c : cells) v.push_back(double(g(c[0], c[1], c[2])));
    return v;
}

void write_source(TableWriter& t, const Options& o, const Source& s, const std::vector<Cell>& pmax,
                  const std::vector<double>& phi_values) {
    const int64_t n_phi = int64_t(pmax.size()), n_voids = int64_t(s.cr.cat.size());
    t.attr("format", kFormat);
    t.attr("output", s.in.root);
    t.attr("catalogue", s.cr.file);
    t.attr("rules", rules_name(o.cat));
    t.attr("redshift", s.in.redshift);
    t.attr("method", s.in.method);
    t.attr("prefix", s.in.prefix);
    t.attr("n_grid", s.n);
    if (s.k > 1) t.attr("coarsen", s.k);
    t.attr("box_mpc", s.in.full_box_mpc);
    t.attr("cell_mpc", s.cell);
    t.attr("sigma_cells", s.sigma);
    t.attr("footprint", s.footprint);
    t.attr("seed", int64_t(o.seed));
    t.attr("match_rule", o.by_cells ? "cells" : "rv");
    t.attr("match_cells", o.by_cells ? o.match_cells / s.k : kNaN);
    t.attr("match_rv", o.by_cells ? kNaN : o.match_rv);
    t.attr("null_draws", o.null_draws);
    t.attr("rmax_mpc", o.rmax_mpc);
    t.attr("shells", o.shells);
    t.attr("n_phi", n_phi);
    t.attr("n_voids", n_voids);
    std::vector<int64_t> flat;
    for (const Cell& c : pmax) flat.insert(flat.end(), c.begin(), c.end());
    t.i64("phi_maxima_coords", flat, {hsize_t(n_phi), 3});
    t.f64("phi_maxima_values", phi_values);
    std::vector<int64_t> vflat;
    for (const Cell& c : s.cr.cat.coords) vflat.insert(vflat.end(), c.begin(), c.end());
    t.i64("void_coords", vflat, {hsize_t(n_voids), 3});
}

// the planes the script draws: the contrast and the potential at each maximum's z
void write_slices(TableWriter& t, const std::vector<Cell>& pmax, const Grid<float>& delta, const Grid<float>& phi, int64_t n) {
    std::vector<int64_t> zs;
    for (const Cell& c : pmax) zs.push_back(c[2]);
    std::sort(zs.begin(), zs.end());
    zs.erase(std::unique(zs.begin(), zs.end()), zs.end());
    std::vector<float> ds(size_t(zs.size()) * size_t(n * n)), ps(ds.size());
    for (size_t s = 0; s < zs.size(); s++)
        for (int64_t x = 0; x < n; x++)
            for (int64_t y = 0; y < n; y++) {
                const size_t at = s * size_t(n * n) + size_t(x * n + y);
                ds[at] = delta(x, y, zs[s]);
                ps[at] = phi(x, y, zs[s]);
            }
    t.i64("slice_z", zs);
    t.f32("delta_slices", ds, {hsize_t(zs.size()), hsize_t(n), hsize_t(n)});
    t.f32("phi_slices", ps, {hsize_t(zs.size()), hsize_t(n), hsize_t(n)});
}

std::vector<P3> points_of(const std::vector<Cell>& cells) {
    std::vector<P3> p;
    for (const Cell& c : cells) p.push_back({double(c[0]), double(c[1]), double(c[2])});
    return p;
}

// The voids a position may be in: by radius the one it lies deepest in (d / R_v), by cells the one with the nearest centre
struct Voids {
    Nearest tree;
    Within within;
    bool by_cells;
    double match_cells;                          // in this grid's cells
    int64_t n, n_with_rv;

    Voids(const Options& o, const Source& s)
        : tree(points_of(s.cr.cat.coords), double(s.n)),
          within(points_of(s.cr.cat.coords), s.cr.cat.r_v_cells, o.by_cells ? 1.0 : o.match_rv, double(s.n)),
          by_cells(o.by_cells), match_cells(o.match_cells / s.k), n(int64_t(s.cr.cat.size())), n_with_rv(0) {
        for (double r : s.cr.cat.r_v_cells) n_with_rv += std::isfinite(r) && r > 0;
    }
};

// each maximum's nearest void centre and the void it is in
struct Match {
    std::vector<double> dist, depth;             // cells; d / R_v in the void matched (NaN: in none)
    std::vector<int64_t> nearest, in_void;       // catalogue rows (-1: none)
    std::vector<uint8_t> matched;
    double fraction = 0, completeness = kNaN, median_sep_mpc = 0;
};

Match match(const Voids& voids, const std::vector<Cell>& pmax, double cell) {
    const int64_t n_phi = int64_t(pmax.size());
    Match m;
    m.dist.resize(pmax.size());
    m.nearest.resize(pmax.size());
    m.matched.resize(pmax.size());
    m.depth.assign(pmax.size(), kNaN);
    m.in_void.assign(pmax.size(), -1);
    int64_t n_matched = 0;
    std::vector<uint8_t> hit(static_cast<size_t>(voids.n), 0);
    for (int64_t i = 0; i < n_phi; i++) {
        const P3 q = {double(pmax[size_t(i)][0]), double(pmax[size_t(i)][1]), double(pmax[size_t(i)][2])};
        const auto [d, j] = voids.tree.query(q);
        m.dist[size_t(i)] = d;
        m.nearest[size_t(i)] = j;
        int64_t to = j;
        if (voids.by_cells) {
            m.matched[size_t(i)] = d <= voids.match_cells;
        } else {
            const auto [u, w] = voids.within.query(q);
            m.matched[size_t(i)] = w >= 0;
            to = w;
            if (w >= 0) m.depth[size_t(i)] = u, m.in_void[size_t(i)] = w;
        }
        if (m.matched[size_t(i)]) {
            n_matched++;
            hit[size_t(to)] = 1;
        }
    }
    m.fraction = double(n_matched) / double(n_phi);
    // the share of the voids that hold a matched maximum (of those with an R_v under the radius rule)
    const int64_t n_can = voids.by_cells ? voids.n : voids.n_with_rv;
    if (n_can) m.completeness = double(std::count(hit.begin(), hit.end(), uint8_t(1))) / double(n_can);
    std::vector<double> sorted = m.dist;
    m.median_sep_mpc = np_median(sorted) * cell;
    return m;
}

// the same of 'draws' x n_phi uniform positions in the box of n cells, with their 95% bands
struct NullMatch {
    std::vector<double> fractions, medians_mpc, fraction_band, median_band;
};

NullMatch match_random(const Voids& voids, int64_t n, int64_t n_phi, int64_t draws, double cell, NumpyRng& rng) {
    NullMatch out;
    const int64_t m = draws * n_phi;
    std::vector<P3> upts(static_cast<size_t>(m));
    for (auto& p : upts)
        for (int k = 0; k < 3; k++) p[size_t(k)] = 0.0 + double(n) * rng.next_double();
    std::vector<double> ud(static_cast<size_t>(m));
    std::vector<uint8_t> uin(static_cast<size_t>(m));
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < m; i++) {
        ud[size_t(i)] = voids.tree.query(upts[size_t(i)]).first;
        uin[size_t(i)] = voids.by_cells ? ud[size_t(i)] <= voids.match_cells : voids.within.query(upts[size_t(i)]).second >= 0;
    }
    for (std::vector<double>* x : {&out.fractions, &out.medians_mpc}) x->resize(size_t(draws));
    for (int64_t b = 0; b < draws; b++) {
        int64_t c = 0;
        for (int64_t i = 0; i < n_phi; i++) c += uin[size_t(b * n_phi + i)];
        out.fractions[size_t(b)] = double(c) / double(n_phi);
        std::vector<double> row(ud.begin() + long(b * n_phi), ud.begin() + long((b + 1) * n_phi));
        out.medians_mpc[size_t(b)] = np_median(row) * cell;
    }
    const std::vector<double> band = {2.5, 97.5};
    std::vector<double> tmp = out.fractions;
    out.fraction_band = np_percentiles(tmp, band);
    tmp = out.medians_mpc;
    out.median_band = np_percentiles(tmp, band);
    return out;
}

// the contrast at the maxima: its mean (float32, as numpy's mean of a float32 array), the fraction below zero and the
// Spearman rank correlation with the potential's height
struct AtMaxima {
    std::vector<double> delta;
    double mean = 0, frac_neg = 0, spear_r = kNaN, spear_p = kNaN;
};

AtMaxima contrast_at(const std::vector<Cell>& pmax, const Grid<float>& delta, const std::vector<double>& phi_values) {
    AtMaxima a;
    const int64_t n_phi = int64_t(pmax.size());
    a.delta.resize(pmax.size());
    std::vector<float> dmax(static_cast<size_t>(n_phi));
    int64_t n_neg = 0;
    for (int64_t i = 0; i < n_phi; i++) {
        dmax[size_t(i)] = delta(pmax[size_t(i)][0], pmax[size_t(i)][1], pmax[size_t(i)][2]);
        a.delta[size_t(i)] = double(dmax[size_t(i)]);
        n_neg += dmax[size_t(i)] < 0.0f;
    }
    a.mean = double(pairwise_sum<float, float>(dmax.data(), n_phi) / float(n_phi));
    a.frac_neg = double(n_neg) / double(n_phi);
    if (n_phi >= 3) std::tie(a.spear_r, a.spear_p) = spearman(phi_values, a.delta);
    return a;
}

// the spheres' mean contrast at each radius: around the maxima, and around each draw of as many random cells
struct Spheres {
    std::vector<double> radii_mpc, radii_cells, maxima;
    std::vector<std::vector<double>> random;     // (shells, draws)
};

// The contrast top-hat filtered at each radius, worked at the maxima and at the random cells only
Spheres spheres_of(const Options& o, Fourier3D& modes, const std::vector<Cell>& pmax, int64_t n, double cell, NumpyRng& rng) {
    const int64_t shells = o.shells, draws = o.null_draws, n_phi = int64_t(pmax.size()), m = draws * n_phi;
    std::vector<Cell> cells = pmax;
    {
        std::vector<int64_t> drawn;
        rng.below(n, m * 3, drawn);
        cells.resize(size_t(n_phi + m));
        for (int64_t i = 0; i < m; i++) std::copy_n(&drawn[size_t(i * 3)], 3, cells[size_t(n_phi + i)].begin());
    }
    Spheres s;
    s.radii_mpc.resize(size_t(shells));
    s.radii_cells.resize(size_t(shells));
    s.maxima.resize(size_t(shells));
    s.random.assign(size_t(shells), std::vector<double>(size_t(draws)));
    const double lo = o.rmax_mpc / double(shells), step = (o.rmax_mpc - lo) / double(shells - 1);
    for (int64_t j = 0; j < shells; j++) s.radii_mpc[size_t(j)] = double(j) * step + lo;
    s.radii_mpc.back() = o.rmax_mpc;
    for (int64_t j = 0; j < shells; j++) s.radii_cells[size_t(j)] = s.radii_mpc[size_t(j)] / cell;
    // the window of a radius depends on |k| alone: a table over the integer |k|^2 of the modes taken
    const std::vector<double> square_of = modes.square_by_reach();
    std::vector<double> window;
    std::vector<int64_t> square(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; i++) square[size_t(i)] = std::min(i, n - i) * std::min(i, n - i);
    const Fourier3D::RowFactor of_window = [&](int64_t i, int64_t j, int64_t l, int64_t count, double* f) {
        const int64_t at = square[size_t(i)] + square[size_t(j)];
        for (int64_t q = 0; q < count; q++) f[q] = window[size_t(at + (l + q) * (l + q))];
    };
    for (int64_t j = 0; j < shells; j++) {
        const double R = s.radii_cells[size_t(j)];
        const int64_t reach = reach_of(square_of, n, R);
        window.resize(size_t(3 * reach * reach + 1));
#pragma omp parallel for schedule(static)
        for (int64_t k = 0; k < int64_t(window.size()); k++)
            window[size_t(k)] = theory::tophat_w(2.0 * M_PI / double(n) * std::sqrt(double(k)) * R);
        const std::vector<double> at = modes.at_cells(of_window, cells, reach);
        s.maxima[size_t(j)] = np_mean(at.data(), n_phi);
#pragma omp parallel for schedule(static)
        for (int64_t b = 0; b < draws; b++) s.random[size_t(j)][size_t(b)] = np_mean(&at[size_t((b + 1) * n_phi)], n_phi);
    }
    return s;
}

// shells by differencing the spheres (volumes as radius cubed), with the band of the random cells' shells
struct Profile {
    std::vector<double> mean, lo, hi;
    double r_sig = kNaN;                         // where the run of shells below the band from the first ends
};

Profile profile_of(const Spheres& s, int64_t draws) {
    const int64_t shells = int64_t(s.radii_cells.size());
    Profile p;
    for (std::vector<double>* x : {&p.mean, &p.lo, &p.hi}) x->resize(size_t(shells));
    std::vector<double> vol(static_cast<size_t>(shells));
    for (int64_t j = 0; j < shells; j++) vol[size_t(j)] = std::pow(s.radii_cells[size_t(j)], 3.0);
    p.mean[0] = s.maxima[0];
    for (int64_t j = 1; j < shells; j++)
        p.mean[size_t(j)] = (vol[size_t(j)] * s.maxima[size_t(j)] - vol[size_t(j - 1)] * s.maxima[size_t(j - 1)]) /
                             (vol[size_t(j)] - vol[size_t(j - 1)]);
    for (int64_t j = 0; j < shells; j++) {
        std::vector<double> col(static_cast<size_t>(draws));
        for (int64_t b = 0; b < draws; b++) {
            const double x = s.random[size_t(j)][size_t(b)];
            col[size_t(b)] = j == 0 ? x
                                    : (vol[size_t(j)] * x - vol[size_t(j - 1)] * s.random[size_t(j - 1)][size_t(b)]) /
                                          (vol[size_t(j)] - vol[size_t(j - 1)]);
        }
        std::vector<double> c2 = col;
        p.lo[size_t(j)] = np_percentile(col, 2.5);
        p.hi[size_t(j)] = np_percentile(c2, 97.5);
    }
    if (p.mean[0] < p.lo[0]) {
        int64_t k = 0;
        while (k + 1 < shells && p.mean[size_t(k + 1)] < p.lo[size_t(k + 1)]) k++;
        p.r_sig = s.radii_mpc[size_t(k)];
    }
    return p;
}

void write_results(TableWriter& t, const Voids& voids, const Match& m, const NullMatch& null, const AtMaxima& at,
                   const std::vector<double>& radii_mpc, const Profile& p) {
    t.f64("distances_cells", m.dist);
    t.i64("void_index", m.nearest);
    t.u8("matched", m.matched);
    if (!voids.by_cells) {
        t.f64("match_depth_rv", m.depth);          // d / R_v in the void matched (NaN: in none)
        t.i64("match_void", m.in_void);            // its catalogue row (-1: none)
    }
    t.f64("null_fractions", null.fractions);
    t.f64("null_medians_mpc", null.medians_mpc);
    t.f64("delta_at_max", at.delta);
    t.f64("radii_mpc", radii_mpc);
    t.f64("profile", p.mean);
    t.f64("profile_lo", p.lo);
    t.f64("profile_hi", p.hi);
    t.attr("match_fraction", m.fraction);
    t.attr("completeness", m.completeness);
    t.attr("n_voids_rv", voids.n_with_rv);
    t.attr("median_sep_mpc", m.median_sep_mpc);
    t.attr("frac_lo", null.fraction_band[0]);
    t.attr("frac_hi", null.fraction_band[1]);
    t.attr("med_lo", null.median_band[0]);
    t.attr("med_hi", null.median_band[1]);
    t.attr("delta_at_max_mean", at.mean);
    t.attr("frac_neg", at.frac_neg);
    t.attr("spear_r", at.spear_r);
    t.attr("spear_p", at.spear_p);
    t.attr("r_sig", p.r_sig);
}

void measure_and_write(const Options& o) {
    const Source src = source_of(o);
    const int64_t n = src.n;
    // the smoothed contrast and the potential's maxima, as 'lamina fields' has them
    StageClock clock;
    Grid<float> delta = read_density(src.in, src.k);
    clock.mark("read");
    const float rho_mean = density_contrast_inplace(delta);
    gaussian_smooth(delta, src.sigma, Edge::wrap);
    clock.mark("smooth");
    // one transform for the potential and for the profile below (under --python's rules the potential has a float32 one)
    Grid<float> phi;
    if (o.cat.python) {
        Spectrum spec(delta);
        phi = potential(spec, src.in.frame.cell_mpc * src.k, double(rho_mean));
    }
    Fourier3D modes(delta);
    clock.mark("transform");
    if (!o.cat.python) {
        phi = large_grid<float>(3, n, n, n);
        potential_of(modes, n, n, n, src.in.frame.cell_mpc * src.k, double(rho_mean), phi.v.data(), false);
    }
    clock.mark("potential");
    const std::vector<Cell>* const known = maxima_of(src.cr, n, src.sigma, src.footprint);
    const std::vector<Cell> pmax = known ? *known : local_extrema(phi, src.footprint, true, true);
    clock.mark("maxima");
    say("lamina phi-voids: " + std::to_string(pmax.size()) + " potential maxima, " + std::to_string(src.cr.cat.size()) + " voids");

    TableWriter t(o.out);
    const std::vector<double> phi_values = values_at(phi, pmax);
    write_source(t, o, src, pmax, phi_values);
    if (o.slices) write_slices(t, pmax, delta, phi, n);
    phi.release();
    if (pmax.empty() || !src.cr.cat.size()) {
        t.close();
        say("lamina phi-voids: nothing to match -> " + o.out);
        return;
    }
    const Voids voids(o, src);
    NumpyRng rng(o.seed);
    const Match m = match(voids, pmax, src.cell);
    const NullMatch null = match_random(voids, n, int64_t(pmax.size()), o.null_draws, src.cell, rng);
    say("lamina phi-voids: match fraction " + std::to_string(m.fraction) +
        (o.by_cells ? " (within " + fmt_g(voids.match_cells) + " cells" : " (within " + fmt_g(o.match_rv) + " R_v") + "; null " +
        std::to_string(null.fraction_band[0]) + "-" + std::to_string(null.fraction_band[1]) + "), median separation " +
        std::to_string(m.median_sep_mpc) + " Mpc");
    const AtMaxima at = contrast_at(pmax, delta, phi_values);
    delta.release();
    clock.mark("match");
    const Spheres spheres = spheres_of(o, modes, pmax, n, src.cell, rng);
    clock.mark("spheres");
    write_results(t, voids, m, null, at, spheres.radii_mpc, profile_of(spheres, o.null_draws));
    t.close();
    say("lamina phi-voids: -> " + o.out);
}

}  // namespace

int run_phi_voids(int argc, char** argv) {
    Options o;
    const po::options_description opts = options_of(o);
    po::options_description hidden;
    hidden.add_options()("path", po::value(&o.path));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("phi-voids", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    o.by_cells = vm.count("match-cells") > 0;
    if (const std::string why = problem_of(o, vm.count("match-rv") > 0); !why.empty()) return say("lamina phi-voids: " + why), 2;
    if (o.threads > 0) omp_set_num_threads(o.threads);
    fftw_threads(omp_get_max_threads());
    if (o.box_mpc > 0) o.ov.box_mpc = o.box_mpc;
    o.ov.estimator = o.estimator;
    try {
        measure_and_write(o);
        return 0;
    } catch (const std::exception& e) {
        say(std::string("lamina phi-voids: ") + e.what());
        return 1;
    }
}

}  // namespace lamina
