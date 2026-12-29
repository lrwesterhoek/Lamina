// lamina correlation: the marked correlations of the void catalogue's shapes with separation, which
// plot_marked_correlation_BBKS draws. The sample is the catalogue's voids with valid BBKS shape marks
// (e >= 0, |p| <= e); over the pair separations (periodic, the nearest image) it measures, in N_EVAL windows that
// widen with separation, the Pearson correlation of the two voids' ellipticity e and prolateness p, the marked
// correlation M(r) = <e_i e_j> / <e>^2 and the orientation correlation 2 <|cos|> - 1 of the major axes, each smoothed
// over the windows, with the central band of the same statistic over random reassignments of the marks to the voids
// (numpy's default_rng(seed).permutation, draw for draw; scipy's gaussian_filter1d 'nearest', numpy's nanpercentile). The
// pairs are sorted once into the bins between the windows' edges and each reassignment is one pass over them, its sums
// added up window by window, which agrees to rounding with summing every window anew. One HDF5 table.
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <omp.h>

#include "../base/cli.h"
#include "../base/grid.h"
#include "../grids/grid_input.h"
#include "../base/ndfilter.h"
#include "../base/npstats.h"
#include "../base/numpy_ops.h"
#include "../grids/spectral.h"
#include "../base/table_io.h"
#include "tools.h"
#include "../base/util.h"
#include "../voids/void_source.h"

namespace lamina {

namespace {

constexpr const char* kFormat = "lamina-void-correlation-1";
const double kNaN = std::numeric_limits<double>::quiet_NaN();

void say(const std::string& s) { std::cerr << s << std::endl; }

double np_mean_of(const std::vector<double>& v) { return np_mean(v.data(), int64_t(v.size())); }

// scipy.ndimage.gaussian_filter1d(row, sigma, mode='nearest') of one short row (correlate1d's symmetric loop)
std::vector<double> gaussian1d_nearest(const std::vector<double>& row, const std::vector<double>& w) {
    const int64_t n = int64_t(row.size()), s1 = int64_t(w.size()) / 2;
    std::vector<double> ext(static_cast<size_t>(n + 2 * s1));
    for (int64_t i = 0; i < n + 2 * s1; i++) ext[size_t(i)] = row[size_t(std::clamp<int64_t>(i - s1, 0, n - 1))];
    std::vector<double> out(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; i++)
        out[size_t(i)] = scipy_fma() ? detail::corr_sym<true>(&ext[size_t(i + s1)], 1, w.data(), s1)
                                     : detail::corr_sym<false>(&ext[size_t(i + s1)], 1, w.data(), s1);
    return out;
}

// One curve smoothed along the windows: the finite values smoothed over their own weight
std::vector<double> smooth_row(const std::vector<double>& c, const std::vector<double>& w) {
    std::vector<double> vals(c.size());
    std::vector<double> ok(c.size());
    for (size_t i = 0; i < c.size(); i++) {
        const bool v = std::isfinite(c[i]);
        vals[i] = v ? c[i] : 0.0;
        ok[i] = v ? 1.0 : 0.0;
    }
    const std::vector<double> num = gaussian1d_nearest(vals, w), den = gaussian1d_nearest(ok, w);
    std::vector<double> out(c.size());
    for (size_t i = 0; i < c.size(); i++) out[i] = ok[i] != 0.0 ? num[i] / den[i] : kNaN;
    return out;
}

// The windows (build_windows): np.linspace(0, r_max, n_eval), each w0 (1 + r / r_max) wide, w0 = r_max / 8. They overlap:
// a pair is sorted once, into the bins between the edges of them all, and a window is a run of whole bins.
struct Windows {
    std::vector<double> r;              // the separations evaluated
    std::vector<double> edge;           // the bins' lower edges, ascending from 0; none of the windows reaches past the last
    std::vector<size_t> first, end;     // window k: the bins first[k] .. end[k] - 1
    size_t bins() const { return edge.size() - 1; }
};
Windows windows_of(double r_max, int64_t n_eval) {
    Windows w;
    const double step = r_max / double(n_eval - 1), w0 = r_max / 8.0;
    std::vector<double> from, to;
    for (int64_t k = 0; k < n_eval; k++) {
        const double r = k + 1 < n_eval ? double(k) * step + 0.0 : r_max, wide = w0 * (1.0 + r / r_max);
        w.r.push_back(r);
        from.push_back(std::max(0.0, r - wide / 2));
        // (a pair at the window's upper end is in it: the next bin begins at the number after)
        to.push_back(std::nextafter(std::min(r_max, r + wide / 2), std::numeric_limits<double>::infinity()));
    }
    w.edge = from;
    w.edge.insert(w.edge.end(), to.begin(), to.end());
    std::sort(w.edge.begin(), w.edge.end());
    w.edge.erase(std::unique(w.edge.begin(), w.edge.end()), w.edge.end());
    for (size_t k = 0; k < w.r.size(); k++) {
        w.first.push_back(size_t(std::lower_bound(w.edge.begin(), w.edge.end(), from[k]) - w.edge.begin()));
        w.end.push_back(size_t(std::lower_bound(w.edge.begin(), w.edge.end(), to[k]) - w.edge.begin()));
    }
    return w;
}

// The pairs i < j by the bin of their separation (the nearest image's), 4 bytes a pair.
struct Pairs {
    int64_t n = 0;
    size_t bins = 0;
    std::vector<uint32_t> partner;      // row by row the voids j of void i, bin by bin; those in no window's reach left out
    std::vector<uint32_t> at;           // [i (bins + 1) + b]: where bin b begins in row i
    int64_t row(int64_t i) const { return i * (2 * n - i - 1) / 2; }
    const uint32_t* starts(int64_t i) const { return at.data() + size_t(i) * (bins + 1); }
};
Pairs pairs_of(const std::vector<std::array<double, 3>>& P, double box, const Windows& w) {
    Pairs out;
    const int64_t n = out.n = int64_t(P.size());
    const size_t bins = out.bins = w.bins();
    large_zeros(out.partner, n * (n - 1) / 2);
    out.at.assign(size_t(n) * (bins + 1), 0);
#pragma omp parallel
    {
        std::vector<uint32_t> bin(static_cast<size_t>(n)), next;
#pragma omp for schedule(dynamic, 16)
        for (int64_t i = 0; i < n; i++) {
            uint32_t* const start = out.at.data() + size_t(i) * (bins + 1);
            for (int64_t j = i + 1; j < n; j++) {
                std::array<double, 3> d{};
                for (int a = 0; a < 3; a++) {
                    d[size_t(a)] = P[size_t(j)][size_t(a)] - P[size_t(i)][size_t(a)];
                    d[size_t(a)] = d[size_t(a)] - box * std::nearbyint(d[size_t(a)] / box);
                }
                const double dist = std::sqrt((d[0] * d[0] + d[1] * d[1]) + d[2] * d[2]);
                const size_t b = size_t(std::upper_bound(w.edge.begin(), w.edge.end(), dist) - w.edge.begin()) - 1;
                bin[size_t(j)] = uint32_t(b);
                if (b < bins) start[b + 1]++;
            }
            for (size_t b = 0; b < bins; b++) start[b + 1] += start[b];
            next.assign(start, start + bins);
            uint32_t* const row = out.partner.data() + out.row(i);
            for (int64_t j = i + 1; j < n; j++)
                if (const uint32_t b = bin[size_t(j)]; b < bins) row[next[b]++] = uint32_t(j);
        }
    }
    return out;
}

// What the statistics take of a void: its marks less their means over the voids, their squares, and its major axis.
struct alignas(64) Marks {
    double e, p, ee, pp, x, y, z;
};

// The four statistics in every window (NaN where a window holds fewer than min_pairs pairs)
enum Statistic { kEllipticity, kProlateness, kMarked, kOrientation, kStatistics };
using Curves = std::array<std::vector<double>, kStatistics>;

// Those of the voids' marks given to the positions as 'v' has them: per window the marks' Pearson correlation over the pairs
// (pearson_curves), <e_i e_j> / <e>^2 (mcf_curves) and 2 <|cos|> - 1 of the major axes (alignment_curves), all from sums
// per bin made in one pass over the pairs.
Curves curves_of(const Pairs& pairs, const Windows& w, const std::vector<int64_t>& counts, const std::vector<Marks>& v, double e_mean,
                 int64_t min_pairs) {
    struct Mark {
        double i = 0, j = 0, ii = 0, jj = 0, ij = 0;      // the sums of m_i, m_j, m_i^2, m_j^2, m_i m_j
        void add(const Mark& o) { i += o.i, j += o.j, ii += o.ii, jj += o.jj, ij += o.ij; }
    };
    struct Sums {
        Mark e, p;
        double cos = 0;
    };
    std::vector<Sums> bin(pairs.bins);
    for (int64_t i = 0; i < pairs.n; i++) {
        const Marks& a = v[size_t(i)];
        const uint32_t *const row = pairs.partner.data() + pairs.row(i), *const start = pairs.starts(i);
        for (size_t b = 0; b < pairs.bins; b++) {
            if (start[b] == start[b + 1]) continue;
            double e = 0, p = 0, ee = 0, pp = 0, cos = 0;
            for (uint32_t t = start[b]; t < start[b + 1]; t++) {
                const Marks& o = v[row[t]];
                e += o.e, p += o.p, ee += o.ee, pp += o.pp;
                cos += std::fabs((a.x * o.x + a.y * o.y) + a.z * o.z);
            }
            const double m = double(start[b + 1] - start[b]);
            bin[b].e.add({m * a.e, e, m * a.ee, ee, a.e * e});
            bin[b].p.add({m * a.p, p, m * a.pp, pp, a.p * p});
            bin[b].cos += cos;
        }
    }
    const auto pearson = [](const Mark& s, double m) {
        const double mi = s.i / m, mj = s.j / m, vi = s.ii / m - mi * mi, vj = s.jj / m - mj * mj;
        // (one void on a side of all the window's pairs: no spread, but for the squares' rounding)
        if (!(vi > 1e-12 * s.ii / m && vj > 1e-12 * s.jj / m)) return kNaN;
        const double si = std::sqrt(vi), sj = std::sqrt(vj);
        return si > 1e-10 && sj > 1e-10 ? std::clamp((s.ij / m - mi * mj) / (si * sj), -1.0, 1.0) : kNaN;
    };
    Curves out;
    for (auto& c : out) c.assign(counts.size(), kNaN);
    for (size_t k = 0; k < counts.size(); k++) {
        if (counts[k] < min_pairs) continue;
        Sums s;
        for (size_t b = w.first[k]; b < w.end[k]; b++) s.e.add(bin[b].e), s.p.add(bin[b].p), s.cos += bin[b].cos;
        const double m = double(counts[k]);
        out[kEllipticity][k] = pearson(s.e, m);
        out[kProlateness][k] = pearson(s.p, m);
        out[kMarked][k] = (s.e.ij / m + e_mean * ((s.e.i + s.e.j) / m) + e_mean * e_mean) / (e_mean * e_mean);
        out[kOrientation][k] = 2.0 * (s.cos / m) - 1.0;
    }
    return out;
}

}  // namespace

int run_correlation(int argc, char** argv) {
    std::string path, out, estimator;
    double box_mpc = 0, max_sep = 0, band_lo = 2.5, band_hi = 97.5, smooth = 2.0;
    int64_t n_eval = 60, min_pairs = 20, n_perm = 1000;
    uint64_t seed = 42;
    int threads = 0;
    CatalogueOptions o;
    InputOverrides ov;
    po::options_description opts(
        "lamina correlation <output> -o <table.h5> [options]\n\n"
        "How the shapes of a catalogue's voids go together with separation: the correlation of their ellipticity and "
        "prolateness, the marked correlation of the ellipticity and the alignment of their major axes, each beside random "
        "reassignments.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("seed", po::value(&seed), "the reassignments' random seed (default 42; the script adds the snapshot number)")
        ("permutations", po::value(&n_perm), "random reassignments of the marks (default 1000)")
        ("n-eval", po::value(&n_eval), "separations evaluated (default 60)")
        ("min-pairs", po::value(&min_pairs), "the fewest pairs a window is measured with (default 20)")
        ("max-sep", po::value(&max_sep), "the largest separation, Mpc (default: half the box's diagonal)")
        ("band-lo", po::value(&band_lo), "the band's lower percentile (default 2.5)")
        ("band-hi", po::value(&band_hi), "the band's upper percentile (default 97.5)")
        ("smooth", po::value(&smooth), "the curves' Gaussian smoothing, in separations evaluated (default 2)")
        ("threads", po::value(&threads), "threads (default: all cores)");
    add_catalogue_options(opts, o, ov, estimator, box_mpc);
    po::options_description hidden;
    hidden.add_options()("path", po::value(&path));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("correlation", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (path.empty() || out.empty()) return say("lamina correlation: give the output and -o <table.h5> ('lamina correlation --help')"), 2;
    if (o.smooth_mpc > 0 && o.smooth_cells > 0) return say("lamina correlation: give --smooth-mpc or --smooth-cells, not both"), 2;
    if (n_eval < 2) return say("lamina correlation: --n-eval must be at least 2"), 2;
    if (n_perm < 1) return say("lamina correlation: --permutations must be at least 1"), 2;
    if (!(smooth > 0)) return say("lamina correlation: --smooth must be positive"), 2;
    if (!(band_lo >= 0 && band_lo < band_hi && band_hi <= 100)) return say("lamina correlation: the band needs 0 <= --band-lo < --band-hi <= 100"), 2;
    if (threads > 0) omp_set_num_threads(threads);
    fftw_threads(omp_get_max_threads());
    if (box_mpc > 0) ov.box_mpc = box_mpc;
    ov.estimator = estimator;
    try {
        const OutputInput in = find_output(path, ov);
        if (in.dim != 3 || !in.frame.periodic) {
            say("lamina correlation: " + in.root + ": the correlations need a periodic 3D box");
            return 1;
        }
        CatalogueResult cr;
        try {
            cr = catalogue_for(in, o, "lamina correlation", say);
        } catch (const CatalogueRefused& e) {
            say(std::string("lamina correlation: ") + e.what());
            return 1;
        }
        const VoidCatalogue& cat = cr.cat;
        const double box = in.full_box_mpc;
        // the sample (void_sample): valid BBKS marks; positions in Mpc; the major axis (smallest |eigenvalue|), unit
        std::vector<std::array<double, 3>> P, major;
        std::vector<double> e_mark, p_mark;
        for (size_t i = 0; i < cat.size(); i++) {
            const double e = cat.bbks[i][0], p = cat.bbks[i][1];
            if (!(std::isfinite(e) && std::isfinite(p) && e >= 0 && std::fabs(p) <= e)) continue;
            P.push_back({double(cat.positions_mpc[i][0]), double(cat.positions_mpc[i][1]), double(cat.positions_mpc[i][2])});
            int idx = 0;
            for (int a = 1; a < 3; a++)
                if (std::fabs(cat.eigenvalues[i][size_t(a)]) < std::fabs(cat.eigenvalues[i][size_t(idx)])) idx = a;
            std::array<double, 3> v{};
            for (int r = 0; r < 3; r++) v[size_t(r)] = cat.eigenvectors[i][size_t(r * 3 + idx)];
            const double norm = std::sqrt((v[0] * v[0] + v[1] * v[1]) + v[2] * v[2]);
            for (auto& x : v) x = x / norm;
            major.push_back(v);
            e_mark.push_back(e);
            p_mark.push_back(p);
        }
        const int64_t n = int64_t(P.size());
        if (n < 10) {
            say("lamina correlation: only " + std::to_string(n) + " voids with valid shape marks (10 needed)");
            return 1;
        }
        const double r_max = max_sep > 0 ? max_sep : std::pow(3.0, 0.5) / 2 * box;
        const Windows windows = windows_of(r_max, n_eval);
        const Pairs pairs = pairs_of(P, box, windows);
        const int64_t n_pairs = n * (n - 1) / 2;
        std::vector<int64_t> counts(static_cast<size_t>(n_eval));
        int64_t n_masked = 0;
        for (size_t k = 0; k < counts.size(); k++) {
            for (int64_t i = 0; i < n; i++) counts[k] += pairs.starts(i)[windows.end[k]] - pairs.starts(i)[windows.first[k]];
            n_masked += counts[k] < min_pairs;
        }
        say("lamina correlation: " + std::to_string(n) + " voids, " + std::to_string(n_pairs) + " pairs, " +
            std::to_string(n_eval) + " separations (" + std::to_string(n_masked) + " with fewer than " +
            std::to_string(min_pairs) + " pairs), " + std::to_string(n_perm) + " reassignments");
        const double e_mean = np_mean_of(e_mark), p_mean = np_mean_of(p_mark);
        std::vector<Marks> marks;
        for (size_t i = 0; i < size_t(n); i++) {
            const double e = e_mark[i] - e_mean, p = p_mark[i] - p_mean;
            marks.push_back({e, p, e * e, p * p, major[i][0], major[i][1], major[i][2]});
        }
        const std::vector<double> gw = gaussian_weights(smooth);
        const auto smoothed = [&](const std::vector<Marks>& v) {
            Curves c = curves_of(pairs, windows, counts, v, e_mean, min_pairs);
            for (auto& row : c) row = smooth_row(row, gw);
            return c;
        };
        const Curves measured = smoothed(marks);
        // the reassignments: rng.permutation(n), one stream, in order
        NumpyRng rng(seed);
        std::vector<uint32_t> perms;
        perms.reserve(size_t(n_perm * n));
        for (int64_t b = 0; b < n_perm; b++)
            for (const int64_t i : rng.permutation(n)) perms.push_back(uint32_t(i));
        std::vector<Curves> reassigned(static_cast<size_t>(n_perm));
#pragma omp parallel
        {
            std::vector<Marks> v(static_cast<size_t>(n));
#pragma omp for schedule(dynamic, 1)
            for (int64_t b = 0; b < n_perm; b++) {
                for (int64_t i = 0; i < n; i++) v[size_t(i)] = marks[perms[size_t(b * n + i)]];
                reassigned[size_t(b)] = smoothed(v);
            }
        }
        const std::vector<double> q = {band_lo, band_hi};
        TableWriter tw(out);
        // each measured curve and the band of the reassigned ones (curve_with_band)
        const char* const names[kStatistics] = {"ellipticity_correlation", "prolateness_correlation", "marked_M_ellipticity",
                                                "orientation_correlation"};
        for (size_t s = 0; s < kStatistics; s++) {
            std::vector<double> lo(static_cast<size_t>(n_eval)), hi(static_cast<size_t>(n_eval)), col(static_cast<size_t>(n_perm));
            for (size_t k = 0; k < size_t(n_eval); k++) {
                for (size_t b = 0; b < size_t(n_perm); b++) col[b] = reassigned[b][s][k];
                const std::vector<double> pc = np_nanpercentiles(col, q);
                lo[k] = pc[0];
                hi[k] = pc[1];
            }
            const std::string name = names[s];
            tw.f64(name, measured[s]);
            tw.f64(name + "_lo", lo);
            tw.f64(name + "_hi", hi);
        }
        tw.f64("r", windows.r);
        tw.i64("pairs", counts);
        if (!counts.empty()) {                  // the summary's pairs per window: min, int(np.median), max
            std::vector<double> c(counts.begin(), counts.end());
            tw.attr("pairs_min", *std::min_element(counts.begin(), counts.end()));
            tw.attr("pairs_max", *std::max_element(counts.begin(), counts.end()));
            tw.attr("pairs_median", int64_t(np_median(c)));
        }
        tw.attr("format", kFormat);
        tw.attr("output", in.root);
        tw.attr("catalogue", cr.file);
        tw.attr("rules", rules_name(o));
        tw.attr("redshift", in.redshift);
        tw.attr("method", in.method);
        tw.attr("prefix", in.prefix);
        tw.attr("box_mpc", box);
        tw.attr("max_sep", r_max);
        tw.attr("n_voids", n);
        tw.attr("n_pairs", n_pairs);
        tw.attr("n_masked", n_masked);
        tw.attr("min_pairs", min_pairs);
        tw.attr("permutations", n_perm);
        tw.attr("seed", int64_t(seed));
        tw.attr("band_lo", band_lo);
        tw.attr("band_hi", band_hi);
        tw.attr("smooth", smooth);
        tw.attr("e_mean", e_mean);
        tw.attr("e_std", np_std(e_mark, 0));
        tw.attr("p_mean", p_mean);
        tw.attr("p_std", np_std(p_mark, 0));
        tw.close();
        say("lamina correlation: -> " + out);
        return 0;
    } catch (const std::exception& e) {
        say(std::string("lamina correlation: ") + e.what());
        return 1;
    }
}

}  // namespace lamina
