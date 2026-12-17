// lamina correlation: the marked correlations of the void catalogue's shapes with separation, with the Python script
// (plot_marked_correlation_BBKS) as the reference. The sample is the catalogue's voids with valid BBKS shape marks
// (e >= 0, |p| <= e); over the pair separations (periodic, the nearest image) it measures, in N_EVAL windows that
// widen with separation, the Pearson correlation of the two voids' ellipticity e and prolateness p, the marked
// correlation M(r) = <e_i e_j> / <e>^2 and the orientation correlation 2 <|cos|> - 1 of the major axes, each smoothed
// over the windows, with the central band of the same statistic over random reassignments of the marks to the voids
// (numpy's default_rng(seed).permutation, draw for draw). numpy's arithmetic throughout (pairwise sums, two-pass
// standard deviations, scipy's gaussian_filter1d 'nearest', nanpercentile), so the curves agree with Python's to the
// rounding of the major axes' dot products (a BLAS product in Python). One HDF5 table.
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <omp.h>

#include "cli.h"
#include "grid_input.h"
#include "ndfilter.h"
#include "npstats.h"
#include "numpy_ops.h"
#include "table_io.h"
#include "tools.h"
#include "util.h"
#include "void_source.h"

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

// plot_marked_correlation_BBKS.smooth_rows for one curve: the finite values smoothed over their own weight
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

// np.std (ddof 0) of a run, numpy's two passes
double std_of(const double* a, int64_t m, std::vector<double>& work) {
    const double mu = pairwise_sum<double>(a, m) / double(m);
    work.resize(size_t(m));
    for (int64_t t = 0; t < m; t++) {
        const double x = a[t] - mu;
        work[size_t(t)] = x * x;
    }
    return std::sqrt(pairwise_sum<double>(work.data(), m) / double(m));
}

struct Scratch {
    std::vector<double> a, b, c, w;
};

// The statistics of one row in every window (NaN where a window holds fewer than min_pairs pairs).
// pearson: the marks' Pearson correlation over the pairs (pearson_curves)
std::vector<double> pearson(const std::vector<double>& mark, const std::vector<int64_t>& ii, const std::vector<int64_t>& jj,
                            const std::vector<std::vector<int64_t>>& members, int64_t min_pairs, Scratch& s) {
    std::vector<double> out(members.size(), kNaN);
    for (size_t k = 0; k < members.size(); k++) {
        const std::vector<int64_t>& idx = members[k];
        const int64_t m = int64_t(idx.size());
        if (m < min_pairs) continue;
        s.a.resize(size_t(m));
        s.b.resize(size_t(m));
        s.c.resize(size_t(m));
        for (int64_t t = 0; t < m; t++) {
            s.a[size_t(t)] = mark[size_t(ii[size_t(idx[size_t(t)])])];
            s.b[size_t(t)] = mark[size_t(jj[size_t(idx[size_t(t)])])];
        }
        const double ma = pairwise_sum<double>(s.a.data(), m) / double(m), mb = pairwise_sum<double>(s.b.data(), m) / double(m);
        for (int64_t t = 0; t < m; t++) {
            s.a[size_t(t)] = s.a[size_t(t)] - ma;
            s.b[size_t(t)] = s.b[size_t(t)] - mb;
        }
        const double si = std_of(s.a.data(), m, s.w), sj = std_of(s.b.data(), m, s.w);
        for (int64_t t = 0; t < m; t++) s.c[size_t(t)] = s.a[size_t(t)] * s.b[size_t(t)];
        const double cov = pairwise_sum<double>(s.c.data(), m) / double(m);
        if (si > 1e-10 && sj > 1e-10) out[k] = std::clamp(cov / (si * sj), -1.0, 1.0);
    }
    return out;
}

// mcf: <m_i m_j> / <m>^2 over the pairs (mcf_curves)
std::vector<double> mcf(const std::vector<double>& mark, const std::vector<int64_t>& ii, const std::vector<int64_t>& jj,
                        const std::vector<std::vector<int64_t>>& members, int64_t min_pairs, Scratch& s) {
    std::vector<double> out(members.size(), kNaN);
    const double mbar = np_mean_of(mark), mbar2 = mbar * mbar;
    for (size_t k = 0; k < members.size(); k++) {
        const std::vector<int64_t>& idx = members[k];
        const int64_t m = int64_t(idx.size());
        if (m < min_pairs) continue;
        s.c.resize(size_t(m));
        for (int64_t t = 0; t < m; t++)
            s.c[size_t(t)] = mark[size_t(ii[size_t(idx[size_t(t)])])] * mark[size_t(jj[size_t(idx[size_t(t)])])];
        out[k] = (pairwise_sum<double>(s.c.data(), m) / double(m)) / mbar2;
    }
    return out;
}

// alignment: 2 <A[P_i, P_j]> - 1 over the pairs, A the major axes' |cos| (alignment_curves)
std::vector<double> alignment(const std::vector<int64_t>& perm, const std::vector<double>& A, int64_t n,
                              const std::vector<int64_t>& ii, const std::vector<int64_t>& jj,
                              const std::vector<std::vector<int64_t>>& members, int64_t min_pairs, Scratch& s) {
    std::vector<double> out(members.size(), kNaN);
    for (size_t k = 0; k < members.size(); k++) {
        const std::vector<int64_t>& idx = members[k];
        const int64_t m = int64_t(idx.size());
        if (m < min_pairs) continue;
        s.c.resize(size_t(m));
        for (int64_t t = 0; t < m; t++) {
            const int64_t p = idx[size_t(t)];
            s.c[size_t(t)] = A[size_t(perm[size_t(ii[size_t(p)])] * n + perm[size_t(jj[size_t(p)])])];
        }
        out[k] = 2.0 * (pairwise_sum<double>(s.c.data(), m) / double(m)) - 1.0;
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
        "The marked correlations of the catalogue's void shapes with separation (plot_marked_correlation_BBKS): the "
        "Pearson correlation of the BBKS ellipticity and prolateness of void pairs, the marked correlation M(r) of the "
        "ellipticity and the orientation correlation of the major axes, in windows that widen with separation, each "
        "with the central band of the same curve over random reassignments of the marks.\n\nOptions");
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
        // the pairs (pair_geometry): i < j, row by row; the nearest image's separation
        std::vector<int64_t> ii, jj;
        std::vector<double> dist;
        ii.reserve(size_t(n * (n - 1) / 2));
        jj.reserve(ii.capacity());
        dist.reserve(ii.capacity());
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = i + 1; j < n; j++) {
                std::array<double, 3> d{};
                for (int a = 0; a < 3; a++) {
                    d[size_t(a)] = P[size_t(j)][size_t(a)] - P[size_t(i)][size_t(a)];
                    d[size_t(a)] = d[size_t(a)] - box * std::nearbyint(d[size_t(a)] / box);
                }
                ii.push_back(i);
                jj.push_back(j);
                dist.push_back(std::sqrt((d[0] * d[0] + d[1] * d[1]) + d[2] * d[2]));
            }
        // the windows (build_windows): np.linspace(0, r_max, n_eval), each w0 (1 + r / r_max) wide, w0 = r_max / 8
        const double r_max = max_sep > 0 ? max_sep : std::pow(3.0, 0.5) / 2 * box;
        const double step = r_max / double(n_eval - 1);
        std::vector<double> r_eval(static_cast<size_t>(n_eval));
        for (int64_t k = 0; k < n_eval; k++) r_eval[size_t(k)] = double(k) * step + 0.0;
        r_eval.back() = r_max;
        const double w0 = r_max / 8.0;
        std::vector<std::vector<int64_t>> members(static_cast<size_t>(n_eval));
        std::vector<int64_t> counts(static_cast<size_t>(n_eval));
        int64_t n_masked = 0;
        for (int64_t k = 0; k < n_eval; k++) {
            const double r = r_eval[size_t(k)], w = w0 * (1.0 + r / r_max);
            const double lo = std::max(0.0, r - w / 2), hi = std::min(r_max, r + w / 2);
            for (size_t q = 0; q < dist.size(); q++)
                if (dist[q] >= lo && dist[q] <= hi) members[size_t(k)].push_back(int64_t(q));
            counts[size_t(k)] = int64_t(members[size_t(k)].size());
            n_masked += counts[size_t(k)] < min_pairs;
        }
        say("lamina correlation: " + std::to_string(n) + " voids, " + std::to_string(dist.size()) + " pairs, " +
            std::to_string(n_eval) + " separations (" + std::to_string(n_masked) + " with fewer than " +
            std::to_string(min_pairs) + " pairs), " + std::to_string(n_perm) + " reassignments");
        // the reassignments: rng.permutation(n), one stream, in order
        NumpyRng rng(seed);
        std::vector<std::vector<int64_t>> perms(static_cast<size_t>(n_perm));
        for (auto& pr : perms) pr = rng.permutation(n);
        // the major axes' |cos| for every pair of voids (np.abs(major @ major.T))
        std::vector<double> A(static_cast<size_t>(n * n));
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++) {
                const auto& a = major[size_t(i)];
                const auto& b = major[size_t(j)];
                A[size_t(i * n + j)] = std::fabs((a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]);
            }
        const std::vector<double> gw = gaussian_weights(smooth);
        const std::vector<double> q = {band_lo, band_hi};
        std::vector<int64_t> identity(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; i++) identity[size_t(i)] = i;
        TableWriter tw(out);
        // one statistic: the data's curve and the band of the reassigned ones, each smoothed (curve_with_band)
        auto statistic = [&](const std::string& name, auto&& curve_of) {
            Scratch s0;
            const std::vector<double> curve = smooth_row(curve_of(identity, s0), gw);
            std::vector<std::vector<double>> rows(static_cast<size_t>(n_perm));
#pragma omp parallel
            {
                Scratch s;
#pragma omp for schedule(dynamic, 4)
                for (int64_t b = 0; b < n_perm; b++) rows[size_t(b)] = smooth_row(curve_of(perms[size_t(b)], s), gw);
            }
            std::vector<double> lo(static_cast<size_t>(n_eval)), hi(static_cast<size_t>(n_eval)), col(static_cast<size_t>(n_perm));
            for (int64_t k = 0; k < n_eval; k++) {
                for (int64_t b = 0; b < n_perm; b++) col[size_t(b)] = rows[size_t(b)][size_t(k)];
                const std::vector<double> pc = np_nanpercentiles(col, q);
                lo[size_t(k)] = pc[0];
                hi[size_t(k)] = pc[1];
            }
            tw.f64(name, curve);
            tw.f64(name + "_lo", lo);
            tw.f64(name + "_hi", hi);
        };
        auto permuted = [&](const std::vector<double>& mark, const std::vector<int64_t>& perm) {
            std::vector<double> m(static_cast<size_t>(n));
            for (int64_t t = 0; t < n; t++) m[size_t(t)] = mark[size_t(perm[size_t(t)])];
            return m;
        };
        statistic("ellipticity_correlation", [&](const std::vector<int64_t>& perm, Scratch& s) {
            return pearson(permuted(e_mark, perm), ii, jj, members, min_pairs, s);
        });
        statistic("prolateness_correlation", [&](const std::vector<int64_t>& perm, Scratch& s) {
            return pearson(permuted(p_mark, perm), ii, jj, members, min_pairs, s);
        });
        statistic("marked_M_ellipticity", [&](const std::vector<int64_t>& perm, Scratch& s) {
            return mcf(permuted(e_mark, perm), ii, jj, members, min_pairs, s);
        });
        statistic("orientation_correlation", [&](const std::vector<int64_t>& perm, Scratch& s) {
            return alignment(perm, A, n, ii, jj, members, min_pairs, s);
        });
        tw.f64("r", r_eval);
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
        tw.attr("rules", o.python ? "python" : "default");
        tw.attr("redshift", in.redshift);
        tw.attr("method", in.method);
        tw.attr("prefix", in.prefix);
        tw.attr("box_mpc", box);
        tw.attr("max_sep", r_max);
        tw.attr("n_voids", n);
        tw.attr("n_pairs", int64_t(dist.size()));
        tw.attr("n_masked", n_masked);
        tw.attr("min_pairs", min_pairs);
        tw.attr("permutations", n_perm);
        tw.attr("seed", int64_t(seed));
        tw.attr("band_lo", band_lo);
        tw.attr("band_hi", band_hi);
        tw.attr("smooth", smooth);
        tw.attr("e_mean", np_mean_of(e_mark));
        tw.attr("e_std", np_std(e_mark, 0));
        tw.attr("p_mean", np_mean_of(p_mark));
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
