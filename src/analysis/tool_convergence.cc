// lamina convergence: are the void statistics properties of the voids, or of the grid and the estimator? As
// plot_void_convergence.py measured them (dtfelib/convergence.py): the catalogue of one output against the catalogues of
// its density averaged over f^3 blocks at the same smoothing in Mpc, matched void by void (the nearest centre within
// --match-sigma smoothing lengths, periodic, and whether the match is mutual), with the R_v of the distinct voids and
// the stacked density (and radial velocity) profile of the voids with R_v in one range at every grid; and, with --pair,
// one output's catalogue against another's (PS-DTFE against DTFE) at the same grid. One HDF5 table (-o); the script
// only draws.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <omp.h>

#include "abundance.h"
#include "cli.h"
#include "fieldset.h"
#include "grid_input.h"
#include "npstats.h"
#include "spectral.h"
#include "table_io.h"
#include "theory.h"
#include "tools.h"
#include "util.h"
#include "void_source.h"
#include "void_stats.h"

namespace lamina {

namespace {

namespace po = boost::program_options;
namespace fs = std::filesystem;

void say(const std::string& s) { std::cerr << s << std::endl; }

std::string gfmt(double v, int digits = 6) {
    char b[64];
    std::snprintf(b, sizeof b, "%.*g", digits, v);
    return b;
}

// convergence.block_average: the mean over f^3 blocks (summed in double, as numpy's float64 mean), as float32
Grid<float> block_average(const Grid<float>& g, int f) {
    const int64_t n = g.n0, m = n / f;
    Grid<float> out(3, m, m, m);
    const double cnt = double(f) * f * f;
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < m; i++)
        for (int64_t j = 0; j < m; j++)
            for (int64_t k = 0; k < m; k++) {
                double s = 0.0;
                for (int a = 0; a < f; a++)
                    for (int b = 0; b < f; b++)
                        for (int c = 0; c < f; c++) s += double(g(i * f + a, j * f + b, k * f + c));
                out(i, j, k) = float(s / cnt);
            }
    return out;
}

// convergence.block_average_velocity: the coarse cell's velocity as a coarser run of the same deposit gives it
// (volume: the plain block mean; mass: the mass-weighted block mean, the plain one where a block holds no mass)
VecGrid block_average_velocity(const VecGrid& v, const Grid<float>& rho, int f, const std::string& weighting) {
    const int64_t n = v.n, m = n / f;
    VecGrid out;
    out.n = m;
    out.v.assign(size_t(m * m * m * 3), 0.0f);
    const double cnt = double(f) * f * f;
    const bool mass = weighting == "mass";
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < m; i++)
        for (int64_t j = 0; j < m; j++)
            for (int64_t k = 0; k < m; k++) {
                double plain[3] = {0, 0, 0}, mom[3] = {0, 0, 0}, ms = 0.0;
                for (int a = 0; a < f; a++)
                    for (int b = 0; b < f; b++)
                        for (int c = 0; c < f; c++) {
                            const float* x = v.at(i * f + a, j * f + b, k * f + c);
                            const float r = rho(i * f + a, j * f + b, k * f + c);
                            for (int d = 0; d < 3; d++) {
                                plain[d] += double(x[d]);
                                mom[d] += double(float(x[d] * r));
                            }
                            ms += double(r);
                        }
                float* o = &out.v[size_t(((i * m + j) * m + k) * 3)];
                const double mf = double(float(ms / cnt));
                for (int d = 0; d < 3; d++) {
                    const float pl = float(plain[d] / cnt);
                    if (!mass) {
                        o[d] = pl;
                        continue;
                    }
                    const double mo = double(float(mom[d] / cnt));
                    o[d] = mf > 0 ? float(mo / mf) : pl;
                }
            }
    return out;
}

// convergence.distinct_rows: well resolved, with a crossing R_v, distinct
std::vector<int64_t> distinct_rows(const VoidCatalogue& cat) {
    const std::vector<double> r = r_v_mpc_of(cat, "crossing");
    std::vector<uint8_t> sel(cat.size());
    for (size_t i = 0; i < sel.size(); i++) sel[i] = cat.well_resolved[i] && std::isfinite(r[i]);
    const std::vector<uint8_t> keep = distinct_mask(cat, sel);
    std::vector<int64_t> rows;
    for (size_t i = 0; i < keep.size(); i++)
        if (keep[i]) rows.push_back(int64_t(i));
    return rows;
}

std::vector<std::array<double, 3>> centres_frac(const VoidCatalogue& cat, const std::vector<int64_t>& rows) {
    const double n = double(cat.frame.n);
    std::vector<std::array<double, 3>> c(rows.size());
    for (size_t t = 0; t < rows.size(); t++)
        for (int a = 0; a < 3; a++) c[t][size_t(a)] = (double(cat.coords[size_t(rows[t])][size_t(a)]) + 0.5) / n;
    return c;
}

// voids.match_catalog_void over the centres 'cs': the nearest (periodic, minimum image) to 'c', np.argmin's first on
// a tie, and its distance in box units (np.linalg.norm: (x^2 + y^2) + z^2)
std::pair<int64_t, double> nearest(const std::vector<std::array<double, 3>>& cs, const std::array<double, 3>& c) {
    int64_t best = -1;
    double bd = INFINITY;
    for (size_t i = 0; i < cs.size(); i++) {
        double d[3];
        for (int a = 0; a < 3; a++) {
            const double x = cs[i][size_t(a)] - c[size_t(a)];
            d[a] = x - std::nearbyint(x);
        }
        const double r = std::sqrt((d[0] * d[0] + d[1] * d[1]) + d[2] * d[2]);
        if (r < bd || best < 0) {
            bd = r;
            best = int64_t(i);
        }
    }
    return {best, bd};
}

struct Match {
    std::vector<int64_t> ref, test, test_rows;
    std::vector<double> dist_mpc, r_v_ref, r_v_test, delta_ref, delta_test;
    std::vector<uint8_t> mutual, test_matched;
    double max_dist_mpc = NAN;
};

// convergence.match: each reference void (ref_rows) to the nearest test void (test_rows) within max_dist_mpc
Match match(const VoidCatalogue& ref, const std::vector<int64_t>& ref_rows, const VoidCatalogue& test,
            const std::vector<int64_t>& test_rows, double box_mpc, double max_dist_mpc) {
    Match m;
    const size_t nr = ref_rows.size(), nt = test_rows.size();
    m.ref = ref_rows;
    m.test.assign(nr, -1);
    m.dist_mpc.assign(nr, NAN);
    m.mutual.assign(nr, 0);
    m.test_rows = test_rows;
    m.test_matched.assign(nt, 0);
    m.max_dist_mpc = max_dist_mpc;
    const std::vector<double> r_ref = r_v_mpc_of(ref, "crossing"), r_test = r_v_mpc_of(test, "crossing");
    m.r_v_ref.resize(nr);
    m.delta_ref.resize(nr);
    for (size_t i = 0; i < nr; i++) {
        m.r_v_ref[i] = r_ref[size_t(ref_rows[i])];
        m.delta_ref[i] = double(ref.delta_values[size_t(ref_rows[i])]);
    }
    m.r_v_test.assign(nr, NAN);
    m.delta_test.assign(nr, NAN);
    if (!nr || !nt) return m;
    const double lim = max_dist_mpc / box_mpc;
    const auto c_ref = centres_frac(ref, ref_rows), c_test = centres_frac(test, test_rows);
    for (size_t i = 0; i < nr; i++) {
        const auto [j, d] = nearest(c_test, c_ref[i]);
        m.dist_mpc[i] = d * box_mpc;
        if (!(d <= lim)) continue;
        m.test[i] = test_rows[size_t(j)];
        m.test_matched[size_t(j)] = 1;
        m.r_v_test[i] = r_test[size_t(test_rows[size_t(j)])];
        m.delta_test[i] = double(test.delta_values[size_t(test_rows[size_t(j)])]);
        m.mutual[i] = nearest(c_ref, c_test[size_t(j)]).first == int64_t(i);
    }
    return m;
}

// convergence.match_summary
struct Summary {
    int64_t n_ref = 0, n_test = 0, n_matched = 0, n_mutual = 0;
    double frac_ref_unmatched = NAN, frac_test_unmatched = NAN, offset_med_mpc = NAN, offset_med_sigma = NAN,
           delta_diff_med = NAN;
    std::vector<double> ratio_pct{NAN, NAN, NAN};
};

Summary summarise(const Match& m, double sigma_mpc) {
    Summary s;
    s.n_ref = int64_t(m.test.size());
    s.n_test = int64_t(m.test_matched.size());
    std::vector<double> ratio, off, dd;
    int64_t tm = 0;
    for (size_t i = 0; i < m.test.size(); i++) {
        s.n_mutual += m.mutual[i];
        if (m.test[i] < 0) continue;
        s.n_matched++;
        const double r = m.r_v_test[i] / m.r_v_ref[i];
        if (std::isfinite(r)) ratio.push_back(r);
        off.push_back(m.dist_mpc[i]);
        const double d = m.delta_test[i] - m.delta_ref[i];
        if (!std::isnan(d)) dd.push_back(d);
    }
    for (auto x : m.test_matched) tm += x;
    if (s.n_ref) s.frac_ref_unmatched = 1.0 - double(s.n_matched) / double(s.n_ref);
    if (s.n_test) s.frac_test_unmatched = 1.0 - double(tm) / double(s.n_test);
    if (!ratio.empty()) s.ratio_pct = np_percentiles(ratio, {16.0, 50.0, 84.0});
    if (!off.empty()) {
        s.offset_med_mpc = np_median(off);
        s.offset_med_sigma = s.offset_med_mpc / sigma_mpc;
    }
    if (s.n_matched && !dd.empty()) s.delta_diff_med = np_median(dd);
    return s;
}

// dn/dlnR_v of a radius sample in the figure's bins (0.3 - 30 sigma, 15 bins): '<pre>dn_dlnr', its error, the counts
void write_dn(TableWriter& tw, const std::string& pre, const std::vector<double>& r, double box,
              const std::vector<double>& edges) {
    const Abundance a = void_dn_dlnr(r, box, edges);
    tw.f64(pre + "dn_dlnr", a.n);
    tw.f64(pre + "dn_dlnr_err", a.err);
    tw.i64(pre + "dn_count", a.count);
}

// the figure's dn/dlnR bins for the smoothing length
std::vector<double> dn_edges(double sigma) { return theory::geomspace(0.3 * sigma, 30.0 * sigma, 16); }

// np.median of the values (NaN for none), as the summary quotes it
double median_or_nan(std::vector<double> v) { return v.empty() ? NAN : np_median(v); }

// the peak of a stacked mean profile (np.nanmax and the bin of np.nanargmax): NaNs when it is all NaN
std::pair<double, double> peak_of(const std::vector<double>& mean, const std::vector<double>& bins) {
    double best = NAN, at = NAN;
    for (size_t i = 0; i < mean.size() && i < bins.size(); i++)
        if (!std::isnan(mean[i]) && (std::isnan(best) || mean[i] > best)) best = mean[i], at = bins[i];
    return {best, at};
}

void write_match(TableWriter& tw, const std::string& pre, const Match& m, const Summary& s) {
    tw.attr(pre + "max_dist_mpc", m.max_dist_mpc);
    {   // R_v(test) / R_v(ref) of each reference void, NaN where unmatched (the figure and the void-by-void table)
        std::vector<double> ratio(m.ref.size(), NAN);
        for (size_t i = 0; i < m.ref.size(); i++)
            if (m.test[i] >= 0) ratio[i] = m.r_v_test[i] / m.r_v_ref[i];
        tw.f64(pre + "ratio", ratio);
    }
    tw.i64(pre + "ref", m.ref);
    tw.i64(pre + "test", m.test);
    tw.i64(pre + "test_rows", m.test_rows);
    tw.f64(pre + "dist_mpc", m.dist_mpc);
    tw.u8(pre + "mutual", m.mutual);
    tw.u8(pre + "test_matched", m.test_matched);
    tw.f64(pre + "r_v_ref", m.r_v_ref);
    tw.f64(pre + "r_v_test", m.r_v_test);
    tw.f64(pre + "delta_ref", m.delta_ref);
    tw.f64(pre + "delta_test", m.delta_test);
    tw.attr(pre + "n_ref", s.n_ref);
    tw.attr(pre + "n_test", s.n_test);
    tw.attr(pre + "n_matched", s.n_matched);
    tw.attr(pre + "n_mutual", s.n_mutual);
    tw.attr(pre + "frac_ref_unmatched", s.frac_ref_unmatched);
    tw.attr(pre + "frac_test_unmatched", s.frac_test_unmatched);
    tw.f64(pre + "ratio_pct", s.ratio_pct);
    tw.attr(pre + "offset_med_mpc", s.offset_med_mpc);
    tw.attr(pre + "offset_med_sigma", s.offset_med_sigma);
    tw.attr(pre + "delta_diff_med", s.delta_diff_med);
}

void write_frame(TableWriter& tw, const OutputInput& in, const CatalogueResult& cr, const CatalogueOptions& o,
                 double sigma) {
    tw.attr("output", in.root);
    tw.attr("catalogue", cr.file);
    tw.attr("rules", o.python ? "python" : "default");
    tw.attr("gate", o.gate);
    tw.attr("sigma_mpc", sigma);
    tw.attr("sigma_cells", cr.cat.settings.sigma_cells);
    tw.attr("cell_mpc", cr.cat.frame.cell_mpc);
    tw.attr("box_mpc", cr.cat.frame.box_mpc());
    tw.attr("n_grid", cr.cat.frame.n);
    tw.attr("redshift", in.redshift);
    tw.attr("method", in.method);
    tw.attr("prefix", in.prefix);
    tw.attr("snap", in.snap);
}

// the catalogue of 'in' at the full grid unless --coarsen says otherwise (the convergence's native level)
CatalogueResult native_catalogue(const OutputInput& in, CatalogueOptions o) {
    if (o.coarsen <= 0) o.coarsen = 1;
    return catalogue_for(in, o, "lamina convergence", say);
}

}  // namespace

int run_convergence(int argc, char** argv) {
    std::string path, out, estimator, pair;
    double box_mpc = 0, match_sigma = 1.0;
    std::vector<int> factors{2, 4};
    std::vector<double> rv_range{2.5, 5.0};
    int points = 400, n_boot = 200, threads = 0;
    bool no_velocity = false;
    CatalogueOptions o;
    InputOverrides ov;
    po::options_description opts(
        "lamina convergence <output> -o <table.h5> [options]\n"
        "lamina convergence <output> --pair <other output> -o <table.h5> [--match-sigma K]\n\n"
        "The void catalogue of one output against the catalogues of its density averaged over f^3 blocks (--factors) at "
        "the same smoothing in Mpc, matched void by void: each distinct void of the full grid to the nearest distinct "
        "void of the coarser one within --match-sigma smoothing lengths (periodic; mutual when that one's nearest is it "
        "back), the R_v ratio and centre offset of the matched voids, the unmatched fractions both ways, the distinct "
        "voids' R_v at every grid and the stacked rho/rho_bar (and radial velocity, block-averaged as the run deposited "
        "it) of the voids with R_v in --rv-range. --pair matches the output's catalogue to another output's at the same "
        "grid (PS-DTFE against DTFE) instead.\n\nOptions");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("factors", po::value(&factors)->multitoken(), "the block sizes the density is averaged over (default 2 4)")
        ("match-sigma", po::value(&match_sigma), "the match radius in smoothing lengths (default 1)")
        ("rv-range", po::value(&rv_range)->multitoken(), "LO HI: the stacks' R_v range in smoothing lengths (default 2.5 5)")
        ("points", po::value(&points), "points per profile shell (default 400)")
        ("n-boot", po::value(&n_boot), "bootstrap resamples of the stacks (default 200)")
        ("no-velocity", po::bool_switch(&no_velocity), "leave the velocity grid out (no v_r stacks)")
        ("pair", po::value(&pair), "OUTPUT: match against this output's catalogue (a snapshot folder: its DTFE grids)")
        ("threads", po::value(&threads), "threads (default: all cores)");
    add_catalogue_options(opts, o, ov, estimator, box_mpc);
    po::options_description hidden;
    hidden.add_options()("path", po::value(&path));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("convergence", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (out.empty() || path.empty()) {
        say("lamina convergence: give the output and -o <table.h5> ('lamina convergence --help')");
        return 2;
    }
    if (!(match_sigma > 0)) return say("lamina convergence: --match-sigma must be positive"), 2;
    if (rv_range.size() != 2 || !(rv_range[1] > rv_range[0]) || !(rv_range[0] >= 0))
        return say("lamina convergence: --rv-range takes two increasing numbers, LO HI in smoothing lengths"), 2;
    for (int f : factors)
        if (f < 2) return say("lamina convergence: --factors must be 2 or more"), 2;
    if (points < 1 || n_boot < 1) return say("lamina convergence: --points and --n-boot must be positive"), 2;
    if (o.smooth_mpc > 0 && o.smooth_cells > 0) return say("lamina convergence: give --smooth-mpc or --smooth-cells, not both"), 2;
    if (!pair.empty() && (vm.count("factors") || vm.count("rv-range") || vm.count("points") || vm.count("n-boot") || no_velocity))
        return say("lamina convergence: --pair matches two catalogues: no --factors, --rv-range, --points, --n-boot or "
                   "--no-velocity"), 2;
    if (threads > 0) omp_set_num_threads(threads);
    fftw_threads(omp_get_max_threads());
    if (box_mpc > 0) ov.box_mpc = box_mpc;
    ov.estimator = estimator;
    try {
        const OutputInput in = find_output(path, ov);
        if (in.dim != 3 || !in.frame.periodic) {
            say("lamina convergence: " + in.root + ": the convergence needs a periodic 3D box");
            return 1;
        }
        CatalogueResult ref;
        try {
            ref = native_catalogue(in, o);
        } catch (const CatalogueRefused& e) {
            say(std::string("lamina convergence: ") + e.what());
            return 1;
        }
        const VoidCatalogue& rc = ref.cat;
        const int64_t n = rc.frame.n;
        const double box = rc.frame.box_mpc();
        const double sigma = std::max(rc.settings.sigma_cells, 1.0) * rc.frame.cell_mpc;
        const std::vector<int64_t> ref_rows = distinct_rows(rc);

        if (!pair.empty()) {
            // (c) the estimator: this output's catalogue against the other's, at the same grid
            InputOverrides ov2 = ov;
            ov2.estimator = "dtfe";
            const OutputInput in2 = find_output(pair, ov2);
            if (in2.dim != 3 || !in2.frame.periodic) {
                say("lamina convergence: " + in2.root + ": the convergence needs a periodic 3D box");
                return 1;
            }
            CatalogueResult other;
            try {
                other = native_catalogue(in2, o);
            } catch (const CatalogueRefused& e) {
                say(std::string("lamina convergence: ") + e.what());
                return 1;
            }
            if (other.cat.frame.n != n) {
                say("lamina convergence: the grids differ (" + std::to_string(n) + "^3 " + in.root + ", " +
                    std::to_string(other.cat.frame.n) + "^3 " + in2.root + "): no match");
                return 3;
            }
            const std::vector<int64_t> rows = distinct_rows(other.cat);
            const Match m = match(rc, ref_rows, other.cat, rows, box, match_sigma * sigma);
            const Summary s = summarise(m, sigma);
            const std::vector<double> r_other = r_v_mpc_of(other.cat, "crossing");
            std::vector<double> r_v_other, pos;
            for (int64_t r : rows) r_v_other.push_back(r_other[size_t(r)]);
            for (int64_t r : ref_rows)
                for (int a = 0; a < 3; a++) pos.push_back(double(rc.coords[size_t(r)][size_t(a)]) * rc.frame.cell_mpc);
            TableWriter tw(out);
            tw.attr("format", "lamina-void-convergence-pair-1");
            write_frame(tw, in, ref, o, sigma);
            tw.attr("pair_output", in2.root);
            tw.attr("pair_catalogue", other.file);
            tw.attr("pair_method", in2.method);
            tw.attr("pair_prefix", in2.prefix);
            tw.attr("match_sigma", match_sigma);
            write_match(tw, "", m, s);
            tw.f64("r_v_pair", r_v_other);
            tw.f64("dn_edges_mpc", dn_edges(sigma));
            write_dn(tw, "ref_", m.r_v_ref, box, dn_edges(sigma));
            write_dn(tw, "pair_", r_v_other, box, dn_edges(sigma));
            tw.f64("pos_ref_mpc", pos, {hsize_t(ref_rows.size()), 3});
            tw.close();
            say("lamina convergence: " + std::to_string(s.n_ref) + " distinct voids of " + in.root + " against " +
                std::to_string(s.n_test) + " of " + in2.root + ": " + std::to_string(s.n_matched) + " matched (" +
                std::to_string(s.n_mutual) + " mutual), R_v ratio " + gfmt(s.ratio_pct[1], 4) + " -> " + out);
            return 0;
        }

        // (a) the grid: the full grid and its block averages
        const double lo = rv_range[0] * sigma, hi = rv_range[1] * sigma;
        Grid<float> rho = read_density(in, int(in.n / n));
        const bool has_vel = !no_velocity && !in.field_path("velocity").empty();
        VecGrid vel = has_vel ? read_velocity(in, int(in.n / n)) : VecGrid{};
        const auto [weighting, why] = run_velocity_weighting(in.method, in.root + ".runlog");
        if (has_vel) say("lamina convergence: velocity: " + weighting + "-weighted block means (" + why + ")");
        const std::vector<double> bins = default_shell_bins();
        TableWriter tw(out);
        tw.attr("format", "lamina-void-convergence-1");
        write_frame(tw, in, ref, o, sigma);
        tw.attr("match_sigma", match_sigma);
        tw.attr("rv_lo_mpc", lo);
        tw.attr("rv_hi_mpc", hi);
        tw.f64("rv_range_sigma", rv_range);
        tw.attr("points", int64_t(points));
        tw.attr("n_boot", int64_t(n_boot));
        tw.attr("velocity_weighting", has_vel ? weighting : std::string());
        tw.attr("velocity_weighting_why", why);
        tw.f64("bins", bins);
        tw.f64("dn_edges_mpc", dn_edges(sigma));
        std::vector<int64_t> used{1}, skipped;
        for (int f : factors) (n % f ? skipped : used).push_back(f);
        for (int64_t f : skipped) say("lamina convergence: factor " + std::to_string(f) + ": " + std::to_string(n) +
                                      " is not divisible by it, left out");
        tw.i64("factors", used);
        tw.i64("factors_left_out", skipped);
        for (size_t L = 0; L < used.size(); L++) {
            const int f = int(used[L]);
            const std::string pre = "level" + std::to_string(L) + "_";
            CatalogueResult cr;
            if (f == 1) cr = ref;
            else {
                // the block-averaged grid's catalogue at the same sigma in Mpc, its footprint for the sigma in ITS cells
                CatalogueOptions oc = o;
                oc.coarsen = int(in.n / n) * f;
                oc.footprint = 0;
                if (oc.smooth_cells > 0) {
                    oc.smooth_mpc = oc.smooth_cells * (in.frame.cell_mpc * double(in.n / n));
                    oc.smooth_cells = 0;
                }
                try {
                    cr = catalogue_for(in, oc, "lamina convergence", say);
                } catch (const CatalogueRefused& e) {
                    say(std::string("lamina convergence: ") + e.what());
                    return 1;
                }
            }
            const VoidCatalogue& c = cr.cat;
            const int64_t nl = c.frame.n;
            const std::vector<int64_t> rows = f == 1 ? ref_rows : distinct_rows(c);
            const std::vector<double> r_all = r_v_mpc_of(c, "crossing");
            std::vector<double> r_v;
            for (int64_t r : rows) r_v.push_back(r_all[size_t(r)]);
            int64_t n_resolved = 0;
            for (auto w : c.well_resolved) n_resolved += w;
            tw.attr(pre + "n_grid", nl);
            tw.attr(pre + "factor", int64_t(f));
            tw.attr(pre + "catalogue", cr.file);
            tw.attr(pre + "n_minima", int64_t(c.size()));
            tw.attr(pre + "n_resolved", n_resolved);
            tw.attr(pre + "sigma_cells", c.settings.sigma_cells);
            tw.attr(pre + "footprint_cells", int64_t(c.settings.footprint));
            tw.i64(pre + "rows", rows);
            tw.f64(pre + "r_v", r_v);
            tw.attr(pre + "r_v_median", median_or_nan(r_v));
            write_dn(tw, pre, r_v, box, dn_edges(sigma));
            Summary s;
            if (f > 1) {
                const Match m = match(rc, ref_rows, c, rows, box, match_sigma * sigma);
                s = summarise(m, sigma);
                write_match(tw, pre + "match_", m, s);
            }
            // the stacked profile at this grid (convergence.stacked_profile)
            Grid<float> rho_l;
            VecGrid vel_l;
            if (f > 1) {
                rho_l = block_average(rho, f);
                if (has_vel) vel_l = block_average_velocity(vel, rho, f, weighting);
            }
            const Grid<float>& rg = f > 1 ? rho_l : rho;
            const VecGrid* vg = has_vel ? (f > 1 ? &vel_l : &vel) : nullptr;
            ProfileGrids pg;
            pg.density = &rg;
            pg.velocity = vg;
            const double cell = box / double(nl);
            std::vector<double> rc_cells(rows.size());
            for (size_t t = 0; t < rows.size(); t++) rc_cells[t] = r_v[t] / cell;
            const Profiles prof = profile_grids(pg, centres_frac(c, rows), rc_cells, bins, points);
            std::vector<double> r_loc(prof.rows());
            for (size_t t = 0; t < prof.rows(); t++) r_loc[t] = r_v[size_t(prof.index[t])];
            const Stack st = stack_profiles(prof, r_loc, {lo, hi}, n_boot, 0, 5);
            tw.attr(pre + "stack_profiled", int64_t(prof.rows()));
            tw.attr(pre + "stack_dropped", prof.dropped);
            tw.attr(pre + "stack_count", st.count.empty() ? int64_t(0) : st.count[0]);
            const hsize_t nb = bins.size();
            tw.f64(pre + "stack_density_mean", st.density.mean, {1, nb});
            tw.f64(pre + "stack_density_lo", st.density.lo, {1, nb});
            tw.f64(pre + "stack_density_hi", st.density.hi, {1, nb});
            {
                const auto [mx, at] = peak_of(st.density.mean, bins);
                tw.attr(pre + "stack_density_max", mx);
                tw.attr(pre + "stack_density_max_at", at);
            }
            if (st.has_v_r) {
                const auto [mx, at] = peak_of(st.v_r.mean, bins);
                tw.attr(pre + "stack_v_r_max", mx);
                tw.attr(pre + "stack_v_r_max_at", at);
                tw.f64(pre + "stack_v_r_mean", st.v_r.mean, {1, nb});
                tw.f64(pre + "stack_v_r_lo", st.v_r.lo, {1, nb});
                tw.f64(pre + "stack_v_r_hi", st.v_r.hi, {1, nb});
            }
            std::string line = "lamina convergence: " + std::to_string(nl) + "^3" +
                               (f > 1 ? " (x" + std::to_string(f) + ")" : "") + ": " + std::to_string(c.size()) +
                               " minima, " + std::to_string(rows.size()) + " distinct";
            if (f > 1)
                line += "; matched " + std::to_string(s.n_matched) + " (" + std::to_string(s.n_mutual) + " mutual), R_v ratio " +
                        gfmt(s.ratio_pct[1], 4) + ", offset " + gfmt(s.offset_med_sigma, 3) + " sigma";
            say(line);
        }
        tw.attr("n_levels", int64_t(used.size()));
        tw.close();
        say("lamina convergence: -> " + out);
        return 0;
    } catch (const std::exception& e) {
        say(std::string("lamina convergence: ") + e.what());
        return 1;
    }
}

}  // namespace lamina
