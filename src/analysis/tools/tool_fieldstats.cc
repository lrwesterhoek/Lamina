// lamina fieldstats: the numbers the field figure scripts drew from 'lamina fields' and took with numpy and scipy
// before (plot_PDF_CDF, plot_eigenvalues, plot_tidal_correlation; those scripts now only draw):
//   * the critical points' heights nu = (delta - mean) / std per kind (minima, the two kinds of saddle, maxima; float32
//     as the scripts had them): their counts, number densities and shares, the Morse sum, mean / std / median, the
//     200-bin pdf over [-4, 4] with a least-squares Gaussian fit and its curve, the cdf (counting every point, also
//     those below -4, which the old script's cdf left out), the standard normal cdf, and the number density above a
//     threshold;
//   * the 0.5, 50 and 99.5 percentiles of the Hessian's eigenvalues on the three middle slices and of their size;
//   * with --sections, the deep voids on the three middle slices (plot_ellipses_contour_3D): their centres near each
//     slice and where Explore's drawn ellipsoids cut it (the old script drew an ellipse from the two largest Hessian
//     eigenvalues' in-plane eigenvector parts, which is no section of the void);
//   * with --tidal, the alignment of the voids' major and minor axes with the tidal field's stretching and strongest
//     compression axes: |cos theta| per void, its histogram (20 bins, density), mean and spread, and the band of the
//     mean under random pairings (numpy's default_rng(seed).permutation, as the script drew them).
// One HDF5 table. The fields table is built or reused as 'lamina fields' does.
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

#include <omp.h>

#include <boost/json.hpp>

#include "../voids/catalogue_io.h"
#include "../base/cli.h"
#include "../explore/explore_voids.h"
#include "../voids/fields_table.h"
#include "../grids/figstats.h"
#include "../grids/grid_input.h"
#include "../base/npstats.h"
#include "../base/numpy_ops.h"
#include "../grids/spectral.h"
#include "../base/table_io.h"
#include "tools.h"
#include "../voids/void_source.h"
#include "../voids/void_stats.h"

namespace lamina {

namespace {

constexpr const char* kFormat = "lamina-fieldstats-1";
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

void say(const std::string& s) { std::cerr << s << std::endl; }

// np.mean / np.std / np.median of a float32 array, in float32 as numpy takes them (pairwise float32 sums, each divided
// by the count and rounded to float32; the median the float32 mean of the two middle values)
struct F32Stats {
    double mean = kNaN, std = kNaN, median = kNaN;
};

F32Stats f32_stats(const std::vector<float>& v) {
    F32Stats s;
    const int64_t n = int64_t(v.size());
    if (!n) return s;
    const float m = float(double(pairwise_sum<float, float>(v.data(), n)) / double(n));
    std::vector<float> d(v.size());
    for (size_t i = 0; i < v.size(); i++) {
        const float x = v[i] - m;
        d[i] = x * x;
    }
    const float var = float(double(pairwise_sum<float, float>(d.data(), n)) / double(n));
    std::vector<float> w = v;
    const size_t h = w.size() / 2;
    std::nth_element(w.begin(), w.begin() + std::ptrdiff_t(h), w.end());
    float med = w[h];
    if (w.size() % 2 == 0) {
        const float lo = *std::max_element(w.begin(), w.begin() + std::ptrdiff_t(h));
        med = float(double(lo + med) / 2.0);
    }
    s.mean = double(m);
    s.std = double(std::sqrt(var));
    s.median = double(med);
    return s;
}

std::vector<double> to_f64(const std::vector<float>& v) { return std::vector<double>(v.begin(), v.end()); }

// the unit column 'col' of a 3x3 matrix stored [row * 3 + col]
std::array<double, 3> column(const double* m, int col) {
    std::array<double, 3> c{m[col], m[3 + col], m[6 + col]};
    return c;
}

std::array<double, 3> unit(std::array<double, 3> v) {
    const double nr = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    for (double& x : v) x /= nr;
    return v;
}

double absdot(const std::array<double, 3>& a, const std::array<double, 3>& b) {
    return std::fabs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2]);
}

// what a person asks for
struct Options {
    FieldsRequest r;
    std::string out;
    int threads = 0, permutations = 1000, tolerance = 5;
    bool sections = false;
    int64_t seed = 42;
    std::vector<double> band{2.5, 97.5};
};

po::options_description options_of(Options& o) {
    po::options_description opts(
        "lamina fieldstats <output> -o <table.h5> [options]\n\n"
        "Statistics of the 'lamina fields' table (made if needed): the critical points' heights, the Hessian's eigenvalues on "
        "the middle slices and, with --tidal, how the voids align with the tidal axes.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&o.out), "the table to write (HDF5)")
        ("seed", po::value(&o.seed), "--tidal: the random pairings' seed (numpy default_rng; default 42)")
        ("permutations", po::value(&o.permutations), "--tidal: the random pairings (default 1000)")
        ("band", po::value(&o.band)->multitoken(), "--tidal: the null band's percentiles (default 2.5 97.5)")
        ("sections", po::bool_switch(&o.sections), "also the deep voids on the three middle slices")
        ("tolerance", po::value(&o.tolerance), "--sections: voids within this many cells of the slice (default 5)")
        ("threads", po::value(&o.threads), "threads (default: all cores)");
    o.r.o.whole = true;                    // (how many critical points there are depends on the cells)
    add_fields_options(opts, o.r);
    return opts;
}

// why the options cannot be taken; "" when they can
std::string problem_of(const Options& o) {
    if (o.out.empty() || o.r.path.empty()) return "give the output and -o <table.h5>";
    if (const std::string why = fields_request_problem(o.r); !why.empty()) return why;
    if (o.band.size() != 2 || !(o.band[0] >= 0 && o.band[0] <= o.band[1] && o.band[1] <= 100))
        return "--band takes two percentiles, low then high";
    if (o.permutations < 1) return "--permutations must be at least 1";
    if (o.tolerance < 0) return "--tolerance must not be negative";
    return "";
}

void write_source(TableWriter& tw, const TableReader& ft, const std::string& fields_file, const OutputInput& in, double box,
                  double volume) {
    tw.attr("format", kFormat);
    tw.attr("fields", fields_file);
    for (const char* a : {"sim", "snap", "method", "prefix"}) tw.attr(a, ft.attr_str(a));
    tw.attr("grids", std::filesystem::path(in.root).filename().generic_string());    // 'ps_output': the grid set's name
    tw.attr("redshift", in.redshift);
    tw.attr("box_mpc", box);
    tw.attr("volume_mpc3", volume);
    tw.attr("n_grid", ft.attr_i64("n_grid"));
    tw.attr("cell_mpc", ft.attr_f64("cell_mpc"));
    tw.attr("sigma_cells", ft.attr_f64("sigma_cells"));
    tw.attr("sigma_mpc", ft.attr_f64("sigma_mpc"));
    tw.attr("footprint", ft.attr_i64("footprint"));
    tw.attr("gradient_threshold", ft.attr_f64("gradient_threshold"));
    tw.attr("field_mean", ft.attr_f64("field_mean"));
    tw.attr("field_std", ft.attr_f64("field_std"));
}

// where the heights are counted, in standard deviations
struct Bins {
    std::vector<double> edges = np_linspace(-4.0, 4.0, 201), centres;
    std::vector<double> fine = np_linspace(-4.0, 4.0, 400), thresholds = np_linspace(-4.0, 4.0, 100);
    Bins() {
        for (size_t i = 0; i + 1 < edges.size(); i++) centres.push_back(0.5 * (edges[i] + edges[i + 1]));
    }
};

// the heights of one kind of critical point
struct Heights {
    int64_t n = 0;
    F32Stats nu;
    std::vector<double> pdf, cdf, fit_curve;
    figstats::GaussFit fit;
    std::vector<double> number_density;          // above each threshold, per Mpc^3
};

// 'values': the kind's contrasts. Its heights are float32 as the script took them: (float32(delta) - mean) / std.
Heights heights_of(const std::vector<double>& values, float mean32, float std32, double volume, const Bins& b) {
    Heights out;
    std::vector<float> nu(values.size());
    for (size_t i = 0; i < values.size(); i++) nu[i] = (float(values[i]) - mean32) / std32;
    const std::vector<double> nu64 = to_f64(nu);
    out.n = int64_t(nu.size());
    out.nu = f32_stats(nu);
    // pdf: np.histogram(density=True) over [-4, 4] (zero where nothing falls in), Gaussian fit from the peak
    const std::vector<int64_t> h = figstats::histogram(nu64, b.edges);
    out.pdf.assign(b.centres.size(), 0.0);
    if (out.n) {
        out.pdf = figstats::histogram_density(h, b.edges);
        for (double& v : out.pdf)
            if (!std::isfinite(v)) v = 0.0;
    }
    out.fit = figstats::fit_gaussian(b.centres, out.pdf);
    const figstats::GaussFit& g = out.fit;
    for (const double x : b.fine) {
        const double dx = x - g.mu;
        out.fit_curve.push_back(g.a * std::exp(-dx * dx / (2.0 * g.sigma * g.sigma)));
    }
    // cdf at the right edges: every point at or below, those under -4 included
    int64_t below = 0;
    for (double v : nu64) below += v < b.edges.front();
    int64_t run = below;
    for (const int64_t in_bin : h) {
        run += in_bin;
        out.cdf.push_back(out.n ? double(run) / double(out.n) : 0.0);
    }
    std::vector<double> sorted = nu64;
    std::sort(sorted.begin(), sorted.end());
    for (const double t : b.thresholds)
        out.number_density.push_back(double(sorted.end() - std::upper_bound(sorted.begin(), sorted.end(), t)) / volume);
    return out;
}

// the critical points' heights per kind; returns how many points there are
int64_t write_heights(TableWriter& tw, const TableReader& ft, double volume) {
    const Bins b;
    tw.f64("pdf_edges", b.edges);
    tw.f64("pdf_centres", b.centres);
    tw.f64("fine_x", b.fine);
    tw.f64("threshold_x", b.thresholds);
    std::vector<double> ncdf(b.fine.size());
    for (size_t i = 0; i < b.fine.size(); i++) ncdf[i] = 0.5 * std::erfc(-b.fine[i] / std::sqrt(2.0));
    tw.f64("normal_cdf", ncdf);
    const float mean32 = float(ft.attr_f64("field_mean")), std32 = float(ft.attr_f64("field_std"));
    const std::vector<std::string> kinds{"minima", "saddle1", "saddle2", "maxima"};
    std::vector<int64_t> counts;
    std::vector<double> total_density(b.thresholds.size(), 0.0);
    for (const std::string& name : kinds) {
        const Heights h = heights_of(ft.f64(name + "_values"), mean32, std32, volume, b);
        counts.push_back(h.n);
        tw.attr("n_" + name, h.n);
        tw.attr("density_" + name, double(h.n) / volume);
        tw.attr("nu_mean_" + name, h.nu.mean);
        tw.attr("nu_std_" + name, h.nu.std);
        tw.attr("nu_median_" + name, h.nu.median);
        tw.f64("pdf_" + name, h.pdf);
        tw.f64("fit_" + name, {h.fit.a, h.fit.mu, h.fit.sigma});
        tw.attr("fit_ok_" + name, h.fit.ok);
        tw.f64("fit_curve_" + name, h.fit_curve);
        tw.f64("cdf_" + name, h.cdf);
        for (size_t i = 0; i < total_density.size(); i++) total_density[i] += h.number_density[i];
        tw.f64("number_density_" + name, h.number_density);
    }
    tw.f64("number_density_total", total_density);
    const int64_t total = counts[0] + counts[1] + counts[2] + counts[3];
    tw.attr("n_total", total);
    tw.attr("density_total", double(total) / volume);
    for (size_t k = 0; k < kinds.size(); k++)
        tw.attr("percent_" + kinds[k], total ? 100.0 * double(counts[k]) / double(total) : 0.0);
    const int64_t chi = counts[0] - counts[1] + counts[2] - counts[3];
    tw.attr("chi", chi);
    tw.attr("chi_fraction", total ? std::fabs(double(chi)) / double(total) : kNaN);
    return total;
}

// the Hessian's eigenvalues on the three middle slices (float32, as the script had them): rows lambda1..3, columns the
// 0.5, 50 and 99.5 percentiles and the 99.5 percentile of |lambda|
std::vector<double> eigen_percentiles(const TableReader& ft) {
    std::vector<double> st;
    for (int l = 1; l <= 3; l++) {
        std::vector<double> v, a;
        for (int d = 0; d < 3; d++)
            for (double x : ft.f64("eig" + std::to_string(d) + "_lambda" + std::to_string(l))) {
                const float f = float(x);
                if (std::isfinite(f)) v.push_back(double(f)), a.push_back(double(std::fabs(f)));
            }
        std::vector<double> q{kNaN, kNaN, kNaN};
        double qa = kNaN;
        if (!v.empty()) {
            q = np_percentiles(v, {0.5, 50.0, 99.5});
            qa = np_percentile(a, 99.5);
        }
        st.insert(st.end(), {q[0], q[1], q[2], qa});
    }
    return st;
}

// the deep voids on one middle slice, in its Mpc frame (y up; the angle counter-clockwise, in degrees)
struct Slice {
    double pos = 0;
    std::vector<double> marks, ellipses;
    std::vector<int64_t> mark_rows, ellipse_rows;
    std::array<double, 4> extent{};
};

Slice slice_of(const explore::VoidCatalogue& ec, const VoidCatalogue& cat, const explore::VoidSet& vs, const std::vector<double>& lo,
               int d, int64_t mid, int64_t n, int64_t tolerance) {
    Slice s;
    const std::array<int, 2> rest = explore::rest_axes(d);
    const std::array<double, 2> wlo{lo[size_t(rest[0])], lo[size_t(rest[1])]},
                                whi{wlo[0] + ec.box, wlo[1] + ec.box};
    s.extent = {wlo[0], whi[0], wlo[1], whi[1]};
    s.pos = lo[size_t(d)] + (double(mid) + 0.5) * ec.cell;
    for (size_t k = 0; k < ec.size(); k++) {
        if (!ec.deep[k]) continue;
        int64_t off = cat.coords[k][size_t(d)] - mid;
        if (ec.periodic) off -= n * int64_t(std::llround(double(off) / double(n)));
        if (std::llabs(off) > tolerance) continue;
        s.marks.push_back(ec.centres[k][size_t(rest[0])]);
        s.marks.push_back(ec.centres[k][size_t(rest[1])]);
        s.mark_rows.push_back(int64_t(k));
    }
    const explore::Overlay ov = explore::void_overlay(vs, d, s.pos, rest, wlo, whi, ec.box, ec.box, 0.0, ec.periodic);      // (y down)
    for (const auto& e : ov.ellipses) {
        s.ellipses.insert(s.ellipses.end(), {wlo[0] + e.x, whi[1] - e.y, 2.0 * e.rx, 2.0 * e.ry, -e.angle});
        s.ellipse_rows.push_back(e.k);
    }
    return s;
}

// The deep voids on the middle slices (plot_ellipses_contour_3D): the centres within 'tolerance' cells of each slice, and
// the sections of Explore's drawn ellipsoids (its ellipsoid sample) by the slice's plane, with their periodic copies.
void write_sections(TableWriter& tw, const CatalogueResult& cr, int64_t n, int tolerance) {
    const VoidCatalogue& cat = cr.cat;
    const explore::VoidCatalogue ec =
        explore::read_catalogue(boost::json::parse(outlines_json(cat, cr.src, cr.extrema, 0.0)).as_object());
    const int64_t mid = n / 2;
    std::vector<double> lo(3, 0.0);
    for (size_t a = 0; a < 3 && a < ec.lo.size(); a++) lo[a] = std::isfinite(ec.lo[a]) ? ec.lo[a] : 0.0;
    std::vector<int64_t> rows;
    int64_t n_deep = 0;
    for (size_t k = 0; k < ec.size(); k++) {
        if (ec.shown_ell[k]) rows.push_back(int64_t(k));
        n_deep += ec.deep[k];
    }
    const explore::VoidSet vs = explore::void_set(ec, rows);
    std::vector<double> centres, extent;
    for (int a = 0; a < 3; a++)
        for (int64_t i = 0; i < n; i++) centres.push_back(lo[size_t(a)] + (double(i) + 0.5) * ec.cell);
    tw.f64("cell_centres_mpc", centres, {3, hsize_t(n)});
    for (int d = 0; d < 3; d++) {
        const Slice s = slice_of(ec, cat, vs, lo, d, mid, n, tolerance);
        extent.insert(extent.end(), s.extent.begin(), s.extent.end());
        const std::string sd = std::to_string(d);
        tw.f64("marks" + sd, s.marks, {hsize_t(s.mark_rows.size()), 2});
        tw.i64("mark_rows" + sd, s.mark_rows);
        tw.f64("ellipses" + sd, s.ellipses, {hsize_t(s.ellipse_rows.size()), 5});
        tw.i64("ellipse_rows" + sd, s.ellipse_rows);
        tw.attr("slice_mpc" + sd, s.pos);
    }
    tw.f64("slice_extent_mpc", extent, {3, 4});
    tw.attr("slice_index", mid);
    tw.attr("tolerance_cells", int64_t(tolerance));
    tw.attr("n_catalogue", int64_t(ec.size()));
    tw.attr("n_deep", n_deep);
    tw.attr("n_ellipsoids", int64_t(rows.size()));
}

using Axes = std::vector<std::array<double, 3>>;               // one a void

// the voids' long and short axes and the tidal field's at them
struct Frames {
    Axes major, minor;
    Axes t1, t3;                                 // of the strongest compression, of the stretching
};

Frames frames_of(const VoidCatalogue& cat, const TableReader& ft, const std::string& fields_file) {
    if (!ft.has("tidal_eigenvectors")) throw std::runtime_error(fields_file + " holds no tidal frame");
    const size_t n = cat.size();
    const std::vector<int64_t> tc = ft.i64("tidal_coords");
    bool same = tc.size() == 3 * n;
    for (size_t i = 0; same && i < n; i++)
        for (int a = 0; a < 3; a++) same = same && tc[i * 3 + size_t(a)] == cat.coords[i][size_t(a)];
    if (!same) throw std::runtime_error("the tidal frame was measured at other voids than the catalogue's");
    const std::vector<double> tv = ft.f64("tidal_eigenvectors");
    Frames out;
    for (Axes* a : {&out.major, &out.minor, &out.t1, &out.t3}) a->resize(n);
    for (size_t i = 0; i < n; i++) {
        const auto& ev = cat.eigenvalues[i];
        int imaj = 0, imin = 0;
        for (int a = 1; a < 3; a++) {
            if (std::fabs(ev[size_t(a)]) < std::fabs(ev[size_t(imaj)])) imaj = a;
            if (std::fabs(ev[size_t(a)]) > std::fabs(ev[size_t(imin)])) imin = a;
        }
        out.major[i] = unit(column(cat.eigenvectors[i].data(), imaj));
        out.minor[i] = unit(column(cat.eigenvectors[i].data(), imin));
        out.t1[i] = column(&tv[i * 9], 2);     // the largest eigenvalue: the strongest compression
        out.t3[i] = column(&tv[i * 9], 0);     // the smallest: the stretching axis
    }
    return out;
}

// |cos theta| of each void's axis with the tidal one, and the band of the mean under the random pairings
struct Alignment {
    std::vector<double> cosines, hist;
    double mean = kNaN, sd = kNaN, lo = kNaN, hi = kNaN;
};

Alignment align(const Axes& axes, const Axes& tidal, const std::vector<std::vector<int64_t>>& perms, const std::vector<double>& edges,
                const std::vector<double>& band) {
    const size_t n = axes.size();
    Alignment a;
    for (size_t i = 0; i < n; i++) a.cosines.push_back(std::min(1.0, absdot(axes[i], tidal[i])));
    a.hist.assign(edges.size() - 1, kNaN);
    if (!n) return a;
    a.mean = np_mean(a.cosines.data(), int64_t(n));
    a.sd = np_std(a.cosines, 0);
    a.hist = figstats::histogram_density(figstats::histogram(a.cosines, edges), edges);
    std::vector<double> null_means(perms.size());
#pragma omp parallel for schedule(static)
    for (size_t b = 0; b < perms.size(); b++) {
        std::vector<double> pc(n);
        for (size_t i = 0; i < n; i++) pc[i] = absdot(axes[size_t(perms[b][i])], tidal[i]);
        null_means[b] = np_mean(pc.data(), int64_t(n));
    }
    const std::vector<double> q = np_percentiles(null_means, band);
    a.lo = q[0], a.hi = q[1];
    return a;
}

void write_alignment(TableWriter& tw, const Options& o, const Frames& f) {
    const size_t n = f.major.size();
    // the random pairings: void axes shuffled against the tidal axes (rng.permutation(n), 'permutations' times)
    std::vector<std::vector<int64_t>> perms;
    if (n) {
        NumpyRng rng(static_cast<uint64_t>(o.seed));
        perms.reserve(size_t(o.permutations));
        for (int b = 0; b < o.permutations; b++) perms.push_back(rng.permutation(int64_t(n)));
    }
    tw.attr("n_voids", int64_t(n));
    tw.attr("seed", o.seed);
    tw.attr("permutations", int64_t(o.permutations));
    tw.attr("band_lo", o.band[0]);
    tw.attr("band_hi", o.band[1]);
    const std::vector<double> cos_edges = np_linspace(0.0, 1.0, 21);
    tw.f64("cos_edges", cos_edges);
    for (const auto& [combo, axes, tidal] : {std::tuple{std::string("major_t3"), &f.major, &f.t3},
                                             std::tuple{std::string("minor_t1"), &f.minor, &f.t1}}) {
        const Alignment a = align(*axes, *tidal, perms, cos_edges, o.band);
        tw.f64("cos_" + combo, a.cosines);
        tw.f64("cos_hist_" + combo, a.hist);
        tw.attr("mean_" + combo, a.mean);
        tw.attr("std_" + combo, a.sd);
        tw.attr("null_lo_" + combo, a.lo);
        tw.attr("null_hi_" + combo, a.hi);
        tw.attr("significant_" + combo, bool(n && !(a.lo <= a.mean && a.mean <= a.hi)));
    }
}

void measure_and_write(const Options& o) {
    const FieldsRequest& r = o.r;
    const std::string fields_file = fields_table(r);
    InputOverrides ov = r.ov;
    if (r.box_mpc > 0) ov.box_mpc = r.box_mpc;
    ov.estimator = r.estimator;
    const OutputInput in = find_output(r.path, ov);
    const TableReader ft(fields_file);
    const double box = ft.attr_f64("box_mpc"), volume = std::pow(box, 3.0);   // Python's box**3
    TableWriter tw(o.out);
    write_source(tw, ft, fields_file, in, box, volume);
    const int64_t total = write_heights(tw, ft, volume);
    tw.f64("eigen_percentiles", eigen_percentiles(ft), {3, 4});
    // the catalogue (as lamina fields --tidal took it)
    CatalogueResult cr;
    if (r.tidal || o.sections) {
        CatalogueOptions co = r.o;
        co.no_raw = co.no_extrema = false;
        co.out.clear();
        co.force = false;
        cr = catalogue_for(in, co, "lamina fieldstats, catalogue", say);
    }
    if (o.sections) write_sections(tw, cr, ft.attr_i64("n_grid"), o.tolerance);
    if (r.tidal) write_alignment(tw, o, frames_of(cr.cat, ft, fields_file));
    tw.close();
    say("lamina fieldstats: " + std::to_string(total) + " critical points" +
        (o.sections ? ", the deep voids on the middle slices" : "") +
        (r.tidal ? ", the alignment of the voids with the tidal axes" : "") + " -> " + o.out);
}

}  // namespace

int run_fieldstats(int argc, char** argv) {
    Options o;
    const po::options_description opts = options_of(o);
    po::options_description hidden;
    hidden.add_options()("path", po::value(&o.r.path));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("fieldstats", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (const std::string why = problem_of(o); !why.empty()) return say("lamina fieldstats: " + why), 2;
    if (o.threads > 0) omp_set_num_threads(o.threads);
    fftw_threads(omp_get_max_threads());
    try {
        measure_and_write(o);
        return 0;
    } catch (const std::exception& e) {
        say(std::string("lamina fieldstats: ") + e.what());
        return 1;
    }
}

}  // namespace lamina
