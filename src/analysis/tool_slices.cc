// lamina slices: the three middle slices (index n // 2 normal to each axis) of an output's density, velocity,
// velocity divergence and velocity-shear magnitude, the maps plot_DTFE draws (it loaded the whole cubes and derived
// the mean flow's derivatives itself before). The density in rho/rho_bar (FieldSet.density(units='mean')), smoothed
// with scipy's periodic Gaussian at --smooth cells where the slices need it (the slabs round them: what the whole-cube
// gaussian_filter gives there, each pass in the grid's precision), and unsmoothed as the arrows' weights when the run
// deposited its velocity mass-weighted (io.run_velocity_weighting). The velocity in km/s (the u-units factor applied
// in the grid's precision, as FieldSet.load). The divergence and the 5-component shear of the mean flow for PS-DTFE
// (--ps-gradient mean-field, the default: a face-gradient run's own grids, the files 'lamina meanfield' wrote, else
// derived from the velocity grid by FFT as FieldSet.mean_field), the stored grids otherwise. The shear magnitude
// sqrt(Sxx^2 + Syy^2 + Szz^2 + 2 (Sxy^2 + Sxz^2 + Syz^2)) with Szz = -(Sxx + Syy), in the grid's precision and numpy's
// order. One HDF5 table of n x n planes.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <omp.h>

#include "cli.h"
#include "fieldset.h"
#include "grid.h"
#include "ndfilter.h"
#include "npstats.h"
#include "numpy_ops.h"
#include "meanfield.h"
#include "midslices.h"
#include "spectral.h"
#include "table_io.h"
#include "tools.h"
#include "util.h"

namespace lamina {

namespace {

namespace fs = std::filesystem;
using namespace midslices;

constexpr const char* kFormat = "lamina-slices-1";

void say(const std::string& s) { std::cerr << s << std::endl; }

// The three middle planes of an ncomp-component field, taken plane by plane (axis 0) as it is read: p[0] the plane
// i = p, p[1] the rows j = p of every plane, p[2] the columns k = p; each n x n x ncomp, row-major over the other two
// axes (extract_2d_slice's order).
template <class T>
struct MidPlanes {
    int64_t n = 0, nc = 1, p = 0;
    std::array<std::vector<T>, 3> pl;
    MidPlanes(int64_t n_, int64_t nc_) : n(n_), nc(nc_), p(n_ / 2) {
        for (auto& v : pl) v.assign(size_t(n * n * nc), T(0));
    }
    // plane i of component c (n x n values), or of all components interleaved when c < 0
    void take(int64_t i, const T* plane, int c = -1) {
        const int64_t k0 = c < 0 ? 0 : c, k1 = c < 0 ? nc : c + 1, stride = c < 0 ? nc : 1, off = 0;
        (void)off;
        for (int64_t q = k0; q < k1; q++) {
            const int64_t src = c < 0 ? q : 0;
            if (i == p)
                for (int64_t jk = 0; jk < n * n; jk++) pl[0][size_t(jk * nc + q)] = plane[jk * stride + src];
            for (int64_t k = 0; k < n; k++) pl[1][size_t((i * n + k) * nc + q)] = plane[(p * n + k) * stride + src];
            for (int64_t j = 0; j < n; j++) pl[2][size_t((i * n + j) * nc + q)] = plane[(j * n + p) * stride + src];
        }
    }
    void scale(float fac) {
        if (fac == 1.0f) return;
        for (auto& v : pl)
            for (auto& x : v) x = T(x * T(fac));
    }
};

// Reads an (n, n, n, ncomp) grid file of T plane by plane into 'sink(i, plane)'.
template <class T, class F>
void read_planes(const std::string& path, int64_t n, int64_t nc, F sink) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot read " + path);
    std::vector<T> buf(size_t(n * n * nc));
    for (int64_t i = 0; i < n; i++) {
        if (std::fread(buf.data(), sizeof(T), buf.size(), f) != buf.size()) {
            std::fclose(f);
            throw std::runtime_error(path + ": shorter than " + std::to_string(n) + "^3 x " + std::to_string(nc) +
                                     " values");
        }
        sink(i, buf.data());
    }
    std::fclose(f);
}

void check_shape(const std::string& path, int64_t n, int64_t nc, int bytes) {
    const auto [gn, item] = grid_shape_of(path, int(nc));
    if (gn != n || item != bytes)
        throw std::runtime_error(path + ": not an " + std::to_string(n) + "^3 x " + std::to_string(nc) + " grid of " +
                                 std::to_string(bytes * 8) + "-bit values");
}

struct Writer {
    TableWriter& t;
    int64_t n;
    std::map<std::string, std::vector<double>> kept;    // the planes the arrows need (weight_<d>, velocity_<d>)
    template <class T>
    void put(const std::string& name, const std::vector<T>& v, int64_t nc = 1) {
        std::vector<hsize_t> dims{hsize_t(n), hsize_t(n)};
        if (nc > 1) dims.push_back(hsize_t(nc));
        if constexpr (sizeof(T) == 4) t.f32(name, v, dims);
        else t.f64(name, v, dims);
        if (name.rfind("weight_", 0) == 0 || name.rfind("velocity_", 0) == 0) kept[name].assign(v.begin(), v.end());
    }
};

// The density's three slices in rho/rho_bar, smoothed at sigma (0: as stored), and the unsmoothed ones when 'weights'.
// FieldSet.density(units='mean'): the grid read as rho/rho_bar ('mean') or divided by rho_bar ('physical'), by its
// sampled mean m (every 997th value)
std::string density_units_of(double m, double rho_bar, bool warn) {
    if (m > 0.2 && m < 5.0) return "mean";
    if (m / rho_bar > 0.2 && m / rho_bar < 5.0) return "physical";
    const double ratio = m / rho_bar;
    const std::string conv =
        std::fabs(std::log10(std::max(m, 1e-30))) < std::fabs(std::log10(std::max(ratio, 1e-30))) ? "mean" : "physical";
    if (warn)
        say("lamina slices: WARNING: the density grid's mean " + fmt_g(m, 4) +
            " matches neither rho/rho_bar (~1) nor the physical mean; read as units='" + conv + "'");
    return conv;
}

template <class T>
void density_slices(const FieldSet& fset, int64_t n, double sigma, bool weights, Writer& w) {
    const std::string path = fset.field_path("density");
    check_shape(path, n, 1, int(sizeof(T)));
    Slabs<T> sl(n, radius_of(sigma));
    double s = 0;
    int64_t cnt = 0;
    read_planes<T>(path, n, 1, [&](int64_t i, const T* plane) {
        // FieldSet._density_convention: every 997th value of the flattened grid
        const int64_t base = i * n * n;
        for (int64_t q = (997 - base % 997) % 997; q < n * n; q += 997, cnt++) s += double(plane[q]);
        sl.take_plane(i, plane);
    });
    const std::string conv = density_units_of(cnt ? s / double(cnt) : 1.0, fset.meta.rho_bar, true);
    if (conv == "physical") {
        const T rb = T(fset.meta.rho_bar);
        for (auto* v : {&sl.b0, &sl.b1, &sl.b2})
            for (auto& x : *v) x = x / rb;
    }
    w.t.attr("density_units", conv);
    const auto sm = smoothed_slices(sl, sigma);
    for (int d = 0; d < 3; d++) w.put("density_" + std::to_string(d), sm[size_t(d)]);
    if (weights) {
        const auto raw = sigma > 0 ? smoothed_slices(sl, 0.0) : sm;
        for (int d = 0; d < 3; d++) w.put("weight_" + std::to_string(d), raw[size_t(d)]);
    }
}

template <class T>
void velocity_slices(const FieldSet& fset, int64_t n, Writer& w) {
    const std::string path = fset.field_path("velocity");
    check_shape(path, n, 3, int(sizeof(T)));
    MidPlanes<T> mp(n, 3);
    read_planes<T>(path, n, 3, [&](int64_t i, const T* plane) { mp.take(i, plane); });
    mp.scale(fset.scale_factor32("velocity"));
    for (int d = 0; d < 3; d++) w.put("velocity_" + std::to_string(d), mp.pl[size_t(d)], 3);
}

// The middle planes of the divergence (1 component) or the shear (5): the mean flow's (derived or written) or a file's.
template <class T>
MidPlanes<T> derivative_planes(const FieldSet& fset, int64_t n, const std::string& name, bool mean_field,
                               std::string& source) {
    const int64_t nc = name == "shear" ? 5 : 1;
    MidPlanes<T> mp(n, nc);
    std::string file;
    if (mean_field && fset.method == "ps" && !fset.face_gradient()) {
        const std::string vel = fset.field_path("velocity");
        const auto written = mean_field_files(vel, fset.meta.box_mpc);
        if (written.count(name)) {
            file = written.at(name);
            source = "mean field ('lamina meanfield' grid " + fs::path(file).filename().generic_string() + ")";
        } else {
            check_shape(vel, n, 3, int(sizeof(T)));
            mean_field_components(vel, n, fset.meta.box_mpc, int(sizeof(T)), name, [&](int c, const void* cube) {
                const T* x = static_cast<const T*>(cube);
                for (int64_t i = 0; i < n; i++) mp.take(i, x + size_t(i) * size_t(n * n), c);
            });
            source = "mean field (FFT of the PS velocity grid)";
        }
    } else {
        file = fset.field_path(name);
        source = fset.method == "ps" ? (fset.face_gradient() ? "the face-gradient run's grid" : "the stored PS grid")
                                     : "the stored grid";
    }
    if (!file.empty()) {
        check_shape(file, n, nc, int(sizeof(T)));
        read_planes<T>(file, n, nc, [&](int64_t i, const T* plane) { mp.take(i, plane); });
    }
    mp.scale(fset.scale_factor32(name));
    return mp;
}

template <class T>
void shear_magnitude(const MidPlanes<T>& mp, int64_t n, Writer& w) {
    for (int d = 0; d < 3; d++) {
        const auto& v = mp.pl[size_t(d)];
        std::vector<T> out(size_t(n * n));
        for (int64_t q = 0; q < n * n; q++) {
            const T* s = &v[size_t(q * 5)];
            const T xx = s[0], xy = s[1], xz = s[2], yy = s[3], yz = s[4];
            const T zz = -(xx + yy);
            const T diag = (xx * xx + yy * yy) + zz * zz;
            const T off = (xy * xy + xz * xz) + yz * yz;
            out[size_t(q)] = std::sqrt(diag + T(2) * off);
        }
        w.put("shear_" + std::to_string(d), out);
    }
}

// Whether load(name, mean_field) can serve the field (FieldSet.has(name, mean_field=...)).
bool can_load(const FieldSet& fset, const std::string& name, bool mean_field) {
    if (mean_field && fset.method == "ps" && (name == "divergence" || name == "shear")) {
        if (fset.face_gradient()) return fset.has(name);
        return fset.has("velocity");
    }
    return fset.has(name);
}

// ---- whole cubes (plot_PS_DTFE's raw fields: each component smoothed over the whole periodic cube first, as
// fields.smooth_components did, then the magnitude; the cube's statistics the script printed)

constexpr double kStreamTol = 1e-3;     // dtfelib.STREAM_TOL: '.streams' is a float multiplicity

// component c of an nc-component field, scaled as FieldSet.load, smoothed at sigma cells (periodic)
template <class T>
Grid<T> cube_component(const FieldSet& fset, const std::string& name, int64_t n, int64_t nc, int64_t c, double sigma) {
    const std::string path = fset.field_path(name);
    check_shape(path, n, nc, int(sizeof(T)));
    Grid<T> g(3, n, n, n);
    read_planes<T>(path, n, nc, [&](int64_t i, const T* plane) {
        T* dst = g.v.data() + size_t(i * n * n);
        for (int64_t jk = 0; jk < n * n; jk++) dst[jk] = plane[jk * nc + c];
    });
    const float fac = fset.scale_factor32(name);
    if (fac != 1.0f)
        for (auto& x : g.v) x = T(x * T(fac));
    if (sigma > 0) gaussian_filter(g, sigma, Edge::wrap);
    return g;
}

// the three middle planes of a cube (extract_2d_slice), into component c of mp
template <class T>
void take_cube(MidPlanes<T>& mp, const Grid<T>& g, int c = -1) {
    const int64_t n = g.n0;
    for (int64_t i = 0; i < n; i++) mp.take(i, g.v.data() + size_t(i * n * n), c);
}

template <class T>
struct CubeStats {
    double min = NAN, max = NAN, mean = NAN;
};

template <class T>
CubeStats<T> cube_stats(const Grid<T>& g) {
    CubeStats<T> s;
    if (g.v.empty()) return s;
    T lo = g.v[0], hi = g.v[0];
    for (T x : g.v) lo = std::min(lo, x), hi = std::max(hi, x);
    s.min = double(lo);
    s.max = double(hi);
    s.mean = double(T(double(pairwise_sum<T, T>(g.v.data(), g.size())) / double(g.size())));   // numpy's mean
    return s;
}

template <class T>
void put_mid(Writer& w, const std::string& stem, const MidPlanes<T>& mp) {
    for (int d = 0; d < 3; d++) w.put(stem + "_" + std::to_string(d), mp.pl[size_t(d)], mp.nc);
}

// a scalar field: its smoothed middle slices and the cube's min / max / mean (streams: also the multi-stream share of
// the cube and of each slice)
template <class T>
void scalar_cube(const FieldSet& fset, const std::string& name, const std::string& stem, int64_t n, double sigma,
                 Writer& w) {
    const Grid<T> g = cube_component<T>(fset, name, n, 1, 0, sigma);
    MidPlanes<T> mp(n, 1);
    take_cube(mp, g);
    put_mid(w, stem, mp);
    const auto st = cube_stats(g);
    w.t.attr(stem + "_min", st.min);
    w.t.attr(stem + "_max", st.max);
    w.t.attr(stem + "_mean", st.mean);
    if (name == "streams") {
        int64_t multi = 0;
        for (T x : g.v) multi += double(x) > 1.0 + kStreamTol;
        w.t.attr("streams_multi_percent", 100.0 * double(multi) / double(g.size()));
        for (int d = 0; d < 3; d++) {
            const auto& v = mp.pl[size_t(d)];
            int64_t m = 0;
            double mx = -INFINITY;
            for (T x : v) m += double(x) > 1.0 + kStreamTol, mx = std::max(mx, double(x));
            w.t.attr("streams_slice_max_" + std::to_string(d), mx);
            w.t.attr("streams_slice_multi_percent_" + std::to_string(d), 100.0 * double(m) / double(v.size()));
        }
    }
}

// |v| (sqrt of the components' squares summed in order) or the dispersion tensor's magnitude sqrt(xx^2 + yy^2 + zz^2 +
// 2 (xy^2 + xz^2 + yz^2)), each component smoothed first; the slices and the cube's mean
template <class T>
void magnitude_cube(const FieldSet& fset, const std::string& name, const std::string& stem, int64_t n, double sigma,
                    Writer& w) {
    const bool tensor = name == "dispersion_tensor";
    const int64_t nc = tensor ? 6 : 3;
    Grid<T> diag(3, n, n, n), off;
    if (tensor) off = Grid<T>(3, n, n, n);
    for (int64_t c = 0; c < nc; c++) {
        const Grid<T> g = cube_component<T>(fset, name, n, nc, c, sigma);
        // the tensor's components: xx, xy, xz, yy, yz, zz; diagonal (0, 3, 5) and off-diagonal (1, 2, 4) sums in order
        const bool is_off = tensor && (c == 1 || c == 2 || c == 4);
        Grid<T>& acc = is_off ? off : diag;
        const bool first = tensor ? (c == 0 || c == 1) : c == 0;
#pragma omp parallel for schedule(static)
        for (int64_t q = 0; q < g.size(); q++) {
            const T sq = g.v[size_t(q)] * g.v[size_t(q)];
            acc.v[size_t(q)] = first ? sq : T(acc.v[size_t(q)] + sq);
        }
    }
#pragma omp parallel for schedule(static)
    for (int64_t q = 0; q < diag.size(); q++)
        diag.v[size_t(q)] = std::sqrt(tensor ? T(diag.v[size_t(q)] + T(T(2) * off.v[size_t(q)])) : diag.v[size_t(q)]);
    MidPlanes<T> mp(n, 1);
    take_cube(mp, diag);
    put_mid(w, stem, mp);
    const auto st = cube_stats(diag);
    w.t.attr(stem + "_mean", st.mean);
    w.t.attr(stem + "_max", st.max);
}


// plot_DTFE's arrows (fields.block_mean_slice): per middle slice the in-plane velocity averaged over step x step
// blocks of cells (edge blocks hold the remainder; density-weighted where the run deposited mass-weighted velocities,
// the plain mean where a block's weights sum to 0), in the map's orientation (rows along the second in-plane axis),
// the blocks' centres in Mpc, the arrows' lengths and the quiver scale (half their 95th percentile)
void quiver_arrows(Writer& w, int64_t n, int step, double box) {
    const int64_t nb = (n + step - 1) / step;
    for (int d = 0; d < 3; d++) {
        const std::string sd = std::to_string(d);
        const auto vit = w.kept.find("velocity_" + sd);
        if (vit == w.kept.end()) continue;
        const std::vector<double>& vel = vit->second;            // (u, v, 3): u, v the in-plane axes in order
        const auto wit = w.kept.find("weight_" + sd);
        const std::vector<double>* wt = wit == w.kept.end() ? nullptr : &wit->second;
        const int a = d == 0 ? 1 : 0, b = d == 2 ? 1 : 2;        // the in-plane velocity components
        const size_t nbs = static_cast<size_t>(nb);
        std::vector<double> U(nbs * nbs), V(nbs * nbs), mag(nbs * nbs), xc(nbs), yc(nbs);
        for (int64_t q = 0; q < nb; q++) {
            const int64_t lo = q * step, hi = std::min(n, lo + step);
            xc[size_t(q)] = (double(lo) + 0.5 * double(hi - lo)) * box / double(n);
            yc[size_t(q)] = xc[size_t(q)];
        }
        for (int64_t by = 0; by < nb; by++)               // rows: the second in-plane axis (the map's y)
            for (int64_t bx = 0; bx < nb; bx++) {
                double su = 0, sv = 0, sw = 0, swu = 0, swv = 0;
                int64_t cnt = 0;
                for (int64_t yv = by * step; yv < std::min(n, (by + 1) * step); yv++)
                    for (int64_t xu = bx * step; xu < std::min(n, (bx + 1) * step); xu++) {
                        const size_t cell = size_t(xu * n + yv);
                        const double u = vel[cell * 3 + size_t(a)], v = vel[cell * 3 + size_t(b)];
                        su += u, sv += v, cnt++;
                        if (wt) {
                            const double ww = (*wt)[cell];
                            sw += ww, swu += ww * u, swv += ww * v;
                        }
                    }
                const size_t k = size_t(by * nb + bx);
                U[k] = su / double(cnt);
                V[k] = sv / double(cnt);
                if (wt && sw > 0) U[k] = swu / sw, V[k] = swv / sw;
                mag[k] = std::sqrt(U[k] * U[k] + V[k] * V[k]);
            }
        w.t.f64("quiver_u_" + sd, U, {hsize_t(nb), hsize_t(nb)});
        w.t.f64("quiver_v_" + sd, V, {hsize_t(nb), hsize_t(nb)});
        w.t.f64("quiver_mag_" + sd, mag, {hsize_t(nb), hsize_t(nb)});
        w.t.f64("quiver_x_" + sd, xc);
        w.t.f64("quiver_y_" + sd, yc);
        w.t.attr("quiver_scale_" + sd, np_percentile(mag, 95.0) * 0.5);
    }
    w.t.attr("quiver_step", int64_t(step));
}

}  // namespace

int run_slices(int argc, char** argv) {
    std::string snapdir, out, method = "auto", prefix, gradient = "mean-field";
    std::vector<std::string> fields{"density", "velocity", "divergence", "shear"};
    double smooth = 0.0;
    int threads = 0;
    bool raw = false, cube_stats_on = false;
    int quiver_step = 0;
    po::options_description opts(
        "lamina slices <snapshot dir> -o <table.h5> [options]\n\n"
        "The three middle slices of an output's density (rho/rho_bar, optionally smoothed), velocity, velocity "
        "divergence and shear magnitude: the maps plot_DTFE draws.\n\nOptions");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("fields", po::value(&fields)->multitoken(), "any of density velocity divergence shear (default those four) "
         "and plot_PS_DTFE's: streams dispersion dispersion_tensor velmag "
         "(smoothed at --smooth over the whole cube, component by component, with the cube's statistics)")
        ("quiver-step", po::value(&quiver_step), "with velocity: plot_DTFE's arrows, block means over this many "
         "cells (default 0: none)")
        ("stats", po::bool_switch(&cube_stats_on), "also the density cube's min / max / mean (rho/rho_bar, smoothed)")
        ("smooth", po::value(&smooth), "the density's Gaussian sigma in cells (default 0: as stored)")
        ("ps-gradient", po::value(&gradient), "PS-DTFE: mean-field (default: the mean flow's derivatives) or stored")
        ("estimator", po::value(&method), "auto (default), ps or dtfe")
        ("prefix", po::value(&prefix), "the grids' prefix (default: the estimator's)")
        ("raw", po::bool_switch(&raw), "the unaveraged grids")
        ("threads", po::value(&threads), "threads (default: all cores)");
    po::options_description hidden;
    hidden.add_options()("path", po::value(&snapdir));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("slices", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (snapdir.empty() || out.empty())
        return say("lamina slices: give the snapshot folder and -o <table.h5> ('lamina slices --help')"), 2;
    if (gradient != "mean-field" && gradient != "stored") return say("lamina slices: --ps-gradient is mean-field or stored"), 2;
    if (!std::isfinite(smooth) || smooth < 0) return say("lamina slices: --smooth is a number of cells, at least 0"), 2;
    const std::set<std::string> known{"density", "velocity", "divergence", "shear", "streams", "dispersion",
                                      "dispersion_tensor", "velmag"};
    std::set<std::string> want;
    for (const auto& f : fields) {
        if (!known.count(f)) return say("lamina slices: --fields takes density, velocity, divergence, shear, streams, "
                                        "dispersion, dispersion_tensor and velmag, not '" + f + "'"), 2;
        want.insert(f);
    }
    if (threads > 0) omp_set_num_threads(threads);
    try {
        const FieldSet fset(snapdir, method, !raw, prefix);
        const int64_t n = fset.grid_n();
        const bool mean_field = gradient == "mean-field";
        fftw_threads(omp_get_max_threads());
        say("lamina slices: " + fset.root() + ": " + std::to_string(n) + "^3 cells");
        TableWriter t(out);
        Writer w{t, n};
        std::vector<std::string> done;
        const auto [weighting, why] = run_velocity_weighting(fset.method, fset.root() + ".runlog");
        const bool has_den = want.count("density") && fset.has("density");
        const bool has_vel = want.count("velocity") && fset.has("velocity");
        // the arrows' weights: the unsmoothed density, when the run's velocity is mass-weighted
        const bool weights = has_vel && weighting == "mass" && fset.has("density");
        if (has_den || weights) {
            if (fset.dtype_bytes("density") == 8) density_slices<double>(fset, n, has_den ? smooth : 0.0, weights, w);
            else density_slices<float>(fset, n, has_den ? smooth : 0.0, weights, w);
            if (has_den) done.push_back("density");
        }
        if (has_vel) {
            if (fset.dtype_bytes("velocity") == 8) velocity_slices<double>(fset, n, w);
            else velocity_slices<float>(fset, n, w);
            done.push_back("velocity");
        }
        for (const std::string name : {"divergence", "shear"}) {
            if (!want.count(name) || !can_load(fset, name, mean_field)) continue;
            const bool derived = mean_field && fset.method == "ps" && !fset.face_gradient();
            const int bytes = fset.dtype_bytes(derived ? "velocity" : name);
            std::string source;
            if (bytes == 8) {
                auto mp = derivative_planes<double>(fset, n, name, mean_field, source);
                if (name == "shear") shear_magnitude(mp, n, w);
                else for (int d = 0; d < 3; d++) w.put("divergence_" + std::to_string(d), mp.pl[size_t(d)]);
            } else {
                auto mp = derivative_planes<float>(fset, n, name, mean_field, source);
                if (name == "shear") shear_magnitude(mp, n, w);
                else for (int d = 0; d < 3; d++) w.put("divergence_" + std::to_string(d), mp.pl[size_t(d)]);
            }
            t.attr(name + "_source", source);
            done.push_back(name);
        }
        if (has_vel && quiver_step > 0) quiver_arrows(w, n, quiver_step, fset.meta.box_mpc);
        // plot_PS_DTFE's raw fields, whole cubes
        auto by_type = [&](const std::string& field, auto fn) {
            if (fset.dtype_bytes(field) == 8) fn(double{});
            else fn(float{});
        };
        if (cube_stats_on && fset.has("density")) {
            by_type("density", [&](auto z) {
                using T = decltype(z);
                Grid<T> g = cube_component<T>(fset, "density", n, 1, 0, 0.0);
                double sm = 0;
                int64_t cnt = 0;
                for (int64_t q = 0; q < g.size(); q += 997, cnt++) sm += double(g.v[size_t(q)]);
                if (density_units_of(cnt ? sm / double(cnt) : 1.0, fset.meta.rho_bar, false) == "physical") {
                    const T rb = T(fset.meta.rho_bar);
                    for (auto& x : g.v) x = x / rb;
                }
                if (smooth > 0) gaussian_filter(g, smooth, Edge::wrap);
                const auto st = cube_stats(g);
                t.attr("density_min", st.min);
                t.attr("density_max", st.max);
                t.attr("density_mean", st.mean);
            });
        }
        for (const auto& [field, stem] : std::vector<std::pair<std::string, std::string>>{
                 {"streams", "streams"}, {"dispersion", "velDisp"}}) {
            if (!want.count(field) || !fset.has(field)) continue;
            by_type(field, [&](auto z) { scalar_cube<decltype(z)>(fset, field, stem, n, smooth, w); });
            done.push_back(field);
        }
        for (const auto& [field, src, stem] : std::vector<std::tuple<std::string, std::string, std::string>>{
                 {"dispersion_tensor", "dispersion_tensor", "velDispMag"}, {"velmag", "velocity", "velMag"}}) {
            if (!want.count(field) || !fset.has(src)) continue;
            by_type(src, [&](auto z) { magnitude_cube<decltype(z)>(fset, src, stem, n, smooth, w); });
            done.push_back(field);
        }
        t.attr("format", kFormat);
        t.attr("snapdir", snapdir);
        t.attr("method", fset.method);
        t.attr("prefix", fset.prefix);
        t.attr("averaged", int64_t(!raw));
        t.attr("ps_gradient", gradient);
        t.attr("smooth_cells", smooth);
        t.attr("n_grid", n);
        t.attr("slice_index", n / 2);
        t.attr("box_mpc", fset.meta.box_mpc);
        t.attr("redshift", fset.meta.redshift);
        t.attr("velocity_weighting", has_vel ? weighting : std::string());
        t.attr("velocity_weighting_why", has_vel ? why : std::string());
        t.attr_strings("fields", done);
        t.close();
        std::string list;
        for (const auto& d : done) list += (list.empty() ? "" : ", ") + d;
        say("lamina slices: " + (list.empty() ? std::string("no field") : list) + " -> " + out);
    } catch (const std::exception& e) {
        say(std::string("lamina slices: ") + e.what());
        return 1;
    }
    return 0;
}

}  // namespace lamina
