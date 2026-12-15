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
#include <vector>

#include <omp.h>

#include "cli.h"
#include "fieldset.h"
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
    template <class T>
    void put(const std::string& name, const std::vector<T>& v, int64_t nc = 1) {
        std::vector<hsize_t> dims{hsize_t(n), hsize_t(n)};
        if (nc > 1) dims.push_back(hsize_t(nc));
        if constexpr (sizeof(T) == 4) t.f32(name, v, dims);
        else t.f64(name, v, dims);
    }
};

// The density's three slices in rho/rho_bar, smoothed at sigma (0: as stored), and the unsmoothed ones when 'weights'.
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
    const double m = cnt ? s / double(cnt) : 1.0;
    std::string conv;
    if (m > 0.2 && m < 5.0) conv = "mean";
    else if (m / fset.meta.rho_bar > 0.2 && m / fset.meta.rho_bar < 5.0) conv = "physical";
    else {
        const double ratio = m / fset.meta.rho_bar;
        conv = std::fabs(std::log10(std::max(m, 1e-30))) < std::fabs(std::log10(std::max(ratio, 1e-30))) ? "mean"
                                                                                                          : "physical";
        say("lamina slices: WARNING: the density grid's mean " + fmt_g(m, 4) +
            " matches neither rho/rho_bar (~1) nor the physical mean; read as units='" + conv + "'");
    }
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
            source = "mean field ('lamina meanfield' grid " + fs::path(file).filename().string() + ")";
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

}  // namespace

int run_slices(int argc, char** argv) {
    std::string snapdir, out, method = "auto", prefix, gradient = "mean-field";
    std::vector<std::string> fields{"density", "velocity", "divergence", "shear"};
    double smooth = 0.0;
    int threads = 0;
    bool raw = false;
    po::options_description opts(
        "lamina slices <snapshot dir> -o <table.h5> [options]\n\n"
        "The three middle slices of an output's density (rho/rho_bar, optionally smoothed), velocity, velocity "
        "divergence and shear magnitude: the maps plot_DTFE draws.\n\nOptions");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("fields", po::value(&fields)->multitoken(), "any of density velocity divergence shear (default all four)")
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
    const std::set<std::string> known{"density", "velocity", "divergence", "shear"};
    std::set<std::string> want;
    for (const auto& f : fields) {
        if (!known.count(f)) return say("lamina slices: --fields takes density, velocity, divergence and shear, not '" + f + "'"), 2;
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
