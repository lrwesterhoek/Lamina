// lamina veldiv: the velocity divergence against the density contrast of one output, with the Python script
// (plot_velDiv_den) as the reference: the contrast from the density in units of its mean, the divergence (a standard
// DTFE output's own grid; a PS-DTFE one's mean field: a face-gradient run's own grid, else the grid 'lamina meanfield'
// wrote, else computed here from the velocity grid; '--ps-gradient stored': the PS grid as stored), both optionally
// smoothed; the least-squares slope through the origin over every cell with |delta| above the threshold and over the
// linear regime, the regime's Pearson coefficient and residual spread, linear theory's slope -a H(z) f(z), a sample of
// the regime's points for the scatter (numpy's default_rng(seed).choice, draw for draw) and the middle planes of the
// contrast, the divergence and the residual. The arithmetic is numpy's in the grids' own precision (float32 grids:
// float32 sums, as the script takes them); the Pearson coefficient agrees to its rounding (numpy's dot products). One
// HDF5 table.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <omp.h>

#include "cli.h"
#include "fieldset.h"
#include "grid.h"
#include "meanfield.h"
#include "ndfilter.h"
#include "npstats.h"
#include "numpy_ops.h"
#include "spectral.h"
#include "pairwise_omp.h"
#include "smooth3d.h"
#include "table_io.h"
#include "tools.h"
#include "theory.h"
#include "util.h"

namespace lamina {

namespace {

constexpr const char* kFormat = "lamina-veldiv-1";
const double kNaN = std::numeric_limits<double>::quiet_NaN();

void say(const std::string& s) { std::cerr << s << std::endl; }

// numpy's pairwise sum of the n values next() yields, in order (pairwise_sum's blocks, consumed left to right).
template <class S, class Next>
S pairwise_stream(int64_t n, Next& next) {
    if (n < 8) {
        S r = 0;
        for (int64_t i = 0; i < n; i++) r += next();
        return r;
    }
    if (n <= 128) {
        S r[8];
        for (int j = 0; j < 8; j++) r[j] = next();
        int64_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += next();
        S res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += next();
        return res;
    }
    int64_t n2 = n / 2;
    n2 -= n2 % 8;
    const S left = pairwise_stream<S>(n2, next);
    const S right = pairwise_stream<S>(n - n2, next);
    return left + right;
}

// The cells of a mask, in C order, one value of f(cell) each (the masked arrays numpy's boolean indexing makes).
template <class T, class F>
struct MaskedStream {
    const std::vector<uint8_t>& mask;
    F f;
    size_t at = 0;
    T operator()() {
        while (!mask[at]) at++;
        return f(at++);
    }
};

// A mask with the cells counted by blocks, so that a sum over them can start at any of them: numpy's pairwise sum of the
// masked array, its upper levels on parallel tasks (the same tree of additions, so the same sum).
struct Masked {
    static constexpr int64_t kBlock = 1 << 16;
    const std::vector<uint8_t>& mask;
    std::vector<int64_t> before;                     // the masked cells before each block, and all of them
    explicit Masked(const std::vector<uint8_t>& m) : mask(m), before((m.size() + kBlock - 1) / kBlock + 1, 0) {
        const int64_t blocks = int64_t(before.size()) - 1, cells = int64_t(m.size());
#pragma omp parallel for schedule(static)
        for (int64_t b = 0; b < blocks; b++)
            for (int64_t i = b * kBlock; i < std::min(cells, (b + 1) * kBlock); i++) before[size_t(b) + 1] += mask[size_t(i)];
        for (int64_t b = 0; b < blocks; b++) before[size_t(b) + 1] += before[size_t(b)];
    }
    int64_t count() const { return before.back(); }
    size_t cell(int64_t rank) const {                // of the masked cell with this many before it
        const size_t b = size_t(std::upper_bound(before.begin(), before.end(), rank) - before.begin()) - 1;
        size_t i = b * size_t(kBlock);
        for (int64_t left = rank - before[b];; i++)
            if (mask[i] && left-- == 0) return i;
    }
    template <class T, class F>
    T part(const F& f, int64_t rank, int64_t n, int depth) const {
        if (depth <= 0 || n <= 4096) {
            if (n == 0) return T(0);
            MaskedStream<T, F> next{mask, f, cell(rank)};
            return pairwise_stream<T>(n, next);
        }
        int64_t n2 = n / 2;
        n2 -= n2 % 8;
        T a = 0, b = 0;
#pragma omp task shared(a, f)
        a = part<T>(f, rank, n2, depth - 1);
        b = part<T>(f, rank + n2, n - n2, depth - 1);
#pragma omp taskwait
        return a + b;
    }
    template <class T, class F>
    T sum(const F& f) const {
        T out = 0;
#pragma omp parallel
#pragma omp single
        out = part<T>(f, 0, count(), 6);
        return out;
    }
};

template <class T>
struct Analysis {
    T slope_full = 0, slope = 0;
    int64_t n_full = 0, n_lin = 0;
    double pearson = kNaN, rms = kNaN;
    std::vector<double> sample_delta, sample_div;
};

// compute_regression: sum(d v) / sum(d^2) over the masked cells, both sums numpy's pairwise ones in T
template <class T>
T slope_over(const Masked& mask, const std::vector<T>& d, const std::vector<T>& v) {
    const T num = mask.sum<T>([&](size_t i) { return T(d[i] * v[i]); });
    const T den = mask.sum<T>([&](size_t i) { return T(d[i] * d[i]); });
    return T(num / den);
}

template <class T>
Analysis<T> analyse(const std::vector<T>& d, const std::vector<T>& v, double threshold, double lo, double hi,
                    int64_t sample, uint64_t seed) {
    Analysis<T> out;
    const size_t cells = d.size();
    const T thr = T(threshold), tlo = T(lo), thi = T(hi);   // the script's bounds, as numpy compares them with T
    std::vector<uint8_t> full(cells), lin(cells);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(cells); i++) {
        const T x = d[size_t(i)];
        full[size_t(i)] = std::fabs(x) > thr;
        lin[size_t(i)] = full[size_t(i)] && x >= tlo && x <= thi;
    }
    {
        const Masked in_full(full);
        out.n_full = in_full.count();
        out.slope_full = slope_over(in_full, d, v);
    }
    full.clear();
    full.shrink_to_fit();
    const Masked in(lin);
    out.n_lin = in.count();
    out.slope = slope_over(in, d, v);
    const int64_t m = out.n_lin;
    if (m > 2) {
        // pearsonr in T: the means, the deviations scaled by their largest, the norms, the dot product
        const T xmean = T(in.sum<T>([&](size_t i) { return d[i]; }) / T(m));
        const T ymean = T(in.sum<T>([&](size_t i) { return v[i]; }) / T(m));
        T xmax = 0, ymax = 0;
#pragma omp parallel for schedule(static) reduction(max : xmax, ymax)
        for (int64_t c = 0; c < int64_t(cells); c++) {
            const size_t i = size_t(c);
            if (lin[i]) {
                xmax = std::max(xmax, T(std::fabs(T(d[i] - xmean))));
                ymax = std::max(ymax, T(std::fabs(T(v[i] - ymean))));
            }
        }
        const T xx = in.sum<T>([&](size_t i) { const T s = T(T(d[i] - xmean) / xmax); return T(s * s); });
        const T normx = T(xmax * T(std::sqrt(xx)));
        const T yy = in.sum<T>([&](size_t i) { const T s = T(T(v[i] - ymean) / ymax); return T(s * s); });
        const T normy = T(ymax * T(std::sqrt(yy)));
        const T xy = in.sum<T>([&](size_t i) { return T(T(T(d[i] - xmean) / normx) * T(T(v[i] - ymean) / normy)); });
        out.pearson = std::clamp(double(xy), -1.0, 1.0);
        // np.std(v - slope d), numpy's two passes in T
        const T sl = out.slope;
        const T rmean = T(in.sum<T>([&](size_t i) { return T(v[i] - T(sl * d[i])); }) / T(m));
        const T r2 = in.sum<T>([&](size_t i) { const T e = T(T(v[i] - T(sl * d[i])) - rmean); return T(e * e); });
        out.rms = double(T(std::sqrt(T(r2 / T(m)))));
    }
    // sample_scatter_data: the regime's points, or default_rng(seed).choice(m, sample, replace=False) of them
    std::vector<int64_t> pick;
    if (m > sample) {
        NumpyRng rng(seed);
        pick = rng.choice(m, sample);
    } else {
        pick.resize(static_cast<size_t>(m));
        for (int64_t i = 0; i < m; i++) pick[size_t(i)] = i;
    }
    std::vector<std::pair<int64_t, size_t>> order(pick.size());
    for (size_t k = 0; k < pick.size(); k++) order[k] = {pick[k], k};
    std::sort(order.begin(), order.end());
    out.sample_delta.resize(pick.size());
    out.sample_div.resize(pick.size());
#pragma omp parallel for schedule(dynamic, 64)
    for (int64_t b = 0; b < int64_t(in.before.size()) - 1; b++) {
        size_t next = size_t(std::lower_bound(order.begin(), order.end(), std::pair<int64_t, size_t>{in.before[size_t(b)], 0}) - order.begin());
        int64_t rank = in.before[size_t(b)] - 1;
        for (size_t i = size_t(b * Masked::kBlock); next < order.size() && order[next].first < in.before[size_t(b) + 1]; i++) {
            if (!lin[i]) continue;
            rank++;
            while (next < order.size() && order[next].first == rank) {
                out.sample_delta[order[next].second] = double(d[i]);
                out.sample_div[order[next].second] = double(v[i]);
                next++;
            }
        }
    }
    return out;
}

// extract_2d_slice(field, axis) at n // 2
template <class T>
std::vector<double> middle_plane(const std::vector<T>& g, int64_t n, int axis, const std::vector<T>* other = nullptr,
                                 T slope = 0) {
    std::vector<double> out(static_cast<size_t>(n * n));
    const int64_t c = n / 2;
    for (int64_t a = 0; a < n; a++)
        for (int64_t b = 0; b < n; b++) {
            const int64_t i = axis == 0 ? c : a, j = axis == 0 ? a : axis == 1 ? c : b, k = axis == 2 ? c : b;
            const size_t at = size_t((i * n + j) * n + k);
            // the residual velDiv - slope delta, in T as numpy forms it
            out[size_t(a * n + b)] = other ? double(T(g[at] - T(slope * (*other)[at]))) : double(g[at]);
        }
    return out;
}

template <class T>
void smooth(std::vector<T>& v, int64_t n, double sigma) {
    if (!(sigma > 0)) return;
    Grid<T> g;
    g.dim = 3;
    g.n0 = g.n1 = g.n2 = n;
    g.v = std::move(v);
    if constexpr (std::is_same_v<T, float>) gaussian_smooth(g, sigma, Edge::wrap);     // (gaussian_filter's bits, sooner)
    else gaussian_filter(g, sigma, Edge::wrap);
    v = std::move(g.v);
}

}  // namespace

int run_veldiv(int argc, char** argv) {
    std::string snapdir, out, method = "auto", prefix, gradient = "mean-field";
    double sigma = 0, threshold = 1e-3, lin_lo = -0.5, lin_hi = 1.0, redshift = kNaN;
    double h0 = kNaN, omega_m = kNaN, omega_l = kNaN;
    int64_t sample = 100000;
    uint64_t seed = 42;
    int threads = 0;
    bool raw = false;
    po::options_description opts(
        "lamina veldiv <snapshot dir> -o <table.h5> [options]\n\n"
        "The velocity divergence against the density contrast (plot_velDiv_den): the slope through the origin over "
        "every cell with |delta| above the threshold and over the linear regime, the regime's Pearson coefficient and "
        "residual spread, linear theory's slope -a H(z) f(z), a sample of the regime's points and the middle planes of "
        "the contrast, the divergence and the residual.\n\nOptions");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("estimator", po::value(&method), "auto (default), ps or dtfe")
        ("prefix", po::value(&prefix), "the grids' prefix (default: the estimator's)")
        ("raw", po::bool_switch(&raw), "the unaveraged grids")
        ("ps-gradient", po::value(&gradient), "PS-DTFE: mean-field (default) or stored")
        ("smooth", po::value(&sigma), "Gaussian smoothing of both fields, cells (default 0: none)")
        ("threshold", po::value(&threshold), "the smallest |delta| fitted (default 1e-3)")
        ("linear-lo", po::value(&lin_lo), "the linear regime's lowest delta (default -0.5)")
        ("linear-hi", po::value(&lin_hi), "the linear regime's highest delta (default 1)")
        ("redshift", po::value(&redshift), "the redshift linear theory is taken at (default: the snapshot header's)")
        ("h0", po::value(&h0), "H0, km/s/Mpc (default: 100 x the snapshot header's HubbleParam, else 67.74)")
        ("omega-m", po::value(&omega_m), "Omega_m today (default: the header's Omega0, else 0.3089)")
        ("omega-lambda", po::value(&omega_l), "Omega_Lambda today (default: the header's OmegaLambda, else 0.6911)")
        ("sample", po::value(&sample), "points kept for the scatter (default 100000)")
        ("seed", po::value(&seed), "the sample's random seed (default 42)")
        ("threads", po::value(&threads), "threads (default: all cores)");
    po::options_description hidden;
    hidden.add_options()("path", po::value(&snapdir));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("veldiv", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (snapdir.empty() || out.empty()) return say("lamina veldiv: give the snapshot folder and -o <table.h5> ('lamina veldiv --help')"), 2;
    if (gradient != "mean-field" && gradient != "stored") return say("lamina veldiv: --ps-gradient is mean-field or stored"), 2;
    if (sigma < 0 || !(threshold >= 0) || !(lin_lo < lin_hi) || sample < 1) return say("lamina veldiv: a setting is out of range"), 2;
    if (threads > 0) omp_set_num_threads(threads);
    fftw_threads(omp_get_max_threads());
    try {
        const FieldSet fs(snapdir, method, !raw, prefix);
        const int64_t n = fs.grid_n();
        const bool mean_field = gradient == "mean-field";
        const bool face = fs.face_gradient();
        // the divergence (FieldSet.load('divergence', mean_field=...)): what it is, for the log and the summary, and its
        // precision; read in run() in the grids' own type (a float32 pair: two float cubes, never a double copy)
        std::string source;
        int div_bytes = 4;
        std::string div_file;                             // the grid 'lamina meanfield' wrote ('' to make it here)
        const bool from_velocity = fs.method == "ps" && mean_field && !face;
        if (from_velocity) {
            div_bytes = fs.dtype_bytes("velocity");
            const auto written = mean_field_files(fs.field_path("velocity"), fs.meta.box_mpc);
            if (written.count("divergence")) div_file = written.at("divergence");
            source = "mean field div<v> (FFT divergence of the velocity grid; --ps-gradient mean-field)";
        } else {
            div_bytes = fs.dtype_bytes("divergence");
            if (fs.method == "ps")
                source = face ? "mean field div<v> (the binary's grid, from exact face sums: a face-gradient run; "
                                "--ps-gradient " + gradient + ")"
                              : "stored stream average <div v> (the binary's grid; --ps-gradient stored)";
        }
        const int den_bytes = fs.dtype_bytes("density");
        if (den_bytes != div_bytes) throw std::runtime_error("the density and divergence grids differ in precision");
        // the divergence in T (the grids' type): each value as the double path gave it, rounded to T
        auto load_divergence = [&](auto tag) {
            using T = decltype(tag);
            if (!from_velocity) return fs.load_as<T>("divergence");
            std::vector<T> div;
            const std::string vel = fs.field_path("velocity");
            if (!div_file.empty()) {
                // the grid 'lamina meanfield' wrote, in the velocity grid's precision
                const int64_t count = n * n * n;
                div.resize(size_t(count));
                FILE* f = std::fopen(div_file.c_str(), "rb");
                if (!f) throw std::runtime_error("cannot read " + div_file);
                const bool ok = std::fread(div.data(), sizeof(T), size_t(count), f) == size_t(count);
                std::fclose(f);
                if (!ok) throw std::runtime_error(div_file + ": not a " + std::to_string(n) + "^3 grid");
            } else if constexpr (std::is_same_v<T, float>) {
                div = mean_field_divergence_f32(vel, n, fs.meta.box_mpc);
            } else {
                div = mean_field_divergence(vel, n, fs.meta.box_mpc, div_bytes);
            }
            // FieldSet._mean_field_scaled: the u-units factor (float32) in the grid's precision
            const float fac = fs.scale_factor32("divergence");
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < int64_t(div.size()); i++) div[size_t(i)] = div[size_t(i)] * T(fac);
            return div;
        };
        if (!source.empty()) say("lamina veldiv: PS divergence: " + source);
        // linear theory (fields.get_cosmology_params) at the given redshift, in the snapshot header's cosmology where
        // no option names one (Planck 2015 where the header has none)
        std::string cosmo_source;
        theory::Cosmo cosmo = theory::snapshot_cosmology(snapdir, &cosmo_source);
        const int given = int(std::isfinite(h0)) + int(std::isfinite(omega_m)) + int(std::isfinite(omega_l));
        if (std::isfinite(h0)) cosmo.h = h0 / 100.0;
        if (std::isfinite(omega_m)) cosmo.omega_m = omega_m;
        if (std::isfinite(omega_l)) cosmo.omega_l = omega_l;
        if (std::isfinite(omega_m) || std::isfinite(omega_l)) cosmo.curvature = true;   // the options' own cosmology
        if (given) cosmo_source = given == 3 ? "options" : "options+" + cosmo_source;
        if (!std::isfinite(h0)) h0 = 100.0 * cosmo.h;
        if (!std::isfinite(omega_m)) omega_m = cosmo.omega_m;
        if (!std::isfinite(omega_l)) omega_l = cosmo.omega_l;
        const double z = std::isfinite(redshift) ? redshift : fs.meta.redshift;
        const double a_scale = 1.0 / (1.0 + z);
        // the curvature term is 0 exactly for a flat cosmology (TNG's): then the Python's numbers to the bit
        const double p3 = std::pow(1 + z, 3);
        const double e2 = theory::e2_of_z(z, cosmo);
        const double H_z = h0 * std::sqrt(e2);
        const double om_z = omega_m * p3 / e2;
        const double f_growth = std::pow(om_z, 0.55);
        const double slope_theory = -a_scale * H_z * f_growth;
        TableWriter t(out);
        auto run = [&](auto tag) {
            using T = decltype(tag);
            std::vector<T> v = load_divergence(tag);
            // the contrast: (rho - mean) / mean with numpy's mean of the grid, in T
            std::vector<T> d = fs.density_mean_as<T>();
            const T mean = T(pairwise_parallel<T>([&](int64_t i) { return d[size_t(i)]; }, int64_t(d.size())) / T(d.size()));
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < int64_t(d.size()); i++) d[size_t(i)] = T(T(d[size_t(i)] - mean) / mean);
            smooth(d, n, sigma);
            smooth(v, n, sigma);
            say("lamina veldiv: " + fs.root() + ": " + std::to_string(n) + "^3 cells" +
                (sigma > 0 ? ", smoothed over " + std::to_string(sigma) + " cells" : ""));
            const Analysis<T> r = analyse(d, v, threshold, lin_lo, lin_hi, sample, seed);
            t.f64("sample_delta", r.sample_delta);
            t.f64("sample_divergence", r.sample_div);
            for (int ax = 0; ax < 3; ax++) {
                const std::string s = std::to_string(ax);
                const std::vector<double> planes[3] = {middle_plane(d, n, ax), middle_plane(v, n, ax),
                                                       middle_plane(v, n, ax, &d, r.slope)};
                const char* names[3] = {"delta", "divergence", "residual"};
                for (int k = 0; k < 3; k++) {
                    const std::string name = std::string(names[k]) + "_slice" + s;
                    t.f64(name, planes[k], {hsize_t(n), hsize_t(n)});
                    // the summary's ranges (np.min / np.max: NaN when the plane holds one)
                    const auto& p = planes[k];
                    double lo = p.empty() ? std::nan("") : p[0], hi = lo;
                    for (double x : p) {
                        if (std::isnan(x)) { lo = hi = x; break; }
                        lo = std::min(lo, x), hi = std::max(hi, x);
                    }
                    t.attr(name + "_min", lo);
                    t.attr(name + "_max", hi);
                }
            }
            t.attr("slope_full", double(r.slope_full));
            t.attr("slope", double(r.slope));
            t.attr("n_full", r.n_full);
            t.attr("n_linear", r.n_lin);
            t.attr("pearson_r", r.pearson);
            t.attr("residual_rms", r.rms);
            t.attr("density_mean", double(mean));
            return r.slope;
        };
        const double slope = den_bytes == 8 ? double(run(double(0))) : double(run(float(0)));
        t.attr("format", kFormat);
        t.attr("snapdir", snapdir);
        t.attr("method", fs.method);
        t.attr("prefix", fs.prefix);
        t.attr("averaged", int64_t(!raw));
        t.attr("face_gradient", int64_t(face));
        t.attr("ps_gradient", gradient);
        t.attr("divergence_source", source);
        t.attr("n_grid", n);
        t.attr("grid_bytes", int64_t(den_bytes));
        t.attr("box_mpc", fs.meta.box_mpc);
        t.attr("smooth", sigma);
        t.attr("threshold", threshold);
        t.attr("linear_lo", lin_lo);
        t.attr("linear_hi", lin_hi);
        t.attr("sample", sample);
        t.attr("seed", int64_t(seed));
        t.attr("redshift", z);
        t.attr("a", a_scale);
        t.attr("H_z", H_z);
        t.attr("Omega_m_z", om_z);
        t.attr("H0", h0);
        t.attr("Omega_m0", omega_m);
        t.attr("Omega_Lambda0", omega_l);
        theory::write_cosmology(t, cosmo, cosmo_source);
        t.attr("f_growth", f_growth);
        t.attr("slope_theory", slope_theory);
        t.close();
        say("lamina veldiv: slope " + std::to_string(slope) + " (theory " + std::to_string(slope_theory) + ") -> " + out);
        return 0;
    } catch (const std::exception& e) {
        say(std::string("lamina veldiv: ") + e.what());
        return 1;
    }
}

}  // namespace lamina
