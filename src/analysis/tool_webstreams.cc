// lamina webstreams: stream multiplicity and caustic class by cosmic-web environment, the numbers plot_web_streams draws
// (the Python dtfelib.webstreams.environment_table computed them before). For every class of a T-web or V-web grid
// (0 void, 1 wall, 2 filament, 3 node, 4 any other label) the cells and the density sum in each stream bin (empty,
// single, hidden multi, 1 < s <= 3, 3 < s <= 5, s > 5: a float stream count against the tolerance 1e-3 in float32, the
// single-stream rule io.single_stream_mask with the hidden-stream bit 1), the sum of the multiplicity (volume- and
// mass-weighted) and, when the run wrote a caustic class, the cells and density in each collapse bin (none, k = 0..3:
// the highest collapse bit) and of the fold condition (io.caustic_is_fold: s > 1 + tol, the hidden bit 1, or both parity
// bits). The script turns the sums into its fractions (webstreams.table_from_sums).
//
// The V-web: the stored grid ('--ps-gradient stored', standard DTFE, a face-gradient PS run), else the mean flow's,
// derived from the velocity grid as FieldSet.mean_field does (meanfield.h; the run log's --lambda-th). The sums run
// over slabs of planes along the first axis and, within a slab, cell by cell, as numpy's bincount did: the table
// equals the Python's to the last bit for stored webs. One HDF5 table.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <omp.h>

#include "cli.h"
#include "fieldset.h"
#include "meanfield.h"
#include "spectral.h"
#include "table_io.h"
#include "tools.h"
#include "util.h"

namespace lamina {

namespace {

constexpr const char* kFormat = "lamina-webstreams-1";
constexpr double kTol = 1e-3;                     // io.STREAM_TOL
constexpr int kClasses = 5, kStreamBins = 6, kCollapseBins = 5;
constexpr int64_t kParityPair = (1 << 0) | (1 << 1);
const int64_t kCollapse[4] = {1 << 2, 1 << 3, 1 << 4, 1 << 5};

void say(const std::string& s) { std::cerr << s << std::endl; }

// One grid file read plane by plane (float32 or float64), checked to hold n^3 values.
struct GridFile {
    std::string path;
    int bytes = 4;
    FILE* f = nullptr;
    GridFile(const std::string& p, int64_t n, int b) : path(p), bytes(b) {
        std::error_code ec;
        const auto size = std::filesystem::file_size(p, ec);
        const uint64_t want = uint64_t(n) * uint64_t(n) * uint64_t(n) * uint64_t(b);
        if (ec) throw std::runtime_error("cannot read " + p);
        if (size != want)
            throw std::runtime_error(p + ": " + std::to_string(size / uint64_t(b)) + " values != " + std::to_string(n) +
                                     "^3");
        f = std::fopen(p.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot read " + p);
    }
    ~GridFile() {
        if (f) std::fclose(f);
    }
    GridFile(const GridFile&) = delete;
    GridFile& operator=(const GridFile&) = delete;
    // the next 'count' values, in the file's precision (at(i) widens them)
    std::vector<float> f32;
    std::vector<double> f64;
    void next(size_t count) {
        if (bytes == 8) {
            f64.resize(count);
            if (std::fread(f64.data(), 8, count, f) != count) throw std::runtime_error("cannot read " + path);
        } else {
            f32.resize(count);
            if (std::fread(f32.data(), 4, count, f) != count) throw std::runtime_error("cannot read " + path);
        }
    }
    double at(size_t i) const { return bytes == 8 ? f64[i] : double(f32[i]); }
};

// np.rint(x).astype(int) & 1 of a float32 hidden-streams value (0 where the cast has no value)
inline int hidden_bit1(float h) {
    const float r = std::nearbyint(h);
    if (!std::isfinite(r) || std::fabs(r) >= 2147483648.0f) return 0;
    return int(int64_t(r) & 1);
}

// np.asarray(mask).astype(np.int64) of a caustic-class value (0 where the cast has no value)
inline int64_t mask_bits(double m) {
    if (!std::isfinite(m) || std::fabs(m) >= 9.2e18) return 0;
    return int64_t(m);
}

struct Sums {
    std::vector<int64_t> n = std::vector<int64_t>(kClasses * kStreamBins, 0);
    std::vector<double> m = std::vector<double>(kClasses * kStreamBins, 0.0);
    std::vector<double> s_sum = std::vector<double>(kClasses, 0.0), s_mass = std::vector<double>(kClasses, 0.0);
    std::vector<int64_t> c = std::vector<int64_t>(kClasses * kCollapseBins, 0);
    std::vector<double> cm = std::vector<double>(kClasses * kCollapseBins, 0.0);
    std::vector<double> fold = std::vector<double>(kClasses, 0.0), fold_m = std::vector<double>(kClasses, 0.0);
};

}  // namespace

int run_webstreams(int argc, char** argv) {
    std::string snapdir, out, method = "ps", prefix, web = "tweb", gradient = "mean-field";
    int threads = 0;
    bool raw = false;
    po::options_description opts(
        "lamina webstreams <snapshot dir> -o <table.h5> [options]\n\n"
        "Stream multiplicity and caustic class by T-web or V-web class (plot_web_streams): per class the cells and the "
        "density in each stream bin and collapse bin, the fold cells, and the multiplicity's sums.\n\nOptions");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("web", po::value(&web), "tweb (default) or vweb")
        ("ps-gradient", po::value(&gradient), "the V-web of PS-DTFE grids: mean-field (default: the mean flow's, from "
                                              "the velocity grid unless the run stored it) or stored")
        ("estimator", po::value(&method), "ps (default), dtfe or auto")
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
    if (!cli_parse("webstreams", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (snapdir.empty() || out.empty())
        return say("lamina webstreams: give the snapshot folder and -o <table.h5> ('lamina webstreams --help')"), 2;
    if (web != "tweb" && web != "vweb") return say("lamina webstreams: --web is tweb or vweb"), 2;
    if (gradient != "mean-field" && gradient != "stored")
        return say("lamina webstreams: --ps-gradient is mean-field or stored"), 2;
    if (threads > 0) omp_set_num_threads(threads);
    try {
        const FieldSet fs(snapdir, method, !raw, prefix);
        if (!fs.has("streams"))
            throw std::runtime_error("no streams grid (method '" + fs.method + "', prefix " + fs.prefix + ")");
        const int64_t n = fs.grid_n();
        const size_t plane = size_t(n) * size_t(n);
        // the web: stored, or the mean flow's V-web derived here (FieldSet.load(field, mean_field=...))
        const bool mf = gradient == "mean-field" && web == "vweb";
        const std::string field = web == "tweb" ? "tweb" : "vweb";
        const bool derive = mf && fs.method == "ps" && !fs.face_gradient();
        std::vector<float> derived;
        double lambda_th = std::nan("");
        if (derive) {
            if (!fs.has("velocity")) throw std::runtime_error("no 'velocity' grid to derive the mean-field V-web from");
            lambda_th = run_lambda_th((std::filesystem::path(fs.snapdir) / (fs.prefix + "runlog")).string());
            const double a = 1.0 / (1.0 + fs.meta.redshift);
            fftw_threads(omp_get_max_threads());
            derived = mean_field_vweb(fs.field_path("velocity"), n, fs.meta.box_mpc, fs.dtype_bytes("velocity"), a,
                                      fs.meta.hubble_h, lambda_th);
        } else if (!fs.has(field)) {
            throw std::runtime_error("no '" + field + "' grid");
        }
        std::unique_ptr<GridFile> g_web;
        if (!derive) g_web = std::make_unique<GridFile>(fs.field_path(field), n, fs.dtype_bytes(field));
        GridFile g_s(fs.field_path("streams"), n, fs.dtype_bytes("streams"));
        std::unique_ptr<GridFile> g_h, g_d, g_c;
        if (fs.has("hidden_streams"))
            g_h = std::make_unique<GridFile>(fs.field_path("hidden_streams"), n, fs.dtype_bytes("hidden_streams"));
        if (fs.has("density")) g_d = std::make_unique<GridFile>(fs.field_path("density"), n, fs.dtype_bytes("density"));
        if (fs.has("caustic_class"))
            g_c = std::make_unique<GridFile>(fs.field_path("caustic_class"), n, fs.dtype_bytes("caustic_class"));
        const bool with_caustic = bool(g_c), mass_weighted = bool(g_d);

        // environment_table's slabs: ~256 MB of float32 per grid
        const int64_t thickness = std::max<int64_t>(1, std::min<int64_t>(n, int64_t((size_t(256) << 20) / (plane * 4))));
        const float lo = float(1.0 - kTol), tolf = float(kTol), hi3 = float(3.0 + kTol), hi5 = float(5.0 + kTol);
        Sums tot;
        std::vector<uint8_t> cls, sbin, cbin, fold;
        for (int64_t start = 0; start < n; start += thickness) {
            const size_t cells = size_t(std::min(thickness, n - start)) * plane;
            if (g_web) g_web->next(cells);
            g_s.next(cells);
            if (g_h) g_h->next(cells);
            if (g_d) g_d->next(cells);
            if (g_c) g_c->next(cells);
            const GridFile& vs = g_s;
            cls.resize(cells), sbin.resize(cells), cbin.resize(cells), fold.resize(cells);
            const float* dw = derive ? derived.data() + size_t(start) * plane : nullptr;
#pragma omp parallel for schedule(static)
            for (int64_t ii = 0; ii < int64_t(cells); ii++) {
                const size_t i = size_t(ii);
                // webstreams.web_classes: rint of the float32 label, 0..3, else 4
                const float w = derive ? dw[i] : float(g_web->at(i));
                const float r = std::nearbyint(w);
                cls[i] = (r == 0.0f || r == 1.0f || r == 2.0f || r == 3.0f) ? uint8_t(r) : uint8_t(4);
                // webstreams.stream_bins in float32
                const float s = float(vs.at(i));
                const bool hid = g_h && hidden_bit1(float(g_h->at(i))) != 0;
                const bool near = std::fabs(s - 1.0f) <= tolf;
                const bool single = near && !hid;
                uint8_t b = 3;
                if (s < lo) b = 0;
                if (single) b = 1;
                if (near && !single) b = 2;
                if (s > hi3) b = 4;
                if (s > hi5) b = 5;
                sbin[i] = b;
                if (with_caustic) {
                    const int64_t m = mask_bits(g_c->at(i));
                    int k = -1;                                       // io.caustic_collapse_max: the highest bit
                    for (int j = 0; j < 4; j++)
                        if (m & kCollapse[j]) k = j;
                    cbin[i] = uint8_t(k + 1);
                    fold[i] = uint8_t((s - 1.0f) > tolf || hid || (m & kParityPair) == kParityPair);
                }
            }
            // the sums of this slab, cell by cell (np.bincount), then onto the totals; each sum its own section
            Sums sl;
#pragma omp parallel sections
            {
#pragma omp section
                {
                    for (size_t i = 0; i < cells; i++) sl.n[cls[i] * kStreamBins + sbin[i]]++;
                    if (with_caustic)
                        for (size_t i = 0; i < cells; i++) {
                            sl.c[cls[i] * kCollapseBins + cbin[i]]++;
                            sl.fold[cls[i]] += double(fold[i]);
                        }
                }
#pragma omp section
                {
                    for (size_t i = 0; i < cells; i++) sl.s_sum[cls[i]] += vs.at(i);
                }
#pragma omp section
                {
                    if (mass_weighted)
                        for (size_t i = 0; i < cells; i++) sl.m[cls[i] * kStreamBins + sbin[i]] += g_d->at(i);
                }
#pragma omp section
                {
                    if (mass_weighted)
                        for (size_t i = 0; i < cells; i++) sl.s_mass[cls[i]] += g_d->at(i) * vs.at(i);
                }
#pragma omp section
                {
                    if (mass_weighted && with_caustic)
                        for (size_t i = 0; i < cells; i++) {
                            const double d = g_d->at(i);
                            sl.cm[cls[i] * kCollapseBins + cbin[i]] += d;
                            sl.fold_m[cls[i]] += d * double(fold[i]);
                        }
                }
            }
            for (size_t j = 0; j < tot.n.size(); j++) tot.n[j] += sl.n[j], tot.m[j] += sl.m[j];
            for (size_t j = 0; j < tot.c.size(); j++) tot.c[j] += sl.c[j], tot.cm[j] += sl.cm[j];
            for (int j = 0; j < kClasses; j++) {
                tot.s_sum[size_t(j)] += sl.s_sum[size_t(j)];
                tot.s_mass[size_t(j)] += sl.s_mass[size_t(j)];
                tot.fold[size_t(j)] += sl.fold[size_t(j)];
                tot.fold_m[size_t(j)] += sl.fold_m[size_t(j)];
            }
        }
        std::vector<int64_t> fold_cells(kClasses);
        for (int j = 0; j < kClasses; j++) fold_cells[size_t(j)] = int64_t(tot.fold[size_t(j)]);
        say("lamina webstreams: " + fs.root() + ": " + std::to_string(n) + "^3 cells, " +
            (web == "tweb" ? "T-web" : "V-web") + (derive ? " (the mean flow's, derived)" : ""));
        TableWriter t(out);
        t.i64("cells", tot.n, {hsize_t(kClasses), hsize_t(kStreamBins)});
        t.f64("mass", tot.m, {hsize_t(kClasses), hsize_t(kStreamBins)});
        t.f64("streams_sum", tot.s_sum);
        t.f64("streams_mass_sum", tot.s_mass);
        t.i64("collapse_cells", tot.c, {hsize_t(kClasses), hsize_t(kCollapseBins)});
        t.f64("collapse_mass", tot.cm, {hsize_t(kClasses), hsize_t(kCollapseBins)});
        t.i64("fold_cells", fold_cells);
        t.f64("fold_mass", tot.fold_m);
        t.attr("format", kFormat);
        t.attr("snapdir", snapdir);
        t.attr("method", fs.method);
        t.attr("prefix", fs.prefix);
        t.attr("averaged", int64_t(!raw));
        t.attr("web", web == "tweb" ? "T-web" : "V-web");
        t.attr("vweb_source", web == "vweb" ? (mf ? "mean-field" : "stored") : "");
        t.attr("derived", int64_t(derive));
        if (derive) t.attr("lambda_th", lambda_th);
        t.attr("with_caustic", int64_t(with_caustic));
        t.attr("mass_weighted", int64_t(mass_weighted));
        t.attr("tol", kTol);
        t.attr("n_grid", n);
        t.attr("redshift", fs.meta.redshift);
        t.close();
    } catch (const std::exception& e) {
        say(std::string("lamina webstreams: ") + e.what());
        return 1;
    }
    return 0;
}

}  // namespace lamina
