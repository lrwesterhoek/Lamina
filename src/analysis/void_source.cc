#include "void_source.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include "../posix_compat.h"

#include "extrema.h"
#include "numpy_ops.h"
#include "util.h"

namespace fs = std::filesystem;
namespace po = boost::program_options;

namespace lamina {

namespace {

constexpr double kProductionCells = 10.0;    // the production smoothing: 10 cells of a 512^3 grid of the box
constexpr double kProductionGrid = 512.0;
constexpr double kCoarseMinSigma = 4.0;      // a block average keeps the smoothing over at least this many cells
// the build's peak per cell: contrast, transform, work copy, potential; the transform and work copy in double (the
// default rules) or float32 (--python). Measured at 512^3: 28.6 and 16.5 on macOS, 24.3 and 16.3 on Linux
constexpr double kBytesPerCell = 29.0, kBytesPerCellPython = 17.0;
constexpr double kHeadroom = 4e9;

std::string gfmt(double v, int digits = 6) {
    char b[48];
    std::snprintf(b, sizeof b, "%.*g", digits, v);
    return b;
}

// sigma in cells of a grid of 'cell_mpc' for a smoothing of sigma_mpc (pipeline.set_smoothing: rounded to 1e-9).
double sigma_cells_for(double sigma_mpc, double cell_mpc) { return py_round(sigma_mpc / cell_mpc, 9); }

bool writable_dir(const fs::path& d) { return access(d.generic_string().c_str(), W_OK) == 0; }

// the memory a build may plan with: --memory-gb, else a share of the machine's RAM (not what happens to be free now:
// the block average, and so the catalogue, would then depend on what else the machine holds at the time; the same
// output gave 1024^3 or 512^3 voids from one run to the next)
constexpr double kRamShare = 0.6;
double build_memory(const CatalogueOptions& o) {
    if (o.memory_gb > 0) return o.memory_gb * 1e9;
    if (const char* f = std::getenv("LAMINA_FREE_GB"); f && *f) return available_memory_bytes();   // (tests)
    const double ram = physical_memory_bytes();
    return ram > 0 ? kRamShare * ram : available_memory_bytes();
}

}  // namespace

CatalogueResult catalogue_for(const OutputInput& in, const CatalogueOptions& o, const std::string& who,
                              const std::function<void(const std::string&)>& say) {
    CatalogueResult res;
    const double cell = in.frame.cell_mpc;
    // the smoothing in Mpc (in cells when no box is known)
    res.production = !(o.smooth_mpc > 0) && !(o.smooth_cells > 0);
    res.sigma_mpc = o.smooth_cells > 0 ? o.smooth_cells * cell
                  : o.smooth_mpc > 0 ? o.smooth_mpc
                  : kProductionCells * (in.full_box_mpc / kProductionGrid);
    const double sigma_mpc = res.sigma_mpc;
    // the block size: given, else the smallest that fits in memory with the smoothing still over 4 cells
    const double avail = build_memory(o);
    const double bytes_per_cell = o.python ? kBytesPerCellPython : kBytesPerCell;
    auto cells_of = [&](int k) { double c = 1; for (int a = 0; a < in.dim; a++) c *= double(in.n / k); return c; };
    auto sigma_at = [&](int k) { return o.smooth_cells > 0 ? o.smooth_cells / k : sigma_cells_for(sigma_mpc, cell * k); };
    int k = o.coarsen;
    if (k <= 0) {
        k = 0;
        for (int c : {1, 2, 4, 8}) {
            if (c > 1 && (in.n % c || sigma_at(c) < kCoarseMinSigma)) break;
            if (avail <= 0 || bytes_per_cell * cells_of(c) <= avail - kHeadroom) {
                k = c;
                break;
            }
        }
        if (!k)
            throw CatalogueRefused("no catalogue for " + in.root + ": building it at " + std::to_string(in.n) +
                                   " cells needs about " + gfmt(bytes_per_cell * cells_of(1) / 1e9, 3) + " GB with " +
                                   gfmt(avail / 1e9, 3) + " GB to plan with (" + (o.memory_gb > 0 ? "--memory-gb" : "60% of the RAM") + "), and averaging blocks would leave the smoothing under " +
                                   gfmt(kCoarseMinSigma, 2) + " cells; give --coarsen or --memory-gb");
    }
    if (in.n % k)
        throw CatalogueRefused("the grid's " + std::to_string(in.n) + " cells do not divide into blocks of " + std::to_string(k));
    res.k = k;
    Frame fr = in.frame;
    fr.n = in.n / k;
    fr.cell_mpc = cell * k;
    VoidSettings s = o.python ? python_settings() : VoidSettings{};
    if (!o.smoothing.empty()) {
        if (o.smoothing != "fourier" && o.smoothing != "real")
            throw CatalogueRefused("--smoothing must be fourier or real, got " + o.smoothing);
        s.smoothing = o.smoothing;
        if (s.smoothing == "fourier" && !(fr.periodic && in.dim == 3)) {
            // smooth_catalogue_field smooths such a grid in real space: record (and tag) what is done
            std::cerr << "note: --smoothing fourier needs a periodic 3D grid; " << in.root
                      << " is smoothed in real space (no _fourier tag)\n";
            s.smoothing = "real";
        }
    }
    s.sigma_cells = sigma_at(k);
    s.footprint = o.footprint > 0 ? o.footprint : (o.smooth_cells > 0 ? 11 : footprint_for(s.sigma_cells));
    s.raw = !o.no_raw;
    const std::string gate = void_gate(o);
    if (gate != "ellipsoid" && gate != "none") throw CatalogueRefused("--gate must be none or ellipsoid, got " + gate);
    if (gate == "none") s.max_axis_sigma = s.max_axis_box_frac = std::numeric_limits<double>::infinity();
    // the catalogue's file: next to the grids, tagged by a non-production smoothing and a block average
    std::string tag;
    if (!res.production) tag += "_s" + gfmt(o.smooth_cells > 0 ? o.smooth_cells * cell : o.smooth_mpc) + "Mpc";
    if (k > 1) tag += "_avg" + std::to_string(k);
    if (gate == "none") tag += "_gatenone";   // (always named: an untagged file holds the ellipsoid gate's voids)
    if (o.python) tag += "_py";
    if (s.smoothing == "fourier") tag += "_fourier";
    // given --cache-dir (the app's), it is written there and one next to the grids is only read: nothing is
    // written beside the data. Without it, beside the grids when that folder is writable (one in the cache, the
    // app's, is read first if it matches), else in the cache. The app's cache is this one (jobs::void_cache_dir).
    fs::path file = o.out, near_only;
    if (file.empty()) {
        const fs::path near = in.kind == "stack" ? fs::path(in.root) / ("voids" + tag + ".h5")
                                                 : fs::path(in.root + ".voids" + tag + ".h5");
        const fs::path dir = o.cache_dir.empty() ? fs::path(cache_root()) / "voids" : fs::path(o.cache_dir);
        const size_t h = std::hash<std::string>{}(in.root);
        char hx[20];
        std::snprintf(hx, sizeof hx, "%016zx", h);
        const fs::path cached = dir / (fs::path(in.root).filename().generic_string() + "_" + hx + tag + ".h5");
        if (o.cache_dir.empty() && writable_dir(near.parent_path())) {
            file = near;
            if (fs::is_regular_file(cached)) near_only = cached;
        } else {
            if (!o.status_only) fs::create_directories(dir);
            file = cached;
            if (fs::is_regular_file(near)) near_only = near;
        }
    }
    CatalogueSource want;
    want.grid_path = in.density_path;
    want.stamp = in.stamp;
    want.coarsen = k;
    want.sim = in.sim;
    want.snap = in.snap;
    want.method = in.method;
    want.prefix = in.prefix;
    if (in.box_known) want.frame = fr;
    std::string why;
    bool reuse = !o.force && read_catalogue(file.generic_string(), s, want, res.cat, res.src, res.extrema, why);
    if (!reuse && !o.force && !near_only.empty()) {   // one beside the data that matches (a run's own build)
        std::string why_near;
        if (read_catalogue(near_only.generic_string(), s, want, res.cat, res.src, res.extrema, why_near)) {
            file = near_only;
            reuse = true;
        }
    }
    res.file = file.generic_string();
    res.cached = reuse;
    if (reuse) {
        say(who + ": " + file.generic_string() + " (cached)");
        return res;
    }
    if (o.status_only) {
        res.why = why.empty() ? "no catalogue yet" : why;
        return res;
    }
    say(who + ": " + in.root + ": " + std::to_string(fr.n) + "^" + std::to_string(in.dim) + " cells" +
        (k > 1 ? " (blocks of " + std::to_string(k) + " averaged)" : "") + ", sigma " + gfmt(s.sigma_cells) +
        " cells = " + gfmt(s.sigma_cells * fr.cell_mpc, 4) + " Mpc, footprint " + std::to_string(s.footprint) +
        (in.box_known ? "" : " (no box found, cells of 1 Mpc: --box-mpc gives it)") +
        (fr.periodic ? "" : ", a region with edges") + (why == "no catalogue yet" || why.empty() ? "" : " (the file there was " + why + ")"));
    StageClock clock;
    Grid<float> rho = read_density(in, k);
    clock.mark("read");
    Extrema pm;
    res.cat = build_void_catalogue(rho, fr, s, [&] { return read_density(in, k); },
                                   o.no_extrema || !fr.periodic || in.dim != 3 ? nullptr : &pm);
    rho.release();
    clock.mark("catalogue");
    res.extrema.clear();
    if (!pm.coords.empty()) res.extrema.push_back(std::move(pm));
    if (!o.no_extrema) {
        StageClock parts;   // (the pieces of field_extrema)
        Grid<float> div = read_field(in, "divergence", k);
        parts.mark("read_divergence");
        if (div.size())
            res.extrema.push_back(smoothed_maxima(div, fr, s.sigma_cells, s.footprint, "velocity_divergence", 0.0f, s.smoothing));
        div.release();
        parts.mark("divergence_maxima");
        Grid<float> st = read_field(in, "streams", k);
        parts.mark("read_streams");
        if (st.size()) res.extrema.push_back(single_stream_regions(st, nullptr, fr, s.footprint, 2.0));
        clock.mark("field_extrema");
    }
    write_catalogue(file.generic_string(), res.cat, want, res.extrema);
    clock.mark("write");
    size_t resolved = 0;
    for (auto w : res.cat.well_resolved) resolved += w;
    std::string ex;
    for (const auto& x : res.extrema) ex += ", " + std::to_string(x.coords.size()) + " " + x.field + " " + x.kind;
    say(who + ": " + std::to_string(res.cat.size()) + " minima, " + std::to_string(resolved) + " resolved" + ex + " -> " +
        file.generic_string());
    res.src = want;
    return res;
}

double sigma_cells_at(const OutputInput& in, const CatalogueOptions& o, double sigma_mpc, int k) {
    return o.smooth_cells > 0 ? o.smooth_cells / k : sigma_cells_for(sigma_mpc, in.frame.cell_mpc * k);
}

int blocks_that_fit(const OutputInput& in, const CatalogueOptions& o, double bytes_per_cell) {
    const double avail = build_memory(o);
    for (int c : {1, 2, 4, 8}) {
        if (in.n % c) break;
        double cells = 1;
        for (int a = 0; a < in.dim; a++) cells *= double(in.n / c);
        if (avail <= 0 || bytes_per_cell * cells <= avail - kHeadroom) return c;
    }
    return 0;
}

void add_catalogue_options(po::options_description& opts, CatalogueOptions& o, InputOverrides& ov,
                           std::string& estimator, double& box_mpc) {
    (void)ov;
    opts.add_options()
        ("smooth-mpc", po::value(&o.smooth_mpc), "the catalogue's smoothing length in Mpc (default: 10 cells of a 512^3 grid of the box)")
        ("smooth-cells", po::value(&o.smooth_cells), "the smoothing length in cells instead (the footprint stays 11)")
        ("footprint", po::value(&o.footprint), "the minima finder's box in cells (odd; default: the odd number nearest 1.1 sigma)")
        ("coarsen", po::value(&o.coarsen), "average blocks of this many cells a side first (default: 1, or the smallest of 2, 4, 8 that fits in memory)")
        ("memory-gb", po::value(&o.memory_gb), "the memory the build may use (default: 60% of the RAM, the same every run)")
        ("estimator", po::value(&estimator), "a snapshot folder's grids: ps or dtfe (default: PS-DTFE when present)")
        ("box-mpc", po::value(&box_mpc), "the box side in Mpc, when the output does not say it")
        ("cache-dir", po::value(&o.cache_dir), "write catalogues here, never beside the data (a matching one beside the grids is still read); default: beside the grids when that folder is writable, else the cache")
        ("python", po::bool_switch(&o.python), "the void catalogue under the Python pipeline's rules (lamina voids --python)")
        ("smoothing", po::value(&o.smoothing), "the catalogue's smoothing of a periodic grid: real (default: three float32 passes as scipy's) or fourier (one product in Fourier space, the same kernel, rounded once; file tag _fourier)")
        ("gate", po::value(&o.gate), "the resolution gate: none (default), voids of any size, or ellipsoid, which leaves out those with a semi-axis over 10 smoothing lengths or half the box (the default under --python)");
}

}  // namespace lamina
