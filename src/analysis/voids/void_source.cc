#include "void_source.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include "../../env_knobs.h"
#include "../../posix_compat.h"

#include "../base/cli.h"
#include "extrema.h"
#include "../base/numpy_ops.h"
#include "../runs/run_times.h"
#include "../base/util.h"

namespace fs = std::filesystem;
namespace po = boost::program_options;

namespace lamina {

namespace {

constexpr double kProductionCells = 10.0;    // the production smoothing: 10 cells of a 512^3 grid of the box
constexpr double kProductionGrid = 512.0;
constexpr double kCoarseMinSigma = 4.0;      // a block average keeps the smoothing over at least this many cells
constexpr double kPlanPerCellPython = 17.0;  // kVoidPlanPerCell under --python (its transforms are in float32)

// sigma in cells of a grid of 'cell_mpc' for a smoothing of sigma_mpc (rounded to 1e-9).
double sigma_cells_for(double sigma_mpc, double cell_mpc) { return py_round(sigma_mpc / cell_mpc, 9); }

bool writable_dir(const fs::path& d) { return access(d.generic_string().c_str(), W_OK) == 0; }

double build_memory(const CatalogueOptions& o) { return o.memory_gb > 0 ? o.memory_gb * gb::kMemory : void_plan_bytes(); }
double plan_room(const CatalogueOptions& o) {
    const double avail = build_memory(o);
    return avail > 0 ? avail - kVoidPlanSpare : std::numeric_limits<double>::infinity();
}

// the bytes a cell a catalogue is planned with
double plan_per_cell(const CatalogueOptions& o) { return o.python ? kPlanPerCellPython : kVoidPlanPerCell; }

}  // namespace

double smoothing_mpc(const OutputInput& in, const CatalogueOptions& o) {
    return o.smooth_cells > 0 ? o.smooth_cells * in.frame.cell_mpc
         : o.smooth_mpc > 0 ? o.smooth_mpc
         : kProductionCells * (in.full_box_mpc / kProductionGrid);
}

int catalogue_blocks(const OutputInput& in, const CatalogueOptions& o, double sigma_mpc) {
    int most = 1;
    while (most < 8 && sigma_cells_at(in, o, sigma_mpc, 2 * most) >= kCoarseMinSigma) most *= 2;
    return blocks_that_fit({"", in.n, plan_per_cell(o), 0, in.dim}, plan_room(o), most);
}

CatalogueOptions with_blocks(const OutputInput& in, CatalogueOptions o) {
    if (o.coarsen > 0) return o;
    o.coarsen = catalogue_blocks(in, o, smoothing_mpc(in, o));
    o.whole = o.coarsen == 0;
    return o;
}

void need_whole_grid(const OutputInput& in, const CatalogueOptions& o, const std::string& what, double per_cell) {
    if (!o.whole || o.coarsen > 0) return;
    blocks_or_refuse({what, in.n, per_cell, 0, in.dim}, o.memory_gb > 0 ? o.memory_gb * gb::kMemory : free_memory_room(), 1,
                     "--coarsen 2 averages blocks of 2 cells a side first, --coarsen 1 tries it all the same");
}

CatalogueResult catalogue_for(const OutputInput& in, const CatalogueOptions& o, const std::string& who,
                              const std::function<void(const std::string&)>& say) {
    CatalogueResult res;
    const double cell = in.frame.cell_mpc;
    res.production = !(o.smooth_mpc > 0) && !(o.smooth_cells > 0);
    const double sigma_mpc = res.sigma_mpc = smoothing_mpc(in, o);
    // the block size: given, else what fits in memory
    int k = o.coarsen > 0 ? o.coarsen : o.whole ? 1 : catalogue_blocks(in, o, sigma_mpc);
    if (!k)
        throw CatalogueRefused("too little memory for this grid (" +
                               gb::memory(plan_per_cell(o) * std::pow(double(in.n), in.dim)) +
                               "): choose a larger smoothing");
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
    s.sigma_cells = sigma_cells_at(in, o, sigma_mpc, k);
    s.footprint = o.footprint > 0 ? o.footprint : (o.smooth_cells > 0 ? 11 : footprint_for(s.sigma_cells));
    if (o.sparse && o.python) throw CatalogueRefused("--python is the old pipeline's rules: not with --sparse");
    if (o.sparse && o.footprint > 0) throw CatalogueRefused("--footprint is a box of whole cells: not with --sparse, whose window follows the smoothing");
    if (o.sparse) s.window_rule = "sigma", s.distinct_rule = "measured";
    s.raw = !o.no_raw;
    const std::string gate = void_gate(o);
    if (gate != "ellipsoid" && gate != "none") throw CatalogueRefused("--gate must be none or ellipsoid, got " + gate);
    if (gate == "none") s.max_axis_sigma = s.max_axis_box_frac = std::numeric_limits<double>::infinity();
    // the catalogue's file: next to the grids, tagged by a non-production smoothing and a block average
    std::string tag;
    if (!res.production) tag += "_s" + fmt_g(o.smooth_cells > 0 ? o.smooth_cells * cell : o.smooth_mpc) + "Mpc";
    if (k > 1) tag += "_avg" + std::to_string(k);
    if (gate == "none") tag += "_gatenone";   // (always named: an untagged file holds the ellipsoid gate's voids)
    if (o.python) tag += "_py";
    if (s.smoothing == "fourier") tag += "_fourier";
    if (o.sparse) tag += "_sparse";
    // given --cache-dir (the app's), it is written there and one next to the grids is only read: nothing is
    // written beside the data. Without it, beside the grids when that folder is writable (one in the cache, the
    // app's, is read first if it matches), else in the cache. The app's cache is this one (jobs::void_cache_dir).
    fs::path file, near_only;
    const auto place = [&](const std::string& tagged) {
        file = o.out;
        near_only.clear();
        if (!file.empty()) return;
        const fs::path near = in.kind == "stack" ? fs::path(in.root) / ("voids" + tagged + ".h5")
                                                 : fs::path(in.root + ".voids" + tagged + ".h5");
        const fs::path dir = o.cache_dir.empty() ? fs::path(cache_root()) / "voids" : fs::path(o.cache_dir);
        const size_t h = std::hash<std::string>{}(in.root);
        char hx[20];
        std::snprintf(hx, sizeof hx, "%016zx", h);
        const fs::path cached = dir / (fs::path(in.root).filename().generic_string() + "_" + hx + tagged + ".h5");
        if (o.cache_dir.empty() && writable_dir(near.parent_path())) {
            file = near;
            if (fs::is_regular_file(cached)) near_only = cached;
        } else {
            if (!o.status_only) fs::create_directories(dir);
            file = cached;
            if (fs::is_regular_file(near)) near_only = near;
        }
    };
    CatalogueSource want;
    want.grid_path = in.density_path;
    want.stamp = in.stamp;
    want.coarsen = k;
    want.sim = in.sim;
    want.snap = in.snap;
    want.method = in.method;
    want.prefix = in.prefix;
    if (in.box_known) want.frame = fr;
    want.extrema = !o.no_extrema;
    std::string why;
    const auto find = [&] {
        if (o.force) return false;
        why.clear();
        if (read_catalogue(file.generic_string(), s, want, res.cat, res.src, res.extrema, why)) return true;
        std::string why_near;                         // one beside the data that matches (a run's own build)
        if (near_only.empty() || !read_catalogue(near_only.generic_string(), s, want, res.cat, res.src, res.extrema, why_near))
            return false;
        file = near_only;
        return true;
    };
    place(tag);
    bool reuse = find();
    if (!reuse && o.light && o.out.empty()) {
        s.raw = want.extrema = false;
        place(tag + "_light");
        reuse = find();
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
    need_whole_grid(in, o, "the catalogue needs",
                    o.python ? kPlanPerCellPython : void_build_bytes(double(in.n), s.sigma_cells) / std::pow(double(in.n), 3));
    say(who + ": " + in.root + ": " + std::to_string(fr.n) + "^" + std::to_string(in.dim) + " cells" +
        (k > 1 ? " (blocks of " + std::to_string(k) + " averaged)" : "") + ", sigma " + fmt_g(s.sigma_cells) +
        " cells = " + fmt_g(s.sigma_cells * fr.cell_mpc, 4) + " Mpc, " + (s.window_rule == "sigma" ? "window " + fmt_g(window_half(s.sigma_cells)) + " cells each way"
                                                                           : "footprint " + std::to_string(s.footprint)) +
        (in.box_known ? "" : " (no box found, cells of 1 Mpc: --box-mpc gives it)") +
        (fr.periodic ? "" : ", a region with edges") + (why == "no catalogue yet" || why.empty() ? "" : " (the file there was " + why + ")"));
    const auto t0 = std::chrono::steady_clock::now();
    StageClock clock;
    const bool held = o.density && o.density->dim == in.dim && o.density->n0 == fr.n;
    Grid<float> rho = held ? *o.density : read_density(in, k);
    clock.mark("read");
    Extrema pm;
    res.cat = build_void_catalogue(rho, fr, s, [&] { return read_density(in, k); },
                                   !want.extrema || !fr.periodic || in.dim != 3 ? nullptr : &pm);
    rho.release();
    clock.mark("catalogue");
    res.extrema.clear();
    if (!pm.coords.empty()) res.extrema.push_back(std::move(pm));
    if (want.extrema) {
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
    size_t distinct = 0;
    for (auto d : res.cat.distinct) distinct += d;
    if (!o.sparse && !o.python && res.cat.n_far_claimed >= 5 && 20 * size_t(res.cat.n_far_claimed) >= distinct)
        say(who + ": note: " + std::to_string(res.cat.n_far_claimed) + " of the voids that are not distinct lie past the half-depth radius of the deeper "
            "void whose sphere takes them, " + std::to_string(res.cat.n_far_most) + " of them in one of " + fmt_g(res.cat.far_most_cells * fr.cell_mpc, 3) +
            " Mpc (" + std::to_string(distinct) + " are distinct); in 'lamina voids --sparse' a void takes none past that radius");
    res.src = want;
    // (a search in the background, beside other work (LAMINA_BESIDE, set by 'lamina run'), or under --python's rules, takes
    // longer than one asked for)
    if (in.dim == 3 && !o.python && !::Env::flag("LAMINA_BACKGROUND") && !::Env::flag("LAMINA_BESIDE")) {
        auto t = times::smoothed_search("voids", in.n, sigma_mpc / cell);
        t.what = in.sim, t.engine = "CPU", t.peak_gb = times::own_peak_gb();
        t.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        times::record(t);
    }
    return res;
}

double sigma_cells_at(const OutputInput& in, const CatalogueOptions& o, double sigma_mpc, int k) {
    return o.smooth_cells > 0 ? o.smooth_cells / k : sigma_cells_for(sigma_mpc, in.frame.cell_mpc * k);
}

std::string plan_room_text(const CatalogueOptions& o) {
    return gb::memory(build_memory(o)) + " less " + gb::memory(kVoidPlanSpare) + " kept free";
}

int blocks_that_fit(const OutputInput& in, const CatalogueOptions& o, double bytes_per_cell) {
    return blocks_that_fit({"", in.n, bytes_per_cell, 0, in.dim}, plan_room(o));
}

void add_catalogue_options(po::options_description& opts, CatalogueOptions& o, InputOverrides& ov,
                           std::string& estimator, double& box_mpc) {
    (void)ov;
    opts.add_options()
        ("smooth-mpc", with_default(o.smooth_mpc), "the catalogue's smoothing length in Mpc (default: 10 cells of a 512^3 "
                                                   "grid of the box)")
        ("smooth-cells", with_default(o.smooth_cells), "the smoothing length in cells instead (the footprint stays 11; with "
                                                       "--sparse the window follows the smoothing)")
        ("footprint", with_default(o.footprint), "the minima finder's box in cells, odd (default: about 1.1 smoothing lengths)")
        ("coarsen", with_default(o.coarsen), o.whole ? "first average blocks of this many cells a side (default: 1, the grid's own cells)"
                                                      : "first average blocks of this many cells a side (default: what fits in memory)")
        ("memory-gb", with_default(o.memory_gb), "the memory the build may use (default: 60% of the RAM)")
        ("estimator", with_default(estimator), "a snapshot folder's grids: ps or dtfe (default: PS-DTFE when present)")
        ("box-mpc", with_default(box_mpc), "the box side in Mpc, when the output does not say it")
        ("cache-dir", with_default(o.cache_dir), "write catalogues here (default: beside the grids when writable, else the "
                                                 "cache)")
        ("python", po::bool_switch(&o.python), "the void catalogue under the rules of the old Python pipeline (reproduces its catalogues)")
        ("sparse", po::bool_switch(&o.sparse), "the voids of halos and other sparse samples: a deeper void takes only those inside "
                                               "the radius of half its depth; a minimum is the least within half a smoothing length (file tag _sparse)")
        ("smoothing", with_default(o.smoothing), "how the catalogue smooths a periodic grid: real (default) or fourier (the "
                                                 "same kernel; file tag _fourier)")
        ("gate", with_default(o.gate), "none (default): voids of any size; ellipsoid: none with a semi-axis over 10 "
                                       "smoothing lengths or half the box");
}

}  // namespace lamina
