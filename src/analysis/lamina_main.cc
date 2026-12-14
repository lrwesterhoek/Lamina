// lamina: the analysis program. Subcommands:
//   voids   the void catalogue of one output (density minima, radii, ellipsoids) and the extrema of its other fields,
//           written next to its grids; --json prints what the launcher's Explore map draws.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <string>
#include <unistd.h>

#include <boost/program_options.hpp>
#include <omp.h>

#include "catalogue_io.h"
#include "extrema.h"
#include "grid_input.h"
#include "numpy_ops.h"
#include "spectral.h"
#include "voids.h"

namespace fs = std::filesystem;
namespace po = boost::program_options;
using namespace lamina;

namespace {

constexpr double kProductionCells = 10.0;    // the production smoothing: 10 cells of a 512^3 grid of the box
constexpr double kProductionGrid = 512.0;
constexpr double kCoarseMinSigma = 4.0;      // a block average keeps the smoothing over at least this many cells
// the build's peak per cell: contrast, transform, work copy, potential; the transform and work copy in double (the
// default rules) or float32 (--python). Measured at 512^3: 28.6 and 16.5 on macOS, 24.3 and 16.3 on Linux
constexpr double kBytesPerCell = 29.0, kBytesPerCellPython = 17.0;
constexpr double kHeadroom = 4e9;

void say(const std::string& s) { std::cerr << s << std::endl; }

std::string gfmt(double v, int digits = 6) {
    char b[48];
    std::snprintf(b, sizeof b, "%.*g", digits, v);
    return b;
}

// sigma in cells of a grid of 'cell_mpc' for a smoothing of sigma_mpc (pipeline.set_smoothing: rounded to 1e-9).
double sigma_cells_for(double sigma_mpc, double cell_mpc) { return py_round(sigma_mpc / cell_mpc, 9); }

bool writable_dir(const fs::path& d) { return access(d.c_str(), W_OK) == 0; }

fs::path cache_root() {
    if (const char* e = std::getenv("LAMINA_CACHE_DIR")) return e;
#ifdef __APPLE__
    if (const char* h = std::getenv("HOME")) return fs::path(h) / "Library" / "Caches" / "lamina";
#endif
    if (const char* x = std::getenv("XDG_CACHE_HOME")) return fs::path(x) / "lamina";
    if (const char* h = std::getenv("HOME")) return fs::path(h) / ".cache" / "lamina";
    return fs::temp_directory_path() / "lamina";
}

int run_voids(int argc, char** argv) {
    std::string path, out, cache_dir, estimator;
    double smooth_mpc = 0, smooth_cells = 0, box_mpc = 0, memory_gb = 0;
    int coarsen = 0, footprint = 0, threads = 0, dim = 0;
    std::vector<double> region;
    bool json = false, force = false, python = false, no_raw = false, no_extrema = false, periodic = false, open = false;
    po::options_description opts("lamina voids <output> [options]\n\n"
                                 "The void catalogue of one output: the minima of its smoothed density contrast, their "
                                 "Hessian, radii and ellipsoids, and the extrema of its other fields. <output> is a grid "
                                 "set's root ('<dir>/<prefix>'), its density file, a snapshot folder or a slice-stack "
                                 "folder. The catalogue is written next to the grids (else in the cache folder) and reused "
                                 "while the grid and the settings are the same.\n\nOptions");
    opts.add_options()
        ("help,h", "this help")
        ("smooth-mpc", po::value(&smooth_mpc), "the smoothing length in Mpc (default: 10 cells of a 512^3 grid of the box); the footprint follows it")
        ("smooth-cells", po::value(&smooth_cells), "the smoothing length in cells instead (the footprint stays 11, as the Python --smooth)")
        ("footprint", po::value(&footprint), "the minima finder's box in cells (odd; default: the odd number nearest 1.1 sigma)")
        ("coarsen", po::value(&coarsen), "average blocks of this many cells a side first (default: 1, or the smallest of 2, 4, 8 that fits in memory)")
        ("memory-gb", po::value(&memory_gb), "the memory the build may use (default: what is free now)")
        ("estimator", po::value(&estimator), "a snapshot folder's grids: ps or dtfe (default: PS-DTFE when present)")
        ("box-mpc", po::value(&box_mpc), "the box side in Mpc, when the output does not say it")
        ("region", po::value(&region)->multitoken(), "the grid's region in Mpc: x0 x1 y0 y1 [z0 z1]")
        ("periodic", po::bool_switch(&periodic), "treat the grid as periodic")
        ("open", po::bool_switch(&open), "treat the grid as a region with edges (not periodic)")
        ("dim", po::value(&dim), "2 or 3, when the file size leaves it open")
        ("out,o", po::value(&out), "the catalogue file (default: next to the grids)")
        ("cache-dir", po::value(&cache_dir), "where catalogues go when the grids' folder is not writable")
        ("json", po::bool_switch(&json), "print the catalogue as one line of JSON for the launcher's Explore map")
        ("force", po::bool_switch(&force), "build again even when the file matches")
        ("python", po::bool_switch(&python), "the Python pipeline's rules: ellipsoid size 2/sqrt(eigenvalue), overdense "
                                             "minima kept, ridge = largest shell mean, Hessian in float32 (rebuilds its "
                                             "catalogues)")
        ("no-raw", po::bool_switch(&no_raw), "skip the raw-density delta08 radii (the slowest part)")
        ("no-extrema", po::bool_switch(&no_extrema), "skip the other fields' extrema")
        ("threads", po::value(&threads), "threads (default: all cores)");
    po::options_description hidden;
    hidden.add_options()("path", po::value(&path));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    try {
        po::store(po::command_line_parser(argc, argv).options(all).positional(pos).run(), vm);
        po::notify(vm);
    } catch (const std::exception& e) {
        say(std::string("lamina voids: ") + e.what());
        return 2;
    }
    if (vm.count("help") || path.empty()) {
        std::cout << opts << std::endl;
        return path.empty() && !vm.count("help") ? 2 : 0;
    }
    if (smooth_mpc > 0 && smooth_cells > 0) {
        say("lamina voids: give --smooth-mpc or --smooth-cells, not both");
        return 2;
    }
    if (periodic && open) {
        say("lamina voids: give --periodic or --open, not both");
        return 2;
    }
    if (threads > 0) omp_set_num_threads(threads);
    fftw_threads(omp_get_max_threads());

    InputOverrides ov;
    if (box_mpc > 0) ov.box_mpc = box_mpc;
    if (!region.empty()) ov.region = region;
    if (periodic) ov.periodic = true;
    if (open) ov.periodic = false;
    if (dim) ov.dim = dim;
    ov.estimator = estimator;
    try {
        const OutputInput in = find_output(path, ov);
        const double cell = in.frame.cell_mpc;
        // the smoothing in Mpc (in cells when no box is known)
        const bool production = !(smooth_mpc > 0) && !(smooth_cells > 0);
        const double sigma_mpc = smooth_cells > 0 ? smooth_cells * cell
                               : smooth_mpc > 0 ? smooth_mpc
                               : kProductionCells * (in.full_box_mpc / kProductionGrid);
        // the block size: given, else the smallest that fits in memory with the smoothing still over 4 cells
        const double avail = memory_gb > 0 ? memory_gb * 1e9 : available_memory_bytes();
        const double bytes_per_cell = python ? kBytesPerCellPython : kBytesPerCell;
        auto cells_of = [&](int k) { double c = 1; for (int a = 0; a < in.dim; a++) c *= double(in.n / k); return c; };
        auto sigma_at = [&](int k) { return smooth_cells > 0 ? smooth_cells / k : sigma_cells_for(sigma_mpc, cell * k); };
        int k = coarsen;
        if (k <= 0) {
            k = 0;
            for (int c : {1, 2, 4, 8}) {
                if (c > 1 && (in.n % c || sigma_at(c) < kCoarseMinSigma)) break;
                if (avail <= 0 || bytes_per_cell * cells_of(c) <= avail - kHeadroom) {
                    k = c;
                    break;
                }
            }
            if (!k) {
                say("lamina voids: no catalogue for " + in.root + ": building it at " + std::to_string(in.n) +
                    " cells needs about " + gfmt(bytes_per_cell * cells_of(1) / 1e9, 3) + " GB with " +
                    gfmt(avail / 1e9, 3) + " GB free, and averaging blocks would leave the smoothing under " +
                    gfmt(kCoarseMinSigma, 2) + " cells; give --coarsen or --memory-gb");
                return 1;
            }
        }
        if (in.n % k) {
            say("lamina voids: the grid's " + std::to_string(in.n) + " cells do not divide into blocks of " + std::to_string(k));
            return 1;
        }
        Frame fr = in.frame;
        fr.n = in.n / k;
        fr.cell_mpc = cell * k;
        VoidSettings s = python ? python_settings() : VoidSettings{};
        s.sigma_cells = sigma_at(k);
        s.footprint = footprint > 0 ? footprint : (smooth_cells > 0 ? 11 : footprint_for(s.sigma_cells));
        s.raw = !no_raw;
        // the catalogue's file: next to the grids, tagged by a non-production smoothing and a block average
        std::string tag;
        if (!production) tag += "_s" + gfmt(smooth_cells > 0 ? smooth_cells * cell : smooth_mpc) + "Mpc";
        if (k > 1) tag += "_avg" + std::to_string(k);
        if (python) tag += "_py";
        // given --cache-dir (the launcher's), it is written there and one next to the grids is only read: nothing is
        // written beside the data
        fs::path file = out, near_only;
        if (file.empty()) {
            const fs::path near = in.kind == "stack" ? fs::path(in.root) / ("voids" + tag + ".h5")
                                                     : fs::path(in.root + ".voids" + tag + ".h5");
            if (cache_dir.empty() && writable_dir(near.parent_path())) file = near;
            else {
                const fs::path dir = cache_dir.empty() ? cache_root() / "voids" : fs::path(cache_dir);
                fs::create_directories(dir);
                const size_t h = std::hash<std::string>{}(in.root);
                char hx[20];
                std::snprintf(hx, sizeof hx, "%016zx", h);
                file = dir / (fs::path(in.root).filename().string() + "_" + hx + tag + ".h5");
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
        VoidCatalogue cat;
        CatalogueSource got;
        std::vector<Extrema> extrema;
        std::string why;
        bool reuse = !force && read_catalogue(file.string(), s, want, cat, got, extrema, why);
        if (!reuse && !force && !near_only.empty()) {   // one beside the data that matches (a run's own build)
            std::string why_near;
            if (read_catalogue(near_only.string(), s, want, cat, got, extrema, why_near)) {
                file = near_only;
                reuse = true;
            }
        }
        if (reuse) {
            say("lamina voids: " + file.string() + " (cached)");
        } else {
            say("lamina voids: " + in.root + ": " + std::to_string(fr.n) + "^" + std::to_string(in.dim) + " cells" +
                (k > 1 ? " (blocks of " + std::to_string(k) + " averaged)" : "") + ", sigma " + gfmt(s.sigma_cells) +
                " cells = " + gfmt(s.sigma_cells * fr.cell_mpc, 4) + " Mpc, footprint " + std::to_string(s.footprint) +
                (fr.periodic ? "" : ", a region with edges") + (why == "no catalogue yet" || why.empty() ? "" : " (the file there was " + why + ")"));
            Grid<float> rho = read_density(in, k);
            Extrema pm;
            cat = build_void_catalogue(rho, fr, s, [&] { return read_density(in, k); },
                                       no_extrema || !fr.periodic || in.dim != 3 ? nullptr : &pm);
            rho.release();
            extrema.clear();
            if (!pm.coords.empty()) extrema.push_back(std::move(pm));
            if (!no_extrema) {
                Grid<float> div = read_field(in, "divergence", k);
                if (div.size()) extrema.push_back(smoothed_maxima(div, fr, s.sigma_cells, s.footprint, "velocity_divergence", 0.0f));
                div.release();
                Grid<float> st = read_field(in, "streams", k);
                if (st.size()) extrema.push_back(single_stream_regions(st, nullptr, fr, s.footprint, 2.0));
            }
            write_catalogue(file.string(), cat, want, extrema);
            size_t resolved = 0;
            for (auto w : cat.well_resolved) resolved += w;
            std::string ex;
            for (const auto& x : extrema) ex += ", " + std::to_string(x.coords.size()) + " " + x.field + " " + x.kind;
            say("lamina voids: " + std::to_string(cat.size()) + " minima, " + std::to_string(resolved) + " resolved" + ex +
                " -> " + file.string());
            got = want;
        }
        if (json) std::cout << outlines_json(cat, got, extrema, production ? 0.0 : sigma_mpc) << "\n";
        return 0;
    } catch (const std::exception& e) {
        say(std::string("lamina voids: no catalogue for ") + path + ": " + e.what());
        return 1;
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string usage = "usage: lamina <command> [options]\n\ncommands:\n  voids   the void catalogue and field extrema of an output\n\n'lamina <command> --help' describes one.";
    if (argc < 2) {
        std::cerr << usage << std::endl;
        return 2;
    }
    const std::string cmd = argv[1];
    if (cmd == "voids") return run_voids(argc - 1, argv + 1);
    if (cmd == "-h" || cmd == "--help" || cmd == "help") {
        std::cout << usage << std::endl;
        return 0;
    }
    std::cerr << "lamina: unknown command '" << cmd << "'\n" << usage << std::endl;
    return 2;
}
