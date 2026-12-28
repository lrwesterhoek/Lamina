// lamina: the analysis program. The commands: command_groups() below; 'voids' and 'resources' are here, the others in the tool_*.cc.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <string>
#include <thread>
#include <vector>
#include "../posix_compat.h"

#include <boost/json.hpp>
#include <boost/program_options.hpp>
#include <omp.h>

#include "../allocator_cache.h"
#include "../env_knobs.h"
#include "../machine_limits.h"
#include "batch_job.h"
#include "catalogue_io.h"
#include "extrema.h"
#include "grid_input.h"
#include "h5util.h"
#include "numpy_ops.h"
#include "spectral.h"
#include "cli.h"
#include "tools.h"
#include "util.h"
#include "void_source.h"
#include "voids.h"

// the build's git revision and time (build_info.cc)
char const* dtfeBuildRevision();
char const* dtfeBuildTime();

namespace fs = std::filesystem;
namespace po = boost::program_options;
using namespace lamina;

namespace {

void say(const std::string& s) { std::cerr << s << std::endl; }

int run_voids(int argc, char** argv) {
    std::string path, out, cache_dir, estimator;
    double smooth_mpc = 0, smooth_cells = 0, box_mpc = 0, memory_gb = 0;
    int coarsen = 0, footprint = 0, threads = 0, dim = 0;
    std::vector<double> region;
    bool json = false, force = false, python = false, sparse = false, no_raw = false, no_extrema = false, periodic = false, open = false;
    bool status = false;
    std::string gate, smoothing;
    po::options_description opts("lamina voids <output> [options]\n\n"
                                 "The void catalogue of one output: the minima of its smoothed density contrast with their "
                                 "radii, ellipsoids and shapes, and the extrema of its other fields. <output> is a grid set's "
                                 "root ('<folder>/<prefix>'), its density file, a snapshot folder or a stack's folder. The "
                                 "catalogue is kept and reused while the grid and the settings are the same.\n\n"
                                 "Options");
    opts.add_options()
        ("help,h", "this help")
        ("smooth-mpc", po::value(&smooth_mpc), "the smoothing length in Mpc (default: 10 cells of a 512^3 grid of the box)")
        ("smooth-cells", po::value(&smooth_cells), "the smoothing length in cells instead (the footprint stays 11; with --sparse the window follows the smoothing)")
        ("footprint", po::value(&footprint), "the minima finder's box in cells, odd (default: about 1.1 smoothing lengths)")
        ("coarsen", po::value(&coarsen), "first average blocks of this many cells a side (default: what fits in memory)")
        ("memory-gb", po::value(&memory_gb), "the memory the build may use (default: 60% of the RAM)")
        ("estimator", po::value(&estimator), "a snapshot folder's grids: ps or dtfe (default: PS-DTFE when present)")
        ("box-mpc", po::value(&box_mpc), "the box side in Mpc, when the output does not say it")
        ("region", po::value(&region)->multitoken(), "the grid's region in Mpc: x0 x1 y0 y1 [z0 z1]")
        ("periodic", po::bool_switch(&periodic), "treat the grid as periodic")
        ("open", po::bool_switch(&open), "treat the grid as a region with edges (not periodic)")
        ("dim", po::value(&dim), "2 or 3, when the file size leaves it open")
        ("out,o", po::value(&out), "the catalogue file (default: next to the grids)")
        ("cache-dir", po::value(&cache_dir), "write catalogues here (default: beside the grids when writable, else the cache)")
        ("json", po::bool_switch(&json), "print the catalogue as one line of JSON")
        ("force", po::bool_switch(&force), "build again even when the file matches")
        ("status", po::bool_switch(&status), "build nothing: print the catalogue's state as JSON: cached, stale, absent or error")
        ("python", po::bool_switch(&python), "the rules of the old Python pipeline (rebuilds its catalogues)")
        ("gate", po::value(&gate), "none (default): voids of any size; ellipsoid: none with a semi-axis over 10 smoothing "
                                   "lengths or half the box")
        ("sparse", po::bool_switch(&sparse), "for halos and other sparse samples: a deeper void takes only those inside "
                                             "the radius of half its depth; a minimum is the least within half a "
                                             "smoothing length (file tag _sparse)")
        ("smoothing", po::value(&smoothing), "a periodic grid's smoothing: real (default) or fourier (the same kernel; file tag "
                                             "_fourier)")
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
        po::store(po::command_line_parser(argc, argv).options(all).positional(pos).style(kCliStyle).run(), vm);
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

    auto state_line = [](const std::string& state, const std::string& why, const std::string& file) {
        boost::json::object o{{"state", state}, {"why", why}, {"file", file}};
        std::cout << boost::json::serialize(o) << std::endl;
    };
    InputOverrides ov;
    if (box_mpc > 0) ov.box_mpc = box_mpc;
    if (!region.empty()) ov.region = region;
    if (periodic) ov.periodic = true;
    if (open) ov.periodic = false;
    if (dim) ov.dim = dim;
    ov.estimator = estimator;
    try {
        const OutputInput in = find_output(path, ov);
        CatalogueOptions o;
        o.smooth_mpc = smooth_mpc;
        o.smooth_cells = smooth_cells;
        o.memory_gb = memory_gb;
        o.coarsen = coarsen;
        o.footprint = footprint;
        o.python = python;
        o.sparse = sparse;
        o.no_raw = no_raw;
        o.no_extrema = no_extrema;
        o.force = force;
        o.out = out;
        o.cache_dir = cache_dir;
        o.gate = gate;
        o.smoothing = smoothing;
        o.status_only = status;
        CatalogueResult r;
        try {
            r = catalogue_for(in, o, "lamina voids", status ? std::function<void(const std::string&)>([](const std::string&) {}) : std::function<void(const std::string&)>(say));
        } catch (const CatalogueRefused& e) {
            if (status) {
                state_line("error", e.what(), "");
                return 0;
            }
            say(std::string("lamina voids: ") + e.what());
            return 1;
        }
        if (status) {
            state_line(r.cached ? "cached" : r.why == "no catalogue yet" ? "absent" : "stale", r.cached ? "" : r.why,
                       r.file);
            return 0;
        }
        if (json) std::cout << outlines_json(r.cat, r.src, r.extrema, r.production ? 0.0 : r.sigma_mpc) << "\n";
        return 0;
    } catch (const std::exception& e) {
        if (status) {
            state_line("error", e.what(), "");
            return 0;
        }
        say(std::string("lamina voids: no catalogue for ") + path + ": " + e.what());
        return 1;
    }
}

}  // namespace

namespace {
// lamina resources: what this machine, container or batch job gives the programs (CPUs, memory, MPI tasks, time),
// and where each number comes from. For job logs and for checking a cluster setup.
int run_resources(int argc, char** argv) {
    const bool json = argc > 1 && std::string(argv[1]) == "--json";
    if (argc > 1 && !json) {
        std::cout << "lamina resources [--json]\n\nThe CPUs and memory this computer, container or batch job gives "
                     "the programs (Lamina follows the smallest limit), and a Slurm job's tasks, nodes and time left."
                  << std::endl;
        return std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h" ? 0 : 2;
    }
    const auto l = machine_limits::limits(int(std::thread::hardware_concurrency()));
    const double phys = double(sysconf(_SC_PHYS_PAGES)) * double(sysconf(_SC_PAGE_SIZE));
    const double mem = lamina::physical_memory_bytes(), avail = lamina::available_memory_bytes();
    const double left = lamina::batch_job::seconds_left();
    boost::json::object o{{"cpus", l.cpus},
                          {"cpus_from", l.cpus_by},
                          {"hardware_threads", l.hardware},
                          {"affinity_cpus", l.affinity},
                          {"cgroup_cpu_quota", l.quota},
                          {"slurm_cpus", l.slurm_cpus},
                          {"openmp_threads", omp_get_max_threads()},
                          {"memory_bytes", mem},
                          {"physical_memory_bytes", phys},
                          {"cgroup_memory_bytes", l.cgroup_memory},
                          {"slurm_memory_bytes", l.slurm_memory},
                          {"available_bytes", avail},
                          {"cgroup", l.cgroup_version ? "v" + std::to_string(l.cgroup_version) + " " + l.cgroup_dir : std::string()},
                          {"slurm_job", lamina::batch_job::env("SLURM_JOB_ID")},
                          {"slurm_nodes", lamina::batch_job::nodes()},
                          {"slurm_tasks", lamina::batch_job::tasks()},
                          {"seconds_left", left}};
    if (json) {
        std::cout << boost::json::serialize(o) << std::endl;
        return 0;
    }
    char b[512];
    auto size = [](double v) { return v > 0 ? gb::memory(v) : std::string("-"); };
    auto count = [](double v) {
        char t[32];
        std::snprintf(t, sizeof t, v > 0 ? "%g" : "-", v);
        return std::string(t);
    };
    std::snprintf(b, sizeof b, "CPUs: %d (from %s; hardware threads %d, affinity %s, cgroup quota %s, Slurm %s); OpenMP threads %d",
                  l.cpus, l.cpus_by.c_str(), l.hardware, count(l.affinity).c_str(), count(l.quota).c_str(),
                  count(l.slurm_cpus).c_str(), omp_get_max_threads());
    std::cout << b << "\n";
    std::cout << "memory: " << size(mem) << " (physical " << size(phys) << ", cgroup " << size(l.cgroup_memory) << ", Slurm "
              << size(l.slurm_memory) << "); available now " << size(avail) << "\n";
    if (lamina::batch_job::in_slurm())
        std::cout << "Slurm job " << lamina::batch_job::env("SLURM_JOB_ID") << ": " << lamina::batch_job::nodes() << " node(s), "
                  << lamina::batch_job::tasks() << " task(s), "
                  << (left > 0 ? std::to_string(int(left / 60)) + " min left" : std::string("time left unknown")) << "\n";
    return 0;
}

// Every command: the overview of 'lamina --help', group by group, and what main calls.
struct Command {
    const char* name;
    const char* what;
    int (*run)(int, char**);
};
struct CommandGroup {
    const char* title;
    std::vector<Command> commands;
};

const std::vector<CommandGroup>& command_groups() {
    static const std::vector<CommandGroup> groups = {
        {"Grids of a snapshot",
         {{"run", "grid snapshots with PS-DTFE or standard DTFE", run_run},
          {"runs", "earlier runs: settings, files, what failed", run_runs},
          {"job", "the checks and commands of a saved job of the app", run_job},
          {"diskplan", "the files a run will write, and whether they fit", run_diskplan},
          {"meanfield", "gradient, divergence, shear, vorticity of the mean flow", run_meanfield},
          {"streams", "maps of the streams in each cell", run_streams},
          {"stream-velocities", "every stream at chosen points: density, velocity, origin", run_stream_velocities},
          {"multistream", "the volume with 3 streams or more, counted at points", run_multistream},
          {"fold-class", "void, wall, filament or halo from the folds of the matter", run_fold_class},
          {"nexus", "node, filament, wall or void from the shape of the density", run_nexus},
          {"tng-fields", "TNG's own potential, velocity dispersion and gas as grids", run_tng_fields},
          {"coarse", "coarse copies of an output's grids", run_coarse},
          {"bricks", "fast-read copies of an output's grids", run_bricks},
          {"compare", "two outputs of one snapshot compared", run_compare},
          {"manifest", "how each file of an output was made", run_manifest},
          {"field-table", "every grid file an output can hold", run_field_table}}},
        {"Snapshots and simulations",
         {{"demo-snapshot", "a small synthetic snapshot for a first run", run_demo_snapshot},
          {"merge", "a TNG snapshot's chunks in one file", run_merge},
          {"ics", "TNG initial conditions without h in the units", run_ics},
          {"redshifts", "the redshifts of a simulation's snapshots", run_redshifts},
          {"quijote", "a downloaded Quijote box as a simulation", run_quijote},
          {"twin", "a lattice-start simulation of a TNG or 1 Gpc box", run_twin},
          {"box-set", "many boxes with different seeds and their voids", run_box_set},
          {"zoom", "a cluster of a twin again with more particles", run_zoom},
          {"anti-halos", "a twin against its mirror universe", run_anti_halos}}},
        {"Slices and points",
         {{"stack", "a stack of slices through the box", run_stack},
          {"columns", "a stack's copies for planes across the slices", run_columns},
          {"plane", "the sample points of a hi-res slice", run_plane},
          {"pointmaps", "maps of a plane's or a stack's points", run_pointmaps}}},
        {"Voids",
         {{"voids", "the void catalogue of an output", run_voids},
          {"export", "the void catalogue as CSV and HDF5", run_export},
          {"profiles", "stacked profiles around voids", run_profiles},
          {"environment", "void-in-void and void-in-cloud", run_environment},
          {"population", "void counts and the size function", run_population},
          {"shapes", "axis ratios, ellipticity and prolateness", run_shapes},
          {"correlation", "correlations of void shapes and directions", run_correlation},
          {"convergence", "the voids of a coarser grid or another output, one by one", run_convergence},
          {"track", "the deepest voids followed back in time", run_track},
          {"fate", "which voids survive, merge or split between snapshots", run_fate},
          {"basins", "which voids grow, merge or collapse", run_basins},
          {"void-tree", "which void lies inside which", run_void_tree},
          {"phi-voids", "the potential's maxima among the voids", run_phi_voids}}},
        {"Fields",
         {{"slices", "the three middle slices of an output", run_slices},
          {"fields", "critical points, Hessian eigenvalues and potential", run_fields},
          {"fieldstats", "statistics of the critical points and eigenvalues", run_fieldstats},
          {"critical", "a field's critical points, ranked by persistence", run_critical},
          {"skeleton", "the caustic skeleton", run_skeleton},
          {"skeleton-mesh", "the caustic skeleton as surfaces and lines", run_skeleton_mesh},
          {"spectrum", "the density power spectrum against theory", run_spectrum},
          {"veldiv", "velocity divergence against density", run_veldiv},
          {"shear", "magnitude and triaxiality of the shear", run_shear}}},
        {"Halos",
         {{"halos", "subhalos followed back along their merger tree", run_halos},
          {"halo-assembly", "formation, accretion and mergers against environment", run_halo_assembly},
          {"void-halos", "halos in and around voids", run_void_halos},
          {"phase-halos", "halos in the phase-space fields", run_phase_halos},
          {"tidal-torque", "the spin predicted by tidal torques", run_tidal_torque},
          {"satellites", "the orbits of satellites", run_satellites}}},
        {"The app and this computer",
         {{"explore", "what the app's Explore tab reads", run_explore},
          {"resources", "the CPUs, memory and time this computer or batch job gives", run_resources},
          {"split-log", "a run's short log on screen, the whole one in a file", run_split_log}}}};
    return groups;
}

std::string usage() {
    std::string s = "usage: lamina <command> [options]\n";
    size_t wide = 0;
    for (const auto& g : command_groups())
        for (const auto& c : g.commands) wide = std::max(wide, std::string(c.name).size() + 2);
    for (const auto& g : command_groups()) {
        s += std::string("\n") + g.title + "\n";
        for (const auto& c : g.commands) {
            const std::string name = c.name;
            s += "  " + name + std::string(wide - name.size(), ' ') + c.what + "\n";
        }
    }
    return s + "\n'lamina <command> --help' lists a command's options; 'lamina --version' names the build.";
}

// (HDF5 falls over a file it could not close, a full disk, as the program ends)
int leave(int rc) {
    if (!h5::Id::file_lost()) return rc;
    std::cout.flush();
    std::cerr.flush();
    std::fflush(nullptr);
    std::_Exit(rc);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "split-log") return run_split_log(argc - 1, argv + 1);
    if (argc > 1 && std::string(argv[1]) == "nexus") restartWithoutAllocatorCache(argv);     // (its arrays come and go, each GBs large)
    lamina::background_process_qos();      // (the app's searches ahead: before OpenMP starts its threads)
    // OpenMP's default is the CPUs this process may run on, which misses a container's CPU quota: take the smaller
    // (on this thread, which runs the tools' parallel loops; OMP_NUM_THREADS, when set, is kept)
    if (!std::getenv("OMP_NUM_THREADS")) {
        int n = lamina::usable_threads();
        if (Env::flag("LAMINA_BACKGROUND")) n = std::min(n, lamina::kBackgroundThreads);
        if (n < omp_get_max_threads()) omp_set_num_threads(n);
    }
    if (argc < 2) {
        std::cerr << usage() << std::endl;
        return 2;
    }
    const std::string cmd = argv[1];
    if (cmd == "-h" || cmd == "--help" || cmd == "help") {
        std::cout << usage() << std::endl;
        return 0;
    }
    if (cmd == "--version") {
        std::cout << "lamina " << dtfeBuildRevision() << " (built " << dtfeBuildTime() << ")" << std::endl;
        return 0;
    }
    for (const auto& g : command_groups())
        for (const auto& c : g.commands)
            if (cmd == c.name) return leave(c.run(argc - 1, argv + 1));
    std::cerr << "lamina: there is no command '" << cmd << "'; 'lamina --help' lists them" << std::endl;
    return 2;
}
