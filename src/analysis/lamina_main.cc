// lamina: the analysis program. Subcommands:
//   voids   the void catalogue of one output (density minima, radii, ellipsoids) and the extrema of its other fields,
//           written next to its grids; --json prints what the launcher's Explore map draws.
//   stack, columns, coarse, bricks, plane, meanfield, compare, merge, ics: the tools of tools.h, one file each (tool_*.cc).
//   profiles, environment, population, convergence, fate: what the void analysis measures (void_stats.h, theory.h), as tables.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <string>
#include <thread>
#include "../posix_compat.h"

#include <boost/json.hpp>
#include <boost/program_options.hpp>
#include <omp.h>

#include "../machine_limits.h"
#include "batch_job.h"
#include "catalogue_io.h"
#include "extrema.h"
#include "grid_input.h"
#include "numpy_ops.h"
#include "spectral.h"
#include "cli.h"
#include "tools.h"
#include "util.h"
#include "void_source.h"
#include "voids.h"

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
    bool json = false, force = false, python = false, no_raw = false, no_extrema = false, periodic = false, open = false;
    bool status = false;
    std::string gate, smoothing;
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
        ("memory-gb", po::value(&memory_gb), "the memory the build may use (default: 60% of the RAM, the same every run)")
        ("estimator", po::value(&estimator), "a snapshot folder's grids: ps or dtfe (default: PS-DTFE when present)")
        ("box-mpc", po::value(&box_mpc), "the box side in Mpc, when the output does not say it")
        ("region", po::value(&region)->multitoken(), "the grid's region in Mpc: x0 x1 y0 y1 [z0 z1]")
        ("periodic", po::bool_switch(&periodic), "treat the grid as periodic")
        ("open", po::bool_switch(&open), "treat the grid as a region with edges (not periodic)")
        ("dim", po::value(&dim), "2 or 3, when the file size leaves it open")
        ("out,o", po::value(&out), "the catalogue file (default: next to the grids)")
        ("cache-dir", po::value(&cache_dir), "write catalogues here, never beside the data (a matching one beside the grids is still read); default: beside the grids when that folder is writable, else the cache")
        ("json", po::bool_switch(&json), "print the catalogue as one line of JSON for the launcher's Explore map")
        ("force", po::bool_switch(&force), "build again even when the file matches")
        ("status", po::bool_switch(&status), "build nothing: print one line of JSON, the catalogue's state ('cached', "
                                             "'stale': a file built from another grid or with other settings, "
                                             "'absent', 'error'), why, and its file (the launcher's Runs tab)")
        ("python", po::bool_switch(&python), "the Python pipeline's rules: ellipsoid size 2/sqrt(eigenvalue), overdense "
                                             "minima kept, ridge = largest shell mean, Hessian in float32 (rebuilds its "
                                             "catalogues)")
        ("gate", po::value(&gate), "the resolution gate: none (default; file tag _gatenone), voids of any size, or ellipsoid, which leaves out those with a semi-axis over 10 smoothing lengths or half the box (the default under --python)")
        ("smoothing", po::value(&smoothing), "how a periodic grid is smoothed: real (default: three float32 passes as scipy's) or fourier (one product in Fourier space, the same kernel, the result rounded once; file tag _fourier)")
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
        std::cout << "lamina resources [--json]\n\nThe CPUs and memory this machine, container or batch job gives "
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
    auto gb = [](double v) {
        char t[32];
        std::snprintf(t, sizeof t, v > 0 ? "%.1f GB" : "-", v / 1e9);
        return std::string(t);
    };
    auto count = [](double v) {
        char t[32];
        std::snprintf(t, sizeof t, v > 0 ? "%g" : "-", v);
        return std::string(t);
    };
    std::snprintf(b, sizeof b, "CPUs: %d (from %s; hardware threads %d, affinity %s, cgroup quota %s, Slurm %s); OpenMP threads %d",
                  l.cpus, l.cpus_by.c_str(), l.hardware, count(l.affinity).c_str(), count(l.quota).c_str(),
                  count(l.slurm_cpus).c_str(), omp_get_max_threads());
    std::cout << b << "\n";
    std::cout << "memory: " << gb(mem) << " (physical " << gb(phys) << ", cgroup " << gb(l.cgroup_memory) << ", Slurm "
              << gb(l.slurm_memory) << "); available now " << gb(avail) << "\n";
    if (lamina::batch_job::in_slurm())
        std::cout << "Slurm job " << lamina::batch_job::env("SLURM_JOB_ID") << ": " << lamina::batch_job::nodes() << " node(s), "
                  << lamina::batch_job::tasks() << " task(s), "
                  << (left > 0 ? std::to_string(int(left / 60)) + " min left" : std::string("time left unknown")) << "\n";
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    lamina::background_process_qos();      // (the app's searches ahead: before OpenMP starts its threads)
    // OpenMP's default is the CPUs this process may run on, which misses a container's CPU quota: take the smaller
    // (on this thread, which runs the tools' parallel loops; OMP_NUM_THREADS, when set, is kept)
    if (!std::getenv("OMP_NUM_THREADS")) {
        const int n = lamina::usable_threads();
        if (n < omp_get_max_threads()) omp_set_num_threads(n);
    }
    const std::string usage =
        "usage: lamina <command> [options]\n\ncommands:\n"
        "  voids      the void catalogue and field extrema of an output\n"
        "  export     an output's void catalogue as CSV and HDF5, with units and the settings it was built with\n"
        "  stack      a whole-box stack of slices, point-evaluated or exact (resumable)\n"
        "  columns    a stack's column copies, for fast planes across the slices\n"
        "  coarse     coarse copies of an output's grids (512^3 and 256^3), for the 3D view and previews\n"
        "  bricks     fast-read copies of an output's grids (32^3 bricks: any x, y or z plane in a fraction of a second)\n"
        "  plane      an image plane's sample points (PS-DTFE --sample-points)\n"
        "  meanfield  the mean-field divergence and shear of an output's velocity\n"
        "  diskplan   the files a run and its after-steps will write, and whether they fit (the drivers' disk check)\n"
        "  field-table  every grid file an output holds: components, units, coarse rule (--json: Python's copy)\n"
        "  manifest   an output's record of how each part was made (the run, mean-field grids, coarse copies)\n"
        "  compare    compare two grid sets of one snapshot (an A/B of two deposits)\n"
        "  merge      combine a TNG snapshot's chunks into one file (and the group catalogues)\n"
        "  ics        h-free initial conditions (positions in Mpc) from a TNG IC file\n"
        "  demo-snapshot  a small synthetic snapshot (a Zel'dovich pancake) for a first run\n"
        "  profiles   void-centred stacked profiles (density, radial velocity, single-stream fraction) and their fits\n"
        "  environment  void-in-void versus void-in-cloud, by every criterion the grids allow\n"
        "  population   void counts, shapes and abundance, and the size function against linear theory\n"
        "  shapes       the void shapes (axis ratios, BBKS e, p, triaxiality): statistics, KDEs and theory\n"
        "  convergence  the voids against a coarser grid of the same output, or another estimator's, void by void\n"
        "  fate       what becomes of every void between snapshots, by its member particles (survive, merge, split, ...)\n"
        "  basins     the density's watershed basins followed by their particles: which voids grow, merge or are crushed\n"
        "  fields     the smoothed contrast's critical points, Hessian eigenvalues and potential, for the field figures\n"
        "  fieldstats the field figures' numbers: critical points' heights (pdf, fit, cdf, densities), eigenvalue percentiles, tidal alignment\n"
        "  skeleton   the caustic skeleton: collapse-class fractions, sheet / line / node components, walls around voids\n"
        "  pointmaps  point-evaluated maps ready to draw: a --sample-points plane's fields, a slice stack's slices and slabs\n"
        "  redshifts  a simulation's snapshot -> redshift table from the headers on disk\n"
        "  critical   one field's minima, saddles and maxima, ranked by persistence (Explore's critical points)\n"
        "  correlation  the voids' marked shape and orientation correlations with separation, with their random bands\n"
        "  phi-voids    how the potential's maxima sit among the voids: match fraction, separations, stacked profile\n"
        "  veldiv     the velocity divergence against the density contrast: slopes, linear theory, planes\n"
        "  spectrum   the density power spectrum P(k) against linear theory, with its Gaussian error bands\n"
        "  shear      the velocity shear's magnitude and triaxiality on the three middle slices\n"
        "  slices     the three middle slices of the density, velocity, divergence and shear (plot_DTFE's maps)\n"
        "  track      the deepest voids followed back in time: size, shape and alignment at every output\n"
        "  halos      subhalos followed back along their merger-tree branch: size, shape, spin, mergers, environment\n"
        "  void-halos halos in and around the voids: number profiles, bias, census, mass function\n"
        "  halo-assembly  halo formation, accretion and mergers against r / R_v and the web class, also at fixed mass\n"
        "  phase-halos    halos in the phase-space fields: mass by stream count and caustic class, single-stream vs non-FoF mass\n"
        "  tidal-torque   tidal-torque theory per halo: the spin predicted from the initial conditions against the actual one\n"
        "  satellites     the satellites' orbits from the merger trees: infall, pericentres, backsplash, mass loss, merging times\n"
        "  run        the batch drivers (run_ps_dtfe.sh, run_dtfe.sh, run_ps_pipeline.sh): runs or plans a batch as they do\n"
        "  runs       earlier runs read back from their run logs: settings, outputs, failed or killed attempts\n"
        "  job        a launcher job worked out from its settings: checks, commands, steps (so far: grids)\n"
        "  explore    the Explore tab's data side: the runs with grids and what their grids are\n"
        "  streams    the per-stream maps of a --ps-cell-streams output (stream counts, the heaviest streams' densities)\n"
        "  twin       a lattice-start twin of a TNG box (monofonIC + Gadget-4), for PS-DTFE's curved cells\n"
        "  box-set    many boxes with different seeds, made and searched for voids one by one, and their voids combined\n"
        "  quijote    Quijote's 1 Gpc/h boxes: what to download, and a downloaded box in Lamina's layout\n"
        "  zoom       a cluster of a twin simulated again with 2, 4 or 8 times its particles per axis, the rest of the box coarser\n"
        "  anti-halos a twin against its mirror universe (twin --invert): the mirror's halos and the voids of the same particles\n"
        "  resources  the CPUs, memory, MPI tasks and time this machine or batch job gives (for job logs)\n\n"
        "'lamina <command> --help' describes one.";
    if (argc < 2) {
        std::cerr << usage << std::endl;
        return 2;
    }
    const std::string cmd = argv[1];
    if (cmd == "voids") return run_voids(argc - 1, argv + 1);
    if (cmd == "coarse") return run_coarse(argc - 1, argv + 1);
    if (cmd == "bricks") return run_bricks(argc - 1, argv + 1);
    if (cmd == "columns") return run_columns(argc - 1, argv + 1);
    if (cmd == "plane") return run_plane(argc - 1, argv + 1);
    if (cmd == "merge") return run_merge(argc - 1, argv + 1);
    if (cmd == "ics") return run_ics(argc - 1, argv + 1);
    if (cmd == "demo-snapshot") return run_demo_snapshot(argc - 1, argv + 1);
    if (cmd == "meanfield") return run_meanfield(argc - 1, argv + 1);
    if (cmd == "diskplan") return run_diskplan(argc - 1, argv + 1);
    if (cmd == "field-table") return run_field_table(argc - 1, argv + 1);
    if (cmd == "manifest") return run_manifest(argc - 1, argv + 1);
    if (cmd == "compare") return run_compare(argc - 1, argv + 1);
    if (cmd == "stack") return run_stack(argc - 1, argv + 1);
    if (cmd == "profiles") return run_profiles(argc - 1, argv + 1);
    if (cmd == "environment") return run_environment(argc - 1, argv + 1);
    if (cmd == "population") return run_population(argc - 1, argv + 1);
    if (cmd == "shapes") return run_shapes(argc - 1, argv + 1);
    if (cmd == "convergence") return run_convergence(argc - 1, argv + 1);
    if (cmd == "fate") return run_fate(argc - 1, argv + 1);
    if (cmd == "basins") return run_basins(argc - 1, argv + 1);
    if (cmd == "fields") return run_fields(argc - 1, argv + 1);
    if (cmd == "fieldstats") return run_fieldstats(argc - 1, argv + 1);
    if (cmd == "skeleton") return run_skeleton(argc - 1, argv + 1);
    if (cmd == "pointmaps") return run_pointmaps(argc - 1, argv + 1);
    if (cmd == "redshifts") return run_redshifts(argc - 1, argv + 1);
    if (cmd == "critical") return run_critical(argc - 1, argv + 1);
    if (cmd == "correlation") return run_correlation(argc - 1, argv + 1);
    if (cmd == "phi-voids") return run_phi_voids(argc - 1, argv + 1);
    if (cmd == "veldiv") return run_veldiv(argc - 1, argv + 1);
    if (cmd == "spectrum") return run_spectrum(argc - 1, argv + 1);
    if (cmd == "shear") return run_shear(argc - 1, argv + 1);
    if (cmd == "slices") return run_slices(argc - 1, argv + 1);
    if (cmd == "track") return run_track(argc - 1, argv + 1);
    if (cmd == "halos") return run_halos(argc - 1, argv + 1);
    if (cmd == "void-halos") return run_void_halos(argc - 1, argv + 1);
    if (cmd == "halo-assembly") return run_halo_assembly(argc - 1, argv + 1);
    if (cmd == "phase-halos") return run_phase_halos(argc - 1, argv + 1);
    if (cmd == "tidal-torque") return run_tidal_torque(argc - 1, argv + 1);
    if (cmd == "satellites") return run_satellites(argc - 1, argv + 1);
    if (cmd == "export") return run_export(argc - 1, argv + 1);
    if (cmd == "run") return run_run(argc - 1, argv + 1);
    if (cmd == "runs") return run_runs(argc - 1, argv + 1);
    if (cmd == "job") return run_job(argc - 1, argv + 1);
    if (cmd == "explore") return run_explore(argc - 1, argv + 1);
    if (cmd == "streams") return run_streams(argc - 1, argv + 1);
    if (cmd == "twin") return run_twin(argc - 1, argv + 1);
    if (cmd == "box-set") return run_box_set(argc - 1, argv + 1);
    if (cmd == "quijote") return run_quijote(argc - 1, argv + 1);
    if (cmd == "zoom") return run_zoom(argc - 1, argv + 1);
    if (cmd == "anti-halos") return run_anti_halos(argc - 1, argv + 1);
    if (cmd == "resources") return run_resources(argc - 1, argv + 1);
    if (cmd == "-h" || cmd == "--help" || cmd == "help") {
        std::cout << usage << std::endl;
        return 0;
    }
    std::cerr << "lamina: unknown command '" << cmd << "'\n" << usage << std::endl;
    return 2;
}
