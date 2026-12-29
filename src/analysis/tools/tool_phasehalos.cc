// lamina phase-halos: the halos of one PS-DTFE output in its phase-space fields. The box's volume and mass split by
// stream count (single-stream cells as io.single_stream_mask, then multi-stream bins of --stream-edges) and, from a
// --ps-caustics run, by collapse class (none, k = 0..3, as lamina skeleton); where the halos sit in those (their
// centre's cell, per halo-mass bin, by number and by mass); the stream count around them (per halo the mean stream
// count and the multi-stream fraction in shells of r / R200, stacked per mass bin with bootstrap bands, and the radius
// where the multi-stream fraction first falls below one half: the phase-space boundary against R200); and the two
// measures of mass outside haloes side by side: the single-stream mass (never shell-crossed) against the mass outside
// the FoF groups (1 - the catalogue's sum of GroupMass over the box's mass). With the snapshot's particles on disk
// (in FoF-group order, so the first sum-of-GroupLen particles are the groups' members) every particle is put in its
// cell: the FoF and non-FoF mass per stream bin and caustic class, and the 2 x 2 split single/multi-stream x in/out of
// a FoF group. With --accretion each halo's accretion rate Gamma = d ln M / d ln a along its SubLink main branch, the
// profiles and the boundary stacked per Gamma bin, the rank correlation of Gamma and the boundary, and beside them the
// splashback radius More, Diemer & Kravtsov (2015, eq. 5) give against Gamma (a reference for R200m radii): is the
// phase-space boundary where fast-accreting halos have their splashback, closer in? One HDF5 table (-o);
// plot_phase_halos.py draws it.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <future>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#include <fcntl.h>
#include <omp.h>

#include "../../posix_compat.h"
#include "../base/cli.h"
#include "../grids/fieldset.h"
#include "../grids/grid_input.h"
#include "../halos/groupcat.h"
#include "../halos/halo_branches.h"
#include "../halos/halo_env.h"
#include "../halos/halocat.h"
#include "../base/npstats.h"
#include "../base/sample_stats.h"
#include "../halos/splashback.h"
#include "../halos/sublink.h"
#include "../base/table_io.h"
#include "../grids/theory.h"
#include "tools.h"
#include "../base/util.h"

namespace lamina {

namespace {

namespace fs = std::filesystem;

void say(const std::string& s) { std::cerr << s << std::endl; }

const double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr int kClasses = 5;                        // none, k = 0, 1, 2, 3
const char* const kClassNames[kClasses] = {"none", "k0", "k1 (sheet)", "k2 (line)", "k3 (node)"};
const int64_t kCollapseBit[4] = {1 << 2, 1 << 3, 1 << 4, 1 << 5};

// a raw n^3 grid of float32 or float64 values (by its size) as float32, its parts read side by side
std::vector<float> read_raw(const std::string& path, int64_t n) {
    const int64_t cells = n * n * n, size = int64_t(fs::file_size(path));
    if (size != cells * 4 && size != cells * 8)
        throw std::runtime_error(path + " is no " + std::to_string(n) + "^3 grid of float32 or float64 values");
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot read " + path);
    std::vector<float> out(static_cast<size_t>(cells));
    const int64_t part = int64_t(1) << 21;
    bool bad = false;
    auto read = [&](void* to, int64_t at, int64_t bytes) {
        for (int64_t got = 0; got < bytes;) {
            const ssize_t r = ::pread(fd, static_cast<char*>(to) + got, size_t(bytes - got), off_t(at + got));
            if (r <= 0) return false;
            got += r;
        }
        return true;
    };
#pragma omp parallel reduction(|| : bad)
    {
        std::vector<double> buf(size == cells * 8 ? size_t(part) : 0);
#pragma omp for schedule(dynamic, 1)
        for (int64_t at = 0; at < cells; at += part) {
            const int64_t take = std::min(part, cells - at);
            if (buf.empty()) {
                bad = !read(&out[size_t(at)], 4 * at, 4 * take) || bad;
                continue;
            }
            bad = !read(buf.data(), 8 * at, 8 * take) || bad;
            for (int64_t i = 0; i < take; i++) out[size_t(at + i)] = float(buf[size_t(i)]);
        }
    }
    ::close(fd);
    if (bad) throw std::runtime_error(path + ": short read");
    return out;
}

int class_of(double v) {                           // caustic_class bitmask -> 0 none, 1 + k for the highest k
    const double r = std::nearbyint(v);
    const int64_t m = std::isfinite(r) && std::fabs(r) < 2147483648.0 ? int64_t(r) : 0;
    int k = -1;
    for (int j = 0; j < 4; j++)
        if (m & kCollapseBit[j]) k = j;
    return k + 1;
}

// The least error (in ln rho) the Diemer & Kravtsov fits give a stacked bin: the bootstrap band of a well-filled bin
// is far narrower than the model's fit to it.
constexpr double kDK14SigmaFloor = 0.02;

// The band of a steepest point over the bootstrap draws: none when the stack itself has no point or fewer than half
// of the draws find one (the few that do would make a band around nothing, or a narrow one).
std::array<double, 2> point_band(double point, const std::vector<double>& draws) {
    size_t n = 0;
    for (double x : draws) n += std::isfinite(x) ? 1 : 0;
    if (!std::isfinite(point) || 2 * n < draws.size()) return {kNan, kNan};
    return band(draws);
}

double finite_mean(const std::vector<float>& a, const std::vector<size_t>& rows, size_t stride, size_t col) {
    double s = 0;
    size_t n = 0;
    for (size_t i : rows) {
        const double x = double(a[i * stride + col]);
        if (std::isfinite(x)) {
            s += x;
            n++;
        }
    }
    return n ? s / double(n) : kNan;
}

// The tests' check of the Diemer & Kravtsov fit (hidden --dk14-check FILE): the file's first line holds the start
// (rho_s x_s x_t alpha beta gamma b_e s_e) and which are fixed (eight 0/1), the rest 'ln x, ln rho, sigma' per line;
// prints R_sp, the slope there, the reduced chi-square, pinned (0/1) and the eight parameters of the fit the stacks make
// (--dk14 free: then all free from it), with the same x_t starts.
int dk14_check_file(const std::string& file, const std::string& mode, double sp_min) {
    std::ifstream f(file);
    DK14 st{};
    std::array<bool, 8> fixed{};
    for (double& v : st.v) f >> v;
    for (bool& b : fixed) {
        int k = 0;
        f >> k;
        b = k != 0;
    }
    std::vector<double> lnx, y, sg;
    double a, b, c;
    while (f >> a >> b >> c) {
        lnx.push_back(a);
        y.push_back(b);
        sg.push_back(c);
    }
    if (lnx.empty()) {
        say("lamina phase-halos: --dk14-check: no points in " + file);
        return 2;
    }
    DK14Fit fit = dk14_fit(lnx, y, sg, st, fixed, {0.8, 1.1, 1.5, 2.0, 2.8});
    if (fit.ok && mode == "free") {
        const DK14Fit f2 = dk14_fit(lnx, y, sg, fit.p, std::array<bool, 8>{}, {});
        if (f2.ok) fit = f2;
    }
    double x_lo = kNan, x_hi = kNan;
    for (size_t j = 0; j < lnx.size(); j++)
        if (std::isfinite(y[j]) && std::isfinite(sg[j])) {
            if (!std::isfinite(x_lo)) x_lo = std::exp(lnx[j]);
            x_hi = std::exp(lnx[j]);
        }
    const Steepest s = fit.ok && !fit.pinned ? dk14_steepest(fit.p, x_lo, x_hi, sp_min) : Steepest{kNan, kNan};
    std::printf("%.17g %.17g %.17g %d", s.x, s.slope, fit.chi2, fit.pinned ? 1 : 0);
    for (double v : fit.p.v) std::printf(" %.17g", v);
    std::printf("\n");
    return fit.ok ? 0 : 1;
}

// what a person asks for
struct Options {
    std::string path, out, estimator, stream_field = "streams", particles = "auto";
    double box_mpc = 0, x_max = 3.0, profile_min_cells = 2.0;
    int x_bins = 15, n_boot = 200, min_count = 5, threads = 0;
    int64_t min_particles = 100, particle_block = int64_t(1) << 23;
    uint64_t seed = 0;
    std::vector<double> mass_edges, stream_edges{3, 10, 30, 100}, gamma_edges{0.5, 1.5, 3.0};
    bool accretion = false;
    double accretion_dlna = std::log(1.5);
    std::string boundary_method = "steepest", gamma_def = "dyn", gamma_mass = "m200m";
    double log_x_min = 0.1, log_x_max = 6.0, boundary_level = 0.5, sp_min = 0.8;
    int log_bins = 60, sg_window = 15, sg_order = 4;
    double stack_coverage = 0.8;
    int64_t rho_min_particles = 1000;
    std::string rho_satellites = "keep";
    std::string dk14 = "fixed", dk14_check;
    HaloRequest hr;
    InputOverrides ov;
};

po::options_description options_of(Options& o) {
    po::options_description opts(
        "lamina phase-halos <output> -o <table.h5> [options]\n\n"
        "The halos of a PS-DTFE output in its phase-space fields: volume and mass by stream count and collapse class, the "
        "stream count around the halos, stacked per mass bin, and the radius where the multi-stream region ends. <output> is a "
        "grid set's root ('<folder>/<prefix>'), its density file or a snapshot folder.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", with_default(o.out), "the table to write (HDF5)")
        ("halo-source", choice_of(o.hr.source, {"auto", "catalogue", "trees"}),
         "auto (default), catalogue (the group catalogue) or trees (the merger trees)")
        ("halos", choice_of(o.hr.kind, {"groups", "centrals", "subhalos"}),
         "groups (default), centrals or subhalos (satellites have no R200, so no profile)")
        ("mass", choice_of(o.hr.mass, {"m200c", "m200m", "fof", "subhalo"}),
         "m200c (default for groups), m200m, fof or subhalo (default for centrals and subhalos)")
        ("min-particles", with_default(o.min_particles), "halos with fewer particles are left out (default 100)")
        ("mass-edges", with_default(o.mass_edges), "lower edges of the mass bins in Msun, the last open (default: 1, 10, 100 x "
                                                   "--min-particles)")
        ("trees-dir", with_default(o.hr.trees_dir), "the merger-tree folder (default: the simulation's)")
        ("streams", choice_of(o.stream_field, {"streams", "cell_streams"}),
         "the stream count: streams (default, the cell average) or cell_streams (--ps-cell-streams)")
        ("stream-edges", with_default(o.stream_edges), "edges of the multi-stream bins, the last open (default 3 10 30 100)")
        ("particles", choice_of(o.particles, {"auto", "yes", "no"}), "split the particles into FoF and others: auto (default: "
                                                                     "when they are there), yes or no")
        ("particle-block", with_default(o.particle_block), "particles read at a time (default 8388608)")
        ("x-max", with_default(o.x_max), "the outermost profile shell in units of R200 (default 3)")
        ("x-bins", with_default(o.x_bins), "profile shells out to --x-max (default 15)")
        ("profile-min-cells", with_default(o.profile_min_cells), "profiles only where R200 spans this many cells (default 2)")
        ("n-boot", with_default(o.n_boot), "bootstrap resamples over the halos (default 200)")
        ("seed", with_default(o.seed), "the bootstrap's random seed (default 0)")
        ("min-count", with_default(o.min_count), "halos a mass bin needs for its stacked profile (default 5)")
        ("boundary", choice_of(o.boundary_method, {"steepest", "fraction"}),
         "the phase-space boundary: steepest (default, where the stream count falls most steeply) or fraction "
         "(--boundary-level)")
        ("boundary-level", with_default(o.boundary_level), "the multi-stream fraction of --boundary fraction (default 0.5)")
        ("log-x-min", with_default(o.log_x_min), "the log-spaced profiles begin at this many R200 (default 0.1)")
        ("log-x-max", with_default(o.log_x_max), "and out to this many (default 6)")
        ("log-bins", with_default(o.log_bins), "bins of the log-spaced profiles (default 60)")
        ("sg-window", with_default(o.sg_window), "log bins of the Savitzky-Golay filter of the slopes (default 15)")
        ("sg-order", with_default(o.sg_order), "of this polynomial order (default 4)")
        ("stack-coverage", with_default(o.stack_coverage), "keep a stacked bin where this fraction of the halos has it "
                                                           "(default 0.8)")
        ("sp-min", with_default(o.sp_min), "look for the steepest slope beyond this many R200 (default 0.8)")
        ("rho-satellites", choice_of(o.rho_satellites, {"keep", "remove"}),
         "the satellites' particles in the density profiles: keep (default) or remove")
        ("dk14", choice_of(o.dk14, {"fixed", "free", "none"}), "R_sp from Diemer & Kravtsov's (2014) profile: fixed (default: "
                                                               "beta, gamma, alpha fixed), free or none")
        ("rho-min-particles", with_default(o.rho_min_particles), "density profiles from particles for halos of at least this "
                                                                 "many (default 1000)")
        ("accretion", po::bool_switch(&o.accretion), "also the accretion rates from the merger trees, with everything stacked "
                                                     "per Gamma bin")
        ("gamma", choice_of(o.gamma_def, {"dyn", "dlna"}), "the bins' Gamma: dyn (default, over one crossing time) or dlna "
                                                           "(over --accretion-dlna)")
        ("gamma-mass", choice_of(o.gamma_mass, {"m200m", "subhalo"}), "the branch's mass: m200m (default, where it is a "
                                                                      "central) or subhalo")
        ("accretion-dlna", with_default(o.accretion_dlna), "--gamma dlna: the step back in ln a (default 0.405: from z = 0.5)")
        ("gamma-edges", with_default(o.gamma_edges), "edges of the Gamma bins, the first and last open (default 0.5 1.5 3)")
        ("estimator", with_default(o.estimator), "a snapshot folder's grids: ps (default) or dtfe (has no stream count)")
        ("box-mpc", with_default(o.box_mpc), "the box side in Mpc, when the output does not say it")
        ("threads", with_default(o.threads), "threads (default: all cores)");
    return opts;
}

// why the options cannot be taken; "" when they can
std::string problem_of(const Options& o) {
    if (o.path.empty() || o.out.empty()) return "give the output and -o <table.h5> ('lamina phase-halos --help')";
    if (const std::string p = halo_request_problem(o.hr); !p.empty()) return p;
    if (!increasing(o.stream_edges, 1) || !(o.stream_edges[0] > 1)) return "--stream-edges takes increasing counts above 1";
    if (!(o.x_max > 0) || o.x_bins < 1 || !(o.profile_min_cells >= 0)) return "--x-max must be positive, --x-bins at least 1";
    if (o.min_particles < 1 || o.n_boot < 1 || o.min_count < 1 || o.particle_block < 1)
        return "--min-particles, --n-boot, --min-count and --particle-block must be at least 1";
    if (!o.mass_edges.empty() && (!increasing(o.mass_edges, 1) || !(o.mass_edges[0] > 0)))
        return "--mass-edges takes increasing positive masses in Msun";
    if (!(o.accretion_dlna > 0) || !increasing(o.gamma_edges, 1)) return "--accretion-dlna must be positive and --gamma-edges increasing";
    if (!(o.boundary_level > 0) || !(o.boundary_level < 1)) return "--boundary-level must be between 0 and 1";
    if (!(o.log_x_min > 0) || !(o.log_x_max > o.log_x_min)) return "--log-x-min must be positive and below --log-x-max";
    if (o.sg_window < 3 || o.sg_window % 2 == 0 || o.sg_order < 1 || o.sg_order >= o.sg_window)
        return "--sg-window must be odd and at least 3, --sg-order from 1 to --sg-window - 1";
    if (o.log_bins < o.sg_window + 2) return "--log-bins must exceed --sg-window by at least 2";
    if (!(o.sp_min > 0)) return "--sp-min must be positive";
    if (!(o.stack_coverage > 0) || !(o.stack_coverage <= 1)) return "--stack-coverage must be above 0 and at most 1";
    if (o.rho_min_particles < 1) return "--rho-min-particles must be at least 1";
    return "";
}

// the output, its halos of at least --min-particles and their mass bins (the row after the bins: all of them)
struct Sample {
    OutputInput in;
    SnapshotOf so;
    int64_t n = 0;                                 // cells a side
    size_t cells = 0;
    double box = 0, cell = 0;                      // Mpc
    HaloSet hs;
    std::vector<size_t> kept;                      // into hs
    std::vector<double> mass_edges;
    std::vector<int64_t> mbin;                     // per kept halo: its mass bin, -1 below the first
    size_t halos() const { return kept.size(); }
    size_t mass_bins() const { return mass_edges.size(); }
    double mass(size_t q) const { return hs.mass_msun[kept[q]]; }
};

Sample read_sample(const Options& o) {
    Sample s;
    s.in = find_output(o.path, o.ov);
    const OutputInput& in = s.in;
    if (in.kind != "grids" || in.dim != 3 || !in.frame.periodic) throw Refused(in.root + ": the halos need a periodic 3D box of grids");
    s.so = snapshot_of(in);
    s.n = in.n;
    s.cells = size_t(s.n) * size_t(s.n) * size_t(s.n);
    s.box = in.full_box_mpc, s.cell = s.box / double(s.n);
    if (in.field_path(o.stream_field).empty())
        throw Refused(in.root + ": no " + o.stream_field + " grid (" +
                      (o.stream_field == "streams" ? "a PS-DTFE run writes one" : "a --ps-cell-streams run or lamina streams writes one") + ")");
    // (the stream count, the density and the cells' two classes)
    blocks_or_refuse({"the halos' streams need", s.n, 10}, free_memory_room());
    s.hs = halos_at(s.so, o.hr, s.box);
    const HaloSet& hs = s.hs;
    for (size_t i = 0; i < hs.size(); i++)
        if (hs.n_particles[i] >= o.min_particles) s.kept.push_back(i);
    s.mass_edges = mass_edges_of(hs, o.mass_edges, o.min_particles);
    for (size_t q = 0; q < s.halos(); q++) s.mbin.push_back(open_bin(s.mass_edges, s.mass(q)));
    say("lamina phase-halos: snapshot " + s.so.snap_s + ": " + std::to_string(s.halos()) + " of " + std::to_string(hs.size()) +
        " " + hs.kind + " (" + hs.source + ") with at least " + std::to_string(o.min_particles) + " particles");
    return s;
}

// the grids and each cell's class: 0 single-stream, 1 + b the multi-stream bin b; from a --ps-caustics run its collapse class
struct StreamGrids {
    std::vector<float> streams, density;
    size_t bins = 0;
    std::vector<uint8_t> bin;
    std::vector<int8_t> cclass;                    // (empty without the run's caustic classes)
    bool have_class() const { return !cclass.empty(); }
};

StreamGrids read_stream_grids(const Options& o, const Sample& s) {
    StreamGrids g;
    g.streams = read_raw(s.in.field_path(o.stream_field), s.n);
    g.bins = o.stream_edges.size() + 2;
    g.bin.resize(s.cells);
    std::vector<float> hid;
    if (o.stream_field == "streams")
        if (const std::string hp = s.in.field_path("hidden_streams"); !hp.empty()) hid = read_raw(hp, s.n);
    const bool cs = o.stream_field == "cell_streams";
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < s.cells; i++) {
        const float v = g.streams[i];
        bool single = cs ? v <= 1.0f : std::fabs(v - 1.0f) <= 1e-3f;
        if (single && !hid.empty()) single = (int(std::nearbyint(hid[i])) & 1) == 0;
        if (single) {
            g.bin[i] = 0;
            continue;
        }
        g.bin[i] = uint8_t(1 + (std::upper_bound(o.stream_edges.begin(), o.stream_edges.end(), double(v)) - o.stream_edges.begin()));
    }
    if (const std::string cp = s.in.field_path("caustic_class"); !cp.empty()) {
        const std::vector<float> c = read_raw(cp, s.n);
        g.cclass.resize(s.cells);
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < s.cells; i++) g.cclass[i] = int8_t(class_of(double(c[i])));
    }
    g.density = read_raw(s.in.density_path, s.n);
    return g;
}

// the names of the stream bins: 1, 1-3, 3-10, ... >=100
std::vector<std::string> stream_bin_names(const std::vector<double>& stream_edges) {
    std::vector<std::string> bin_names{"1"};
    std::string lo = "1";
    for (double e : stream_edges) {
        bin_names.push_back(lo + "-" + fmt_g(e));
        lo = fmt_g(e);
    }
    bin_names.push_back(">=" + lo);
    return bin_names;
}

// the volume and the grid's mass per bin and class
struct StreamShares {
    std::vector<int64_t> bin_cells, class_cells;
    std::vector<double> bin_mass, class_mass;
    double single_volume = kNan, single_mass = kNan;       // the single-stream share of each
};

StreamShares cell_shares(const StreamGrids& g) {
    const size_t cells = g.bin.size(), nsb = g.bins;
    const bool have_class = g.have_class();
    StreamShares v;
    v.bin_cells.assign(nsb, 0), v.class_cells.assign(kClasses, 0);
    v.bin_mass.assign(nsb, 0.0), v.class_mass.assign(kClasses, 0.0);
    const int nt = omp_get_max_threads();
    std::vector<std::vector<double>> bm(size_t(nt), std::vector<double>(nsb, 0.0)), cm(size_t(nt), std::vector<double>(kClasses, 0.0));
    std::vector<std::vector<int64_t>> bc(size_t(nt), std::vector<int64_t>(nsb, 0)), cc(size_t(nt), std::vector<int64_t>(kClasses, 0));
#pragma omp parallel
    {
        const size_t t = size_t(omp_get_thread_num());
#pragma omp for schedule(static)
        for (size_t i = 0; i < cells; i++) {
            const double d = double(g.density[i]);
            bm[t][g.bin[i]] += d;
            bc[t][g.bin[i]]++;
            if (have_class) {
                cm[t][size_t(g.cclass[i])] += d;
                cc[t][size_t(g.cclass[i])]++;
            }
        }
    }
    for (int t = 0; t < nt; t++) {
        for (size_t b = 0; b < nsb; b++) {
            v.bin_mass[b] += bm[size_t(t)][b];
            v.bin_cells[b] += bc[size_t(t)][b];
        }
        for (int c = 0; c < kClasses; c++) {
            v.class_mass[size_t(c)] += cm[size_t(t)][size_t(c)];
            v.class_cells[size_t(c)] += cc[size_t(t)][size_t(c)];
        }
    }
    double total_mass = 0;
    for (double m : v.bin_mass) total_mass += m;
    v.single_volume = double(v.bin_cells[0]) / double(cells);
    v.single_mass = total_mass > 0 ? v.bin_mass[0] / total_mass : kNan;
    return v;
}

// the halos: their centre's cell, the stream count within R200 and the profiles around them
struct HaloShells {
    std::vector<double> x_edges, x_mid;
    std::vector<double> c_streams, r200, in_mean, in_multi, boundary_frac;
    std::vector<int8_t> c_bin, c_class;
    std::vector<uint8_t> profiled;
    std::vector<float> prof_mean, prof_multi;      // (halos, shells)
    size_t shells() const { return x_mid.size(); }
};

HaloShells shells_around(const Options& o, const Sample& s, const StreamGrids& g) {
    const size_t nx = size_t(o.x_bins), nh = s.halos();
    const int64_t n = s.n;
    const double cell = s.cell, x_max = o.x_max;
    const bool have_class = g.have_class();
    HaloShells h;
    h.x_edges.resize(nx + 1), h.x_mid.resize(nx);
    for (size_t j = 0; j <= nx; j++) h.x_edges[j] = x_max * double(j) / double(nx);
    for (size_t j = 0; j < nx; j++) h.x_mid[j] = 0.5 * (h.x_edges[j] + h.x_edges[j + 1]);
    for (auto* v : {&h.c_streams, &h.r200, &h.in_mean, &h.in_multi, &h.boundary_frac}) v->assign(nh, kNan);
    h.c_bin.assign(nh, -1), h.c_class.assign(nh, -1);
    h.profiled.assign(nh, 0);
    h.prof_mean.assign(nh * nx, NAN), h.prof_multi.assign(nh * nx, NAN);
    auto wrapi = [&](int64_t i) { return ((i % n) + n) % n; };
#pragma omp parallel for schedule(dynamic, 16)
    for (size_t q = 0; q < nh; q++) {
        const auto& p = s.hs.pos_mpc[s.kept[q]];
        int64_t c0[3];
        for (int a = 0; a < 3; a++) c0[a] = std::min<int64_t>(n - 1, int64_t(std::floor(p[size_t(a)] / cell)));
        const size_t ci = size_t((c0[0] * n + c0[1]) * n + c0[2]);
        h.c_streams[q] = double(g.streams[ci]);
        h.c_bin[q] = int8_t(g.bin[ci]);
        if (have_class) h.c_class[q] = g.cclass[ci];
        const double R = s.hs.r_mpc.empty() ? kNan : s.hs.r_mpc[s.kept[q]];
        h.r200[q] = R;
        if (!(R > 0)) continue;
        const bool prof = R >= o.profile_min_cells * cell;
        h.profiled[q] = prof;
        const double reach = (prof ? x_max : 1.0) * R;
        std::vector<double> ssum(nx, 0.0);
        std::vector<int64_t> scount(nx, 0), smulti(nx, 0);
        double isum = 0;
        int64_t icount = 0, imulti = 0;
        double cg[3];
        int64_t lo[3], hi[3];
        for (int a = 0; a < 3; a++) {
            cg[a] = p[size_t(a)] / cell;
            lo[a] = int64_t(std::floor(cg[a] - reach / cell - 0.5));
            hi[a] = int64_t(std::ceil(cg[a] + reach / cell));
        }
        for (int64_t i = lo[0]; i <= hi[0]; i++) {
            const double di = (double(i) + 0.5 - cg[0]) * cell;
            const int64_t wi = wrapi(i);
            for (int64_t j = lo[1]; j <= hi[1]; j++) {
                const double dj = (double(j) + 0.5 - cg[1]) * cell;
                const int64_t wj = wrapi(j);
                for (int64_t k = lo[2]; k <= hi[2]; k++) {
                    const double dk = (double(k) + 0.5 - cg[2]) * cell;
                    const double x = std::sqrt(di * di + dj * dj + dk * dk) / R;
                    if (x >= (prof ? x_max : 1.0)) continue;
                    const size_t idx = size_t((wi * n + wj) * n + wrapi(k));
                    const bool multi = g.bin[idx] != 0;
                    if (x < 1.0) {
                        isum += double(g.streams[idx]);
                        icount++;
                        imulti += multi;
                    }
                    if (prof) {
                        const size_t sh = std::min(nx - 1, size_t(x / x_max * double(nx)));
                        ssum[sh] += double(g.streams[idx]);
                        scount[sh]++;
                        smulti[sh] += multi;
                    }
                }
            }
        }
        if (icount > 0) {
            h.in_mean[q] = isum / double(icount);
            h.in_multi[q] = double(imulti) / double(icount);
        } else {                                   // R200 inside one cell: the centre's
            h.in_mean[q] = double(g.streams[ci]);
            h.in_multi[q] = g.bin[ci] != 0;
        }
        if (prof) {
            for (size_t j = 0; j < nx; j++)
                if (scount[j] > 0) {
                    h.prof_mean[q * nx + j] = float(ssum[j] / double(scount[j]));
                    h.prof_multi[q * nx + j] = float(double(smulti[j]) / double(scount[j]));
                }
            // the first shell (outward) whose multi-stream fraction is below the level, interpolated between mids
            double prev_x = kNan, prev_f = kNan;
            const double lv = o.boundary_level;
            for (size_t j = 0; j < nx; j++) {
                const double f = double(h.prof_multi[q * nx + j]);
                if (!std::isfinite(f)) continue;
                if (f < lv) {
                    h.boundary_frac[q] = std::isfinite(prev_f) ? prev_x + (prev_f - lv) / (prev_f - f) * (h.x_mid[j] - prev_x) : h.x_mid[j];
                    break;
                }
                prev_x = h.x_mid[j];
                prev_f = f;
            }
        }
    }
    return h;
}

// log-spaced shells for the slopes
struct LogBins {
    double dlnx = 0;
    std::vector<double> edges, mid, lnx;           // r / R200, and ln of the middles
    size_t size() const { return mid.size(); }
};

LogBins log_bins_of(const Options& o) {
    const size_t nl = size_t(o.log_bins);
    LogBins b;
    b.dlnx = std::log(o.log_x_max / o.log_x_min) / double(nl);
    b.edges.resize(nl + 1), b.mid.resize(nl), b.lnx.resize(nl);
    for (size_t j = 0; j <= nl; j++) b.edges[j] = o.log_x_min * std::exp(double(j) * b.dlnx);
    for (size_t j = 0; j < nl; j++) {
        b.lnx[j] = std::log(o.log_x_min) + (double(j) + 0.5) * b.dlnx;
        b.mid[j] = std::exp(b.lnx[j]);
    }
    return b;
}

// the steepest point of a profile's log slope (NaN without one)
Steepest steepest_of(const Options& o, const LogBins& b, const float* prof) {
    std::vector<double> y(b.size(), kNan);
    for (size_t j = 0; j < b.size(); j++)
        if (prof[j] > 0 && std::isfinite(prof[j])) y[j] = std::log(double(prof[j]));
    return steepest_point(b.lnx, savgol_derivative(y, b.dlnx, o.sg_window, o.sg_order), o.sp_min);
}

// the profiles of one quantity in the log-spaced shells, a row for each halo of 'index' (into the kept ones), and per kept
// halo the steepest point of its own
struct LogProfiles {
    std::vector<size_t> index;
    std::vector<float> rows;                       // (index, shells); empty: not measured
    std::vector<double> sp_x, sp_slope;
};

// the log-spaced profiles of the stream count and of the grid's density (rho / its mean): means over points on a sphere at
// each bin's radius (a Fibonacci lattice, about two points per cell area, 32 to 20000), trilinear in the grids; bins
// inside half a cell are left out
void log_profiles(const Options& o, const Sample& s, const StreamGrids& g, const HaloShells& h, const LogBins& b,
                  LogProfiles& streams, LogProfiles& rho) {
    const size_t nl = b.size(), nh = s.halos(), cells = s.cells;
    const int64_t n = s.n;
    const double cell = s.cell;
    for (size_t q = 0; q < nh; q++)
        if (h.profiled[q]) streams.index.push_back(q);
    const std::vector<size_t>& log_index = rho.index = streams.index;
    const size_t nlh = log_index.size();
    for (LogProfiles* p : {&streams, &rho}) p->rows.assign(nlh * nl, NAN), p->sp_x.assign(nh, kNan), p->sp_slope.assign(nh, kNan);
    if (!nlh) return;
    const auto wrapi = [&](int64_t i) { return ((i % n) + n) % n; };
    double den_sum = 0;
#pragma omp parallel for reduction(+ : den_sum) schedule(static)
    for (size_t i = 0; i < cells; i++) den_sum += double(g.density[i]);
    const double den_mean = den_sum / double(cells);
    const double golden = M_PI * (3.0 - std::sqrt(5.0));
    auto tri = [&](const std::vector<float>& grid, const double* xm) {
        int64_t i0[3];
        double f[3];
        for (int a = 0; a < 3; a++) {
            const double u = xm[a] / cell - 0.5, fl = std::floor(u);
            i0[a] = int64_t(fl);
            f[a] = u - fl;
        }
        double v = 0;
        for (int dx = 0; dx < 2; dx++)
            for (int dy = 0; dy < 2; dy++)
                for (int dz = 0; dz < 2; dz++) {
                    const double w = (dx ? f[0] : 1 - f[0]) * (dy ? f[1] : 1 - f[1]) * (dz ? f[2] : 1 - f[2]);
                    const size_t idx = size_t((wrapi(i0[0] + dx) * n + wrapi(i0[1] + dy)) * n + wrapi(i0[2] + dz));
                    v += w * double(grid[idx]);
                }
        return v;
    };
#pragma omp parallel for schedule(dynamic, 4)
    for (size_t t = 0; t < nlh; t++) {
        const size_t q = log_index[t];
        const auto& p = s.hs.pos_mpc[s.kept[q]];
        for (size_t j = 0; j < nl; j++) {
            const double r = b.mid[j] * h.r200[q];
            if (r < 0.5 * cell) continue;
            const int64_t np_ = std::clamp<int64_t>(int64_t(std::ceil(8.0 * M_PI * (r / cell) * (r / cell))), 32, 20000);
            double ss = 0, sd = 0;
            for (int64_t k = 0; k < np_; k++) {
                const double z = 1.0 - (2.0 * double(k) + 1.0) / double(np_), rxy = std::sqrt(std::max(0.0, 1.0 - z * z));
                const double phi = golden * double(k);
                const double xm[3] = {p[0] + r * rxy * std::cos(phi), p[1] + r * rxy * std::sin(phi), p[2] + r * z};
                ss += tri(g.streams, xm);
                sd += tri(g.density, xm);
            }
            streams.rows[t * nl + j] = float(ss / double(np_));
            rho.rows[t * nl + j] = float(sd / double(np_) / den_mean);
        }
        const Steepest a = steepest_of(o, b, &streams.rows[t * nl]), d = steepest_of(o, b, &rho.rows[t * nl]);
        streams.sp_x[q] = a.x, streams.sp_slope[q] = a.slope;
        rho.sp_x[q] = d.x, rho.sp_slope[q] = d.slope;
    }
}

// per mass bin: the centres in the stream bins and classes, by number and by mass
struct CentreCounts {
    std::vector<int64_t> bin_count, class_count;   // (bins, stream bins), (bins, classes)
    std::vector<double> bin_mass, class_mass;
};

CentreCounts centre_counts(const Sample& s, const StreamGrids& g, const HaloShells& h) {
    const size_t nmb = s.mass_bins(), nsb = g.bins;
    CentreCounts c;
    c.bin_count.assign((nmb + 1) * nsb, 0), c.class_count.assign((nmb + 1) * kClasses, 0);
    c.bin_mass.assign((nmb + 1) * nsb, 0.0), c.class_mass.assign((nmb + 1) * kClasses, 0.0);
    for (size_t q = 0; q < s.halos(); q++) {
        const double m = s.mass(q);
        const std::vector<size_t> rows = s.mbin[q] >= 0 ? std::vector<size_t>{size_t(s.mbin[q]), nmb} : std::vector<size_t>{nmb};
        for (size_t row : rows) {
            c.bin_count[row * nsb + size_t(h.c_bin[q])]++;
            c.bin_mass[row * nsb + size_t(h.c_bin[q])] += m;
            if (g.have_class()) {
                c.class_count[row * kClasses + size_t(h.c_class[q])]++;
                c.class_mass[row * kClasses + size_t(h.c_class[q])] += m;
            }
        }
    }
    return c;
}

// the stacked shells of sets of halos: the median stream count, the mean multi-stream fraction and the median boundary,
// each with its bootstrap band over the halos
struct ShellStacks {
    std::vector<double> mean, multi, boundary;     // (sets, shells, 3), (sets, 3)
    std::vector<int64_t> count, no_boundary;
};

ShellStacks stack_shells(const Options& o, const HaloShells& h, const std::vector<double>& boundary,
                         const std::vector<std::vector<size_t>>& sets, NumpyRng& rng) {
    const size_t nx = h.shells();
    ShellStacks t;
    t.mean.assign(sets.size() * nx * 3, kNan), t.multi.assign(sets.size() * nx * 3, kNan), t.boundary.assign(sets.size() * 3, kNan);
    const std::vector<float> bnd(boundary.begin(), boundary.end());
    const auto stats = [&](const std::vector<size_t>& idx) {
        std::vector<double> v;
        for (size_t j = 0; j < nx; j++) v.push_back(finite_median(h.prof_mean, idx, nx, j));
        for (size_t j = 0; j < nx; j++) v.push_back(finite_mean(h.prof_multi, idx, nx, j));
        v.push_back(finite_median(bnd, idx));
        return v;
    };
    for (size_t row = 0; row < sets.size(); row++) {
        const std::vector<size_t>& mem = sets[row];
        t.count.push_back(int64_t(mem.size()));
        t.no_boundary.push_back(std::count_if(mem.begin(), mem.end(), [&](size_t q) { return !std::isfinite(boundary[q]); }));
        if (int64_t(mem.size()) < o.min_count) continue;
        const std::vector<double> full = stats(mem);
        const std::vector<std::vector<double>> boots = bootstrap(mem, o.n_boot, rng, stats);
        double *mean3 = &t.mean[row * nx * 3], *multi3 = &t.multi[row * nx * 3], *bound3 = &t.boundary[row * 3];
        for (size_t k = 0; k < full.size(); k++)
            put_with_band(k < nx ? mean3 + k * 3 : k < 2 * nx ? multi3 + (k - nx) * 3 : bound3, full, boots,
                          [k](const std::vector<double>& v) { return v[k]; });
    }
    return t;
}

// the accretion rates, what the bins of Gamma hold, the rank correlation with the boundary, the fits of R_sp to compare with
struct Accretion {
    bool done = false;
    std::string note;                              // why there are none
    std::vector<int64_t> subfind;                  // per kept halo, as those below
    std::vector<int8_t> gbin;                      // its bin of --gamma-edges, -1 without a rate
    std::vector<double> gamma, gamma_dyn, gamma_dlna, m200m_msun, nu200m;
    std::vector<double> gamma_bins, nu_bins, r200m_bins, more_bins, d20_bins;      // the medians of each bin, the fits there
    std::vector<double> gamma_grid, more_grid, more_mean_grid, d20_grid, d20_mean_grid;
    ShellStacks stacks;                            // a set for each bin
    double spearman = kNan, omega_m_z = kNan, dlna_dyn = kNan, t_cross = kNan, nu_all = kNan;
    int64_t n_spearman = 0, no_branch = 0;
    std::string cosmo_source, gamma_mass_used;
};

// Spearman's rank correlation (ties: mean ranks); NaN for fewer than three
double rank_correlation(const std::vector<double>& gx, const std::vector<double>& by) {
    if (gx.size() < 3) return kNan;
    auto ranks = [](const std::vector<double>& v) {
        std::vector<size_t> o(v.size());
        for (size_t i = 0; i < o.size(); i++) o[i] = i;
        std::stable_sort(o.begin(), o.end(), [&](size_t a, size_t b) { return v[a] < v[b]; });
        std::vector<double> r(v.size());
        for (size_t i = 0; i < o.size();) {
            size_t j = i;
            while (j + 1 < o.size() && v[o[j + 1]] == v[o[i]]) j++;
            for (size_t k = i; k <= j; k++) r[o[k]] = 0.5 * double(i + j) + 1.0;
            i = j + 1;
        }
        return r;
    };
    const std::vector<double> rx = ranks(gx), ry = ranks(by);
    double mx = 0, my = 0;
    for (size_t i = 0; i < rx.size(); i++) {
        mx += rx[i];
        my += ry[i];
    }
    mx /= double(rx.size());
    my /= double(ry.size());
    double sxy = 0, sxx = 0, syy = 0;
    for (size_t i = 0; i < rx.size(); i++) {
        sxy += (rx[i] - mx) * (ry[i] - my);
        sxx += (rx[i] - mx) * (rx[i] - mx);
        syy += (ry[i] - my) * (ry[i] - my);
    }
    return sxx > 0 && syy > 0 ? sxy / std::sqrt(sxx * syy) : kNan;
}

// each halo's Gamma along its main branch from the redshift z0, and its M200m
void branch_rates(const Options& o, const Sample& s, const SubLinkTrees& trees, const std::map<int64_t, double>& ztab, double z0,
                  Accretion& a) {
    // the branches with each central node's group M200m (for nu200m always, for Gamma with --gamma-mass m200m)
    BranchSet br;
    bool have_m200m = true;
    try {
        br = walk_branches(trees, s.so.snap, a.subfind, std::numeric_limits<double>::infinity(), true);
    } catch (const std::runtime_error& e) {       // trees without the group columns: the subhalo mass
        say(std::string("lamina phase-halos: no M200m along the branches (") + e.what() + ")" +
            (o.gamma_mass == "m200m" ? ": Gamma from SubhaloMass instead" : ""));
        have_m200m = false;
        if (o.gamma_mass == "m200m") a.gamma_mass_used = "subhalo (no Group_M_Mean200 in the trees)";
        br = walk_branches(trees, s.so.snap, a.subfind, std::numeric_limits<double>::infinity(), false);
    }
    const bool with_m200m = have_m200m && o.gamma_mass == "m200m";
    const double lna0 = -std::log1p(z0);
    for (size_t q = 0; q < s.halos(); q++) {
        if (s.hs.mass == "m200m") a.m200m_msun[q] = s.mass(q);
        if (!br.found[q]) {
            a.no_branch++;
            continue;
        }
        if (have_m200m && !(a.m200m_msun[q] > 0) && br.m200m[q][0] > 0) a.m200m_msun[q] = br.m200m[q][0] * 1e10 / s.hs.hubble;
        const auto& sn = br.snap[q];
        std::vector<double> lna(sn.size());
        bool ok = true;
        for (size_t k = 0; k < sn.size(); k++) {
            const double z = sn[k] == s.so.snap ? z0 : (ztab.count(sn[k]) ? ztab.at(sn[k]) : kNan);
            ok = ok && std::isfinite(z);
            lna[k] = -std::log1p(z);
        }
        const std::vector<double>& m = with_m200m ? br.m200m[q] : br.mass[q];
        if (ok) {
            a.gamma_dlna[q] = accretion_rate(lna, m, lna0, o.accretion_dlna);
            if (std::isfinite(a.dlna_dyn)) a.gamma_dyn[q] = accretion_rate(lna, m, lna0, a.dlna_dyn);
        }
        a.gamma[q] = o.gamma_def == "dyn" ? a.gamma_dyn[q] : a.gamma_dlna[q];
        if (std::isfinite(a.gamma[q]))
            a.gbin[q] = int8_t(std::upper_bound(o.gamma_edges.begin(), o.gamma_edges.end(), a.gamma[q]) - o.gamma_edges.begin());
    }
}

// the halos of 'from' in each mass bin, and last all of them
std::vector<std::vector<size_t>> by_mass(const Sample& s, const std::vector<size_t>& from) {
    std::vector<std::vector<size_t>> sets(s.mass_bins() + 1);
    for (size_t q : from)
        if (s.mbin[q] >= 0) sets[size_t(s.mbin[q])].push_back(q);
    sets.back() = from;
    return sets;
}

// the halos of 'from' in each bin of Gamma
std::vector<std::vector<size_t>> by_gamma(const Options& o, const Accretion& a, const std::vector<size_t>& from) {
    std::vector<std::vector<size_t>> sets(o.gamma_edges.size() + 1);
    for (size_t q : from)
        if (a.gbin[q] >= 0) sets[size_t(a.gbin[q])].push_back(q);
    return sets;
}

// the medians of Gamma, nu200m and R200m / R200 in each bin of Gamma
void gamma_medians(const std::vector<std::vector<size_t>>& sets, const std::vector<double>& r200, const theory::Cosmo& cosmo, Accretion& a) {
    // R200m in the profiles' R200 (both comoving; 200 times the mean matter density), for the fits, which are in R200m
    const double m_mean = 200.0 * 4.0 / 3.0 * M_PI * cosmo.omega_m * kRhoCrit * cosmo.h * cosmo.h;  // Msun / Mpc^3
    std::vector<float> r200m(r200.size(), std::nanf(""));
    for (size_t q = 0; q < r200.size(); q++)
        if (a.m200m_msun[q] > 0 && r200[q] > 0) r200m[q] = float(std::cbrt(a.m200m_msun[q] / m_mean) / r200[q]);
    const std::vector<float> gv(a.gamma.begin(), a.gamma.end()), nv(a.nu200m.begin(), a.nu200m.end());
    for (const std::vector<size_t>& mem : sets) {
        a.gamma_bins.push_back(finite_median(gv, mem));
        a.nu_bins.push_back(finite_median(nv, mem));
        a.r200m_bins.push_back(finite_median(r200m, mem));
    }
}

// the fits: More, Diemer & Kravtsov 2015 eq. 5 (median; and their mean) against Gamma, Diemer 2020 against Gamma_dyn at the
// sample's median nu200m (the 75th percentile of the apocentres, about where the median profile is steepest, and their
// mean), and each bin's at its medians
void splashback_fits(Accretion& a) {
    std::vector<double> nv;
    for (size_t q = 0; q < a.gamma.size(); q++)
        if (std::isfinite(a.gamma[q]) && std::isfinite(a.nu200m[q])) nv.push_back(a.nu200m[q]);
    a.nu_all = nv.empty() ? kNan : np_median(nv);
    a.d20_grid.assign(61, kNan), a.d20_mean_grid.assign(61, kNan);
    for (size_t k = 0; k < 61; k++) {
        const double g = 0.1 * double(k);
        a.gamma_grid.push_back(g);
        a.more_grid.push_back(more15_rsp_r200m(g, a.omega_m_z));
        a.more_mean_grid.push_back(more15_rsp_r200m(g, a.omega_m_z, true));
        if (std::isfinite(a.nu_all)) {
            a.d20_grid[k] = diemer20_rsp_r200m(g, a.nu_all, a.omega_m_z, "p75");
            a.d20_mean_grid[k] = diemer20_rsp_r200m(g, a.nu_all, a.omega_m_z, "mean");
        }
    }
    for (size_t g = 0; g < a.gamma_bins.size(); g++) {
        const double gamma = a.gamma_bins[g], nu = a.nu_bins[g];
        a.more_bins.push_back(std::isfinite(gamma) ? more15_rsp_r200m(gamma, a.omega_m_z) : kNan);
        a.d20_bins.push_back(std::isfinite(gamma) && std::isfinite(nu) ? diemer20_rsp_r200m(gamma, nu, a.omega_m_z, "p75") : kNan);
    }
}

// (without --accretion, or where there are no trees: 'done' is false and the rest of the table stands)
Accretion measure_accretion(const Options& o, const Sample& s, const HaloShells& h, const std::vector<size_t>& profiled,
                            const std::vector<double>& boundary, NumpyRng& rng) {
    const size_t nh = s.halos();
    Accretion a;
    a.subfind.assign(nh, -1), a.gbin.assign(nh, -1);
    for (auto* v : {&a.gamma, &a.gamma_dyn, &a.gamma_dlna, &a.m200m_msun, &a.nu200m}) v->assign(nh, kNan);
    a.gamma_mass_used = o.gamma_mass;
    if (!o.accretion) return a;
    try {
        for (size_t q = 0; q < nh; q++) a.subfind[q] = s.hs.subfind[s.kept[q]];
        const SubLinkTrees trees(o.hr.trees_dir.empty() ? SubLinkTrees::find_dir(s.so.sim_root.generic_string()) : o.hr.trees_dir);
        const std::map<int64_t, double> ztab = redshift_table(s.so.sim_root);
        double z0 = s.in.redshift;
        if (!std::isfinite(z0)) {
            const auto it = ztab.find(s.so.snap);
            if (it == ztab.end()) throw std::runtime_error("no redshift of snapshot " + s.so.snap_s);
            z0 = it->second;
        }
        const theory::Cosmo cosmo = theory::snapshot_cosmology(s.in.root, &a.cosmo_source);
        a.omega_m_z = theory::omega_m_of_z(z0, cosmo);
        a.t_cross = crossing_time_gyr(z0, cosmo);
        a.dlna_dyn = dlna_crossing(z0, cosmo);
        branch_rates(o, s, trees, ztab, z0, a);
        a.nu200m = peak_heights(a.m200m_msun, z0, cosmo);
        const std::vector<std::vector<size_t>> sets = by_gamma(o, a, profiled);
        gamma_medians(sets, h.r200, cosmo, a);
        a.stacks = stack_shells(o, h, boundary, sets, rng);
        std::vector<double> gx, by;
        for (size_t q : profiled)
            if (std::isfinite(a.gamma[q]) && std::isfinite(boundary[q])) gx.push_back(a.gamma[q]), by.push_back(boundary[q]);
        a.n_spearman = int64_t(gx.size());
        a.spearman = rank_correlation(gx, by);
        splashback_fits(a);
        say("lamina phase-halos: accretion rates of " + std::to_string(nh - size_t(a.no_branch)) + " halos (" +
            std::to_string(a.no_branch) + " not in the trees); Spearman(Gamma, boundary) = " + fmt_g(a.spearman, 3) +
            " over " + std::to_string(a.n_spearman));
        a.done = true;
    } catch (const std::exception& e) {
        a.note = e.what();
        say("lamina phase-halos: no accretion rates (" + a.note + ")");
    }
    return a;
}

// the FoF groups of the catalogue: their mass, their particles, how many (-1: no catalogue)
struct FofGroups {
    double mass_msun = kNan;
    int64_t particles = -1, groups = -1;
};

FofGroups read_fof_groups(const Sample& s) {
    FofGroups f;
    HaloRequest g;
    g.source = "catalogue";
    g.kind = "groups";
    g.mass = "fof";
    try {
        const HaloSet groups = read_halos(s.so.sim_root, s.so.snap, g);
        f.mass_msun = 0;
        f.particles = 0;
        for (size_t i = 0; i < groups.size(); i++) {
            f.mass_msun += groups.mass_msun[i];
            f.particles += groups.n_particles[i];
        }
        f.groups = int64_t(groups.size());
    } catch (const std::exception& e) {
        say("lamina phase-halos: no group catalogue of snapshot " + s.so.snap_s + " for the FoF mass (" + e.what() + ")");
    }
    return f;
}

// the halos of a set in the cells of a coarse grid that their outermost log-spaced shell overlaps, for the shells a point
// lies in. Lengths in the particles' ckpc/h.
struct ShellFinder {
    double box = 0, log_x_min = 0, dlnx = 0;
    size_t shells = 0;
    std::vector<std::array<double, 3>> centre;
    std::vector<double> r200, reach2, inner2;      // R200; the outermost and the innermost radius, squared
    int64_t nc = 1;
    std::vector<std::vector<uint32_t>> cells;      // (nc, nc, nc): the halos

    // f(halo, shell) for every halo about the point
    template <class F>
    void at(const double* x, const F& f) const {
        int64_t c[3];
        for (int a = 0; a < 3; a++) {
            double u = std::fmod(x[a] / box, 1.0);
            if (u < 0) u += 1.0;
            c[a] = std::min<int64_t>(nc - 1, int64_t(u * double(nc)));
        }
        for (const uint32_t k : cells[size_t((c[0] * nc + c[1]) * nc + c[2])]) {
            double d2 = 0;
            for (int a = 0; a < 3; a++) {
                const double d = min_image(x[a] - centre[k][size_t(a)], box);
                d2 += d * d;
            }
            if (!(d2 < reach2[k]) || !(d2 >= inner2[k])) continue;
            const int64_t b = int64_t(std::floor(std::log(std::sqrt(d2) / (log_x_min * r200[k])) / dlnx));
            if (b >= 0 && b < int64_t(shells)) f(size_t(k), size_t(b));
        }
    }
};

ShellFinder shell_finder(const Options& o, const Sample& s, const LogBins& b, const std::vector<size_t>& halos, const std::vector<double>& r200) {
    const double to_h = s.hs.hubble * 1000.0;      // Mpc -> ckpc/h
    const size_t nrh = halos.size();
    ShellFinder f;
    f.box = s.box * s.hs.hubble * 1000.0, f.log_x_min = o.log_x_min, f.dlnx = b.dlnx, f.shells = b.size();
    f.centre.resize(nrh), f.r200.resize(nrh), f.reach2.resize(nrh), f.inner2.resize(nrh);
    if (!nrh) return f;
    std::vector<double> reach(nrh);
    for (size_t k = 0; k < nrh; k++) {
        const size_t q = halos[k];
        for (int a = 0; a < 3; a++) f.centre[k][size_t(a)] = s.hs.pos_mpc[s.kept[q]][size_t(a)] * to_h;
        f.r200[k] = r200[q] * to_h;
        reach[k] = o.log_x_max * f.r200[k];
        f.reach2[k] = reach[k] * reach[k];
        f.inner2[k] = o.log_x_min * f.r200[k] * o.log_x_min * f.r200[k];
    }
    std::vector<double> rs(reach);
    std::nth_element(rs.begin(), rs.begin() + long(rs.size() / 2), rs.end());
    f.nc = std::clamp<int64_t>(int64_t(f.box / (2.0 * rs[rs.size() / 2])), 1, 128);
    const double cs = f.box / double(f.nc);
    f.cells.resize(size_t(f.nc * f.nc * f.nc));
    for (size_t k = 0; k < nrh; k++) {
        int64_t lo[3], hi[3];
        for (int a = 0; a < 3; a++) {
            lo[a] = int64_t(std::floor((f.centre[k][size_t(a)] - reach[k]) / cs));
            hi[a] = int64_t(std::floor((f.centre[k][size_t(a)] + reach[k]) / cs));
            if (hi[a] - lo[a] + 1 >= f.nc) {
                lo[a] = 0;
                hi[a] = f.nc - 1;
            }
        }
        auto w = [&](int64_t i) { return ((i % f.nc) + f.nc) % f.nc; };
        for (int64_t i = lo[0]; i <= hi[0]; i++)
            for (int64_t j = lo[1]; j <= hi[1]; j++)
                for (int64_t l = lo[2]; l <= hi[2]; l++)
                    f.cells[size_t((w(i) * f.nc + w(j)) * f.nc + w(l))].push_back(uint32_t(k));
    }
    return f;
}

// the particles by stream bin and collapse class, and the density profiles they give the halos
struct ParticleSplit {
    std::string note = "not asked";
    int64_t total = -1;                            // (-1: not counted)
    std::vector<int64_t> bin, cclass;              // (bins, 2), (classes, 2): [.., 0] in a FoF group, [.., 1] not
    LogProfiles rho;                               // rho / its mean
    std::string rho_satellites;
    int64_t satellites = 0;                        // particles left out of the density profiles
};

// the satellites' particles that the density profiles leave out (--rho-satellites remove), as ranges in the file's order
std::vector<std::pair<int64_t, int64_t>> satellites_to_remove(const Sample& s, int64_t n_fof, ParticleSplit& p) {
    std::vector<std::pair<int64_t, int64_t>> sat;
    try {
        sat = satellite_particle_ranges(s.so.sim_root, s.so.snap);
        for (const auto& r : sat) p.satellites += r.second - r.first;
        if (!sat.empty() && sat.back().second > n_fof)
            throw std::runtime_error("the satellites reach past the groups' " + std::to_string(n_fof) + " particles");
        say("lamina phase-halos: the density profiles leave out " + std::to_string(p.satellites) +
            " particles of " + std::to_string(sat.size()) + " groups' satellites");
    } catch (const std::exception& e) {
        sat.clear();
        p.satellites = 0;
        p.rho_satellites = std::string("keep (no satellites to remove: ") + e.what() + ")";
        say("lamina phase-halos: --rho-satellites remove: " + std::string(e.what()) + "; satellites kept");
    }
    return sat;
}

// every particle put in its cell, and its shells about the halos of the finder counted, but the satellites' of 'sat';
// returns the counts (halos, shells)
std::vector<int64_t> count_particles(const Options& o, const Sample& s, const StreamGrids& g, SnapshotParticles& parts, int64_t n_fof,
                                     const std::vector<std::pair<int64_t, int64_t>>& sat, const ShellFinder& finder, ParticleSplit& p) {
    const int64_t n = s.n, n_part = p.total, particle_block = o.particle_block;
    const size_t nsb = g.bins;
    const double box_h = finder.box;
    const bool have_class = g.have_class(), with_shells = !finder.centre.empty();
    std::vector<int64_t> counts(finder.centre.size() * finder.shells, 0);
    auto in_satellite = [&](int64_t i) {
        if (sat.empty() || i >= n_fof) return false;
        auto it = std::upper_bound(sat.begin(), sat.end(), i,
                                   [](int64_t v, const std::pair<int64_t, int64_t>& r) { return v < r.first; });
        return it != sat.begin() && i < std::prev(it)->second;
    };
    const int nt = omp_get_max_threads();
    std::vector<std::vector<int64_t>> tb(size_t(nt), std::vector<int64_t>(nsb * 2, 0)),
        tc(size_t(nt), std::vector<int64_t>(kClasses * 2, 0));
    // the next block is read while this one is counted
    auto block = [&, nt](int64_t off) {
        omp_set_num_threads(nt);      // (a thread of its own takes every core else)
        return parts.stored_coordinates(off, std::min(particle_block, n_part - off));
    };
    std::future<SnapshotParticles::Stored> next = std::async(std::launch::async, block, int64_t(0));
    const double unit = parts.factor();
    for (int64_t off = 0; off < n_part; off += particle_block) {
        const int64_t take = std::min(particle_block, n_part - off);
        const SnapshotParticles::Stored xyz = next.get();
        if (off + take < n_part) next = std::async(std::launch::async, block, off + take);
#pragma omp parallel
        {
            const size_t t = size_t(omp_get_thread_num());
#pragma omp for schedule(static)
            for (int64_t i = 0; i < take; i++) {
                int64_t c[3];
                double x[3];
                for (int a = 0; a < 3; a++) {
                    x[a] = xyz.at(size_t(3 * i + a)) * unit;
                    double f = std::fmod(x[a] / box_h, 1.0);
                    if (f < 0) f += 1.0;
                    c[a] = std::min<int64_t>(n - 1, int64_t(f * double(n)));
                }
                const size_t idx = size_t((c[0] * n + c[1]) * n + c[2]);
                const size_t out_of = off + i < n_fof ? 0 : 1;
                tb[t][size_t(g.bin[idx]) * 2 + out_of]++;
                if (have_class) tc[t][size_t(g.cclass[idx]) * 2 + out_of]++;
                if (with_shells && !in_satellite(off + i))
                    finder.at(x, [&](size_t k, size_t b) {
#pragma omp atomic
                        counts[k * finder.shells + b]++;
                    });
            }
        }
    }
    for (int t = 0; t < nt; t++) {
        for (size_t b = 0; b < nsb * 2; b++) p.bin[b] += tb[size_t(t)][b];
        for (size_t b = 0; b < size_t(kClasses) * 2; b++) p.cclass[b] += tc[size_t(t)][b];
    }
    return counts;
}

// the halos of at least --rho-min-particles whose outermost shell stays within half the box
std::vector<size_t> dense_halos(const Options& o, const Sample& s, const std::vector<double>& r200) {
    const double mp = s.hs.particle_mass_msun;
    // a halo's size in particles by the mass it is binned by (M200 / the particle mass): a FoF group's length
    // would let in groups whose M200 core is far lighter than the group (pairs linked by a bridge)
    auto halo_particles = [&](size_t q) { return mp > 0 ? s.mass(q) / mp : double(s.hs.n_particles[s.kept[q]]); };
    std::vector<size_t> out;
    for (size_t q = 0; q < s.halos(); q++)
        if (halo_particles(q) >= double(o.rho_min_particles) && r200[q] > 0 && o.log_x_max * r200[q] <= 0.5 * s.box) out.push_back(q);
    return out;
}

ParticleSplit split_particles(const Options& o, const Sample& s, const StreamGrids& g, const FofGroups& fof, const LogBins& b,
                              const std::vector<double>& r200) {
    ParticleSplit p;
    p.bin.assign(g.bins * 2, 0), p.cclass.assign(kClasses * 2, 0);
    p.rho.index = dense_halos(o, s, r200);
    p.rho.sp_x.assign(s.halos(), kNan), p.rho.sp_slope.assign(s.halos(), kNan);
    p.rho_satellites = o.rho_satellites;
    if (o.particles == "no") return p;
    std::string why;
    if (fof.particles < 0) why = "no group catalogue (the particles' FoF order needs it)";
    std::unique_ptr<SnapshotParticles> parts;
    if (why.empty()) {
        try {                                  // a header-only combined file has no coordinates: probe one
            parts = std::make_unique<SnapshotParticles>(s.so.snapdir, s.so.snap);
            p.total = parts->total();
            if (p.total > 0) (void)parts->coordinates(0, 1, 1);
        } catch (const std::exception& e) {
            why = e.what();
        }
    }
    if (why.empty() && fof.particles > p.total) why = "the catalogue's groups hold more particles than the snapshot";
    if (!why.empty()) {
        if (o.particles == "yes") throw Refused("--particles yes: " + why);
        p.note = "skipped: " + why;
        p.total = -1;
        say("lamina phase-halos: no particle split (" + why + ")");
        return p;
    }
    const ShellFinder finder = shell_finder(o, s, b, p.rho.index, r200);
    std::vector<std::pair<int64_t, int64_t>> sat;
    if (!p.rho.index.empty() && o.rho_satellites == "remove") sat = satellites_to_remove(s, fof.particles, p);
    const std::vector<int64_t> counts = count_particles(o, s, g, *parts, fof.particles, sat, finder, p);
    p.note = "every particle";
    // rho / rho_bar in the shells: the count over the box's mean count in the shell's volume
    const size_t nl = b.size();
    p.rho.rows.assign(counts.size(), NAN);
    const double nbar = double(p.total) / (finder.box * finder.box * finder.box);
    for (size_t k = 0; k < p.rho.index.size(); k++) {
        for (size_t j = 0; j < nl; j++) {
            const double v = 4.0 / 3.0 * M_PI * std::pow(finder.r200[k], 3.0) * (std::pow(b.edges[j + 1], 3.0) - std::pow(b.edges[j], 3.0));
            p.rho.rows[k * nl + j] = float(double(counts[k * nl + j]) / (nbar * v));
        }
        const Steepest st = steepest_of(o, b, &p.rho.rows[k * nl]);
        p.rho.sp_x[p.rho.index[k]] = st.x;
        p.rho.sp_slope[p.rho.index[k]] = st.slope;
    }
    say("lamina phase-halos: " + std::to_string(p.total) + " particles put in their cells (" + std::to_string(fof.particles) +
        " in " + std::to_string(fof.groups) + " FoF groups)");
    return p;
}

// each halo's peak height for the Diemer & Kravtsov fits' alpha: nu200m from the trees where --accretion has it, else from
// the binning mass (M200m with --mass m200m)
std::vector<double> halo_peak_heights(const Sample& s, const std::vector<double>& nu200m) {
    std::vector<double> nu(s.halos(), kNan);
    double zz = s.in.redshift;
    if (!std::isfinite(zz)) try {
        const std::map<int64_t, double> zt = redshift_table(s.so.sim_root);
        const auto it = zt.find(s.so.snap);
        if (it != zt.end()) zz = it->second;
    } catch (const std::exception&) {
    }
    if (!std::isfinite(zz)) return nu;
    std::vector<double> mm;
    for (size_t q = 0; q < s.halos(); q++) mm.push_back(s.mass(q));
    const std::vector<double> nb = peak_heights(mm, zz, theory::snapshot_cosmology(s.in.root));
    for (size_t q = 0; q < s.halos(); q++) nu[q] = std::isfinite(nu200m[q]) ? nu200m[q] : nb[q];
    return nu;
}

// the splashback stacks of sets of halos: the median of the log-spaced profiles, its log slope and the radius where that is
// steepest (More et al. 2015), with bootstrap bands over the halos
struct LogStacks {
    std::vector<double> prof3, slope, sp3, smin;   // (sets, shells, 3), (sets, shells), (sets, 3), (sets)
    std::vector<int64_t> count;
    // the Diemer & Kravtsov fits (density kinds): R_sp and its band, the slope there, the parameters, the
    // reduced chi-square, the fitted profile and its slope at the bin centres, the stack's nu
    std::vector<double> dk_sp3, dk_smin, dk_par, dk_chi2, dk_model, dk_slope, dk_nu;
    std::vector<int8_t> dk_pinned;
};

struct MedianProfile {
    std::vector<double> profile, slope;
    Steepest at;
};

// the median profile of these rows of a table of profiles, its slope and steepest point
MedianProfile median_profile(const Options& o, const LogBins& b, const std::vector<float>& P, const std::vector<int64_t>& rws) {
    const size_t nl = b.size();
    std::vector<double> med(nl, kNan), y(nl, kNan), v;
    const double need = o.stack_coverage * double(rws.size());
    for (size_t j = 0; j < nl; j++) {
        v.clear();
        for (int64_t r : rws) {
            const double x = double(P[size_t(r) * nl + j]);
            if (std::isfinite(x)) v.push_back(x);
        }
        if (double(v.size()) >= need) med[j] = np_median(v);
        if (med[j] > 0) y[j] = std::log(med[j]);
    }
    const std::vector<double> slope = savgol_derivative(y, b.dlnx, o.sg_window, o.sg_order);
    return {med, slope, steepest_point(b.lnx, slope, o.sp_min)};
}

// the Diemer & Kravtsov fit of ln rho of the stack 'row', with the bootstrap band's half width (in ln, at least
// kDK14SigmaFloor) as the error, then the same fit of every bootstrap median from the stack's
void fit_dk14(const Options& o, const LogBins& b, const std::vector<MedianProfile>& boots, bool gam_row, size_t row, LogStacks& O) {
    const size_t nl = b.size();
    const double nu_row = O.dk_nu[row];
    std::vector<double> y(nl, kNan), sg(nl, kNan);
    double x_lo = kNan, x_hi = kNan;
    for (size_t j = 0; j < nl; j++) {
        const double md = O.prof3[(row * nl + j) * 3], lo = O.prof3[(row * nl + j) * 3 + 1],
                     hi = O.prof3[(row * nl + j) * 3 + 2];
        if (!(md > 0) || !(lo > 0) || !(hi > 0)) continue;
        y[j] = std::log(md);
        sg[j] = std::max(0.5 * (std::log(hi) - std::log(lo)), kDK14SigmaFloor);
        if (!std::isfinite(x_lo)) x_lo = std::exp(b.lnx[j]);
        x_hi = std::exp(b.lnx[j]);
    }
    DK14 st0{{1.0, 0.2, 1.5, std::isfinite(nu_row) ? dk14_alpha(nu_row) : 0.18, gam_row ? 6.0 : 4.0,
              gam_row ? 4.0 : 8.0, 1.0, 1.5}};
    for (size_t j = 0; j < nl; j++)            // rho_s from the profile at about x_s
        if (std::isfinite(y[j]) && std::exp(b.lnx[j]) >= 0.2) {
            st0.v[0] = std::max(1.0, std::exp(y[j]));
            break;
        }
    std::array<bool, 8> fixed{false, false, false, std::isfinite(nu_row), true, true, false, false};
    DK14Fit fit = dk14_fit(b.lnx, y, sg, st0, fixed, {0.8, 1.1, 1.5, 2.0, 2.8});
    if (fit.ok && o.dk14 == "free") {
        const std::array<bool, 8> none{};
        const DK14Fit f2 = dk14_fit(b.lnx, y, sg, fit.p, none, {});
        if (f2.ok) fit = f2;
        fixed = none;
    }
    if (!fit.ok) return;
    for (int i = 0; i < 8; i++) O.dk_par[row * 8 + size_t(i)] = fit.p.v[size_t(i)];
    O.dk_chi2[row] = fit.chi2;
    for (size_t i = 0; i < nl; i++) {
        const double x = std::exp(b.lnx[i]);
        O.dk_model[row * nl + i] = dk14_rho(x, fit.p);
        O.dk_slope[row * nl + i] = dk14_slope(x, fit.p);
    }
    O.dk_pinned[row] = fit.pinned ? 1 : 0;
    const Steepest ds = fit.pinned ? Steepest{kNan, kNan} : dk14_steepest(fit.p, x_lo, x_hi, o.sp_min);
    O.dk_sp3[row * 3] = ds.x;
    O.dk_smin[row] = ds.slope;
    std::vector<double> bdk(static_cast<size_t>(o.n_boot), kNan);
#pragma omp parallel for schedule(dynamic, 1)
    for (int j = 0; j < o.n_boot; j++) {
        std::vector<double> yb(nl, kNan);
        for (size_t i = 0; i < nl; i++) {
            const double v = boots[size_t(j)].profile[i];
            if (std::isfinite(sg[i]) && v > 0) yb[i] = std::log(v);
        }
        const DK14Fit fb = dk14_fit(b.lnx, yb, sg, fit.p, fixed, {});
        if (fb.ok && !fb.pinned) bdk[size_t(j)] = dk14_steepest(fb.p, x_lo, x_hi, o.sp_min).x;
    }
    const auto bd = point_band(O.dk_sp3[row * 3], bdk);
    O.dk_sp3[row * 3 + 1] = bd[0];
    O.dk_sp3[row * 3 + 2] = bd[1];
}

// sets: rows of the profiles' halos; those from 'gamma_from' on are bins of Gamma. nu: per kept halo
LogStacks stack_log_profiles(const Options& o, const LogBins& b, const LogProfiles& p, bool fit_dk, const std::vector<double>& nu,
                             const std::vector<std::vector<size_t>>& sets, size_t gamma_from, NumpyRng& rng) {
    const size_t NR = sets.size(), nl = b.size();
    LogStacks O;
    O.prof3.assign(NR * nl * 3, kNan);
    O.slope.assign(NR * nl, kNan);
    O.sp3.assign(NR * 3, kNan);
    O.smin.assign(NR, kNan);
    O.count.assign(NR, 0);
    if (fit_dk) {
        O.dk_sp3.assign(NR * 3, kNan);
        O.dk_smin.assign(NR, kNan);
        O.dk_par.assign(NR * 8, kNan);
        O.dk_chi2.assign(NR, kNan);
        O.dk_model.assign(NR * nl, kNan);
        O.dk_slope.assign(NR * nl, kNan);
        O.dk_nu.assign(NR, kNan);
        O.dk_pinned.assign(NR, 0);
    }
    std::vector<int64_t> row_of(nu.size(), -1);    // per kept halo: its row in the profiles
    for (size_t t = 0; t < p.index.size(); t++) row_of[p.index[t]] = int64_t(t);
    const auto median_of = [&](const std::vector<int64_t>& rws) { return median_profile(o, b, p.rows, rws); };
    for (size_t row = 0; row < NR; row++) {
        std::vector<int64_t> rws;
        std::vector<double> nus;
        for (size_t q : sets[row]) {
            rws.push_back(row_of[q]);
            if (std::isfinite(nu[q])) nus.push_back(nu[q]);
        }
        O.count[row] = int64_t(rws.size());
        if (int64_t(rws.size()) < o.min_count) continue;
        const MedianProfile full = median_of(rws);
        const std::vector<MedianProfile> boots = bootstrap(rws, o.n_boot, rng, median_of);
        for (size_t j = 0; j < nl; j++) {
            put_with_band(&O.prof3[(row * nl + j) * 3], full, boots, [j](const MedianProfile& m) { return m.profile[j]; });
            O.slope[row * nl + j] = full.slope[j];
        }
        O.sp3[row * 3] = full.at.x;
        O.smin[row] = full.at.slope;
        std::vector<double> bsp;
        for (const MedianProfile& m : boots) bsp.push_back(m.at.x);
        const auto bs = point_band(O.sp3[row * 3], bsp);
        O.sp3[row * 3 + 1] = bs[0];
        O.sp3[row * 3 + 2] = bs[1];
        if (!fit_dk) continue;
        O.dk_nu[row] = nus.empty() ? kNan : np_median(nus);
        fit_dk14(o, b, boots, row >= gamma_from, row, O);
    }
    return O;
}

// one quantity in the log-spaced shells: the halos' profiles and their stacks per mass bin, then per bin of Gamma
struct LogKind {
    std::string name;
    LogProfiles prof;
    LogStacks stacks;
};

struct Result {
    StreamShares shares;
    HaloShells shells;
    std::vector<double> boundary;                  // per kept halo, by --boundary, in R200
    CentreCounts centres;
    ShellStacks stacks;                            // per mass bin
    Accretion accretion;
    FofGroups fof;
    double box_mass = kNan;
    ParticleSplit particles;
    LogBins bins;
    std::array<LogKind, 3> kinds;                  // the stream count, the grid's density, the particles'
    // the mass outside the FoF groups by the catalogue and by the particles, the single-stream mass by the particles
    double outside_fof = kNan, outside_fof_particles = kNan, single_particles = kNan;
};

void write_head(TableWriter& tw, const Options& o, const Sample& s, const StreamGrids& g, const Result& r) {
    const OutputInput& in = s.in;
    const HaloSet& hs = s.hs;
    tw.attr("format", "lamina-phase-halos-1");
    tw.attr("output", in.root);
    tw.attr("box_mpc", s.box);
    tw.attr("redshift", in.redshift);
    tw.attr("method", in.method);
    tw.attr("prefix", in.prefix);
    tw.attr("snap", s.so.snap);
    tw.attr("sim", in.sim.empty() ? s.so.sim_root.filename().generic_string() : in.sim);
    tw.attr("grid_n", s.n);
    tw.attr("stream_field", o.stream_field);
    tw.attr("caustic_classes", g.have_class());
    tw.attr("halo_source", hs.source);
    tw.attr("halo_origin", hs.origin);
    tw.attr("halos", hs.kind);
    tw.attr("mass", hs.mass);
    tw.attr("hubble", hs.hubble);
    tw.attr("particle_mass_msun", hs.particle_mass_msun);
    tw.attr("min_particles", o.min_particles);
    tw.attr("n_halos_read", int64_t(hs.size()));
    tw.attr("n_halos", int64_t(s.halos()));
    tw.attr("x_max", o.x_max);
    tw.attr("profile_min_cells", o.profile_min_cells);
    tw.attr("n_boot", int64_t(o.n_boot));
    tw.attr("seed", int64_t(o.seed));
    tw.attr("min_count", int64_t(o.min_count));
    tw.attr("single_volume_fraction", r.shares.single_volume);
    tw.attr("single_mass_fraction", r.shares.single_mass);
    tw.attr("single_mass_fraction_particles", r.single_particles);
    tw.attr("outside_fof_fraction", r.outside_fof);
    tw.attr("outside_fof_fraction_particles", r.outside_fof_particles);
    tw.attr("fof_mass_msun", r.fof.mass_msun);
    tw.attr("box_mass_msun", r.box_mass);
    tw.attr("n_groups", r.fof.groups);
    tw.attr("n_fof_particles", r.fof.particles);
    tw.attr("n_particles", r.particles.total);
    tw.attr("particles", r.particles.note);
    tw.f64("mass_edges", s.mass_edges);
    tw.f64("stream_edges", o.stream_edges);
    tw.strings("stream_bin_names", stream_bin_names(o.stream_edges));
    tw.f64("x_edges", r.shells.x_edges);
    tw.f64("x_mid", r.shells.x_mid);
}

// the shares of the volume, the mass, the halos and the particles in the stream bins and the collapse classes
void write_shares(TableWriter& tw, const Sample& s, const StreamGrids& g, const Result& r) {
    const hsize_t NM = s.mass_bins() + 1, nsb = g.bins;
    const bool counted = r.particles.total > 0;
    tw.i64("bin_cells", r.shares.bin_cells);
    tw.f64("bin_mass", r.shares.bin_mass);
    tw.i64("halo_bin_count", r.centres.bin_count, {NM, nsb});
    tw.f64("halo_bin_mass", r.centres.bin_mass, {NM, nsb});
    if (counted) tw.i64("particle_bin_counts", r.particles.bin, {nsb, 2});
    if (!g.have_class()) return;
    tw.strings("class_names", std::vector<std::string>(kClassNames, kClassNames + kClasses));
    tw.i64("class_cells", r.shares.class_cells);
    tw.f64("class_mass", r.shares.class_mass);
    tw.i64("halo_class_count", r.centres.class_count, {NM, kClasses});
    tw.f64("halo_class_mass", r.centres.class_mass, {NM, kClasses});
    if (counted) tw.i64("particle_class_counts", r.particles.cclass, {kClasses, 2});
}

void write_halos(TableWriter& tw, const Sample& s, bool have_class, const Result& r) {
    const HaloShells& h = r.shells;
    const size_t nh = s.halos(), nx = h.shells();
    std::vector<int64_t> hid(nh), hn(nh);
    std::vector<double> hm(nh);
    std::vector<float> hp(nh * 3);
    for (size_t q = 0; q < nh; q++) {
        hid[q] = s.hs.id[s.kept[q]];
        hn[q] = s.hs.n_particles[s.kept[q]];
        hm[q] = s.hs.mass_msun[s.kept[q]];
        for (int a = 0; a < 3; a++) hp[q * 3 + size_t(a)] = float(s.hs.pos_mpc[s.kept[q]][size_t(a)]);
    }
    tw.i64("halo_id", hid);
    tw.i64("halo_n_particles", hn);
    tw.f64("halo_mass_msun", hm);
    tw.f32("halo_pos_mpc", hp, {hsize_t(nh), 3});
    tw.f64("halo_r200_mpc", h.r200);
    tw.f64("centre_streams", h.c_streams);
    tw.i8("centre_bin", h.c_bin);
    if (have_class) tw.i8("centre_class", h.c_class);
    tw.f64("r200_mean_streams", h.in_mean);
    tw.f64("r200_multi_fraction", h.in_multi);
    tw.u8("profiled", h.profiled);
    tw.f64("boundary_x", r.boundary);
    tw.f32("profile_mean_streams", h.prof_mean, {hsize_t(nh), hsize_t(nx)});
    tw.f32("profile_multi_fraction", h.prof_multi, {hsize_t(nh), hsize_t(nx)});
}

void write_shell_stacks(TableWriter& tw, const std::string& pre, const ShellStacks& t, size_t nx) {
    const hsize_t rows = t.count.size();
    tw.f64(pre + "mean_streams", t.mean, {rows, hsize_t(nx), 3});
    tw.f64(pre + "multi_fraction", t.multi, {rows, hsize_t(nx), 3});
    tw.f64(pre + "boundary_x", t.boundary, {rows, 3});
}

// the rows [r0, r0 + nr) of one quantity's stacks
void write_log_stacks(TableWriter& tw, const std::string& pre, const LogKind& kind, size_t nl, size_t r0, size_t nr) {
    const LogStacks& O = kind.stacks;
    const std::string& k = kind.name;
    auto sub = [&](const std::vector<double>& v, size_t w) {
        return std::vector<double>(v.begin() + long(r0 * w), v.begin() + long((r0 + nr) * w));
    };
    tw.f64(pre + "log_" + k, sub(O.prof3, nl * 3), {hsize_t(nr), hsize_t(nl), 3});
    tw.f64(pre + "slope_" + k, sub(O.slope, nl), {hsize_t(nr), hsize_t(nl)});
    tw.f64(pre + "sp_" + k, sub(O.sp3, 3), {hsize_t(nr), 3});
    tw.f64(pre + "slope_min_" + k, sub(O.smin, 1));
    tw.i64(pre + "n_" + k, std::vector<int64_t>(O.count.begin() + long(r0), O.count.begin() + long(r0 + nr)));
    if (!O.dk_sp3.empty()) {
        tw.f64(pre + "dk14_rsp_" + k, sub(O.dk_sp3, 3), {hsize_t(nr), 3});
        tw.f64(pre + "dk14_slope_min_" + k, sub(O.dk_smin, 1));
        tw.f64(pre + "dk14_params_" + k, sub(O.dk_par, 8), {hsize_t(nr), 8});
        tw.f64(pre + "dk14_chi2_" + k, sub(O.dk_chi2, 1));
        tw.f64(pre + "dk14_model_" + k, sub(O.dk_model, nl), {hsize_t(nr), hsize_t(nl)});
        tw.f64(pre + "dk14_slope_" + k, sub(O.dk_slope, nl), {hsize_t(nr), hsize_t(nl)});
        tw.f64(pre + "dk14_nu_" + k, sub(O.dk_nu, 1));
        tw.i8(pre + "dk14_pinned_" + k,
              std::vector<int8_t>(O.dk_pinned.begin() + long(r0), O.dk_pinned.begin() + long(r0 + nr)));
    }
}

// the boundary and the splashback radii from the log-spaced profiles
void write_log_profiles(TableWriter& tw, const Options& o, const Sample& s, const Result& r) {
    const LogProfiles &streams = r.kinds[0].prof, &rho = r.kinds[1].prof, &part = r.kinds[2].prof;
    const size_t nl = r.bins.size();
    tw.attr("boundary_method", o.boundary_method);
    tw.attr("boundary_level", o.boundary_level);
    tw.attr("log_x_min", o.log_x_min);
    tw.attr("log_x_max", o.log_x_max);
    tw.attr("sg_window", int64_t(o.sg_window));
    tw.attr("sg_order", int64_t(o.sg_order));
    tw.attr("sp_min", o.sp_min);
    tw.attr("stack_coverage", o.stack_coverage);
    tw.attr("rho_min_particles", o.rho_min_particles);
    tw.attr("rho_satellites", r.particles.rho_satellites);
    tw.attr("n_satellite_particles", r.particles.satellites);
    tw.attr("n_rho_profiles", int64_t(part.rows.empty() ? 0 : part.index.size()));
    tw.f64("x_log_edges", r.bins.edges);
    tw.f64("x_log_mid", r.bins.mid);
    tw.f64("boundary_fraction_x", r.shells.boundary_frac);
    tw.f64("sp_streams_x", streams.sp_x);
    tw.f64("sp_streams_slope", streams.sp_slope);
    tw.f64("sp_rho_grid_x", rho.sp_x);
    tw.f64("sp_rho_grid_slope", rho.sp_slope);
    tw.f64("sp_rho_part_x", part.sp_x);
    tw.f64("sp_rho_part_slope", part.sp_slope);
    tw.i64("log_index", std::vector<int64_t>(streams.index.begin(), streams.index.end()));
    tw.f32("log_streams", streams.rows, {hsize_t(streams.index.size()), hsize_t(nl)});
    tw.f32("log_rho_grid", rho.rows, {hsize_t(rho.index.size()), hsize_t(nl)});
    if (!part.rows.empty()) {
        tw.i64("rho_index", std::vector<int64_t>(part.index.begin(), part.index.end()));
        tw.f32("log_rho_part", part.rows, {hsize_t(part.index.size()), hsize_t(nl)});
    }
    const size_t NM = s.mass_bins() + 1;
    for (const LogKind& k : r.kinds) {
        if (k.prof.rows.empty()) continue;
        write_log_stacks(tw, "stack_", k, nl, 0, NM);
        if (r.accretion.done) write_log_stacks(tw, "gamma_stack_", k, nl, NM, o.gamma_edges.size() + 1);
    }
    tw.attr("dk14", o.dk14);
    if (o.dk14 == "none") return;
    tw.attr("dk14_sigma_floor", kDK14SigmaFloor);
    tw.attr("dk14_params", "rho_s x_s x_t alpha beta gamma b_e s_e: rho / rho_mean = rho_s exp(-(2/alpha) ((x/x_s)^alpha - 1)) "
                           "[1 + (x/x_t)^beta]^(-gamma/beta) + 1 + b_e (x/5)^-s_e (capped at 1000), x = r / R200");
}

void write_accretion(TableWriter& tw, const Options& o, const Accretion& a, size_t nx) {
    tw.attr("accretion", a.done);
    if (!a.note.empty()) tw.attr("accretion_skipped", a.note);
    if (!a.done) return;
    tw.attr("accretion_dlna", o.accretion_dlna);
    tw.attr("gamma_boundary_spearman", a.spearman);
    tw.attr("gamma_boundary_n", a.n_spearman);
    tw.attr("no_branch", a.no_branch);
    tw.attr("omega_m_z", a.omega_m_z);
    tw.attr("cosmology", a.cosmo_source);
    tw.attr("splashback_reference", "More, Diemer & Kravtsov 2015 (arXiv 1504.05591) eq. 5 and mean fit: R_sp / "
                                    "R200m for Gamma over ln a = ln 1.5 at z = 0; Diemer 2020 (arXiv "
                                    "2007.10346, Colossus 1.4 coefficients) for Gamma_dyn and nu200m: p75 and "
                                    "mean of the apocentres");
    tw.attr("gamma_definition", o.gamma_def);
    tw.attr("gamma_mass", a.gamma_mass_used);
    tw.attr("dlna_dyn", a.dlna_dyn);
    tw.attr("t_crossing_gyr", a.t_cross);
    tw.attr("nu200m_median", a.nu_all);
    tw.f64("halo_gamma_dyn", a.gamma_dyn);
    tw.f64("halo_gamma_dlna", a.gamma_dlna);
    tw.f64("halo_m200m_msun", a.m200m_msun);
    tw.f64("halo_nu200m", a.nu200m);
    tw.f64("gamma_stack_nu200m", a.nu_bins);
    tw.f64("gamma_stack_r200m", a.r200m_bins);
    tw.f64("diemer20_p75_at_median", a.d20_bins);
    tw.f64("diemer20_p75_rsp_r200m", a.d20_grid);
    tw.f64("diemer20_mean_rsp_r200m", a.d20_mean_grid);
    tw.f64("more15_mean_rsp_r200m", a.more_mean_grid);
    tw.i64("halo_subfind", a.subfind);
    tw.f64("halo_gamma", a.gamma);
    tw.i8("halo_gamma_bin", a.gbin);
    tw.f64("gamma_edges", o.gamma_edges);
    tw.i64("gamma_stack_count", a.stacks.count);
    tw.i64("gamma_stack_no_boundary", a.stacks.no_boundary);
    tw.f64("gamma_stack_median", a.gamma_bins);
    write_shell_stacks(tw, "gamma_stack_", a.stacks, nx);
    tw.f64("more15_at_median", a.more_bins);
    tw.f64("more15_gamma", a.gamma_grid);
    tw.f64("more15_rsp_r200m", a.more_grid);
}

void write_table(const Options& o, const Sample& s, const StreamGrids& g, const Result& r) {
    TableWriter tw(o.out);
    write_head(tw, o, s, g, r);
    write_shares(tw, s, g, r);
    write_halos(tw, s, g.have_class(), r);
    tw.i64("stack_count", r.stacks.count);
    tw.i64("stack_no_boundary", r.stacks.no_boundary);
    write_shell_stacks(tw, "stack_", r.stacks, r.shells.shells());
    write_log_profiles(tw, o, s, r);
    write_accretion(tw, o, r.accretion, r.shells.shells());
    tw.close();
}

// the shares of the mass outside the FoF groups and in single-stream cells, by the catalogue and by the particles
void mass_shares(const Sample& s, Result& r) {
    if (s.in.rho_bar > 0) r.box_mass = s.in.rho_bar * 1e10 * s.box * s.box * s.box;
    if (r.box_mass > 0 && std::isfinite(r.fof.mass_msun)) r.outside_fof = 1.0 - r.fof.mass_msun / r.box_mass;
    const ParticleSplit& p = r.particles;
    if (p.total > 0) {
        r.single_particles = double(p.bin[0] + p.bin[1]) / double(p.total);
        r.outside_fof_particles = 1.0 - double(r.fof.particles) / double(p.total);
    }
}

void measure_and_write(const Options& o) {
    StageClock clock;
    const Sample s = read_sample(o);
    clock.mark("catalogue");
    StreamGrids g = read_stream_grids(o, s);
    Result r;
    r.shares = cell_shares(g);
    clock.mark("grids");
    r.shells = shells_around(o, s, g);
    clock.mark("shells");
    r.bins = log_bins_of(o);
    r.kinds[0].name = "streams", r.kinds[1].name = "rho_grid", r.kinds[2].name = "rho_part";
    LogProfiles& streams = r.kinds[0].prof;
    log_profiles(o, s, g, r.shells, r.bins, streams, r.kinds[1].prof);
    r.boundary = o.boundary_method == "steepest" ? streams.sp_x : r.shells.boundary_frac;
    std::vector<float>().swap(g.streams);
    std::vector<float>().swap(g.density);
    clock.mark("log profiles");
    r.centres = centre_counts(s, g, r.shells);
    NumpyRng rng(o.seed);
    r.stacks = stack_shells(o, r.shells, r.boundary, by_mass(s, streams.index), rng);
    clock.mark("stacks");
    r.accretion = measure_accretion(o, s, r.shells, streams.index, r.boundary, rng);
    r.fof = read_fof_groups(s);
    r.particles = split_particles(o, s, g, r.fof, r.bins, r.shells.r200);
    r.kinds[2].prof = std::move(r.particles.rho);
    mass_shares(s, r);
    clock.mark("accretion and particles");
    const std::vector<double> nu = o.dk14 != "none" ? halo_peak_heights(s, r.accretion.nu200m) : std::vector<double>(s.halos(), kNan);
    NumpyRng rng_log(o.seed + 1);                  // (a stream of its own, after the stacks above)
    for (LogKind& k : r.kinds) {
        if (k.prof.rows.empty()) continue;
        std::vector<std::vector<size_t>> sets = by_mass(s, k.prof.index);
        const size_t gamma_from = sets.size();
        if (r.accretion.done)
            for (std::vector<size_t>& set : by_gamma(o, r.accretion, k.prof.index)) sets.push_back(std::move(set));
        k.stacks = stack_log_profiles(o, r.bins, k.prof, o.dk14 != "none" && k.name != "streams", nu, sets, gamma_from, rng_log);
    }
    clock.mark("splashback stacks");
    write_table(o, s, g, r);
    const std::string by_particles = " (particles: single " + fmt_g(100 * r.single_particles, 3) + "%, outside FoF " +
                                     fmt_g(100 * r.outside_fof_particles, 3) + "%)";
    say("lamina phase-halos: single-stream " + fmt_g(100 * r.shares.single_volume, 3) + "% of the volume, " +
        fmt_g(100 * r.shares.single_mass, 3) + "% of the mass; outside FoF groups " + fmt_g(100 * r.outside_fof, 3) +
        "% of the mass" + (r.particles.total > 0 ? by_particles : "") + " -> " + o.out);
}

}  // namespace

int run_phase_halos(int argc, char** argv) {
    Options o;
    const po::options_description opts = options_of(o);
    po::options_description all, hidden;
    hidden.add_options()("path", po::value(&o.path))("dk14-check", po::value(&o.dk14_check));
    po::positional_options_description pos;
    pos.add("path", 1);
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("phase-halos", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (!o.dk14_check.empty()) return dk14_check_file(o.dk14_check, o.dk14, o.sp_min);
    if (const std::string why = problem_of(o); !why.empty()) {
        say("lamina phase-halos: " + why);
        return 2;
    }
    if (o.threads > 0) omp_set_num_threads(o.threads);
    if (o.accretion) o.hr.want_subfind = true;
    if (o.box_mpc > 0) o.ov.box_mpc = o.box_mpc;
    o.ov.estimator = o.estimator.empty() ? "ps" : o.estimator;
    o.hr.want_radius = true;
    h5::quiet();
    try {
        measure_and_write(o);
        return 0;
    } catch (const Refused& e) {
        say(std::string("lamina phase-halos: ") + e.what());
    } catch (const std::exception& e) {
        say("lamina phase-halos: " + o.path + ": " + e.what());
    }
    return 1;
}

}  // namespace lamina
