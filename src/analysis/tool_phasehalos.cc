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
#include <unistd.h>

#include "cli.h"
#include "fieldset.h"
#include "grid_input.h"
#include "groupcat.h"
#include "halo_branches.h"
#include "halo_env.h"
#include "halocat.h"
#include "npstats.h"
#include "splashback.h"
#include "sublink.h"
#include "table_io.h"
#include "theory.h"
#include "tools.h"
#include "util.h"

namespace lamina {

namespace {

namespace fs = std::filesystem;

void say(const std::string& s) { std::cerr << s << std::endl; }

const double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr int kClasses = 5;                        // none, k = 0, 1, 2, 3
const char* const kClassNames[kClasses] = {"none", "k0", "k1 (sheet)", "k2 (line)", "k3 (node)"};
const int64_t kCollapseBit[4] = {1 << 2, 1 << 3, 1 << 4, 1 << 5};

bool increasing(const std::vector<double>& v, size_t at_least) {
    if (v.size() < at_least) return false;
    for (size_t i = 0; i + 1 < v.size(); i++)
        if (!(v[i + 1] > v[i])) return false;
    return true;
}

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

std::array<double, 2> band(std::vector<double> v) {
    v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return !std::isfinite(x); }), v.end());
    if (v.size() < 2) return {kNan, kNan};
    const std::vector<double> q = np_percentiles(v, {16.0, 84.0});
    return {q[0], q[1]};
}

// The band of a steepest point over the bootstrap draws: none when the stack itself has no point or fewer than half
// of the draws find one (the few that do would make a band around nothing, or a narrow one).
std::array<double, 2> point_band(double point, const std::vector<double>& draws) {
    size_t n = 0;
    for (double x : draws) n += std::isfinite(x) ? 1 : 0;
    if (!std::isfinite(point) || 2 * n < draws.size()) return {kNan, kNan};
    return band(draws);
}

double finite_median(const std::vector<float>& a, size_t stride, size_t col, const std::vector<size_t>& idx) {
    std::vector<double> v;
    for (size_t i : idx) {
        const double x = double(a[i * stride + col]);
        if (std::isfinite(x)) v.push_back(x);
    }
    return v.empty() ? kNan : np_median(v);
}
double finite_mean(const std::vector<float>& a, size_t stride, size_t col, const std::vector<size_t>& idx) {
    double s = 0;
    size_t n = 0;
    for (size_t i : idx) {
        const double x = double(a[i * stride + col]);
        if (std::isfinite(x)) {
            s += x;
            n++;
        }
    }
    return n ? s / double(n) : kNan;
}

}  // namespace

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

int run_phase_halos(int argc, char** argv) {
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
    std::string dk14 = "fixed";
    HaloRequest hr;
    InputOverrides ov;
    po::options_description opts(
        "lamina phase-halos <output> -o <table.h5> [options]\n\n"
        "The halos of one PS-DTFE output in its phase-space fields: the volume and mass by stream count (single-stream, "
        "then --stream-edges bins) and by a --ps-caustics run's collapse class; the halos' centres in those per mass "
        "bin; the stream count and multi-stream fraction in shells of r / R200 around each halo, stacked per mass bin, "
        "and the radius where the multi-stream fraction first falls below one half; the single-stream mass against the "
        "mass outside the FoF groups, and with the snapshot's particles the FoF and non-FoF mass per stream bin and "
        "class. <output> is a snapshot folder (snapdir_NNN of a simulation), its grid set's root or its density file.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("halo-source", po::value(&hr.source), "auto (default: the group catalogue when the snapshot has one, else the merger trees), catalogue or trees")
        ("halos", po::value(&hr.kind), "groups (default: FoF groups), centrals (each group's central subhalo) or subhalos (all; satellites have no R200, so no profile)")
        ("mass", po::value(&hr.mass), "the halo mass: m200c (default for groups), m200m (and its R200m), fof, or subhalo (default for centrals and subhalos)")
        ("min-particles", po::value(&min_particles), "halos with fewer particles are left out (default 100)")
        ("mass-edges", po::value(&mass_edges)->multitoken(), "lower edges of the halo-mass bins in Msun, the last bin open (default: 1, 10 and 100 times the --min-particles mass)")
        ("trees-dir", po::value(&hr.trees_dir), "the merger-tree folder (default: the simulation's)")
        ("streams", po::value(&stream_field), "the stream count: streams (default: the run's volume-averaged a_streams) or cell_streams (the streams --ps-cell-streams found per cell)")
        ("stream-edges", po::value(&stream_edges)->multitoken(), "edges of the multi-stream bins after the single-stream one, the last open (default 3 10 30 100)")
        ("particles", po::value(&particles), "put the snapshot's particles in their cells for the FoF / non-FoF split: auto (default: when the chunks and the group catalogue are there), yes or no")
        ("particle-block", po::value(&particle_block), "particles read at a time (default 8388608)")
        ("x-max", po::value(&x_max), "the outermost profile shell in units of R200 (default 3)")
        ("x-bins", po::value(&x_bins), "profile shells out to --x-max (default 15)")
        ("profile-min-cells", po::value(&profile_min_cells), "profiles only for halos whose R200 spans at least this many grid cells (default 2)")
        ("n-boot", po::value(&n_boot), "bootstrap resamples over the halos (default 200)")
        ("seed", po::value(&seed), "the bootstrap's random seed (default 0)")
        ("min-count", po::value(&min_count), "halos a mass bin needs for its stacked profile (default 5)")
        ("boundary", po::value(&boundary_method), "the phase-space boundary: steepest (default: where the mean stream count falls most steeply, the minimum of its log slope against log r beyond --sp-min R200: the outermost caustic, found as the density's splashback radius is) or fraction (where the multi-stream fraction first falls below --boundary-level)")
        ("boundary-level", po::value(&boundary_level), "the multi-stream fraction of --boundary fraction (default 0.5)")
        ("log-x-min", po::value(&log_x_min), "the log-spaced profiles (stream count and density, for the slopes) from this many R200 (default 0.1)")
        ("log-x-max", po::value(&log_x_max), "and out to this many (default 6)")
        ("log-bins", po::value(&log_bins), "log-spaced bins between them (default 60: d ln r = 0.068, about Diemer & Kravtsov 2014's 80 bins from 0.05 to 10 R_vir, whose binning the More et al. fit was made with)")
        ("sg-window", po::value(&sg_window), "the log slopes by a Savitzky-Golay filter over this many log bins (default 15, as More et al. 2015)")
        ("sg-order", po::value(&sg_order), "of this polynomial order (default 4)")
        ("stack-coverage", po::value(&stack_coverage), "a bin of the stacked log-spaced profiles is kept where at least this fraction of the stacked halos have it (default 0.8: the median is then over about the same halos at every radius; the inner bins of halos only a few cells wide are left out)")
        ("sp-min", po::value(&sp_min), "the steepest slope is the deepest local minimum of the log slope beyond this many R200, none when the slope at the outer end is steeper still (default 0.8: the fits put R_sp above about 0.8 R200m for Gamma up to 5; in TNG's slowly accreting halos the stacked density also steepens about 0.65 R200m, inside the halo)")
        ("rho-satellites", po::value(&rho_satellites), "with the particles: keep (default) the satellite subhalos' particles in the density profiles, as the stacked profiles of Diemer & Kravtsov and More et al., or remove them (every group's satellites, from the group catalogue: the smooth matter, as Mansfield et al. 2017, whose substructure pulled the steepest slope inwards)")
        ("dk14", po::value(&dk14), "fit Diemer & Kravtsov's (2014) profile to every stacked density profile and take R_sp where the fitted profile is steepest (O'Neil et al. 2021; none where the truncation term adds less than 0.25 to the slope there): fixed (default: beta, gamma 4, 8 for the mass bins and 6, 4 for the Gamma bins, alpha from the stack's median peak height, as Diemer & Kravtsov), free (all eight parameters, from the fixed fit) or none")
        ("rho-min-particles", po::value(&rho_min_particles), "with the particles: the density profile counted from them for halos whose mass (the --mass one) is at least this many particles (default 1000)")
        ("accretion", po::bool_switch(&accretion), "also each halo's accretion rate Gamma from the merger trees, the profiles, the boundary and the splashback radii stacked per Gamma bin, beside the splashback radius the fits of More, Diemer & Kravtsov (2015) and Diemer (2020) give")
        ("gamma", po::value(&gamma_def), "the Gamma the bins take: dyn (default: over one crossing time 2 R200m / V200m back, Diemer 2017's Gamma_dyn, what the Diemer 2020 fit takes) or dlna (over --accretion-dlna in ln a, as More et al.); the table has both")
        ("gamma-mass", po::value(&gamma_mass), "the mass along the branch: m200m (default: the FoF group's M200m where the branch's subhalo is its central, as Diemer; a node that is a satellite leaves Gamma NaN) or subhalo (SubhaloMass); the peak height nu200m is the group's M200m either way")
        ("accretion-dlna", po::value(&accretion_dlna), "Gamma over this step in ln a back from the snapshot for --gamma dlna (default ln 1.5 = 0.405: z = 0.5 -> 0, as More et al.)")
        ("gamma-edges", po::value(&gamma_edges)->multitoken(), "edges of the Gamma bins, the first and last open (default 0.5 1.5 3)")
        ("estimator", po::value(&estimator), "a snapshot folder's grids: ps (default) or dtfe (has no stream count)")
        ("box-mpc", po::value(&box_mpc), "the box side in Mpc, when the output does not say it")
        ("threads", po::value(&threads), "threads (default: all cores)");
    std::string dk14_check;
    po::options_description hidden;
    hidden.add_options()("path", po::value(&path))("dk14-check", po::value(&dk14_check));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("phase-halos", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (!dk14_check.empty()) return dk14_check_file(dk14_check, dk14, sp_min);
    auto refuse = [](const std::string& why) {
        say("lamina phase-halos: " + why);
        return 2;
    };
    if (path.empty() || out.empty()) return refuse("give the output and -o <table.h5> ('lamina phase-halos --help')");
    if (const std::string p = halo_request_problem(hr); !p.empty()) return refuse(p);
    if (stream_field != "streams" && stream_field != "cell_streams") return refuse("--streams must be streams or cell_streams");
    if (particles != "auto" && particles != "yes" && particles != "no") return refuse("--particles must be auto, yes or no");
    if (!increasing(stream_edges, 1) || !(stream_edges[0] > 1)) return refuse("--stream-edges takes increasing counts above 1");
    if (!(x_max > 0) || x_bins < 1 || !(profile_min_cells >= 0)) return refuse("--x-max must be positive, --x-bins at least 1");
    if (min_particles < 1 || n_boot < 1 || min_count < 1 || particle_block < 1)
        return refuse("--min-particles, --n-boot, --min-count and --particle-block must be at least 1");
    if (!mass_edges.empty() && (!increasing(mass_edges, 1) || !(mass_edges[0] > 0)))
        return refuse("--mass-edges takes increasing positive masses in Msun");
    if (!(accretion_dlna > 0) || !increasing(gamma_edges, 1)) return refuse("--accretion-dlna must be positive and --gamma-edges increasing");
    if (boundary_method != "steepest" && boundary_method != "fraction") return refuse("--boundary must be steepest or fraction");
    if (!(boundary_level > 0) || !(boundary_level < 1)) return refuse("--boundary-level must be between 0 and 1");
    if (!(log_x_min > 0) || !(log_x_max > log_x_min)) return refuse("--log-x-min must be positive and below --log-x-max");
    if (sg_window < 3 || sg_window % 2 == 0 || sg_order < 1 || sg_order >= sg_window)
        return refuse("--sg-window must be odd and at least 3, --sg-order from 1 to --sg-window - 1");
    if (log_bins < sg_window + 2) return refuse("--log-bins must exceed --sg-window by at least 2");
    if (!(sp_min > 0)) return refuse("--sp-min must be positive");
    if (!(stack_coverage > 0) || !(stack_coverage <= 1)) return refuse("--stack-coverage must be above 0 and at most 1");
    if (rho_min_particles < 1) return refuse("--rho-min-particles must be at least 1");
    if (rho_satellites != "keep" && rho_satellites != "remove") return refuse("--rho-satellites must be keep or remove");
    if (dk14 != "fixed" && dk14 != "free" && dk14 != "none") return refuse("--dk14 must be fixed, free or none");
    if (gamma_def != "dyn" && gamma_def != "dlna") return refuse("--gamma must be dyn or dlna");
    if (gamma_mass != "m200m" && gamma_mass != "subhalo") return refuse("--gamma-mass must be m200m or subhalo");
    if (threads > 0) omp_set_num_threads(threads);
    if (accretion) hr.want_subfind = true;
    if (box_mpc > 0) ov.box_mpc = box_mpc;
    ov.estimator = estimator.empty() ? "ps" : estimator;
    hr.want_radius = true;
    h5::quiet();
    try {
        StageClock clock;
        const OutputInput in = find_output(path, ov);
        if (in.kind != "grids" || in.dim != 3 || !in.frame.periodic) {
            say("lamina phase-halos: " + in.root + ": the halos need a periodic 3D box of grids");
            return 1;
        }
        const SnapshotOf so = snapshot_of(in, "lamina phase-halos");
        const int64_t n = in.n;
        const size_t cells = size_t(n) * size_t(n) * size_t(n);
        const double box = in.full_box_mpc, cell = box / double(n);
        const std::string sp = in.field_path(stream_field);
        if (sp.empty()) {
            say("lamina phase-halos: " + in.root + ": no " + stream_field + " grid (" +
                (stream_field == "streams" ? "a PS-DTFE run writes one" : "a --ps-cell-streams run or lamina streams writes one") + ")");
            return 1;
        }
        HaloSet hs;
        try {
            hs = read_halos(so.sim_root, so.snap, hr);
        } catch (const std::exception& e) {
            say("lamina phase-halos: snapshot " + so.snap_s + ": " + e.what());
            return 1;
        }
        if (std::fabs(hs.box_mpc - box) > 1e-4 * box) {
            say("lamina phase-halos: the halos' box (" + fmt_g(hs.box_mpc) + " Mpc) is not the grids' (" + fmt_g(box) + " Mpc)");
            return 1;
        }
        std::vector<size_t> kept;
        for (size_t i = 0; i < hs.size(); i++)
            if (hs.n_particles[i] >= min_particles) kept.push_back(i);
        const size_t nh = kept.size();
        const double mp = hs.particle_mass_msun;
        if (mass_edges.empty()) {
            if (!(mp > 0)) {
                say("lamina phase-halos: no particle mass to set the mass bins from; give --mass-edges");
                return 1;
            }
            for (double f : {1.0, 10.0, 100.0}) mass_edges.push_back(f * double(min_particles) * mp);
        }
        const size_t nmb = mass_edges.size(), NM = nmb + 1;
        std::vector<int64_t> mbin(nh, -1);
        for (size_t q = 0; q < nh; q++) {
            const double m = hs.mass_msun[kept[q]];
            if (m >= mass_edges[0])
                mbin[q] = int64_t(std::upper_bound(mass_edges.begin(), mass_edges.end(), m) - mass_edges.begin()) - 1;
        }
        say("lamina phase-halos: snapshot " + so.snap_s + ": " + std::to_string(nh) + " of " + std::to_string(hs.size()) +
            " " + hs.kind + " (" + hs.source + ") with at least " + std::to_string(min_particles) + " particles");

        clock.mark("catalogue");
        // the stream classes of the cells: 0 single-stream, 1 + b the multi-stream bin b
        const size_t nsb = stream_edges.size() + 2;
        std::vector<float> S = read_raw(sp, n);
        std::vector<uint8_t> sbin(cells);
        {
            std::vector<float> hid;
            if (stream_field == "streams") {
                const std::string hp = in.field_path("hidden_streams");
                if (!hp.empty()) hid = read_raw(hp, n);
            }
            const bool cs = stream_field == "cell_streams";
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < cells; i++) {
                const float s = S[i];
                bool single = cs ? s <= 1.0f : std::fabs(s - 1.0f) <= 1e-3f;
                if (single && !hid.empty()) single = (int(std::nearbyint(hid[i])) & 1) == 0;
                if (single) {
                    sbin[i] = 0;
                    continue;
                }
                sbin[i] = uint8_t(1 + (std::upper_bound(stream_edges.begin(), stream_edges.end(), double(s)) - stream_edges.begin()));
            }
        }
        std::vector<std::string> bin_names{"1"};
        {
            std::string lo = "1";
            for (double e : stream_edges) {
                bin_names.push_back(lo + "-" + fmt_g(e));
                lo = fmt_g(e);
            }
            bin_names.push_back(">=" + lo);
        }
        // the collapse classes, from a --ps-caustics run
        std::vector<int8_t> cclass;
        const std::string cp = in.field_path("caustic_class");
        if (!cp.empty()) {
            const std::vector<float> c = read_raw(cp, n);
            cclass.resize(cells);
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < cells; i++) cclass[i] = int8_t(class_of(double(c[i])));
        }
        const bool have_class = !cclass.empty();
        // the volume and the grid's mass per bin and class
        std::vector<int64_t> bin_cells(nsb, 0), class_cells(kClasses, 0);
        std::vector<double> bin_mass(nsb, 0.0), class_mass(kClasses, 0.0);
        double total_mass = 0;
        std::vector<float> den = read_raw(in.density_path, n);
        {
            const int nt = omp_get_max_threads();
            std::vector<std::vector<double>> bm(size_t(nt), std::vector<double>(nsb, 0.0)), cm(size_t(nt), std::vector<double>(kClasses, 0.0));
            std::vector<std::vector<int64_t>> bc(size_t(nt), std::vector<int64_t>(nsb, 0)), cc(size_t(nt), std::vector<int64_t>(kClasses, 0));
#pragma omp parallel
            {
                const size_t t = size_t(omp_get_thread_num());
#pragma omp for schedule(static)
                for (size_t i = 0; i < cells; i++) {
                    const double d = double(den[i]);
                    bm[t][sbin[i]] += d;
                    bc[t][sbin[i]]++;
                    if (have_class) {
                        cm[t][size_t(cclass[i])] += d;
                        cc[t][size_t(cclass[i])]++;
                    }
                }
            }
            for (int t = 0; t < nt; t++) {
                for (size_t b = 0; b < nsb; b++) {
                    bin_mass[b] += bm[size_t(t)][b];
                    bin_cells[b] += bc[size_t(t)][b];
                }
                for (int c = 0; c < kClasses; c++) {
                    class_mass[size_t(c)] += cm[size_t(t)][size_t(c)];
                    class_cells[size_t(c)] += cc[size_t(t)][size_t(c)];
                }
            }
            for (double m : bin_mass) total_mass += m;
        }

        clock.mark("grids");
        // the halos: their centre's cell, the stream count within R200 and the profiles around them
        const size_t nx = size_t(x_bins);
        std::vector<double> x_edges(nx + 1), x_mid(nx);
        for (size_t j = 0; j <= nx; j++) x_edges[j] = x_max * double(j) / double(nx);
        for (size_t j = 0; j < nx; j++) x_mid[j] = 0.5 * (x_edges[j] + x_edges[j + 1]);
        std::vector<double> c_streams(nh, kNan), r200(nh, kNan), in_mean(nh, kNan), in_multi(nh, kNan), boundary(nh, kNan),
            boundary_frac(nh, kNan);
        std::vector<int8_t> c_bin(nh, -1), c_class(nh, -1);
        std::vector<uint8_t> profiled(nh, 0);
        std::vector<float> prof_mean(nh * nx, NAN), prof_multi(nh * nx, NAN);
        auto wrapi = [&](int64_t i) { return ((i % n) + n) % n; };
#pragma omp parallel for schedule(dynamic, 16)
        for (size_t q = 0; q < nh; q++) {
            const auto& p = hs.pos_mpc[kept[q]];
            int64_t c0[3];
            for (int a = 0; a < 3; a++) c0[a] = std::min<int64_t>(n - 1, int64_t(std::floor(p[size_t(a)] / cell)));
            const size_t ci = size_t((c0[0] * n + c0[1]) * n + c0[2]);
            c_streams[q] = double(S[ci]);
            c_bin[q] = int8_t(sbin[ci]);
            if (have_class) c_class[q] = cclass[ci];
            const double R = hs.r_mpc.empty() ? kNan : hs.r_mpc[kept[q]];
            r200[q] = R;
            if (!(R > 0)) continue;
            const bool prof = R >= profile_min_cells * cell;
            profiled[q] = prof;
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
                        const bool multi = sbin[idx] != 0;
                        if (x < 1.0) {
                            isum += double(S[idx]);
                            icount++;
                            imulti += multi;
                        }
                        if (prof) {
                            const size_t sh = std::min(nx - 1, size_t(x / x_max * double(nx)));
                            ssum[sh] += double(S[idx]);
                            scount[sh]++;
                            smulti[sh] += multi;
                        }
                    }
                }
            }
            if (icount > 0) {
                in_mean[q] = isum / double(icount);
                in_multi[q] = double(imulti) / double(icount);
            } else {                                   // R200 inside one cell: the centre's
                in_mean[q] = double(S[ci]);
                in_multi[q] = sbin[ci] != 0;
            }
            if (prof) {
                for (size_t j = 0; j < nx; j++)
                    if (scount[j] > 0) {
                        prof_mean[q * nx + j] = float(ssum[j] / double(scount[j]));
                        prof_multi[q * nx + j] = float(double(smulti[j]) / double(scount[j]));
                    }
                // the first shell (outward) whose multi-stream fraction is below the level, interpolated between mids
                double prev_x = kNan, prev_f = kNan;
                const double lv = boundary_level;
                for (size_t j = 0; j < nx; j++) {
                    const double f = double(prof_multi[q * nx + j]);
                    if (!std::isfinite(f)) continue;
                    if (f < lv) {
                        boundary_frac[q] = std::isfinite(prev_f) ? prev_x + (prev_f - lv) / (prev_f - f) * (x_mid[j] - prev_x) : x_mid[j];
                        break;
                    }
                    prev_x = x_mid[j];
                    prev_f = f;
                }
            }
        }
        clock.mark("shells");
        // the log-spaced profiles of the stream count and of the grid's density (rho / its mean) for the slopes: means
        // over points on a sphere at each bin's radius (a Fibonacci lattice, about two points per cell area, 32 to
        // 20000), trilinear in the grids; bins inside half a cell are left out
        const size_t nl = size_t(log_bins);
        const double dlnx = std::log(log_x_max / log_x_min) / double(nl);
        std::vector<double> xl_edges(nl + 1), xl_mid(nl), lnx(nl);
        for (size_t j = 0; j <= nl; j++) xl_edges[j] = log_x_min * std::exp(double(j) * dlnx);
        for (size_t j = 0; j < nl; j++) {
            lnx[j] = std::log(log_x_min) + (double(j) + 0.5) * dlnx;
            xl_mid[j] = std::exp(lnx[j]);
        }
        std::vector<size_t> log_index;                 // the profiled halos (into the kept ones)
        for (size_t q = 0; q < nh; q++)
            if (profiled[q]) log_index.push_back(q);
        const size_t nlh = log_index.size();
        std::vector<float> lg_streams(nlh * nl, NAN), lg_rho(nlh * nl, NAN);
        std::vector<double> sp_streams(nh, kNan), sp_streams_slope(nh, kNan), sp_rho_grid(nh, kNan),
            sp_rho_grid_slope(nh, kNan), sp_rho_part(nh, kNan), sp_rho_part_slope(nh, kNan);
        // the steepest point of a profile's log slope (NaN without one)
        auto steepest_of = [&](const float* prof) {
            std::vector<double> y(nl, kNan);
            for (size_t j = 0; j < nl; j++)
                if (prof[j] > 0 && std::isfinite(prof[j])) y[j] = std::log(double(prof[j]));
            return steepest_point(lnx, savgol_derivative(y, dlnx, sg_window, sg_order), sp_min);
        };
        if (nlh) {
            double den_sum = 0;
#pragma omp parallel for reduction(+ : den_sum) schedule(static)
            for (size_t i = 0; i < cells; i++) den_sum += double(den[i]);
            const double den_mean = den_sum / double(cells);
            const double golden = M_PI * (3.0 - std::sqrt(5.0));
            auto tri = [&](const std::vector<float>& g, const double* xm) {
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
                            v += w * double(g[idx]);
                        }
                return v;
            };
#pragma omp parallel for schedule(dynamic, 4)
            for (size_t t = 0; t < nlh; t++) {
                const size_t q = log_index[t];
                const auto& p = hs.pos_mpc[kept[q]];
                for (size_t j = 0; j < nl; j++) {
                    const double r = xl_mid[j] * r200[q];
                    if (r < 0.5 * cell) continue;
                    const int64_t np_ = std::clamp<int64_t>(int64_t(std::ceil(8.0 * M_PI * (r / cell) * (r / cell))), 32, 20000);
                    double ss = 0, sd = 0;
                    for (int64_t k = 0; k < np_; k++) {
                        const double z = 1.0 - (2.0 * double(k) + 1.0) / double(np_), rho = std::sqrt(std::max(0.0, 1.0 - z * z));
                        const double phi = golden * double(k);
                        const double xm[3] = {p[0] + r * rho * std::cos(phi), p[1] + r * rho * std::sin(phi), p[2] + r * z};
                        ss += tri(S, xm);
                        sd += tri(den, xm);
                    }
                    lg_streams[t * nl + j] = float(ss / double(np_));
                    lg_rho[t * nl + j] = float(sd / double(np_) / den_mean);
                }
                const Steepest a = steepest_of(&lg_streams[t * nl]), b = steepest_of(&lg_rho[t * nl]);
                sp_streams[q] = a.x;
                sp_streams_slope[q] = a.slope;
                sp_rho_grid[q] = b.x;
                sp_rho_grid_slope[q] = b.slope;
            }
        }
        for (size_t q = 0; q < nh; q++) boundary[q] = boundary_method == "steepest" ? sp_streams[q] : boundary_frac[q];
        std::vector<float>().swap(S);
        std::vector<float>().swap(den);
        clock.mark("log profiles");
        // per mass bin: the centres in the stream bins and classes, by number and by mass
        std::vector<int64_t> h_bin_count(NM * nsb, 0), h_class_count(NM * kClasses, 0);
        std::vector<double> h_bin_mass(NM * nsb, 0.0), h_class_mass(NM * kClasses, 0.0);
        for (size_t q = 0; q < nh; q++) {
            const double m = hs.mass_msun[kept[q]];
            const std::vector<size_t> rows = mbin[q] >= 0 ? std::vector<size_t>{size_t(mbin[q]), nmb} : std::vector<size_t>{nmb};
            for (size_t row : rows) {
                h_bin_count[row * nsb + size_t(c_bin[q])]++;
                h_bin_mass[row * nsb + size_t(c_bin[q])] += m;
                if (have_class) {
                    h_class_count[row * kClasses + size_t(c_class[q])]++;
                    h_class_mass[row * kClasses + size_t(c_class[q])] += m;
                }
            }
        }
        // the stacked profiles per mass bin, with bootstrap bands over the halos
        std::vector<double> st_mean(NM * nx * 3, kNan), st_multi(NM * nx * 3, kNan), st_boundary(NM * 3, kNan);
        std::vector<int64_t> st_count(NM, 0), st_no_boundary(NM, 0);
        NumpyRng rng(seed);
        const std::vector<float> bnd(boundary.begin(), boundary.end());
        // the median profiles and boundary of the halos 'mem', with bootstrap bands (the next draws of rng)
        auto stack = [&](const std::vector<size_t>& mem, double* mean3, double* multi3, double* bound3) {
            const int64_t m = int64_t(mem.size());
            std::vector<int64_t> draws;
            rng.below(m, int64_t(n_boot) * m, draws);
            std::vector<double> bmean(size_t(n_boot) * nx), bmulti(size_t(n_boot) * nx), bbound(static_cast<size_t>(n_boot));
#pragma omp parallel for schedule(dynamic, 4)
            for (int b = 0; b < n_boot; b++) {
                std::vector<size_t> pick(static_cast<size_t>(m));
                for (int64_t k = 0; k < m; k++) pick[size_t(k)] = mem[size_t(draws[size_t(int64_t(b) * m + k)])];
                for (size_t j = 0; j < nx; j++) {
                    bmean[size_t(b) * nx + j] = finite_median(prof_mean, nx, j, pick);
                    bmulti[size_t(b) * nx + j] = finite_mean(prof_multi, nx, j, pick);
                }
                bbound[size_t(b)] = finite_median(bnd, 1, 0, pick);
            }
            for (size_t j = 0; j < nx; j++) {
                std::vector<double> v1(static_cast<size_t>(n_boot)), v2(static_cast<size_t>(n_boot));
                for (int b = 0; b < n_boot; b++) {
                    v1[size_t(b)] = bmean[size_t(b) * nx + j];
                    v2[size_t(b)] = bmulti[size_t(b) * nx + j];
                }
                const auto b1 = band(v1), b2 = band(v2);
                mean3[j * 3] = finite_median(prof_mean, nx, j, mem);
                mean3[j * 3 + 1] = b1[0];
                mean3[j * 3 + 2] = b1[1];
                multi3[j * 3] = finite_mean(prof_multi, nx, j, mem);
                multi3[j * 3 + 1] = b2[0];
                multi3[j * 3 + 2] = b2[1];
            }
            const auto bb = band(bbound);
            bound3[0] = finite_median(bnd, 1, 0, mem);
            bound3[1] = bb[0];
            bound3[2] = bb[1];
        };
        for (size_t row = 0; row < NM; row++) {
            std::vector<size_t> mem;
            for (size_t q = 0; q < nh; q++)
                if (profiled[q] && (row == nmb || mbin[q] == int64_t(row))) mem.push_back(q);
            st_count[row] = int64_t(mem.size());
            for (size_t q : mem) st_no_boundary[row] += !std::isfinite(boundary[q]);
            if (int64_t(mem.size()) < min_count) continue;
            stack(mem, &st_mean[row * nx * 3], &st_multi[row * nx * 3], &st_boundary[row * 3]);
        }

        clock.mark("stacks");
        // the accretion rates, the stacks per Gamma bin, the rank correlation with the boundary, More et al.'s R_sp
        const size_t NG = gamma_edges.size() + 1;
        std::vector<double> gamma(nh, kNan), ac_mean(NG * nx * 3, kNan), ac_multi(NG * nx * 3, kNan),
            ac_boundary(NG * 3, kNan), ac_gamma(NG, kNan), more_bins(NG, kNan), more_grid(61), gamma_grid(61);
        std::vector<int64_t> ac_count(NG, 0), ac_no_boundary(NG, 0), hsub(nh, -1);
        std::vector<int8_t> gbin(nh, -1);
        std::vector<double> gamma_dyn(nh, kNan), gamma_dlna(nh, kNan), m200m_msun(nh, kNan), nu200m(nh, kNan),
            nu_bins(NG, kNan), d20_bins(NG, kNan), d20_grid(61, kNan), d20_mean_grid(61, kNan), more_mean_grid(61, kNan);
        double spearman = kNan, omega_m_z = kNan, dlna_dyn = kNan, t_cross = kNan, nu_all = kNan;
        int64_t n_spearman = 0, no_branch = 0;
        std::string cosmo_source, accretion_note, gamma_mass_used = gamma_mass;
        if (accretion) try {
            for (size_t q = 0; q < nh; q++) hsub[q] = hs.subfind[kept[q]];
            const std::string tree_dir = hr.trees_dir.empty() ? SubLinkTrees::find_dir(so.sim_root.generic_string()) : hr.trees_dir;
            const SubLinkTrees trees(tree_dir);
            const std::map<int64_t, double> ztab = redshift_table(so.sim_root);
            double z0 = in.redshift;
            if (!std::isfinite(z0)) {
                const auto it = ztab.find(so.snap);
                if (it == ztab.end()) throw std::runtime_error("no redshift of snapshot " + so.snap_s);
                z0 = it->second;
            }
            const theory::Cosmo cosmo = theory::snapshot_cosmology(in.root, &cosmo_source);
            omega_m_z = theory::omega_m_of_z(z0, cosmo);
            t_cross = crossing_time_gyr(z0, cosmo);
            dlna_dyn = dlna_crossing(z0, cosmo);
            // the branches with each central node's group M200m (for nu200m always, for Gamma with --gamma-mass m200m)
            BranchSet br;
            bool have_m200m = true;
            try {
                br = walk_branches(trees, so.snap, hsub, std::numeric_limits<double>::infinity(), true);
            } catch (const std::runtime_error& e) {       // trees without the group columns: the subhalo mass
                say(std::string("lamina phase-halos: no M200m along the branches (") + e.what() + ")" +
                    (gamma_mass == "m200m" ? ": Gamma from SubhaloMass instead" : ""));
                have_m200m = false;
                if (gamma_mass == "m200m") gamma_mass_used = "subhalo (no Group_M_Mean200 in the trees)";
                br = walk_branches(trees, so.snap, hsub, std::numeric_limits<double>::infinity(), false);
            }
            const bool with_m200m = have_m200m && gamma_mass == "m200m";
            const double lna0 = -std::log1p(z0);
            for (size_t q = 0; q < nh; q++) {
                if (hs.mass == "m200m") m200m_msun[q] = hs.mass_msun[kept[q]];
                if (!br.found[q]) {
                    no_branch++;
                    continue;
                }
                if (have_m200m && !(m200m_msun[q] > 0) && br.m200m[q][0] > 0) m200m_msun[q] = br.m200m[q][0] * 1e10 / hs.hubble;
                const auto& s = br.snap[q];
                std::vector<double> lna(s.size());
                bool ok = true;
                for (size_t k = 0; k < s.size(); k++) {
                    const double z = s[k] == so.snap ? z0 : (ztab.count(s[k]) ? ztab.at(s[k]) : kNan);
                    ok = ok && std::isfinite(z);
                    lna[k] = -std::log1p(z);
                }
                const std::vector<double>& m = with_m200m ? br.m200m[q] : br.mass[q];
                if (ok) {
                    gamma_dlna[q] = accretion_rate(lna, m, lna0, accretion_dlna);
                    if (std::isfinite(dlna_dyn)) gamma_dyn[q] = accretion_rate(lna, m, lna0, dlna_dyn);
                }
                gamma[q] = gamma_def == "dyn" ? gamma_dyn[q] : gamma_dlna[q];
                if (std::isfinite(gamma[q]))
                    gbin[q] = int8_t(std::upper_bound(gamma_edges.begin(), gamma_edges.end(), gamma[q]) - gamma_edges.begin());
            }
            nu200m = peak_heights(m200m_msun, z0, cosmo);
            for (size_t g = 0; g < NG; g++) {
                std::vector<size_t> mem;
                for (size_t q = 0; q < nh; q++)
                    if (profiled[q] && gbin[q] == int8_t(g)) mem.push_back(q);
                ac_count[g] = int64_t(mem.size());
                for (size_t q : mem) ac_no_boundary[g] += !std::isfinite(boundary[q]);
                if (mem.empty()) continue;
                std::vector<float> gv(gamma.begin(), gamma.end());
                ac_gamma[g] = finite_median(gv, 1, 0, mem);
                std::vector<float> nv(nu200m.begin(), nu200m.end());
                nu_bins[g] = finite_median(nv, 1, 0, mem);
                if (int64_t(mem.size()) < min_count) continue;
                stack(mem, &ac_mean[g * nx * 3], &ac_multi[g * nx * 3], &ac_boundary[g * 3]);
            }
            // Spearman's rank correlation of Gamma and the boundary (ties: mean ranks)
            std::vector<double> gx, by;
            for (size_t q = 0; q < nh; q++)
                if (profiled[q] && std::isfinite(gamma[q]) && std::isfinite(boundary[q])) {
                    gx.push_back(gamma[q]);
                    by.push_back(boundary[q]);
                }
            n_spearman = int64_t(gx.size());
            if (gx.size() >= 3) {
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
                if (sxx > 0 && syy > 0) spearman = sxy / std::sqrt(sxx * syy);
            }
            // the fits: More, Diemer & Kravtsov 2015 eq. 5 (median; and their mean) against Gamma, Diemer 2020 against
            // Gamma_dyn at the sample's median nu200m (the 75th percentile of the apocentres, about where the median
            // profile is steepest, and their mean), and each bin's at its medians
            {
                std::vector<double> nv;
                for (size_t q = 0; q < nh; q++)
                    if (std::isfinite(gamma[q]) && std::isfinite(nu200m[q])) nv.push_back(nu200m[q]);
                nu_all = nv.empty() ? kNan : np_median(nv);
            }
            for (size_t k = 0; k < gamma_grid.size(); k++) {
                gamma_grid[k] = 0.1 * double(k);
                more_grid[k] = more15_rsp_r200m(gamma_grid[k], omega_m_z);
                more_mean_grid[k] = more15_rsp_r200m(gamma_grid[k], omega_m_z, true);
                if (std::isfinite(nu_all)) {
                    d20_grid[k] = diemer20_rsp_r200m(gamma_grid[k], nu_all, omega_m_z, "p75");
                    d20_mean_grid[k] = diemer20_rsp_r200m(gamma_grid[k], nu_all, omega_m_z, "mean");
                }
            }
            for (size_t g = 0; g < NG; g++) {
                more_bins[g] = std::isfinite(ac_gamma[g]) ? more15_rsp_r200m(ac_gamma[g], omega_m_z) : kNan;
                if (std::isfinite(ac_gamma[g]) && std::isfinite(nu_bins[g]))
                    d20_bins[g] = diemer20_rsp_r200m(ac_gamma[g], nu_bins[g], omega_m_z, "p75");
            }
            say("lamina phase-halos: accretion rates of " + std::to_string(nh - size_t(no_branch)) + " halos (" +
                std::to_string(no_branch) + " not in the trees); Spearman(Gamma, boundary) = " + fmt_g(spearman, 3) +
                " over " + std::to_string(n_spearman));
        } catch (const std::exception& e) {           // no trees: the rest of the table stands
            accretion_note = e.what();
            say("lamina phase-halos: no accretion rates (" + accretion_note + ")");
            accretion = false;
        }

        // the mass outside the FoF groups: the catalogue's groups, then (with the particles) every particle's cell
        double fof_mass_cat = kNan, box_mass = kNan;
        int64_t n_fof = -1, n_groups = -1;
        {
            HaloRequest g;
            g.source = "catalogue";
            g.kind = "groups";
            g.mass = "fof";
            try {
                const HaloSet groups = read_halos(so.sim_root, so.snap, g);
                fof_mass_cat = 0;
                n_fof = 0;
                for (size_t i = 0; i < groups.size(); i++) {
                    fof_mass_cat += groups.mass_msun[i];
                    n_fof += groups.n_particles[i];
                }
                n_groups = int64_t(groups.size());
            } catch (const std::exception& e) {
                say("lamina phase-halos: no group catalogue of snapshot " + so.snap_s + " for the FoF mass (" + e.what() + ")");
            }
        }
        if (in.rho_bar > 0) box_mass = in.rho_bar * 1e10 * box * box * box;
        std::vector<int64_t> p_bin(nsb * 2, 0), p_class(kClasses * 2, 0);   // [.., 0] in a FoF group, [.., 1] not
        // the density profiles from the particles: the halos with --rho-min-particles whose outermost shell stays
        // within half the box, each in the cells of a coarse grid its reach overlaps
        std::vector<size_t> rho_index;
        // a halo's size in particles by the mass it is binned by (M200 / the particle mass): a FoF group's length
        // would let in groups whose M200 core is far lighter than the group (pairs linked by a bridge)
        auto halo_particles = [&](size_t q) {
            return mp > 0 ? hs.mass_msun[kept[q]] / mp : double(hs.n_particles[kept[q]]);
        };
        for (size_t q = 0; q < nh; q++)
            if (halo_particles(q) >= double(rho_min_particles) && r200[q] > 0 && log_x_max * r200[q] <= 0.5 * box)
                rho_index.push_back(q);
        const size_t nrh = rho_index.size();
        std::vector<int64_t> rho_counts(nrh * nl, 0);
        std::vector<float> lg_rho_part;
        int64_t n_part = -1;
        std::string rho_satellites_used = rho_satellites;
        int64_t n_satellite_particles = 0;
        std::string particle_note = "not asked";
        if (particles != "no") {
            std::string why;
            if (n_fof < 0) why = "no group catalogue (the particles' FoF order needs it)";
            std::unique_ptr<SnapshotParticles> parts;
            if (why.empty()) {
                try {                                  // a header-only combined file has no coordinates: probe one
                    parts = std::make_unique<SnapshotParticles>(so.snapdir, so.snap);
                    n_part = parts->total();
                    if (n_part > 0) (void)parts->coordinates(0, 1, 1);
                } catch (const std::exception& e) {
                    why = e.what();
                }
            }
            if (why.empty() && n_fof > n_part) why = "the catalogue's groups hold more particles than the snapshot";
            if (!why.empty()) {
                if (particles == "yes") {
                    say("lamina phase-halos: --particles yes: " + why);
                    return 1;
                }
                particle_note = "skipped: " + why;
                n_part = -1;
                say("lamina phase-halos: no particle split (" + why + ")");
            } else {
                const double box_h = box * hs.hubble * 1000.0;     // ckpc/h
                const double to_h = hs.hubble * 1000.0;            // Mpc -> ckpc/h
                // the satellites' particles the density profiles leave out (--rho-satellites remove)
                std::vector<std::pair<int64_t, int64_t>> sat;
                if (nrh && rho_satellites == "remove") {
                    try {
                        sat = satellite_particle_ranges(so.sim_root, so.snap);
                        for (const auto& r : sat) n_satellite_particles += r.second - r.first;
                        if (!sat.empty() && sat.back().second > n_fof)
                            throw std::runtime_error("the satellites reach past the groups' " + std::to_string(n_fof) + " particles");
                        say("lamina phase-halos: the density profiles leave out " + std::to_string(n_satellite_particles) +
                            " particles of " + std::to_string(sat.size()) + " groups' satellites");
                    } catch (const std::exception& e) {
                        sat.clear();
                        n_satellite_particles = 0;
                        rho_satellites_used = std::string("keep (no satellites to remove: ") + e.what() + ")";
                        say("lamina phase-halos: --rho-satellites remove: " + std::string(e.what()) + "; satellites kept");
                    }
                }
                auto in_satellite = [&](int64_t g) {
                    if (sat.empty() || g >= n_fof) return false;
                    auto it = std::upper_bound(sat.begin(), sat.end(), g,
                                               [](int64_t v, const std::pair<int64_t, int64_t>& r) { return v < r.first; });
                    return it != sat.begin() && g < std::prev(it)->second;
                };
                std::vector<std::array<double, 3>> hc(nrh);
                std::vector<double> hreach2(nrh), hlo2(nrh), hR(nrh);
                std::vector<double> reach(nrh);
                for (size_t k = 0; k < nrh; k++) {
                    const size_t q = rho_index[k];
                    for (int a = 0; a < 3; a++) hc[k][size_t(a)] = hs.pos_mpc[kept[q]][size_t(a)] * to_h;
                    hR[k] = r200[q] * to_h;
                    reach[k] = log_x_max * hR[k];
                    hreach2[k] = reach[k] * reach[k];
                    hlo2[k] = log_x_min * hR[k] * log_x_min * hR[k];
                }
                int64_t hnc = 1;
                if (nrh) {
                    std::vector<double> rs(reach);
                    std::nth_element(rs.begin(), rs.begin() + long(rs.size() / 2), rs.end());
                    hnc = std::clamp<int64_t>(int64_t(box_h / (2.0 * rs[rs.size() / 2])), 1, 128);
                }
                const double hcs = box_h / double(hnc);
                std::vector<std::vector<uint32_t>> hcell(nrh ? size_t(hnc * hnc * hnc) : 0);
                for (size_t k = 0; k < nrh; k++) {
                    int64_t lo[3], hi[3];
                    for (int a = 0; a < 3; a++) {
                        lo[a] = int64_t(std::floor((hc[k][size_t(a)] - reach[k]) / hcs));
                        hi[a] = int64_t(std::floor((hc[k][size_t(a)] + reach[k]) / hcs));
                        if (hi[a] - lo[a] + 1 >= hnc) {
                            lo[a] = 0;
                            hi[a] = hnc - 1;
                        }
                    }
                    auto w = [&](int64_t i) { return ((i % hnc) + hnc) % hnc; };
                    for (int64_t i = lo[0]; i <= hi[0]; i++)
                        for (int64_t j = lo[1]; j <= hi[1]; j++)
                            for (int64_t l = lo[2]; l <= hi[2]; l++)
                                hcell[size_t((w(i) * hnc + w(j)) * hnc + w(l))].push_back(uint32_t(k));
                }
                const int nt = omp_get_max_threads();
                std::vector<std::vector<int64_t>> tb(size_t(nt), std::vector<int64_t>(nsb * 2, 0)),
                    tc(size_t(nt), std::vector<int64_t>(kClasses * 2, 0));
                // the next block is read while this one is counted
                auto block = [&, nt](int64_t off) {
                    omp_set_num_threads(nt);      // (a thread of its own takes every core else)
                    return parts->stored_coordinates(off, std::min(particle_block, n_part - off));
                };
                std::future<SnapshotParticles::Stored> next = std::async(std::launch::async, block, int64_t(0));
                const double unit = parts->factor();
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
                            tb[t][size_t(sbin[idx]) * 2 + out_of]++;
                            if (have_class) tc[t][size_t(cclass[idx]) * 2 + out_of]++;
                            if (nrh && !in_satellite(off + i)) {     // the shells of the halos about it
                                int64_t hcix[3];
                                for (int a = 0; a < 3; a++) {
                                    double f = std::fmod(x[a] / box_h, 1.0);
                                    if (f < 0) f += 1.0;
                                    hcix[a] = std::min<int64_t>(hnc - 1, int64_t(f * double(hnc)));
                                }
                                for (const uint32_t k : hcell[size_t((hcix[0] * hnc + hcix[1]) * hnc + hcix[2])]) {
                                    double d2 = 0;
                                    for (int a = 0; a < 3; a++) {
                                        const double d = min_image(x[a] - hc[k][size_t(a)], box_h);
                                        d2 += d * d;
                                    }
                                    if (!(d2 < hreach2[k]) || !(d2 >= hlo2[k])) continue;
                                    const int64_t b = int64_t(std::floor(std::log(std::sqrt(d2) / (log_x_min * hR[k])) / dlnx));
                                    if (b < 0 || b >= int64_t(nl)) continue;
#pragma omp atomic
                                    rho_counts[size_t(k) * nl + size_t(b)]++;
                                }
                            }
                        }
                    }
                }
                for (int t = 0; t < nt; t++) {
                    for (size_t b = 0; b < nsb * 2; b++) p_bin[b] += tb[size_t(t)][b];
                    for (size_t b = 0; b < size_t(kClasses) * 2; b++) p_class[b] += tc[size_t(t)][b];
                }
                particle_note = "every particle";
                // rho / rho_bar in the shells: the count over the box's mean count in the shell's volume
                lg_rho_part.assign(nrh * nl, NAN);
                const double nbar = double(n_part) / (box_h * box_h * box_h);
                for (size_t k = 0; k < nrh; k++) {
                    for (size_t j = 0; j < nl; j++) {
                        const double v = 4.0 / 3.0 * M_PI * std::pow(hR[k], 3.0) *
                                         (std::pow(xl_edges[j + 1], 3.0) - std::pow(xl_edges[j], 3.0));
                        lg_rho_part[k * nl + j] = float(double(rho_counts[k * nl + j]) / (nbar * v));
                    }
                    const Steepest st = steepest_of(&lg_rho_part[k * nl]);
                    sp_rho_part[rho_index[k]] = st.x;
                    sp_rho_part_slope[rho_index[k]] = st.slope;
                }
                say("lamina phase-halos: " + std::to_string(n_part) + " particles put in their cells (" + std::to_string(n_fof) +
                    " in " + std::to_string(n_groups) + " FoF groups)");
            }
        }
        clock.mark("accretion and particles");
        const double f_single_vol = double(bin_cells[0]) / double(cells);
        const double f_single_mass = total_mass > 0 ? bin_mass[0] / total_mass : kNan;
        const double f_out_fof_cat = box_mass > 0 && std::isfinite(fof_mass_cat) ? 1.0 - fof_mass_cat / box_mass : kNan;
        double f_single_part = kNan, f_out_fof_part = kNan;
        if (n_part > 0) {
            f_single_part = double(p_bin[0] + p_bin[1]) / double(n_part);
            f_out_fof_part = 1.0 - double(n_fof) / double(n_part);
        }

        // each halo's peak height for the Diemer & Kravtsov fits' alpha: nu200m from the trees where --accretion has it,
        // else from the binning mass (M200m with --mass m200m)
        std::vector<double> nu_halo(nh, kNan);
        if (dk14 != "none") {
            double zz = in.redshift;
            if (!std::isfinite(zz)) try {
                const std::map<int64_t, double> zt = redshift_table(so.sim_root);
                const auto it = zt.find(so.snap);
                if (it != zt.end()) zz = it->second;
            } catch (const std::exception&) {
            }
            if (std::isfinite(zz)) {
                std::vector<double> mm(nh);
                for (size_t q = 0; q < nh; q++) mm[q] = hs.mass_msun[kept[q]];
                const std::vector<double> nb = peak_heights(mm, zz, theory::snapshot_cosmology(in.root));
                for (size_t q = 0; q < nh; q++) nu_halo[q] = std::isfinite(nu200m[q]) ? nu200m[q] : nb[q];
            }
        }

        // the splashback stacks: per mass bin and per Gamma bin, the median of the log-spaced profiles (stream count,
        // grid density, particle density), its log slope and the radius where that is steepest (More et al. 2015),
        // with bootstrap bands over the halos (their own random stream, seed + 1, after the stacks above)
        struct LogKind {
            std::string name;
            const std::vector<float>* prof;
            std::vector<int64_t> row;                 // per kept halo: its row in prof, -1 without one
        };
        std::vector<LogKind> kinds{{"streams", &lg_streams, std::vector<int64_t>(nh, -1)},
                                   {"rho_grid", &lg_rho, std::vector<int64_t>(nh, -1)},
                                   {"rho_part", &lg_rho_part, std::vector<int64_t>(nh, -1)}};
        for (size_t t = 0; t < nlh; t++) kinds[0].row[log_index[t]] = kinds[1].row[log_index[t]] = int64_t(t);
        if (!lg_rho_part.empty())
            for (size_t k = 0; k < nrh; k++) kinds[2].row[rho_index[k]] = int64_t(k);
        const size_t NR = NM + (accretion ? NG : 0);   // the mass rows, then the Gamma rows
        struct LogOut {
            std::vector<double> prof3, slope, sp3, smin;
            std::vector<int64_t> count;
            // the Diemer & Kravtsov fits (density kinds): R_sp and its band, the slope there, the parameters, the
            // reduced chi-square, the fitted profile and its slope at the bin centres, the stack's nu
            std::vector<double> dk_sp3, dk_smin, dk_par, dk_chi2, dk_model, dk_slope, dk_nu;
            std::vector<int8_t> dk_pinned;
        };
        std::vector<LogOut> lout(kinds.size());
        NumpyRng rng_log(seed + 1);
        for (size_t kk = 0; kk < kinds.size(); kk++) {
            const LogKind& K = kinds[kk];
            LogOut& O = lout[kk];
            O.prof3.assign(NR * nl * 3, kNan);
            O.slope.assign(NR * nl, kNan);
            O.sp3.assign(NR * 3, kNan);
            O.smin.assign(NR, kNan);
            O.count.assign(NR, 0);
            const bool fit_dk = dk14 != "none" && K.name != "streams";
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
            if (K.prof->empty()) continue;
            const std::vector<float>& P = *K.prof;
            // the median profile of the rows 'rws' and its steepest point
            auto median_of = [&](const std::vector<int64_t>& rws, double* med) {
                std::vector<double> v;
                const double need = stack_coverage * double(rws.size());
                for (size_t j = 0; j < nl; j++) {
                    v.clear();
                    for (int64_t r : rws) {
                        const double x = double(P[size_t(r) * nl + j]);
                        if (std::isfinite(x)) v.push_back(x);
                    }
                    med[j] = v.empty() || double(v.size()) < need ? kNan : np_median(v);
                }
            };
            auto slope_of = [&](const double* med) {
                std::vector<double> y(nl, kNan);
                for (size_t j = 0; j < nl; j++)
                    if (med[j] > 0) y[j] = std::log(med[j]);
                return savgol_derivative(y, dlnx, sg_window, sg_order);
            };
            for (size_t row = 0; row < NR; row++) {
                std::vector<int64_t> rws;
                std::vector<double> nus;
                for (size_t q = 0; q < nh; q++) {
                    if (K.row[q] < 0) continue;
                    const bool in = row < NM ? (row == nmb || mbin[q] == int64_t(row)) : gbin[q] == int8_t(row - NM);
                    if (in) rws.push_back(K.row[q]);
                    if (in && std::isfinite(nu_halo[q])) nus.push_back(nu_halo[q]);
                }
                O.count[row] = int64_t(rws.size());
                if (int64_t(rws.size()) < min_count) continue;
                std::vector<double> med(nl);
                median_of(rws, med.data());
                const std::vector<double> sl = slope_of(med.data());
                const Steepest st = steepest_point(lnx, sl, sp_min);
                for (size_t j = 0; j < nl; j++) {
                    O.prof3[(row * nl + j) * 3] = med[j];
                    O.slope[row * nl + j] = sl[j];
                }
                O.sp3[row * 3] = st.x;
                O.smin[row] = st.slope;
                const int64_t m = int64_t(rws.size());
                std::vector<int64_t> draws;
                rng_log.below(m, int64_t(n_boot) * m, draws);
                std::vector<double> bmed(size_t(n_boot) * nl), bsp(static_cast<size_t>(n_boot));
#pragma omp parallel for schedule(dynamic, 4)
                for (int b = 0; b < n_boot; b++) {
                    std::vector<int64_t> pick(static_cast<size_t>(m));
                    for (int64_t k = 0; k < m; k++) pick[size_t(k)] = rws[size_t(draws[size_t(int64_t(b) * m + k)])];
                    median_of(pick, &bmed[size_t(b) * nl]);
                    bsp[size_t(b)] = steepest_point(lnx, slope_of(&bmed[size_t(b) * nl]), sp_min).x;
                }
                for (size_t j = 0; j < nl; j++) {
                    std::vector<double> v(static_cast<size_t>(n_boot));
                    for (int b = 0; b < n_boot; b++) v[size_t(b)] = bmed[size_t(b) * nl + j];
                    const auto bb = band(v);
                    O.prof3[(row * nl + j) * 3 + 1] = bb[0];
                    O.prof3[(row * nl + j) * 3 + 2] = bb[1];
                }
                const auto bs = point_band(O.sp3[row * 3], bsp);
                O.sp3[row * 3 + 1] = bs[0];
                O.sp3[row * 3 + 2] = bs[1];
                if (!fit_dk) continue;
                // the Diemer & Kravtsov fit of ln rho with the bootstrap band's half width (in ln, at least
                // kDK14SigmaFloor) as the error, then the same fit of every bootstrap median from the stack's
                const double nu_row = nus.empty() ? kNan : np_median(nus);
                O.dk_nu[row] = nu_row;
                std::vector<double> y(nl, kNan), sg(nl, kNan);
                double x_lo = kNan, x_hi = kNan;
                for (size_t j = 0; j < nl; j++) {
                    const double md = O.prof3[(row * nl + j) * 3], lo = O.prof3[(row * nl + j) * 3 + 1],
                                 hi = O.prof3[(row * nl + j) * 3 + 2];
                    if (!(md > 0) || !(lo > 0) || !(hi > 0)) continue;
                    y[j] = std::log(md);
                    sg[j] = std::max(0.5 * (std::log(hi) - std::log(lo)), kDK14SigmaFloor);
                    if (!std::isfinite(x_lo)) x_lo = std::exp(lnx[j]);
                    x_hi = std::exp(lnx[j]);
                }
                const bool gam_row = row >= NM;
                DK14 st0{{1.0, 0.2, 1.5, std::isfinite(nu_row) ? dk14_alpha(nu_row) : 0.18, gam_row ? 6.0 : 4.0,
                          gam_row ? 4.0 : 8.0, 1.0, 1.5}};
                for (size_t j = 0; j < nl; j++)            // rho_s from the profile at about x_s
                    if (std::isfinite(y[j]) && std::exp(lnx[j]) >= 0.2) {
                        st0.v[0] = std::max(1.0, std::exp(y[j]));
                        break;
                    }
                std::array<bool, 8> fixed{false, false, false, std::isfinite(nu_row), true, true, false, false};
                DK14Fit fit = dk14_fit(lnx, y, sg, st0, fixed, {0.8, 1.1, 1.5, 2.0, 2.8});
                if (fit.ok && dk14 == "free") {
                    const std::array<bool, 8> none{};
                    const DK14Fit f2 = dk14_fit(lnx, y, sg, fit.p, none, {});
                    if (f2.ok) fit = f2;
                    fixed = none;
                }
                if (!fit.ok) continue;
                for (int i = 0; i < 8; i++) O.dk_par[row * 8 + size_t(i)] = fit.p.v[size_t(i)];
                O.dk_chi2[row] = fit.chi2;
                for (size_t j = 0; j < nl; j++) {
                    const double x = std::exp(lnx[j]);
                    O.dk_model[row * nl + j] = dk14_rho(x, fit.p);
                    O.dk_slope[row * nl + j] = dk14_slope(x, fit.p);
                }
                O.dk_pinned[row] = fit.pinned ? 1 : 0;
                const Steepest ds = fit.pinned ? Steepest{kNan, kNan} : dk14_steepest(fit.p, x_lo, x_hi, sp_min);
                O.dk_sp3[row * 3] = ds.x;
                O.dk_smin[row] = ds.slope;
                std::vector<double> bdk(static_cast<size_t>(n_boot), kNan);
#pragma omp parallel for schedule(dynamic, 1)
                for (int b = 0; b < n_boot; b++) {
                    std::vector<double> yb(nl, kNan);
                    for (size_t j = 0; j < nl; j++) {
                        const double v = bmed[size_t(b) * nl + j];
                        if (std::isfinite(sg[j]) && v > 0) yb[j] = std::log(v);
                    }
                    const DK14Fit fb = dk14_fit(lnx, yb, sg, fit.p, fixed, {});
                    if (fb.ok && !fb.pinned) bdk[size_t(b)] = dk14_steepest(fb.p, x_lo, x_hi, sp_min).x;
                }
                const auto bd = point_band(O.dk_sp3[row * 3], bdk);
                O.dk_sp3[row * 3 + 1] = bd[0];
                O.dk_sp3[row * 3 + 2] = bd[1];
            }
        }

        clock.mark("splashback stacks");
        // the table
        TableWriter tw(out);
        tw.attr("format", "lamina-phase-halos-1");
        tw.attr("output", in.root);
        tw.attr("box_mpc", box);
        tw.attr("redshift", in.redshift);
        tw.attr("method", in.method);
        tw.attr("prefix", in.prefix);
        tw.attr("snap", so.snap);
        tw.attr("sim", in.sim.empty() ? so.sim_root.filename().generic_string() : in.sim);
        tw.attr("grid_n", n);
        tw.attr("stream_field", stream_field);
        tw.attr("caustic_classes", have_class);
        tw.attr("halo_source", hs.source);
        tw.attr("halo_origin", hs.origin);
        tw.attr("halos", hs.kind);
        tw.attr("mass", hs.mass);
        tw.attr("hubble", hs.hubble);
        tw.attr("particle_mass_msun", mp);
        tw.attr("min_particles", min_particles);
        tw.attr("n_halos_read", int64_t(hs.size()));
        tw.attr("n_halos", int64_t(nh));
        tw.attr("x_max", x_max);
        tw.attr("profile_min_cells", profile_min_cells);
        tw.attr("n_boot", int64_t(n_boot));
        tw.attr("seed", int64_t(seed));
        tw.attr("min_count", int64_t(min_count));
        tw.attr("single_volume_fraction", f_single_vol);
        tw.attr("single_mass_fraction", f_single_mass);
        tw.attr("single_mass_fraction_particles", f_single_part);
        tw.attr("outside_fof_fraction", f_out_fof_cat);
        tw.attr("outside_fof_fraction_particles", f_out_fof_part);
        tw.attr("fof_mass_msun", fof_mass_cat);
        tw.attr("box_mass_msun", box_mass);
        tw.attr("n_groups", n_groups);
        tw.attr("n_fof_particles", n_fof);
        tw.attr("n_particles", n_part);
        tw.attr("particles", particle_note);
        tw.f64("mass_edges", mass_edges);
        tw.f64("stream_edges", stream_edges);
        tw.strings("stream_bin_names", bin_names);
        tw.f64("x_edges", x_edges);
        tw.f64("x_mid", x_mid);
        tw.i64("bin_cells", bin_cells);
        tw.f64("bin_mass", bin_mass);
        tw.i64("halo_bin_count", h_bin_count, {hsize_t(NM), hsize_t(nsb)});
        tw.f64("halo_bin_mass", h_bin_mass, {hsize_t(NM), hsize_t(nsb)});
        if (n_part > 0) tw.i64("particle_bin_counts", p_bin, {hsize_t(nsb), 2});
        if (have_class) {
            tw.strings("class_names", std::vector<std::string>(kClassNames, kClassNames + kClasses));
            tw.i64("class_cells", class_cells);
            tw.f64("class_mass", class_mass);
            tw.i64("halo_class_count", h_class_count, {hsize_t(NM), kClasses});
            tw.f64("halo_class_mass", h_class_mass, {hsize_t(NM), kClasses});
            if (n_part > 0) tw.i64("particle_class_counts", p_class, {kClasses, 2});
        }
        // per halo
        std::vector<int64_t> hid(nh), hn(nh);
        std::vector<double> hm(nh);
        std::vector<float> hp(nh * 3);
        for (size_t q = 0; q < nh; q++) {
            hid[q] = hs.id[kept[q]];
            hn[q] = hs.n_particles[kept[q]];
            hm[q] = hs.mass_msun[kept[q]];
            for (int a = 0; a < 3; a++) hp[q * 3 + size_t(a)] = float(hs.pos_mpc[kept[q]][size_t(a)]);
        }
        tw.i64("halo_id", hid);
        tw.i64("halo_n_particles", hn);
        tw.f64("halo_mass_msun", hm);
        tw.f32("halo_pos_mpc", hp, {hsize_t(nh), 3});
        tw.f64("halo_r200_mpc", r200);
        tw.f64("centre_streams", c_streams);
        tw.i8("centre_bin", c_bin);
        if (have_class) tw.i8("centre_class", c_class);
        tw.f64("r200_mean_streams", in_mean);
        tw.f64("r200_multi_fraction", in_multi);
        tw.u8("profiled", profiled);
        tw.f64("boundary_x", boundary);
        tw.f32("profile_mean_streams", prof_mean, {hsize_t(nh), hsize_t(nx)});
        tw.f32("profile_multi_fraction", prof_multi, {hsize_t(nh), hsize_t(nx)});
        // the stacks
        tw.i64("stack_count", st_count);
        tw.i64("stack_no_boundary", st_no_boundary);
        tw.f64("stack_mean_streams", st_mean, {hsize_t(NM), hsize_t(nx), 3});
        tw.f64("stack_multi_fraction", st_multi, {hsize_t(NM), hsize_t(nx), 3});
        tw.f64("stack_boundary_x", st_boundary, {hsize_t(NM), 3});
        // the boundary and the splashback radii from the log-spaced profiles
        tw.attr("boundary_method", boundary_method);
        tw.attr("boundary_level", boundary_level);
        tw.attr("log_x_min", log_x_min);
        tw.attr("log_x_max", log_x_max);
        tw.attr("sg_window", int64_t(sg_window));
        tw.attr("sg_order", int64_t(sg_order));
        tw.attr("sp_min", sp_min);
        tw.attr("stack_coverage", stack_coverage);
        tw.attr("rho_min_particles", rho_min_particles);
        tw.attr("rho_satellites", rho_satellites_used);
        tw.attr("n_satellite_particles", n_satellite_particles);
        tw.attr("n_rho_profiles", int64_t(lg_rho_part.empty() ? 0 : nrh));
        tw.f64("x_log_edges", xl_edges);
        tw.f64("x_log_mid", xl_mid);
        tw.f64("boundary_fraction_x", boundary_frac);
        tw.f64("sp_streams_x", sp_streams);
        tw.f64("sp_streams_slope", sp_streams_slope);
        tw.f64("sp_rho_grid_x", sp_rho_grid);
        tw.f64("sp_rho_grid_slope", sp_rho_grid_slope);
        tw.f64("sp_rho_part_x", sp_rho_part);
        tw.f64("sp_rho_part_slope", sp_rho_part_slope);
        {
            std::vector<int64_t> li(log_index.begin(), log_index.end());
            tw.i64("log_index", li);
            tw.f32("log_streams", lg_streams, {hsize_t(nlh), hsize_t(nl)});
            tw.f32("log_rho_grid", lg_rho, {hsize_t(nlh), hsize_t(nl)});
            if (!lg_rho_part.empty()) {
                std::vector<int64_t> ri(rho_index.begin(), rho_index.end());
                tw.i64("rho_index", ri);
                tw.f32("log_rho_part", lg_rho_part, {hsize_t(nrh), hsize_t(nl)});
            }
        }
        for (size_t kk = 0; kk < kinds.size(); kk++) {
            const LogOut& O = lout[kk];
            if (kinds[kk].prof->empty()) continue;
            for (const bool gam : {false, true}) {
                if (gam && !accretion) continue;
                const size_t r0 = gam ? NM : 0, nr = gam ? NG : NM;
                const std::string pre = std::string(gam ? "gamma_stack_" : "stack_"), k = kinds[kk].name;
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
        }
        tw.attr("dk14", dk14);
        if (dk14 != "none") tw.attr("dk14_sigma_floor", kDK14SigmaFloor);
        if (dk14 != "none") tw.attr("dk14_params", "rho_s x_s x_t alpha beta gamma b_e s_e: rho / rho_mean = rho_s exp(-(2/alpha) ((x/x_s)^alpha - 1)) "
                               "[1 + (x/x_t)^beta]^(-gamma/beta) + 1 + b_e (x/5)^-s_e (capped at 1000), x = r / R200");
        tw.attr("accretion", accretion);
        if (!accretion_note.empty()) tw.attr("accretion_skipped", accretion_note);
        if (accretion) {
            tw.attr("accretion_dlna", accretion_dlna);
            tw.attr("gamma_boundary_spearman", spearman);
            tw.attr("gamma_boundary_n", n_spearman);
            tw.attr("no_branch", no_branch);
            tw.attr("omega_m_z", omega_m_z);
            tw.attr("cosmology", cosmo_source);
            tw.attr("splashback_reference", "More, Diemer & Kravtsov 2015 (arXiv 1504.05591) eq. 5 and mean fit: R_sp / "
                                            "R200m for Gamma over ln a = ln 1.5 at z = 0; Diemer 2020 (arXiv "
                                            "2007.10346, Colossus 1.4 coefficients) for Gamma_dyn and nu200m: p75 and "
                                            "mean of the apocentres");
            tw.attr("gamma_definition", gamma_def);
            tw.attr("gamma_mass", gamma_mass_used);
            tw.attr("dlna_dyn", dlna_dyn);
            tw.attr("t_crossing_gyr", t_cross);
            tw.attr("nu200m_median", nu_all);
            tw.f64("halo_gamma_dyn", gamma_dyn);
            tw.f64("halo_gamma_dlna", gamma_dlna);
            tw.f64("halo_m200m_msun", m200m_msun);
            tw.f64("halo_nu200m", nu200m);
            tw.f64("gamma_stack_nu200m", nu_bins);
            tw.f64("diemer20_p75_at_median", d20_bins);
            tw.f64("diemer20_p75_rsp_r200m", d20_grid);
            tw.f64("diemer20_mean_rsp_r200m", d20_mean_grid);
            tw.f64("more15_mean_rsp_r200m", more_mean_grid);
            tw.i64("halo_subfind", hsub);
            tw.f64("halo_gamma", gamma);
            tw.i8("halo_gamma_bin", gbin);
            tw.f64("gamma_edges", gamma_edges);
            tw.i64("gamma_stack_count", ac_count);
            tw.i64("gamma_stack_no_boundary", ac_no_boundary);
            tw.f64("gamma_stack_median", ac_gamma);
            tw.f64("gamma_stack_mean_streams", ac_mean, {hsize_t(NG), hsize_t(nx), 3});
            tw.f64("gamma_stack_multi_fraction", ac_multi, {hsize_t(NG), hsize_t(nx), 3});
            tw.f64("gamma_stack_boundary_x", ac_boundary, {hsize_t(NG), 3});
            tw.f64("more15_at_median", more_bins);
            tw.f64("more15_gamma", gamma_grid);
            tw.f64("more15_rsp_r200m", more_grid);
        }
        tw.close();
        say("lamina phase-halos: single-stream " + fmt_g(100 * f_single_vol, 3) + "% of the volume, " +
            fmt_g(100 * f_single_mass, 3) + "% of the mass; outside FoF groups " + fmt_g(100 * f_out_fof_cat, 3) +
            "% of the mass" + (n_part > 0 ? " (particles: single " + fmt_g(100 * f_single_part, 3) + "%, outside FoF " +
                                                fmt_g(100 * f_out_fof_part, 3) + "%)" : std::string()) + " -> " + out);
        return 0;
    } catch (const std::exception& e) {
        say("lamina phase-halos: " + path + ": " + e.what());
        return 1;
    }
}

}  // namespace lamina
