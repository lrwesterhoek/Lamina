// lamina twin: a lattice-start twin of a TNG box, for PS-DTFE's curved cells (--ps-elements quadratic), which need a
// simulation started from a cubic lattice (TNG starts from a glass). monofonIC's NGENIC generator with TNG's own GenIC
// seed rebuilds TNG's initial perturbations on a lattice (checked for TNG300: cross-correlation 1.00 on large scales,
// at an EVEN particle count only: monofonIC's field differs at odd sizes); Gadget-4 evolves it. Both are separate
// programs (GPL-3) that this command only writes settings for and starts, if they are installed.
//
// <folder>/twin.json            what the twin is (box, seed, particles, cosmology, lattice ID order)
// <folder>/ics/monofonic.conf   -> <folder>/ics/ics.hdf5 (positions in Mpc/h, IDs = (i n + j) n + k)
// <folder>/gadget4/param.txt, outputs.txt, Config.sh (the compile options the run needs)
// <folder>/output/snapshot_NNN.hdf5 (Gadget-4's snapshots, one per redshift asked for)
// <folder>/run_twin.sh          the commands, to run by hand
// --check <TNG ICs>: the cross-correlation of the twin's initial density with TNG's own, per |k| band.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <complex>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <fftw3.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif !defined(_WIN32)
#include <unistd.h>
#endif

#include "cli.h"
#include "groupcat.h"
#include "h5util.h"
#include "proc.h"
#include "tools.h"

namespace lamina {

namespace {
namespace fs = std::filesystem;
void say(const std::string& s) { std::cerr << s << std::endl; }

struct Preset {
    const char* name;
    double box;        // Mpc/h
    long seed;         // GenIC seed (TNG forum, topic 695)
    int particles;     // the -3 run's count, rounded to even
};
constexpr Preset kPresets[] = {{"TNG300", 205.0, 2695896, 624}, {"TNG100", 75.0, 5463, 456}, {"TNG50", 35.0, 8458657, 540}};

// TNG's cosmology (Planck 2015)
constexpr double kOm = 0.3089, kOb = 0.0486, kOl = 0.6911, kH = 0.6774, kS8 = 0.8159, kNs = 0.9667;

std::vector<double> parse_list(const std::string& s) {
    std::vector<double> v;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ','))
        if (!t.empty()) v.push_back(std::stod(t));
    return v;
}

void write_file(const fs::path& p, const std::string& text) {
    std::ofstream f(p);
    f << text;
    if (!f) throw std::runtime_error("cannot write " + p.string());
}

// The density contrast of a Gadget-style HDF5 file's PartType1 on an ng^3 grid, cloud-in-cell, positions over the
// file's own BoxSize (so Mpc/h and h-free kpc both work).
std::vector<double> cic_density(const std::string& file, int ng) {
    h5::Id f = h5::open_file(file);
    h5::Id hdr = h5::open_group(f, "Header");
    const double box = h5::attr_doubles(hdr, "BoxSize").at(0);
    h5::Id ds = h5::open_dataset(f, "PartType1/Coordinates");
    const hsize_t n = h5::shape_of(ds).rows();
    std::vector<double> rho(size_t(ng) * ng * ng, 0.);
    const hsize_t chunk = 4'000'000;
    std::vector<double> x(chunk * 3);
    for (hsize_t lo = 0; lo < n; lo += chunk) {
        const hsize_t m = std::min(chunk, n - lo);
        h5::read_rows(ds, lo, m, H5T_NATIVE_DOUBLE, x.data());
        for (hsize_t p = 0; p < m; ++p) {
            int i0[3];
            double fr[3];
            for (int d = 0; d < 3; ++d) {
                const double u = x[3 * p + d] / box * ng - 0.5;
                const double fl = std::floor(u);
                i0[d] = int(fl);
                fr[d] = u - fl;
            }
            for (int c = 0; c < 8; ++c) {
                double w = 1.;
                size_t idx = 0;
                for (int d = 0; d < 3; ++d) {
                    const int b = (c >> d) & 1;
                    w *= b ? fr[d] : 1. - fr[d];
                    idx = idx * ng + size_t(((i0[d] + b) % ng + ng) % ng);
                }
                rho[idx] += w;
            }
        }
    }
    double mean = 0.;
    for (double r : rho) mean += r;
    mean /= double(rho.size());
    for (double& r : rho) r = r / mean - 1.;
    say("  " + file + ": " + std::to_string(n) + " particles, box " + std::to_string(box));
    return rho;
}

// r(k) = Re<d1 d2*> / sqrt(<|d1|^2><|d2|^2>) over bands of |k| (fundamental modes); returns the 3-4 k_f band's r.
double seed_check(const std::string& twin_ics, const std::string& tng_ics, int ng) {
    say("seed check: the twin's initial density against TNG's own (cloud-in-cell, " + std::to_string(ng) + "^3)");
    std::vector<double> a = cic_density(twin_ics, ng), b = cic_density(tng_ics, ng);
    const int nz = ng / 2 + 1;
    std::vector<std::complex<double>> A(size_t(ng) * ng * nz), B(A.size());
    fftw_plan pa = fftw_plan_dft_r2c_3d(ng, ng, ng, a.data(), reinterpret_cast<fftw_complex*>(A.data()), FFTW_ESTIMATE);
    fftw_plan pb = fftw_plan_dft_r2c_3d(ng, ng, ng, b.data(), reinterpret_cast<fftw_complex*>(B.data()), FFTW_ESTIMATE);
    fftw_execute(pa);
    fftw_execute(pb);
    fftw_destroy_plan(pa);
    fftw_destroy_plan(pb);
    const int bands[][2] = {{1, 2}, {3, 4}, {5, 8}, {9, 16}, {17, 32}};
    double r34 = 0.;
    for (const auto& bd : bands) {
        if (bd[0] > ng / 2) break;
        double c = 0., pa2 = 0., pb2 = 0.;
        long modes = 0;
        for (int i = 0; i < ng; ++i)
            for (int j = 0; j < ng; ++j)
                for (int k = 0; k < nz; ++k) {
                    const int ki = i <= ng / 2 ? i : i - ng, kj = j <= ng / 2 ? j : j - ng;
                    const int s = int(std::lround(std::sqrt(double(ki * ki + kj * kj + k * k))));
                    if (s < bd[0] || s > std::min(bd[1], ng / 2)) continue;
                    const auto& x = A[(size_t(i) * ng + j) * nz + k];
                    const auto& y = B[(size_t(i) * ng + j) * nz + k];
                    c += (x * std::conj(y)).real();
                    pa2 += std::norm(x);
                    pb2 += std::norm(y);
                    ++modes;
                }
        const double r = c / std::sqrt(pa2 * pb2);
        if (bd[0] == 3) r34 = r;
        char line[160];
        std::snprintf(line, sizeof line, "  |k| = %2d-%2d k_f (%7ld modes): r = %+.3f", bd[0], std::min(bd[1], ng / 2), modes, r);
        say(line);
    }
    say(r34 > 0.9 ? "  the same perturbations as TNG's" : "  NOT the same perturbations as TNG's (seed, box or an odd particle count?)");
    return r34;
}

// What `lamina twin` starts from unless told otherwise, and why (measured on 64^3 and 128^3 twins at the TNG300
// twin's spacing: docs/tng.md "A lattice twin for curved cells")
// z = 127 stays: later starts (z = 49 or 24 with 3LPT) ran 13-22% faster but grew the multi-stream volume at z = 0
// by 1.1 and 2.1 points and the 20-40 particle FoF haloes by 7%, so the twin would differ from TNG's own z = 127 start
constexpr double kZstartDefault = 127.;
constexpr const char* kZstartHelp = "the starting redshift (default 127, as TNG; later starts change the stream volume)";
constexpr const char* kPmFactorDefault = "auto";
constexpr const char* kPmFactorHelp =
    "the PM mesh per axis in particles per axis, 0.5 to 4, or auto (default): 2 when the run fits in this machine's "
    "memory with room to spare, else 1.5, else 1 (a finer mesh leaves the tree less to do: with the other defaults 2 "
    "and 1.5 ran 14% and 11% faster than 1 at 64^3, and stayed closer to the high-accuracy run)";
constexpr const char* kTimesplitDefault = "on";
constexpr const char* kTimesplitHelp =
    "Gadget-4's TreePM time split: on (default) = the mesh force on the largest step, the tree force on each particle's "
    "own step; off = both every step (the old setting, 17% slower at 64^3)";
constexpr double kRcutDefault = 4.5;
constexpr const char* kRcutHelp =
    "the short-range force cut in mesh cells, 3 to 8 (default 4.5; 0: the code's own, 7.0 in Gadget-4)";
constexpr const char* kAccuracyDefault = "fast";
constexpr const char* kAccuracyHelp =
    "force and timestep tolerances: fast (default), standard (Gadget-4's usual values, the old setting) or high (see "
    "docs/tng.md: fast ran 2x faster than standard at 64^3 with the same distance from high)";
constexpr const char* kRanksHelp =
    "MPI ranks for Gadget-4 (default: the performance cores on a Mac, else the hardware threads; 10 ranks on a Mac's "
    "8 + 2 cores ran 29% slower than 8)";

// Force and timestep tolerances (Gadget-4: ErrTolForceAcc, ErrTolIntAccuracy, MaxSizeTimestep in d ln a; SWIFT:
// epsilon_fmm, eta, dt_max)
struct Tolerances {
    const char* name;
    double force_acc, int_acc, max_step, fmm_eps;
};
constexpr Tolerances kTolerances[] = {{"standard", 0.005, 0.025, 0.025, 0.001},
                                      {"fast", 0.01, 0.035, 0.04, 0.003},
                                      {"high", 0.001, 0.01, 0.01, 0.0003}};

// MPI ranks for Gadget-4 when not given: on Apple silicon the performance cores (Gadget-4 shares the work out evenly,
// so a rank on an efficiency core holds the others up), else the hardware threads
int default_ranks(int hw) {
#if defined(__APPLE__)
    int perf = 0;
    size_t len = sizeof perf;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &perf, &len, nullptr, 0) == 0 && perf > 0 && perf < hw) return perf;
#endif
    return hw;
}

// Memory of a Gadget-4 run in GB. Measured on the Mac (64^3 and 128^3, time split, task 0's pool accounting): the
// particles with their gravity tree 208 B a particle, ~0.35 GB a rank besides (buffers, libraries); LEAN saved 3%.
// The PM mesh (about 3 floats a cell: density, transform, work) comes while the tree is freed: a 2x mesh raised the
// largest rank's resident size by 5 MB where 25 MB would have been added on top. 'likely' takes the larger phase,
// 'worst' adds the mesh on top (if a larger run keeps more alive).
struct MemoryEstimate {
    double likely, worst;
};
MemoryEstimate memory_gb(double n3, int pm, int ranks) {
    const double tree = 210. * n3, mesh = 12. * double(pm) * pm * pm, fixed = 0.35e9 * ranks;
    return {(std::max(tree, 100. * n3 + mesh) + fixed) / 1e9, (tree + mesh + fixed) / 1e9};
}

// Gadget-4 keeps its memory pool in an MPI shared-memory window. Open MPI on macOS backs that with a file in the
// session's TMPDIR on disk (seen on the Mac: an unlinked osc_sm file of 8 x MaxMemSize, its touched pages file-backed),
// so a large twin would write its whole working memory to the disk and fail when the disk fills; 'posix' keeps it in
// anonymous memory (checked: Gadget-4 runs the same, nothing on disk)
[[maybe_unused]] constexpr const char* kOmpiShmemNote =
    "# Open MPI on macOS: Gadget-4's memory pool in RAM, not in a file on the disk";

// the PM mesh: even, at least 8 cells
int pm_mesh(double factor, int particles) { return std::max(8, 2 * int(std::lround(factor * particles / 2.))); }

double physical_ram_gb() {
#if defined(__APPLE__)
    int64_t mem = 0;
    size_t len = sizeof mem;
    if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0 && mem > 0) return double(mem) / 1e9;
#elif !defined(_WIN32)
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page > 0) return double(pages) * double(page) / 1e9;
#endif
    return 0.;
}

// macOS ships Apple's Swift compiler as /usr/bin/swift: never start that as the simulation code
bool is_apple_swift(const std::string& exe) {
    std::error_code ec;
    const fs::path p = fs::weakly_canonical(exe, ec);
    return p.string().rfind("/usr/bin/", 0) == 0 || p.string().find("Xcode") != std::string::npos ||
           p.string().find("CommandLineTools") != std::string::npos;
}

// SWIFT's reader needs PartType1/Masses and Header/NumPart_Total_HighWord, which monofonIC's Gadget HDF5 output leaves
// out (a mass table, 64-bit counts). Both are added in place: Gadget-4 ignores the masses (its mass table is set) and
// PS-DTFE reads the file as before.
void add_swift_fields(const std::string& file) {
    h5::Id f = h5::open_file(file, H5F_ACC_RDWR);
    h5::Id hdr = h5::open_group(f, "Header");
    const double m = h5::attr_doubles(hdr, "MassTable").at(1);
    if (!(m > 0)) throw std::runtime_error(file + ": no PartType1 mass in Header/MassTable");
    if (!h5::has_attr(hdr, "NumPart_Total_HighWord")) h5::set_attr_u32(hdr, "NumPart_Total_HighWord", std::vector<uint32_t>(6, 0u), {6});
    h5::Id grp = h5::open_group(f, "PartType1");
    if (h5::exists(grp, "Masses")) return;
    const hsize_t n = h5::shape_of(h5::open_dataset(grp, "Coordinates")).rows();
    h5::Id ds = h5::create_dataset(grp, "Masses", H5T_NATIVE_FLOAT, {n});
    const hsize_t chunk = 1 << 22;
    std::vector<float> buf(size_t(std::min(n, chunk)), float(m));
    for (hsize_t lo = 0; lo < n; lo += chunk) h5::write_rows(ds, lo, std::min(chunk, n - lo), H5T_NATIVE_FLOAT, buf.data());
    say("  added PartType1/Masses (" + std::to_string(n) + " x " + std::to_string(m) + ") for SWIFT to " + file);
}
}  // namespace

int run_twin(int argc, char** argv) {
    std::string folder, sim = "TNG300", redshifts = "0", sim_dir, snaps, monofonic = "monofonIC", gadget = "Gadget4",
                swift = "swift", code = "gadget4", check, transfer = "CLASS", accuracy = kAccuracyDefault,
                timesplit = kTimesplitDefault, swift_ics, pm_arg = kPmFactorDefault;
    double box = 0., zstart = kZstartDefault, soft = 1. / 40, pm_factor = 0., rcut = kRcutDefault;
    long seed = 0;
    int particles = 0, lpt = 0, ranks = 0, ng = 64, threads = 0;
    bool write_only = false, ics_only = false, reuse_ics = false;
    po::options_description opts(
        "lamina twin <folder> [--sim TNG300|TNG100|TNG50] [--particles N] [--redshifts LIST | --redshifts-of DIR]\n\n"
        "A twin of a TNG box started from a cubic lattice, for PS-DTFE's curved cells (TNG itself starts from a glass): "
        "monofonIC rebuilds TNG's initial perturbations from its GenIC seed on a lattice and Gadget-4 (or SWIFT) evolves "
        "them to the redshifts asked for. Writes their settings into <folder> and runs them when they are installed (all "
        "are separate programs). The snapshots then take '--ps-elements quadratic --ps-lattice-ids'.\n\nOptions");
    opts.add_options()("help,h", "this help")
        ("sim", po::value(&sim), "TNG300 (default), TNG100 or TNG50: box and seed; 'custom' with --box and --seed")
        ("box", po::value(&box), "the box in Mpc/h (with --sim custom)")
        ("seed", po::value(&seed), "the GenIC seed (with --sim custom)")
        ("particles", po::value(&particles), "particles per axis, EVEN (default: the -3 run's, rounded to even: 624, 456, 540)")
        ("redshifts", po::value(&redshifts), "output redshifts, comma separated (default 0)")
        ("redshifts-of", po::value(&sim_dir), "take the output redshifts from a simulation folder's snapshots on disk")
        ("snaps", po::value(&snaps), "with --redshifts-of: only these snapshot numbers (comma separated)")
        ("zstart", po::value(&zstart), kZstartHelp)
        ("lpt", po::value(&lpt), "monofonIC's LPT order, 1 to 3 (default 3 from z <= 100, else 2; TNG's ICs are order 1, same random field)")
        ("transfer", po::value(&transfer), "monofonIC's transfer plugin: CLASS (default) or eisenstein")
        ("softening", po::value(&soft), "comoving softening in mean particle spacings (default 1/40)")
        ("code", po::value(&code), "the N-body code: gadget4 (default) or swift")
        ("pm-factor", po::value(&pm_arg), kPmFactorHelp)
        ("timesplit", po::value(&timesplit), kTimesplitHelp)
        ("rcut", po::value(&rcut), kRcutHelp)
        ("accuracy", po::value(&accuracy), kAccuracyHelp)
        ("monofonic", po::value(&monofonic), "the monofonIC program (default 'monofonIC' in PATH)")
        ("gadget4", po::value(&gadget), "the Gadget-4 program, built with gadget4/Config.sh (default 'Gadget4' in PATH)")
        ("swift", po::value(&swift), "the SWIFT program (built with FFTW and GSL; default 'swift' in PATH, not Apple's compiler)")
        ("ranks", po::value(&ranks), kRanksHelp)
        ("threads", po::value(&threads), "monofonIC's (and SWIFT's) threads (default: the hardware threads)")
        ("check", po::value(&check), "TNG's own IC file: check the twin's initial field against it (cross-correlation)")
        ("check-grid", po::value(&ng), "the check's grid (default 64)")
        ("ics-only", po::bool_switch(&ics_only), "make (and check) the initial conditions, do not run the N-body code")
        ("reuse-ics", po::bool_switch(&reuse_ics), "keep an existing ics/ics.hdf5 instead of running monofonIC again")
        ("write-only", po::bool_switch(&write_only), "write the settings and run_twin.sh only")
        ("swift-ics", po::value(&swift_ics), "add what SWIFT needs (PartType1/Masses, NumPart_Total_HighWord) to this "
                                             "Gadget HDF5 IC file and stop (run_twin.sh does it for --code swift)");
    po::options_description hidden;
    hidden.add_options()("path", po::value(&folder));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("twin", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (!swift_ics.empty()) {
        try {
            h5::quiet();
            add_swift_fields(swift_ics);
            return 0;
        } catch (const std::exception& e) {
            return say(std::string("lamina twin: ") + e.what()), 1;
        }
    }
    if (folder.empty()) return say("lamina twin: give the folder to make the twin in ('lamina twin --help')"), 2;
    try {
        h5::quiet();
        if (sim == "custom") {
            if (box <= 0 || seed <= 0 || particles <= 0) throw std::runtime_error("--sim custom needs --box, --seed and --particles");
        } else {
            const Preset* p = nullptr;
            for (const auto& q : kPresets)
                if (sim == q.name) p = &q;
            if (!p) throw std::runtime_error("unknown --sim '" + sim + "' (TNG300, TNG100, TNG50 or custom)");
            if (vm.count("box") || vm.count("seed")) throw std::runtime_error("--box and --seed go with --sim custom");
            box = p->box, seed = p->seed;
            if (!particles) particles = p->particles;
        }
        if (particles < 8 || particles % 2)
            throw std::runtime_error("--particles must be even (monofonIC's NGENIC field matches TNG's only at even sizes)");
        if (!lpt) lpt = zstart <= 100. ? 3 : 2;
        if (lpt < 1 || lpt > 3) throw std::runtime_error("--lpt takes 1, 2 or 3");
        if (code != "gadget4" && code != "swift") throw std::runtime_error("--code takes gadget4 or swift");
        if (timesplit != "on" && timesplit != "off") throw std::runtime_error("--timesplit takes on or off");
        if (pm_arg != "auto") {
            try {
                size_t used = 0;
                pm_factor = std::stod(pm_arg, &used);
                if (used != pm_arg.size()) pm_factor = 0.;
            } catch (const std::exception&) {
                pm_factor = 0.;
            }
            if (!(pm_factor >= 0.5 && pm_factor <= 4.)) throw std::runtime_error("--pm-factor takes 0.5 to 4, or auto");
        }
        if (rcut != 0. && !(rcut >= 3. && rcut <= 8.)) throw std::runtime_error("--rcut takes 3 to 8 mesh cells (0: the code's default)");
        const Tolerances* tol = nullptr;
        for (const auto& t : kTolerances)
            if (accuracy == t.name) tol = &t;
        if (!tol) throw std::runtime_error("--accuracy takes standard, fast or high");
        if (code == "swift" && vm.count("timesplit")) throw std::runtime_error("--timesplit is a Gadget-4 option (SWIFT always splits)");
        if (code == "swift" && vm.count("ranks")) throw std::runtime_error("--ranks is for Gadget-4 (MPI); SWIFT takes --threads");
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        if (!ranks) ranks = default_ranks(int(hw));
        if (!threads) threads = int(hw);

        // the output redshifts, high to low
        std::vector<double> zs;
        if (!sim_dir.empty()) {
            const auto table = redshift_table(sim_dir);
            const std::vector<double> want = parse_list(snaps);
            for (const auto& [s, z] : table)
                if (want.empty() || std::find(want.begin(), want.end(), double(s)) != want.end()) zs.push_back(z);
            if (zs.empty()) throw std::runtime_error("no snapshot redshifts found in " + sim_dir);
        } else {
            zs = parse_list(redshifts);
        }
        for (double z : zs)
            if (z < 0 || z >= zstart) throw std::runtime_error("output redshifts must lie in [0, zstart)");
        std::sort(zs.begin(), zs.end(), std::greater<double>());
        zs.erase(std::unique(zs.begin(), zs.end()), zs.end());

        const fs::path root = fs::absolute(folder);
        fs::create_directories(root / "ics");
        fs::create_directories(root / code);
        fs::create_directories(root / "output");
        const fs::path ics = root / "ics" / "ics.hdf5";
        const double spacing = box / particles;
        const double n3 = double(particles) * particles * particles;
        const double ram = physical_ram_gb();
        const int mem_ranks = code == "gadget4" ? ranks : 1;
        if (pm_arg == "auto") {
            // 2x when even the worst case leaves a quarter of the memory free, 1.5x when the likely use does at least
            // 15%, else 1x. (The 624^3 TNG300 twin on a 64 GB Mac: 1.5x.)
            pm_factor = 1.;
            if (ram > 0 && memory_gb(n3, pm_mesh(2., particles), mem_ranks).worst <= 0.75 * ram)
                pm_factor = 2.;
            else if (ram > 0 && memory_gb(n3, pm_mesh(1.5, particles), mem_ranks).likely <= 0.85 * ram)
                pm_factor = 1.5;
        }
        const int pm = pm_mesh(pm_factor, particles);
        char num[64];
        auto f6 = [&](double v) { std::snprintf(num, sizeof num, "%.6g", v); return std::string(num); };

        std::ostringstream conf;
        conf << "# written by lamina twin: " << sim << " on a " << particles << "^3 lattice\n"
             << "[setup]\nGridRes = " << particles << "\nBoxLength = " << f6(box) << "\nzstart = " << f6(zstart)
             << "\nLPTorder = " << lpt << "\nDoBaryons = no\nDoBaryonVrel = no\nDoFixing = no\nDoInversion = no\nParticleLoad = sc\n\n"
             << "[cosmology]\nParameterSet = none\nOmega_m = " << kOm << "\nOmega_b = " << kOb << "\nOmega_L = " << kOl
             << "\nH0 = " << 100 * kH << "\nn_s = " << kNs << "\nsigma_8 = " << kS8
             << "\nTcmb = 2.7255\nm_nu1 = 0.0\nN_ur = 3.046\nZeroRadiation = true\ntransfer = " << transfer << "\n"
             // CLASS's z = 0 transfer function scaled back to zstart with the linear growth (the N-body convention);
             // monofonIC's HDF5 output also stops without it when the transfer is CLASS
             << "ztarget = 0\n\n"
             << "[random]\ngenerator = NGENIC\nseed = " << seed << "\n\n[execution]\nNumThreads = " << threads << "\n\n"
             << "[output]\nformat = gadget_hdf5\nfilename = " << ics.string() << "\nUseLongids = "
             << (n3 >= 4294967295. ? "true" : "false") << "\n";
        write_file(root / "ics" / "monofonic.conf", conf.str());

        const double eps = soft * spacing;
        const MemoryEstimate mem = memory_gb(n3, pm, mem_ranks);
        const double need_gb = mem.likely;
        std::string runline;
        if (code == "gadget4") {
            std::ostringstream outs;
            for (double z : zs) outs << f6(1. / (1. + z)) << "\n";   // z descending = ascending a, as Gadget-4 reads them
            write_file(root / "gadget4" / "outputs.txt", outs.str());
            // Gadget-4's MaxMemSize is per rank (MB), reserved at the start (pages are used only when touched): the
            // worst-case estimate without the fixed part, with 30% headroom, at least 2000
            const long maxmem = std::max(2000L, long(1.3 * (mem.worst - 0.35 * mem_ranks) * 1e3 / ranks));
            std::ostringstream par;
            par << "% written by lamina twin: Gadget-4, dark matter only, units Mpc/h (monofonIC's)\n"
                << "InitCondFile " << (root / "ics" / "ics").string() << "\nOutputDir " << (root / "output").string()
                << "\nSnapshotFileBase snapshot\nOutputListFilename " << (root / "gadget4" / "outputs.txt").string()
                << "\nICFormat 3\nSnapFormat 3\nTimeLimitCPU 1e9\nCpuTimeBetRestartFile 7200\nMaxMemSize " << maxmem << "\n"
                << "TimeBegin " << f6(1. / (1. + zstart)) << "\nTimeMax 1.0\nComovingIntegrationOn 1\n"
                << "Omega0 " << kOm << "\nOmegaLambda " << kOl << "\nOmegaBaryon " << kOb << "\nHubbleParam " << kH << "\nHubble 100.0\n"
                << "BoxSize " << f6(box) << "\nOutputListOn 1\nTimeBetSnapshot 0\nTimeOfFirstSnapshot 0\nTimeBetStatistics 0.05\n"
                << "NumFilesPerSnapshot 1\nMaxFilesWithConcurrentIO 1\nErrTolIntAccuracy " << tol->int_acc << "\nCourantFac 0.3\n"
                << "MaxSizeTimestep " << tol->max_step << "\nMinSizeTimestep 0.0\nTypeOfOpeningCriterion 1\nErrTolTheta 0.75\nErrTolThetaMax 1.0\n"
                << "ErrTolForceAcc " << tol->force_acc << "\nTopNodeFactor 3.0\nActivePartFracForNewDomainDecomp 0.01\n"
                << (timesplit == "off" ? "ActivePartFracForPMinsteadOfEwald 0.05\n" : "") << "DesNumNgb 64\n"
                << "MaxNumNgbDeviation 1\nUnitLength_in_cm 3.085678e24\nUnitMass_in_g 1.989e43\nUnitVelocity_in_cm_per_s 1e5\n"
                << "GravityConstantInternal 0\nSofteningComovingClass0 " << f6(eps) << "\nSofteningMaxPhysClass0 " << f6(eps) << "\n";
            for (int t = 0; t < 6; ++t) par << "SofteningClassOfPartType" << t << " 0\n";
            par << "ArtBulkViscConst 1.0\nMinEgySpec 0\nInitGasTemp 0\n";
            write_file(root / "gadget4" / "param.txt", par.str());
            write_file(root / "gadget4" / "Config.sh",
                       "# Gadget-4 compile options for lamina twin runs (copy over Gadget-4's Config.sh, then make)\n"
                       "PERIODIC\nSELFGRAVITY\nNTYPES=6\nNSOFTCLASSES=1\nPMGRID=" + std::to_string(pm) + "\n" +
                       (rcut > 0 ? "RCUT=" + f6(rcut) + "\n" : "") +
                       // off: the long-range (mesh) force on the largest step and the short-range tree force on each
                       // particle's own step; on: both summed every step (the tree takes the whole force on small steps)
                       (timesplit == "off" ? "TREEPM_NOTIMESPLIT\n" : "") + "RANDOMIZE_DOMAINCENTER\n" +
                       std::string(n3 >= 4294967295. ? "IDS_64BIT\n" : "") +
                       "# Gadget-4 writes each output at the nearest point of its largest-timestep grid (a = 0.5 came out as\n"
                       "# 0.496): read the snapshot's Header/Time. Uncomment for outputs at the exact times (not tested here):\n"
                       "#OUTPUT_NON_SYNCHRONIZED_ALLOWED\n");
            runline = "mpirun -np " + std::to_string(ranks) + " '" + gadget + "' gadget4/param.txt > gadget4/run.log 2>&1\n";
#if defined(__APPLE__)
            runline = std::string(kOmpiShmemNote) + "\nexport OMPI_MCA_shmem=\"${OMPI_MCA_shmem:-posix}\"\n" + runline;
#endif
        } else {
            std::ostringstream outs;
            outs << "# Redshift\n";
            for (double z : zs) outs << f6(z) << "\n";
            write_file(root / "swift" / "outputs.txt", outs.str());
            // internal units h-free (SWIFT's convention: cleanup_h_factors converts monofonIC's Mpc/h ICs); snapshots
            // in Mpc/h and 1e10 Msun/h like Gadget-4's, so the PS-DTFE flags are the same
            std::ostringstream y;
            y << "# written by lamina twin: SWIFT, dark matter only; run with --cosmology --self-gravity\n"
              << "InternalUnitSystem:\n  UnitMass_in_cgs: 1.98841e43\n  UnitLength_in_cgs: 3.08567758e24\n"
              << "  UnitVelocity_in_cgs: 1e5\n  UnitCurrent_in_cgs: 1\n  UnitTemp_in_cgs: 1\n"
              << "Cosmology:\n  Omega_cdm: " << kOm - kOb << "\n  Omega_b: " << kOb << "\n  Omega_lambda: " << kOl
              << "\n  h: " << kH << "\n  a_begin: " << f6(1. / (1. + zstart)) << "\n  a_end: 1.0\n"
              << "TimeIntegration:\n  dt_min: 1e-10\n  dt_max: " << tol->max_step << "\n"
              << "Gravity:\n  eta: " << tol->int_acc << "\n  MAC: adaptive\n  theta_cr: 0.7\n  epsilon_fmm: " << tol->fmm_eps
              << "\n  comoving_DM_softening: " << f6(eps / kH) << "\n  max_physical_DM_softening: " << f6(eps / kH)
              << "\n  mesh_side_length: " << pm << "\n" << (rcut > 0 ? "  r_cut_max: " + f6(rcut) + "\n" : "")
              << "Snapshots:\n  subdir: " << (root / "output").string() << "\n  basename: snapshot\n  output_list_on: 1\n"
              << "  output_list: " << (root / "swift" / "outputs.txt").string() << "\n"
              << "  UnitMass_in_cgs: " << f6(1.98841e43 / kH) << "\n  UnitLength_in_cgs: " << f6(3.08567758e24 / kH)
              << "\n  UnitVelocity_in_cgs: 1e5\n  UnitCurrent_in_cgs: 1\n  UnitTemp_in_cgs: 1\n"
              << "Statistics:\n  delta_time: 1.05\n  scale_factor_first: " << f6(1.001 / (1. + zstart)) << "\n"
              << "Scheduler:\n  max_top_level_cells: " << std::max(4, std::min(16, particles / 8)) << "\n"
              << "Restarts:\n  delta_hours: 2.0\n"
              << "InitialConditions:\n  file_name: " << ics.string() << "\n  periodic: 1\n  cleanup_h_factors: 1\n"
              << "  cleanup_velocity_factors: 1\n";
            write_file(root / "swift" / "params.yml", y.str());
            runline = "(cd swift && '" + swift + "' --cosmology --self-gravity --threads=" + std::to_string(threads) +
                      " params.yml > run.log 2>&1)\n";
        }

        std::ostringstream js;
        js << "{\n  \"made_by\": \"lamina twin\",\n  \"sim\": \"" << sim << "\",\n  \"box_mpc_h\": " << f6(box)
           << ",\n  \"seed\": " << seed << ",\n  \"particles\": " << particles << ",\n  \"zstart\": " << f6(zstart)
           << ",\n  \"lpt_order\": " << lpt << ",\n  \"transfer\": \"" << transfer << "\",\n  \"code\": \"" << code
           << "\",\n  \"pm_mesh\": " << pm << ",\n  \"pm_factor\": " << f6(pm_factor) << ",\n  \"rcut\": " << f6(rcut)
           << ",\n  \"timesplit\": \"" << (code == "swift" ? "on" : timesplit) << "\",\n  \"accuracy\": \"" << accuracy << "\",\n"
           << "  \"cosmology\": {\"Omega_m\": " << kOm << ", \"Omega_b\": " << kOb << ", \"Omega_L\": " << kOl
           << ", \"h\": " << kH << ", \"sigma_8\": " << kS8 << ", \"n_s\": " << kNs << "},\n"
           << "  \"lattice\": {\"ids\": \"(i n + j) n + k\", \"tiles\": 1},\n  \"length_unit\": \"Mpc/h\",\n"
           << "  \"redshifts\": [";
        for (size_t i = 0; i < zs.size(); ++i) js << (i ? ", " : "") << f6(zs[i]);
        js << "],\n  \"ps_dtfe\": \"--mpc-unit 1 --ps-elements quadratic --ps-lattice-ids --ps-lagrangian-input ics/ics.hdf5\"\n}\n";
        write_file(root / "twin.json", js.str());

        std::ostringstream sh;
        sh << "#!/usr/bin/env bash\n# written by lamina twin\nset -e\ncd '" << root.string() << "'\n"
           << "'" << monofonic << "' ics/monofonic.conf > ics/monofonic.log 2>&1\n";
        if (code == "swift") sh << "'" << self_exe_path() << "' twin --swift-ics ics/ics.hdf5   # SWIFT reads per-particle masses\n";
        sh << runline;
        write_file(root / "run_twin.sh", sh.str());
        fs::permissions(root / "run_twin.sh", fs::perms::owner_exec, fs::perm_options::add);

        say("lamina twin: " + sim + " (box " + f6(box) + " Mpc/h, seed " + std::to_string(seed) + ") on a " +
            std::to_string(particles) + "^3 lattice, spacing " + f6(spacing) + " Mpc/h, " + std::to_string(zs.size()) +
            " outputs from z = " + f6(zs.front()) + " to " + f6(zs.back()) + "; from z = " + f6(zstart) + " (LPT order " +
            std::to_string(lpt) + "), " + code + ", PM mesh " + std::to_string(pm) + "^3 (" + f6(pm_factor) +
            " x particles" + (pm_arg == "auto" ? ", auto" : "") + "), " + accuracy + " accuracy; settings in " + root.string());
        auto g3 = [&](double v) { std::snprintf(num, sizeof num, "%.3g", v); return std::string(num); };
        say("  memory: about " + g3(need_gb) + " GB (at most " + g3(mem.worst) + ")" +
            (ram > 0 ? " of this machine's " + g3(ram) + " GB" : "") + "; disk: about " + g3(32e-9 * n3) + " GB a snapshot");
        if (ram > 0 && need_gb > 0.9 * ram)
            say("  WARNING: that is more than this machine's memory: lower --particles or --pm-factor");
        if (write_only) return 0;

        auto run_logged = [&](std::vector<std::string> argv, const fs::path& log, const std::string& what) {
            const std::string exe = argv[0].find('/') == std::string::npos ? which(argv[0]) : argv[0];
            if (exe.empty()) throw std::runtime_error(what + " not found ('" + argv[0] + "'): install it or pass its path");
            argv[0] = exe;
            say("  running " + what + " (log " + log.string() + ")");
            FILE* lf = std::fopen(log.string().c_str(), "w");
            if (!lf) throw std::runtime_error("cannot write " + log.string());
            ChildSpec spec;
            spec.argv = argv;
            spec.stderr_fd = fileno(lf);
            spec.pipe_stdout = true;
            Child c(spec);
            std::string line;
            while (c.read_line(line)) std::fputs((line + "\n").c_str(), lf);
            const int rc = c.wait();
            std::fclose(lf);
            if (rc != 0) throw std::runtime_error(what + " failed (exit " + std::to_string(rc) + "), see " + log.string());
        };
        std::string swift_exe;
        if (code == "swift" && !ics_only) {
            swift_exe = swift.find('/') == std::string::npos ? which(swift) : swift;
            if (swift_exe.empty()) throw std::runtime_error("SWIFT not found ('" + swift + "'): install it or pass --swift PATH");
            if (is_apple_swift(swift_exe))
                throw std::runtime_error("'" + swift_exe + "' is Apple's Swift compiler, not the SWIFT simulation code: pass --swift PATH");
        }
        fs::current_path(root);
        if (reuse_ics && fs::exists(ics))
            say("  keeping " + ics.string());
        else
            run_logged({monofonic, (root / "ics" / "monofonic.conf").string()}, root / "ics" / "monofonic.log", "monofonIC");
        if (!fs::exists(ics)) throw std::runtime_error("monofonIC wrote no " + ics.string());
        if (!check.empty() && seed_check(ics.string(), check, ng) <= 0.9)
            throw std::runtime_error("the twin's initial field does not match TNG's: the N-body run not started");
        if (code == "swift") add_swift_fields(ics.string());
        if (ics_only) return 0;
        if (code == "gadget4") {
#if defined(__APPLE__)
            setenv("OMPI_MCA_shmem", "posix", 0);   // (kOmpiShmemNote; a value already set is kept)
#endif
            run_logged({"mpirun", "-np", std::to_string(ranks), gadget, (root / "gadget4" / "param.txt").string()},
                       root / "gadget4" / "run.log", "Gadget-4");
        }
        else {
            fs::current_path(root / "swift");
            run_logged({swift_exe, "--cosmology", "--self-gravity", "--threads=" + std::to_string(threads), "params.yml"},
                       root / "swift" / "run.log", "SWIFT");
        }
        say("lamina twin: done; snapshots in " + (root / "output").string());
        return 0;
    } catch (const std::exception& e) {
        say(std::string("lamina twin: ") + e.what());
        return 1;
    }
}

}  // namespace lamina
