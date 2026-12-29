// lamina dmo: a dark-matter-only (DMO) run of a TNG box from a cubic lattice, for PS-DTFE's curved cells (--ps-elements
// quadratic), which need such a start (TNG starts from a glass). monofonIC's NGENIC generator with TNG's own GenIC
// seed rebuilds TNG's initial perturbations on a lattice (checked for TNG300: cross-correlation 1.00 on large scales,
// at an EVEN particle count only: monofonIC's field differs at odd sizes). The built-in codes evolve it (--code pm, the
// default, or tree), or Gadget-4 or SWIFT. These two and monofonIC are separate programs that this command only writes
// settings for and starts, if they are installed.
//
// <folder>/dmo.json             what the run is (box, seed, particles, cosmology, lattice ID order)
// <folder>/ics/monofonic.conf   -> <folder>/ics/ics.hdf5 (positions in Mpc/h, IDs = (i n + j) n + k), and made.json: what
//                               they were made for (dmo_ics.h)
// <folder>/gadget4/param.txt, outputs.txt, Config.sh (the compile options the run needs)
// <folder>/output/snapshot_NNN.hdf5 (Gadget-4's snapshots, one per redshift asked for)
// <folder>/run_dmo.sh           the commands, to run by hand
// In a Slurm job the run takes the job's CPUs, memory, MPI tasks and nodes, starts Gadget-4 with srun, and stops it
// with restart files before the job's time limit (exit 75); '--continue' resumes it in the next job.
// --check <TNG ICs>: the cross-correlation of the run's initial density with TNG's own, per |k| band.
// --invert: the mirror universe, the same random field with its sign flipped (Pontzen et al. 2016): every void of the
// run starts as a proto-cluster there and every cluster as a proto-void; 'lamina anti-halos' compares the two.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <complex>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include <fftw3.h>
#if defined(__APPLE__)
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <unistd.h>
#elif !defined(_WIN32)
#include <unistd.h>
#endif

#include "../base/batch_job.h"
#include "../base/cli.h"
#include "../base/expansion.h"
#include "../halos/groupcat.h"
#include "../base/h5util.h"
#include "../base/json_get.h"
#include "../base/keep_awake.h"
#include "../base/plan_lines.h"
#include "../base/proc.h"
#include "../runs/run_layout.h"
#include "../runs/run_times.h"
#include "tools.h"
#include "../sim/treepm.h"
#include "../sim/dmo_ics.h"
#include "../sim/dmo_pm.h"
#include "../runs/dmo_presets.h"
#include "../base/util.h"
#include "../../env_knobs.h"

namespace lamina {

namespace {
namespace fs = std::filesystem;
const RunLines say;

// TNG's cosmology (Planck 2015)
constexpr double kSameOutput = 1e-5;       // relative, in the scale factor: an early twin.json has six digits of a redshift
bool snapshot_name(const fs::path& p) { return p.filename().string().rfind("snapshot_", 0) == 0 && p.extension() == ".hdf5"; }

// --reuse-ics over an earlier try of the same run: its snapshots (and Gadget-4's restart files) are out of the way
// while the new run goes, since one that is cut off would look finished with them among its own; they go once it is
// done
const std::string kEarlier = ".earlier";
void set_aside(const fs::path& output, const std::function<void(const std::string&)>& say) {
    std::error_code ec;
    std::vector<fs::path> old;
    int snapshots = 0;
    for (const auto& e : fs::directory_iterator(output, ec))
        if (snapshot_name(e.path())) old.push_back(e.path()), ++snapshots;
        else if (e.path().filename() == "restartfiles") old.push_back(e.path());
    for (const fs::path& p : old) {
        const fs::path to = p.string() + kEarlier;
        if (fs::exists(to)) fs::remove_all(p);             // (of a second run that was cut off)
        else fs::rename(p, to);
    }
    if (snapshots) say("  the earlier run's snapshots are kept as output/snapshot_NNN.hdf5" + kEarlier + " until this run is done, then deleted");
}
void drop_earlier(const fs::path& output) {
    std::error_code ec;
    std::vector<fs::path> old;
    for (const auto& e : fs::directory_iterator(output, ec))
        if (snapshot_name(e.path().stem()) || e.path().stem() == "restartfiles")
            if (e.path().extension() == kEarlier) old.push_back(e.path());
    for (const fs::path& p : old) fs::remove_all(p, ec);
}

bool same_dark_energy(const DarkEnergy& a, const DarkEnergy& b) { return std::abs(a.w0 - b.w0) < 1e-5 && std::abs(a.wa - b.wa) < 1e-5; }
constexpr double kOm = kDmoOmegaM, kOb = kTngOmegaB, kOl = kTngOmegaL, kH = kTngH, kS8 = kDmoSigma8, kNs = kTngNs;

std::vector<double> parse_list(const std::string& s) {
    std::vector<double> v;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ','))
        if (t.find_first_not_of(" \t") != std::string::npos) {
            // (the whole word: "0;1" is not z = 0)
            size_t used = 0;
            double x = 0.;
            try {
                x = std::stod(t, &used);
            } catch (const std::exception&) {
                used = 0;
            }
            if (!used || t.find_first_not_of(" \t", used) != std::string::npos) throw std::runtime_error("'" + t + "' is not a number: give the numbers with commas in between");
            v.push_back(x);
        }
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
    say.detail("  " + file + ": " + std::to_string(n) + " particles, box " + std::to_string(box));
    return rho;
}

// r(k) = Re<d1 d2*> / sqrt(<|d1|^2><|d2|^2>) over bands of |k| (fundamental modes); returns the 3-4 k_f band's r
// (a mirror universe's, --invert, is -1 where the run's is 1: times -1 then).
double seed_check(const std::string& dmo_ics, const std::string& tng_ics, int ng, bool inverted) {
    say.detail("seed check: the run's initial density against TNG's own (cloud-in-cell, " + std::to_string(ng) + "^3)");
    std::vector<double> a = cic_density(dmo_ics, ng), b = cic_density(tng_ics, ng);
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
        say.detail(line);
    }
    if (inverted) r34 = -r34;
    const std::string found = r34 > 0.9 ? (inverted ? "TNG's perturbations with the sign flipped (--invert)" : "the same perturbations as TNG's")
                                        : std::string("NOT ") + (inverted ? "TNG's perturbations with the sign flipped" : "the same perturbations as TNG's") +
                                              " (seed, box or an odd particle count?)";
    say("  seed check: " + found, "  " + found);
    return r34;
}

// Whether an IC file holds the inverted field: monofonIC writes its DoInversion setting into the file. nullopt when
// the file does not say (not monofonIC's).
std::optional<bool> ics_inverted(const std::string& file) {
    const auto v = h5_attr(file, "ICs_parameters", "Mode inversion");
    if (!v || v->empty()) return std::nullopt;
    return v->at(0) != 0.;
}

// What decides a DMO run's initial field beside its box and particles, where its dmo.json differs from this run: the
// option that it was made with; '' where all is the same
std::string other_field(const json::value* dmo, long seed, double om, double s8) {
    const json::object* t = dmo ? dmo->if_object() : nullptr;
    if (!t) return "";
    if (const json::value* v = t->if_contains("seed"); v && v->to_number<int64_t>() != seed) return "--seed " + std::to_string(v->to_number<int64_t>());
    const json::value* c = t->if_contains("cosmology");
    for (const auto& [option, key, asked] : {std::tuple{"--omega-m ", "Omega_m", om}, std::tuple{"--sigma-8 ", "sigma_8", s8}})
        if (const json::value* v = c && c->is_object() ? c->as_object().if_contains(key) : nullptr; v && std::abs(v->to_number<double>() - asked) > 1e-6)
            return option + fmt_g(v->to_number<double>(), 9);
    return "";
}

// What `lamina dmo` starts from unless told otherwise, and why (measured on 64^3 and 128^3 runs, 0.33 Mpc/h
// between the particles: docs/tng.md "A DMO run for curved cells")
// z = 127 stays: later starts (z = 49 or 24 with 3LPT) ran 13-22% faster but grew the multi-stream volume at z = 0
// by 1.1 and 2.1 points and the 20-40 particle FoF haloes by 7%, so the run would differ from TNG's own z = 127 start
constexpr double kZstartDefault = kDmoStart;
constexpr const char* kZstartHelp = "the starting redshift (default 127, as TNG)";
constexpr const char* kPmFactorDefault = "auto";
constexpr const char* kPmFactorHelp =
    "mesh cells per particle spacing, 0.5 to 4 (pm: 1, 2, 3 or 4), or auto (default, as fits in memory: 3, 2 or 1 with pm; "
    "2, 1.5 or 1 with the others)";
constexpr const char* kTimesplitDefault = "on";
constexpr const char* kTimesplitHelp = "Gadget-4's time split: on (default) or off (the mesh force on every step)";
constexpr double kRcutDefault = 4.5;
constexpr const char* kRcutHelp = "the short-range force's reach in mesh cells, 3 to 8 (default 4.5; 0: the code's own)";
constexpr const char* kAccuracyDefault = "fast";
constexpr const char* kAccuracyHelp =
    "force and time step tolerances: fast (default), standard, high, or loose (Gadget-4 only)";
constexpr double kSoftDefault = 1. / 40, kSoftLoose = 1. / 20;   // comoving, in mean particle spacings
constexpr const char* kRanksHelp =
    "MPI ranks for Gadget-4 (default: the performance cores on a Mac, else the hardware threads)";

// Force and timestep tolerances (Gadget-4: ErrTolForceAcc, ErrTolIntAccuracy, MaxSizeTimestep in d ln a; SWIFT:
// epsilon_fmm, eta, dt_max)
struct Tolerances {
    const char* name;
    double force_acc, int_acc, max_step, fmm_eps;
};
constexpr Tolerances kTolerances[] = {{"standard", 0.005, 0.025, 0.025, 0.001},
                                      {"fast", 0.01, 0.035, 0.04, 0.003},
                                      {"high", 0.001, 0.01, 0.01, 0.0003},
                                      // with kSoftLoose (measured with Gadget-4 only, so no SWIFT value)
                                      {"loose", 0.02, 0.07, 0.08, 0.}};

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
    return {(std::max(tree, 100. * n3 + mesh) + fixed) / gb::kMemory, (tree + mesh + fixed) / gb::kMemory};
}

// Gadget-4 keeps its memory pool in an MPI shared-memory window. Open MPI on macOS backs that with a file in the
// session's TMPDIR on disk (seen on the Mac: an unlinked osc_sm file of 8 x MaxMemSize, its touched pages file-backed),
// so a large DMO run would write its whole working memory to the disk and fail when the disk fills; 'posix' keeps it in
// anonymous memory (checked: Gadget-4 runs the same, nothing on disk)
[[maybe_unused]] constexpr const char* kOmpiShmemNote =
    "# Open MPI on macOS: Gadget-4's memory pool in RAM, not in a file on the disk";

// Open MPI's 'posix' shared memory names its segments /open_mpi.0000 .. /open_mpi.0127 and gives up when all 128 are
// taken (exit 16 at the start: "shmem: posix: file name search - max attempts exceeded"). A run that is killed keeps
// its names until the computer restarts (seen on the Mac: all 128, 16 MB each), so count the free ones before a run.
// LAMINA_OMPI_SHM_PREFIX (tests) counts other names, and on Linux (where Open MPI does not use 'posix' unless told)
// turns the check on.
constexpr int kOmpiPosixNames = 128;
int ompi_posix_names_free(const std::string& prefix) {
    int free_names = 0;
    for (int i = 0; i < kOmpiPosixNames; ++i) {
        char name[96];
        std::snprintf(name, sizeof name, "%s%04d", prefix.c_str(), i);
#if defined(__APPLE__)
        const int fd = shm_open(name, O_RDONLY, 0);
        if (fd >= 0)
            close(fd);
        else if (errno != EACCES)   // only a name that exists counts as taken
            ++free_names;
#elif defined(__linux__)
        std::error_code ec;
        if (!fs::exists(fs::path("/dev/shm") / (name + 1), ec)) ++free_names;
#else
        ++free_names;
#endif
    }
    return free_names;
}
constexpr const char* kOmpiShmExhausted = "file name search - max attempts exceeded";

// the PM mesh: even, at least 8 cells
int pm_mesh(double factor, int particles) { return std::max(8, 2 * int(std::lround(factor * particles / 2.))); }

// this machine's memory, or the smaller limit of the batch job or container this runs in
double physical_ram_gb() { return physical_memory_bytes() / gb::kMemory; }

// Gadget-4's exit when it stopped at its time limit (TimeLimitCPU) with restart files written: resume with --continue
constexpr int kExitTimeLimit = 75;

// How Gadget-4's ranks are started: 'auto' takes srun inside a Slurm job (the clusters' way: it places the job's
// tasks on its nodes) and mpirun elsewhere; another command gets '-n <ranks>' unless it holds {ranks}
std::vector<std::string> mpi_launch(const std::string& launcher, int ranks) {
    const std::string n = std::to_string(ranks);
    std::string l = launcher;
    if (l == "auto") l = batch_job::in_slurm() && !which("srun").empty() ? "srun" : "mpirun";
    if (l == "mpirun") return {"mpirun", "-np", n};
    if (l == "srun") return {"srun", "-n", n};
    std::vector<std::string> words;
    std::istringstream ss(l);
    bool placed = false;
    for (std::string w; ss >> w;) {
        for (size_t at; (at = w.find("{ranks}")) != std::string::npos; placed = true) w.replace(at, 7, n);
        words.push_back(w);
    }
    if (words.empty()) throw std::runtime_error("--launcher is empty");
    if (!placed) words.insert(words.end(), {"-n", n});
    return words;
}

std::string shell_quote(const std::string& a) {
    if (!a.empty() && a.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-./=:+,{}") == std::string::npos)
        return a;
    std::string q = "'";
    for (char c : a) q += c == '\'' ? std::string("'\\''") : std::string(1, c);
    return q + "'";
}

std::string shell_join(const std::vector<std::string>& words) {
    std::string s;
    for (const auto& w : words) s += (s.empty() ? "" : " ") + shell_quote(w);
    return s;
}

// The last snapshot in a DMO run's output folder ('--code pm --continue'): its file, number and scale factor
struct LastSnapshot {
    fs::path file;
    int number = -1;
    double a = 0.;
};
LastSnapshot last_snapshot(const fs::path& output, double box, double n3, double om, double ol, const DarkEnergy& de) {
    LastSnapshot l;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(output, ec)) {
        const std::string n = e.path().filename().string();
        int k = -1, end = 0;
        if (std::sscanf(n.c_str(), "snapshot_%d.hdf5%n", &k, &end) == 1 && end == int(n.size()) && k > l.number)
            l.number = k, l.file = e.path();
    }
    if (l.number < 0) throw std::runtime_error("no restart file, and no snapshot in " + output.string() + ", to continue from");
    h5::Id f = h5::open_file(l.file.string());
    h5::Id hdr = h5::open_group(f, "Header");
    const auto a = h5::header_value(f, "Time");
    if (!a) throw std::runtime_error(l.file.string() + ": no Header/Time");
    l.a = *a;
    const double b = h5::attr_doubles(hdr, "BoxSize").at(0);
    const double n = double(h5::shape_of(h5::open_dataset(f, "PartType1/Coordinates")).rows());
    if (std::abs(b / box - 1.) > 1e-5 || n != n3)
        throw std::runtime_error(l.file.string() + " is not of this run (its box is " + std::to_string(b) + " with " +
                                 std::to_string(int64_t(n)) + " particles): give the options the run was made with");
    auto get = [&](const char* k, double none) { return h5::snapshot_value(f, k).value_or(none); };
    if (std::abs(get("Omega0", om) - om) > 1e-4) throw std::runtime_error(l.file.string() + " has another Omega_m than this run");
    if (std::abs(get("OmegaLambda", ol) - ol) > 1e-4 || std::abs(get("DarkEnergyW0", -1.) - de.w0) > 1e-9 ||
        std::abs(get("DarkEnergyWa", 0.) - de.wa) > 1e-9)
        throw std::runtime_error(l.file.string() + " was made with other dark energy than this run: give the --w0 and --wa "
                                 "or --no-dark-energy it was made with");
    return l;
}

// Gadget-4 checks its run time after each step and stops at 0.85 x TimeLimitCPU (writing restart files): set so that
// it stops 'reserve' seconds before the job ends (default 2% of the time left, at least 20 minutes, for the step
// under way and the restart files); 1e9 outside a job with a limit
double time_limit_cpu(double left, double reserve) {
    if (left <= 0) return 1e9;
    if (reserve <= 0) reserve = std::max(1200., 0.02 * left);
    return std::max(300., (left - reserve) / 0.85);
}

void set_param(const fs::path& file, const std::string& key, const std::string& value) {
    std::ifstream in(file);
    if (!in) throw std::runtime_error("cannot read " + file.string());
    std::string out, line;
    bool done = false;
    while (std::getline(in, line)) {
        std::istringstream ls(line);
        std::string k;
        ls >> k;
        if (k == key) {
            line = key + " " + value;
            done = true;
        }
        out += line + "\n";
    }
    if (!done) out += key + " " + value + "\n";
    in.close();
    write_file(file, out);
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
// 'lamina dmo <folder> --hold COMMAND...' (run_dmo.sh): the command in this program's place, with the folder held for
// as long as it goes, as lamina's own runs hold theirs
int run_held(const std::string& folder, char** command) {
    try {
        const runs::FolderHold hold(folder, "run_dmo.sh");
        ::execvp(command[0], command);
        throw std::runtime_error(std::string(command[0]) + " did not start: " + std::strerror(errno));
    } catch (const std::exception& e) {
        return say(std::string("lamina dmo: ") + e.what()), 1;
    }
}

// whether a simulation folder's snapdir_NNN (or groups_NNN) of number s holds an HDF5 file with a redshift in its header
bool redshift_on_disk(const std::string& sim, const std::string& kind, int64_t s) {
    char name[64];
    std::snprintf(name, sizeof name, "%s_%03lld", kind.c_str(), static_cast<long long>(s));
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(fs::path(sim) / name, ec))
        if (e.path().extension() == ".hdf5" && h5_attr(e.path().generic_string(), "Header", "Redshift")) return true;
    return false;
}
// what a person asks for, settled step by step against the box's preset, the machine and the folder's stopped run
struct Options {
    std::string folder, sim = "TNG300", redshifts = "0", sim_dir, snaps, monofonic = "monofonIC", gadget = "Gadget4",
                swift = "swift", code, check, transfer = "CLASS", accuracy = kAccuracyDefault,
                timesplit = kTimesplitDefault, swift_ics, pm_arg = kPmFactorDefault, launcher = "auto";
    double restart_minutes = 30.;
    bool full_snapshots = false;
    double box = 0., zstart = kZstartDefault, soft = kSoftDefault, pm_factor = 0., rcut = kRcutDefault, memory_arg = 0.,
           time_reserve = 0.;
    int nodes = 0;
    bool resume = false;
    long seed = 0;
    int particles = 0, lpt = 0, ranks = 0, ng = 64, threads = 0, pm_steps = 80;
    double pm_a_lin = 0.1, pm_filter_a = 0.1, pm_offset = -1.;
    double om = kOm, s8 = kS8;
    DarkEnergy de;
    bool no_dark_energy = false;
    bool write_only = false, ics_only = false, reuse_ics = false, invert = false, plan = false;
    po::variables_map vm;

    bool given(const char* option) const { return vm.count(option) > 0; }
    bool built_in() const { return code == "pm" || code == "tree"; }
    double omega_l() const { return om == kOm ? kOl : 1. - om; }              // of the initial conditions
    double omega_de() const { return no_dark_energy ? 0. : omega_l(); }
    bool own_universe() const { return om != kOm || s8 != kS8; }
    bool lambda_run() const { return de.lambda() && !no_dark_energy; }
    // a DMO run with other dark energy starts from the Lambda run's initial conditions (its sigma_8 is theirs): the
    // clustering it reaches
    double s8_today() const { return s8 * growth_d(1., om, omega_de(), de) / growth_d(1., om, omega_l()); }
    double n3() const { return double(particles) * particles * particles; }
    double spacing() const { return box / particles; }
};

po::options_description options_of(Options& o) {
    po::options_description opts(
        "lamina dmo <folder> [--sim TNG300|TNG100|TNG50|Gpc] [--particles N] [--redshifts LIST | --redshifts-of DIR]\n\n"
        "A dark-matter-only (DMO) run of a TNG box from a cubic lattice, for PS-DTFE's curved cells: monofonIC makes the "
        "initial conditions from the box's seed, and an N-body code evolves them. The settings go into <folder>.\n\n"
        "Options");
    opts.add_options()("help,h", "this help")
        ("sim", po::value(&o.sim), "TNG300 (default), TNG100, TNG50, Gpc (680 Mpc/h, a seed of its own) or custom (--box, --seed)")
        ("box", po::value(&o.box), "the box in Mpc/h (with --sim custom)")
        ("seed", po::value(&o.seed), "the GenIC seed (custom), or another realisation of the Gpc box")
        ("particles", po::value(&o.particles), "particles per axis, even (default 624, 456, 540; Gpc 624)")
        ("redshifts", po::value(&o.redshifts), "output redshifts, comma separated (default 0; below 0 is the future, "
                                               "--redshifts=-0.5)")
        ("redshifts-of", po::value(&o.sim_dir), "take the output redshifts from a simulation folder's snapshots on disk")
        ("snaps", po::value(&o.snaps), "with --redshifts-of: these snapshot numbers instead (comma separated); a redshift "
                                       "that the folder lacks is interpolated")
        ("zstart", po::value(&o.zstart), kZstartHelp)
        ("lpt", po::value(&o.lpt), "monofonIC's LPT order, 1 to 3 (default 3 from z <= 100, else 2)")
        ("invert", po::bool_switch(&o.invert), "the mirror universe: the random field with its sign flipped ('lamina anti-halos')")
        ("transfer", po::value(&o.transfer), "monofonIC's transfer plugin: CLASS (default) or eisenstein")
        ("softening", po::value(&o.soft), "comoving softening in mean particle spacings (default 1/40; 1/20 with --accuracy loose)")
        ("code", po::value(&o.code), "pm (built in, a particle-mesh run), tree (built in), gadget4 or swift (default: that of the "
                                     "folder's DMO run; pm for a new one)")
        ("omega-m", po::value(&o.om), "Omega_m today, in a flat universe (default 0.3089)")
        ("sigma-8", po::value(&o.s8), "sigma_8 today, as with a cosmological constant (default 0.8159)")
        ("w0", po::value(&o.de.w0), "w(a) = w0 + wa (1 - a) (default -1); with pm, tree or swift, from the same initial conditions")
        ("wa", po::value(&o.de.wa), "how the equation of state changes with the scale factor (default 0)")
        ("no-dark-energy", po::bool_switch(&o.no_dark_energy), "pm or tree: matter alone, an Einstein-de Sitter universe")
        ("pm-steps", po::value(&o.pm_steps), "pm: the steps to z = 0 (default 80)")
        ("pm-factor", po::value(&o.pm_arg), kPmFactorHelp)
        ("timesplit", po::value(&o.timesplit), kTimesplitHelp)
        ("rcut", po::value(&o.rcut), kRcutHelp)
        ("accuracy", po::value(&o.accuracy), kAccuracyHelp)
        ("monofonic", po::value(&o.monofonic), "the monofonIC program (default 'monofonIC' in PATH)")
        ("gadget4", po::value(&o.gadget), "the Gadget-4 program, built with gadget4/Config.sh (default 'Gadget4' in PATH)")
        ("swift", po::value(&o.swift), "the SWIFT program (default 'swift' in PATH)")
        ("ranks", po::value(&o.ranks), kRanksHelp)
        ("threads", po::value(&o.threads), "threads (default: the CPUs of this computer or batch job)")
        ("launcher", po::value(&o.launcher), "how Gadget-4's ranks start: auto (default), mpirun, srun, or a command ({ranks} in "
                                             "it is their number)")
        ("nodes", po::value(&o.nodes), "the nodes Gadget-4 runs on (default: the Slurm job's, else 1)")
        ("memory-gb", po::value(&o.memory_arg), "the memory to plan for, all nodes together (default: this computer's or job's)")
        ("continue", po::bool_switch(&o.resume), "go on with a stopped run from its restart files, or (pm) from its last snapshot")
        ("full-snapshots", po::bool_switch(&o.full_snapshots), "pm: positions and velocities as plain float32 instead of rounded "
                                                               "and compressed")
        ("restart-minutes", po::value(&o.restart_minutes), "pm or tree: minutes between restart files (default 30; 0: only at a "
                                                           "job's time limit)")
        ("check", po::value(&o.check), "TNG's own IC file: check the run's initial field against it (cross-correlation)")
        ("check-grid", po::value(&o.ng), "the check's grid (default 64)")
        ("ics-only", po::bool_switch(&o.ics_only), "make (and check) the initial conditions, do not run the N-body code")
        ("reuse-ics", po::bool_switch(&o.reuse_ics), "keep an existing ics/ics.hdf5 instead of running monofonIC again")
        ("write-only", po::bool_switch(&o.write_only), "write the settings and run_dmo.sh only")
        ("plan", po::bool_switch(&o.plan), "say what the run needs (memory, disk) and stop: nothing is written")
        ("verbose", kVerboseHelp)
        ("swift-ics", po::value(&o.swift_ics), "add what SWIFT needs to this initial-conditions file, then stop");
    return opts;
}

po::options_description hidden_options_of(Options& o) {
    po::options_description hidden;
    hidden.add_options()("path", po::value(&o.folder))
        ("pm-a-lin", po::value(&o.pm_a_lin), "pm: steps uniform in log a before this scale factor, in a after")
        ("pm-filter-a", po::value(&o.pm_filter_a), "pm: forces from the lattice's Nyquist cube only before this a")
        ("time-reserve", po::value(&o.time_reserve), "minutes before a Slurm job's end at which the run stops (default: 2% of the "
                                                     "time left, at least 5 or 20)")
        ("pm-offset", po::value(&o.pm_offset), "pm: the mesh's offset from the lattice in cells (default -1: another each step)");
    return hidden;
}

// the box, its seed and the particles, from the preset unless given
void settle_box(Options& o) {
    if (o.sim == "custom") {
        if (o.box <= 0 || o.seed <= 0 || o.particles <= 0) throw std::runtime_error("--sim custom needs --box, --seed and --particles");
    } else {
        const DmoPreset* p = dmo_preset(o.sim);
        if (!p) throw std::runtime_error("unknown --sim '" + o.sim + "' (TNG300, TNG100, TNG50, Gpc or custom)");
        const bool own_seed = o.sim == "Gpc";   // (not a TNG box: any realisation will do)
        if (o.given("box") || (o.given("seed") && !own_seed)) throw std::runtime_error("--box and --seed go with --sim custom");
        if (o.given("seed") && o.seed <= 0) throw std::runtime_error("--seed takes a whole number above 0");
        o.box = p->box;
        if (!o.given("seed")) o.seed = p->seed;
        if (!o.particles) o.particles = p->particles;
    }
    // (run_dmo.sh and the steps below start them from the run's folder)
    for (std::string* p : {&o.monofonic, &o.gadget, &o.swift})
        if (fs::path(*p).has_parent_path()) *p = fs::absolute(*p).generic_string();
    for (std::string* p : {&o.check, &o.sim_dir})                      // (the program goes on in the run's folder)
        if (!p->empty()) *p = fs::absolute(*p).generic_string();
    if (o.particles < 8 || o.particles % 2)
        throw std::runtime_error("--particles must be even (monofonIC's NGENIC field matches TNG's only at even sizes)");
}

// the matter density and sigma_8, and the start they ask for
void settle_universe(Options& o) {
    if (!(o.om >= 0.1 && o.om <= 1.)) throw std::runtime_error("--omega-m takes 0.1 to 1");
    if (!(o.s8 >= 0.3 && o.s8 <= 1.5)) throw std::runtime_error("--sigma-8 takes 0.3 to 1.5");
    o.om = std::stod(fmt_g(o.om, 9)), o.s8 = std::stod(fmt_g(o.s8, 9));   // (as dmo.json has them, for --continue)
    if (!o.lpt) o.lpt = o.given("zstart") && o.zstart <= 100. ? 3 : 2;
    if (o.own_universe()) {   // (and the scale factors at which the first steps change over)
        const double z = dmo_start(o.om, o.s8), sooner = (1. + kZstartDefault) / (1. + z);
        if (!o.given("zstart")) o.zstart = z;
        if (!o.given("pm-a-lin")) o.pm_a_lin = std::min(1., o.pm_a_lin * sooner);
        if (!o.given("pm-filter-a")) o.pm_filter_a *= sooner;
    }
    if (o.lpt < 1 || o.lpt > 3) throw std::runtime_error("--lpt takes 1, 2 or 3");
}

// the options that do not go with the N-body code or the dark energy
void check_code(const Options& o) {
    if (o.code != "gadget4" && o.code != "swift" && o.code != "pm" && o.code != "tree") throw std::runtime_error("--code takes pm, tree, gadget4 or swift");
    // (an old command without --code may carry another code's options)
    const std::string chosen = o.given("code") ? "" : "; without --code this run is made with " + o.code;
    for (const auto& [name, codes] : {std::pair{"gadget4", "gadget4"}, {"launcher", "gadget4"}, {"ranks", "gadget4"}, {"nodes", "gadget4"},
                                      {"timesplit", "gadget4"}, {"swift", "swift"}, {"rcut", "gadget4 or swift"},
                                      {"accuracy", "tree, gadget4 or swift"}, {"softening", "tree, gadget4 or swift"},
                                      {"pm-steps", "pm"}, {"restart-minutes", "pm or tree"}})
        if (o.given(name) && std::string(codes).find(o.code) == std::string::npos)
            throw std::runtime_error(std::string("--") + name + " goes with --code " + codes + chosen);
    if (o.code == "pm") {
        if (o.pm_steps < 2 || o.pm_steps > 10000) throw std::runtime_error("--pm-steps takes 2 to 10000");
        if (!(o.pm_a_lin > 0. && o.pm_a_lin <= 1.)) throw std::runtime_error("--pm-a-lin takes a scale factor in (0, 1]");
    } else if (o.full_snapshots) {
        throw std::runtime_error("--full-snapshots goes with --code pm" + chosen);
    }
    if (!(o.restart_minutes >= 0.)) throw std::runtime_error("--restart-minutes takes 0 or more");
    if (o.code == "tree") {
        if (o.accuracy == "loose") throw std::runtime_error("--accuracy loose is for Gadget-4 (not measured with --code tree)");
        if (!(o.soft > 0. && o.soft < 1.)) throw std::runtime_error("--softening with --code tree takes a fraction of the particle spacing between 0 and 1");
    }
    if (o.no_dark_energy && !o.de.lambda()) throw std::runtime_error("--no-dark-energy goes without --w0 and --wa");
    if (o.no_dark_energy && !o.built_in()) throw std::runtime_error("--no-dark-energy goes with --code pm or tree");
    if (!o.de.lambda() && o.code == "gadget4")
        throw std::runtime_error("--w0 and --wa go with --code pm, tree or swift (Gadget-4 has the cosmological constant only)");
    if (!(o.de.w0 >= -3. && o.de.w0 <= -1. / 3) || !(o.de.w0 + o.de.wa >= -5. && o.de.w0 + o.de.wa <= -0.4))
        throw std::runtime_error("--w0 takes -3 to -1/3, and w0 + wa -5 to -0.4 (above it the dark energy would already "
                                 "slow the growth before the start, which the initial conditions leave out)");
}

// the forces' and timesteps' settings; the tolerances of --accuracy
const Tolerances* settle_forces(Options& o) {
    if (o.timesplit != "on" && o.timesplit != "off") throw std::runtime_error("--timesplit takes on or off");
    if (o.pm_arg != "auto") {
        try {
            size_t used = 0;
            o.pm_factor = std::stod(o.pm_arg, &used);
            if (used != o.pm_arg.size()) o.pm_factor = 0.;
        } catch (const std::exception&) {
            o.pm_factor = 0.;
        }
        if (!(o.pm_factor >= 0.5 && o.pm_factor <= 4.)) throw std::runtime_error("--pm-factor takes 0.5 to 4, or auto");
        if (o.code == "pm" && o.pm_factor != std::round(o.pm_factor))
            throw std::runtime_error("--pm-factor with --code pm takes 1, 2, 3 or 4 (whole mesh cells per particle spacing)");
    }
    if (o.rcut != 0. && !(o.rcut >= 3. && o.rcut <= 8.)) throw std::runtime_error("--rcut takes 3 to 8 mesh cells (0: the code's default)");
    const Tolerances* tol = nullptr;
    for (const auto& t : kTolerances)
        if (o.accuracy == t.name) tol = &t;
    if (!tol) throw std::runtime_error("--accuracy takes fast, standard, high or loose");
    if (o.accuracy == "loose") {
        if (o.code == "swift") throw std::runtime_error("--accuracy loose is for Gadget-4 (not measured with SWIFT)");
        if (!o.given("softening")) o.soft = kSoftLoose;
    }
    return tol;
}

void settle_nodes(Options& o) {
    if (o.given("nodes") && o.nodes < 1) throw std::runtime_error("--nodes takes 1 or more");
    if (!o.nodes) o.nodes = o.code == "gadget4" ? batch_job::nodes() : 1;
    if (o.given("memory-gb") && !(o.memory_arg > 0)) throw std::runtime_error("--memory-gb takes a size in GB");
    if (o.resume && o.code == "swift") throw std::runtime_error("--continue is for --code gadget4, pm and tree (SWIFT: its own --restart)");
}

// ------------------------------------------------------------------ the folder and what is in it
struct DmoRun {
    std::optional<runs::FolderHold> hold;
    fs::path root, ics, pm_restart, tree_restart, ranks_file;
    const Tolerances* tol = nullptr;
    int cpus = 0;                                  // of this machine or batch job
    bool stopped = false;                          // --code pm --continue from its restart file ...
    PmRestart at;
    TreeRestart tree_at;                           // (--code tree --continue)
    std::vector<double> zs;                        // the output redshifts, high to low
    LastSnapshot last;                             // ... or from the last snapshot, with the dmo.json of the run that made it
    std::optional<json::value> dmo_json;
    int ranks_per_node = 0, listeners = 0;
    double ram = 0;                                // the memory planned for (GB), and whose it is
    const char* ram_whose = "";
    int mem_ranks = 1, pm = 0;                     // pm: the mesh
    MemoryEstimate mem;
    std::vector<std::string> launch;               // of Gadget-4
    // the settings are written once: a run that continues keeps them (Gadget-4 was compiled with its Config.sh)
    bool writes = true;
    void put(const fs::path& p, const std::string& text) const {
        if (writes) write_file(p, text);
    }
};

std::optional<json::value> dmo_json_of(const fs::path& root) { return read_json_file(dmo_settings(root).string()); }

// the N-body code where --code names none: that of the folder's dmo.json (what went on from the last snapshot, before what
// made it), else of a stopped run whose files are there (another code's may have stayed behind); pm for a new run
std::string code_there(const fs::path& root) {
    const auto own = dmo_json_of(root);
    if (const json::object* t = own ? own->if_object() : nullptr)
        for (const char* key : {"continued_with", "code"})
            if (const std::string code = jget::str(*t, key); !code.empty()) return code;
    for (const auto& [code, left] : {std::pair{"pm", "pm/restart.hdf5"}, {"tree", "tree/restart.hdf5"}, {"gadget4", "output/restartfiles"}})
        if (fs::exists(root / left)) return code;
    return "pm";
}

// (the restart files do not hold the seed and sigma_8: dmo.json has them)
void same_field(const Options& o, const DmoRun& dmo, const fs::path& restart) {
    const auto t = dmo_json_of(dmo.root);
    if (const std::string other = other_field(t ? &*t : nullptr, o.seed, o.om, o.s8); !other.empty())
        throw std::runtime_error(restart.string() + " is of a run with other settings: " + other + " (delete it to start over)");
}

// the particle-mesh run's restart file: --continue takes its settings, and refuses other ones given with it
void take_pm_restart(Options& o, DmoRun& dmo) {
    dmo.stopped = o.code == "pm" && o.resume && fs::exists(dmo.pm_restart);   // else --continue: from the last snapshot
    if (!dmo.stopped) {
        if (o.code == "pm" && !o.write_only && !o.ics_only && fs::exists(dmo.pm_restart))
            throw std::runtime_error("a stopped run's restart file is there (" + dmo.pm_restart.string() + "): --continue goes on "
                                     "from it; delete it to start over");
        return;
    }
    dmo.at = read_pm_restart(dmo.pm_restart);
    auto other = [&](const std::string& what) {
        return std::runtime_error(dmo.pm_restart.string() + " is of a run with other settings: " + what +
                                  " (delete it to start over)");
    };
    if (dmo.at.n != o.particles || std::abs(dmo.at.box - o.box) > 1e-5 * o.box)   // (the initial conditions hold the box to 6 digits)
        throw other(std::to_string(dmo.at.n) + "^3 particles in " + std::to_string(dmo.at.box) + " Mpc/h (--sim, --particles, --box)");
    same_field(o, dmo, dmo.pm_restart);
    if (o.given("pm-steps") && o.pm_steps != dmo.at.steps) throw other("--pm-steps " + std::to_string(dmo.at.steps));
    if (o.pm_arg != "auto" && pm_mesh_size(o.pm_factor, o.particles) != dmo.at.mesh)
        throw other("--pm-factor " + std::to_string(dmo.at.mesh / o.particles));
    for (const auto& [name, given, had] : {std::tuple{"pm-a-lin", o.pm_a_lin, dmo.at.a_lin},
                                           std::tuple{"pm-filter-a", o.pm_filter_a, dmo.at.a_filter},
                                           std::tuple{"pm-offset", o.pm_offset, dmo.at.offset}})
        if (o.given(name) && std::abs(given - had) > 1e-9) throw other(std::string("--") + name + " " + std::to_string(had));
    if (std::abs(dmo.at.omega_m - o.om) > 1e-9) throw other("--omega-m " + fmt_g(dmo.at.omega_m, 9));
    if (std::abs(dmo.at.omega_l - o.omega_de()) > 1e-9 || !same_dark_energy(dmo.at.de, o.de))
        throw other("the dark energy (--w0 " + std::to_string(dmo.at.de.w0) + " --wa " + std::to_string(dmo.at.de.wa) +
                    (dmo.at.omega_l > 0 ? ")" : " --no-dark-energy)"));
    o.pm_steps = dmo.at.steps, o.pm_a_lin = dmo.at.a_lin, o.pm_filter_a = dmo.at.a_filter, o.pm_offset = dmo.at.offset;
    o.de = dmo.at.de;                      // (dmo.json has it rounded)
}

// the tree run's: the same
void take_tree_restart(Options& o, DmoRun& dmo) {
    if (o.code != "tree") return;
    if (!o.resume) {
        if (!o.write_only && !o.ics_only && fs::exists(dmo.tree_restart))
            throw std::runtime_error("a stopped run's restart file is there (" + dmo.tree_restart.string() + "): --continue goes on "
                                     "from it; delete it to start over");
        return;
    }
    if (!fs::exists(dmo.tree_restart))
        throw std::runtime_error("no " + dmo.tree_restart.string() + " to continue from (--code pm --continue goes on from the last snapshot)");
    dmo.tree_at = read_tree_restart(dmo.tree_restart);
    if (dmo.tree_at.particles != int64_t(o.particles) * o.particles * o.particles || std::abs(dmo.tree_at.box - o.box) > 1e-5 * o.box ||
        (o.given("softening") && std::abs(dmo.tree_at.softening - o.soft) > 1e-9) ||
        (o.pm_arg != "auto" && pm_mesh(o.pm_factor, o.particles) != dmo.tree_at.mesh))
        throw std::runtime_error(dmo.tree_restart.string() + " is of a run with other settings (delete it to start over)");
    same_field(o, dmo, dmo.tree_restart);
    if (o.given("accuracy") &&
        (dmo.tree_at.alpha != dmo.tol->force_acc || dmo.tree_at.eta != dmo.tol->int_acc || dmo.tree_at.max_step != dmo.tol->max_step))
        throw std::runtime_error(dmo.tree_restart.string() + " is of a run with another --accuracy (delete it to start over)");
    if (std::abs(dmo.tree_at.omega_m - o.om) > 1e-9)
        throw std::runtime_error(dmo.tree_restart.string() + " is of a run with other settings: --omega-m " + fmt_g(dmo.tree_at.omega_m, 9) +
                                 " (delete it to start over)");
    if (std::abs(dmo.tree_at.omega_l - o.omega_de()) > 1e-9 || !same_dark_energy(dmo.tree_at.de, o.de))
        throw std::runtime_error(dmo.tree_restart.string() + " is of a run with other dark energy (--w0 " + std::to_string(dmo.tree_at.de.w0) +
                                 " --wa " + std::to_string(dmo.tree_at.de.wa) + (dmo.tree_at.omega_l > 0. ? ")" : " --no-dark-energy)"));
    o.soft = dmo.tree_at.softening;
    o.de = dmo.tree_at.de;
}

// Gadget-4's ranks (a continued run: as many as wrote its restart files) and the threads
void settle_ranks(Options& o, DmoRun& dmo) {
    int ranks_before = 0;
    if (o.resume && o.code == "gadget4") {
        std::ifstream rf(dmo.ranks_file);
        rf >> ranks_before;
    }
    if (!o.ranks) o.ranks = ranks_before > 0 ? ranks_before : batch_job::tasks() > 0 ? batch_job::tasks() : default_ranks(dmo.cpus);
    if (!o.threads) o.threads = dmo.cpus;
    if (o.resume && ranks_before > 0 && o.ranks != ranks_before)
        throw std::runtime_error("the restart files were written by " + std::to_string(ranks_before) +
                                 " ranks: Gadget-4 resumes only with the same number (--ranks " +
                                 std::to_string(ranks_before) + ")");
    dmo.ranks_per_node = (o.ranks + o.nodes - 1) / o.nodes;
    // Gadget-4 shares memory between at most 64 ranks; on more nodes than one, a node with more ranks is split into
    // islands of at most 64, each with its own listener rank (a single node needs none)
    dmo.listeners = o.nodes > 1 && dmo.ranks_per_node > 64 ? (dmo.ranks_per_node + 63) / 64 : 0;
}

std::string g3(double v) { return fmt_g(v, 3); }
std::string f6(double v) { return fmt_g(v, 6); }
std::string f9(double v) { return fmt_g(v, 9); }    // (what --continue is given again)

// the output redshifts asked for, high to low
std::vector<double> asked_redshifts(const Options& o) {
    std::vector<double> zs;
    if (!o.sim_dir.empty()) {
        const auto table = redshift_table(o.sim_dir);
        const std::vector<double> want = parse_list(o.snaps);
        std::string between;
        for (const auto& [s, z] : table) {
            const bool there = redshift_on_disk(o.sim_dir, "snapdir", s);
            if (want.empty() ? !there : std::find(want.begin(), want.end(), double(s)) == want.end()) continue;
            zs.push_back(z);
            if (!there && !redshift_on_disk(o.sim_dir, "groups", s)) between += (between.empty() ? "" : ", ") + std::to_string(s);
        }
        if (!between.empty()) say("lamina dmo: not in " + o.sim_dir + ", redshift interpolated: snapshot " + between);
        if (zs.empty()) throw std::runtime_error("no snapshot redshifts found in " + o.sim_dir);
    } else {
        zs = parse_list(o.redshifts);
        if (zs.empty()) throw std::runtime_error("--redshifts takes one or more redshifts, comma separated");
    }
    for (double z : zs)
        if (!(z >= -0.99 && z < o.zstart))
            throw std::runtime_error("redshifts must lie between -0.99 and " + g3(o.zstart) + ", where the run starts");
    std::sort(zs.begin(), zs.end(), std::greater<double>());
    zs.erase(std::unique(zs.begin(), zs.end()), zs.end());
    return zs;
}

// a stopped run goes on to its own outputs ('out_a'), high z to low; others given with --continue are refused
std::vector<double> stopped_outputs(const Options& o, const fs::path& restart, const std::vector<double>& out_a, const std::vector<double>& zs) {
    std::vector<double> had;
    for (double a : out_a) had.push_back(1. / a - 1.);
    std::sort(had.begin(), had.end(), std::greater<double>());
    bool same = had.size() == zs.size();
    for (size_t i = 0; same && i < zs.size(); ++i) same = std::abs(had[i] - zs[i]) < kSameOutput * (1. + had[i]);
    if ((o.given("redshifts") || o.given("redshifts-of")) && !same)
        throw std::runtime_error(restart.string() + " is of a run with other output redshifts (delete it to start over)");
    return had;
}

void drop_outputs_until(double a, std::vector<double>& zs) {
    zs.erase(std::remove_if(zs.begin(), zs.end(), [&](double z) { return 1. / (1. + z) <= a * (1. + kSameOutput); }), zs.end());
}

// --code pm --continue: from the last snapshot to the redshifts after it, with the steps and the mesh of the run that made
// it (dmo.json) unless given
void go_on_from_snapshot(Options& o, DmoRun& dmo) {
    if (dmo.stopped && dmo.at.first_output > 0) {   // the stopped run had gone on from this snapshot
        char name[64];
        std::snprintf(name, sizeof name, "snapshot_%03d.hdf5", dmo.at.first_output - 1);
        dmo.last.file = dmo.root / "output" / name, dmo.last.number = dmo.at.first_output - 1, dmo.last.a = dmo.at.a_start;
        o.zstart = 1. / dmo.at.a_ics - 1.;
        if (!fs::exists(dmo.last.file)) throw std::runtime_error("the run in " + dmo.pm_restart.string() + " began at " + dmo.last.file.string() + ", which is gone");
        dmo.dmo_json = dmo_json_of(dmo.root);
    } else if (o.resume && o.code == "pm" && !dmo.stopped) {
        dmo.dmo_json = dmo_json_of(dmo.root);
        if (const json::object* t = dmo.dmo_json ? dmo.dmo_json->if_object() : nullptr) {
            if (const json::value* v = t->if_contains("zstart"); v && !o.given("zstart")) o.zstart = v->to_number<double>();
            if (const json::value* v = t->if_contains("pm_steps"); v && !o.given("pm-steps")) o.pm_steps = v->to_number<int>();
            if (const json::value* v = t->if_contains("pm_factor"); v && !o.given("pm-factor") && t->contains("pm_steps"))
                o.pm_factor = v->to_number<double>(), o.pm_arg = "the run's";
            if (const std::string other = other_field(&*dmo.dmo_json, o.seed, o.om, o.s8); !other.empty())
                throw std::runtime_error("the run in " + dmo.root.string() + " was made with " + other + ": give the options it was made with");
        }
        dmo.last = last_snapshot(dmo.root / "output", o.box, o.n3(), o.om, o.omega_de(), o.de);
        drop_outputs_until(dmo.last.a, dmo.zs);
        if (dmo.zs.empty())
            throw std::runtime_error("no output redshift after the last snapshot, " + dmo.last.file.string() + " (z = " +
                                     std::to_string(1. / dmo.last.a - 1.) + "): give later ones with --redshifts");
    }
    if (o.resume && o.code == "pm") {   // the snapshots in the form of the ones before them
        const auto own = dmo.dmo_json ? dmo.dmo_json : dmo_json_of(dmo.root);
        if (const json::object* t = own ? own->if_object() : nullptr)
            if (const json::value* v = t->if_contains("compact_snapshots"); v && v->is_bool() && !v->as_bool()) o.full_snapshots = true;
    }
    if (o.resume && o.code == "gadget4" && !fs::is_directory(dmo.root / "output" / "restartfiles"))
        throw std::runtime_error("no restart files in " + (dmo.root / "output" / "restartfiles").string() + " to continue from (--code pm --continue goes on from the last snapshot)");
}

// a DMO run and its mirror each keep a folder of their own: the second would overwrite the first's ICs and snapshots
void refuse_another_run(const Options& o, DmoRun& dmo) {
    const auto own = dmo_json_of(dmo.root);
    const json::object* t = own ? own->if_object() : nullptr;
    if (t) {
        const auto* was = t->if_contains("inverted");
        if ((was && was->is_bool() && was->as_bool()) != o.invert)
            throw std::runtime_error(dmo.root.string() + " holds " + (o.invert ? "a DMO run that is not inverted" : "an inverted run (--invert)") +
                                     ": give the " + (o.invert ? "mirror" : "DMO run") + " a folder of its own");
    }
    // (as lamina zoom: a finished run is not written over, unless --reuse-ics asks for the same run once more)
    std::string there;
    if (std::error_code ec; !o.resume && !o.plan && fs::is_directory(dmo.root / "output", ec))
        for (const auto& e : fs::directory_iterator(dmo.root / "output", ec))
            if (snapshot_name(e.path())) there = e.path().filename().string();
    if (!there.empty() && !o.ics_only && !o.reuse_ics)
        throw std::runtime_error(dmo.root.string() + " holds a DMO run's snapshots already (output/" + there + "): give the new one another folder, or delete them" +
                                 (o.code == "pm" || (o.code == "gadget4" && fs::is_directory(dmo.root / "output" / "restartfiles")) ? "; --continue goes on with a run that stopped" : "") +
                                 "; --reuse-ics runs it again from its own initial conditions and replaces them");
    const bool stopped_one = fs::exists(dmo.pm_restart) || fs::exists(dmo.tree_restart) || fs::is_directory(dmo.root / "output" / "restartfiles");
    if (!o.resume && !o.plan && (!there.empty() || (o.ics_only && stopped_one))) {       // the same run only
        auto same = [&](const char* k, double v, double digits = 0) {
            const json::value* had = t ? t->if_contains(k) : nullptr;
            return had && had->is_number() && std::abs(had->to_number<double>() - v) <= digits * std::abs(v);
        };
        const json::value* tr = t ? t->if_contains("transfer") : nullptr;
        // (dmo.json has w0 and wa only where they are not the cosmological constant's; the initial conditions are the
        // same for any dark energy, but not for another matter density or sigma_8)
        const json::value* c = t ? t->if_contains("cosmology") : nullptr;
        auto had = [&](const char* k, double none) {
            const json::value* v = c && c->is_object() ? c->as_object().if_contains(k) : nullptr;
            return v && v->is_number() ? v->to_number<double>() : none;
        };
        const bool same_universe = std::abs(had("Omega_m", kOm) - o.om) < 1e-6 && std::abs(had("sigma_8", kS8) - o.s8) < 1e-6 &&
                                   (o.ics_only || (same_dark_energy({had("w0", -1.), had("wa", 0.)}, o.de) &&
                                                   std::abs(had("Omega_L", kOl) - o.omega_de()) < 1e-5));
        if ((t || o.ics_only) && !(same("box_mpc_h", o.box, 1e-5) && same("seed", double(o.seed)) && same("particles", o.particles) &&
                                   same("zstart", o.zstart, 1e-5) && same("lpt_order", o.lpt) && same_universe &&
                                   (!tr || *tr == json::string(o.transfer))))
            throw std::runtime_error(dmo.root.string() + " holds another DMO run (" + dmo_settings(dmo.root).filename().string() +
                                     "): give the options it was made with (--sim, --box, --seed, --particles, --zstart, --lpt, --transfer, --omega-m, --sigma-8, --w0, --wa, --no-dark-energy), or another folder");
        if (o.ics_only) dmo.writes = false;         // (its own initial conditions once more: its settings stay as they are)
    }
}

// the memory planned for, and the mesh: as asked, a stopped run's, or by the memory
void choose_mesh(Options& o, DmoRun& dmo) {
    const double n3 = o.n3();
    // the memory planned for: given, or this machine's (a batch job's limit on this node, times its nodes)
    dmo.ram = o.memory_arg > 0 ? o.memory_arg : physical_ram_gb() * o.nodes;
    dmo.ram_whose = o.memory_arg > 0 ? "the " : batch_job::in_slurm() ? (o.nodes > 1 ? "this job's nodes' " : "this job's ") : "this computer's ";
    dmo.mem_ranks = o.code == "gadget4" ? o.ranks : 1;
    if (o.code == "pm") {
        o.pm_factor = dmo.stopped ? double(dmo.at.mesh) / o.particles : o.pm_arg == "auto" ? pm_mesh_factor(o.particles, dmo.ram) : o.pm_factor;
    } else if (o.code == "tree") {
        if (o.resume) {
            o.pm_factor = double(dmo.tree_at.mesh) / o.particles;
        } else if (o.pm_arg == "auto") {   // 2x: the tree reaches 3.1 particle spacings
            o.pm_factor = 1.;
            for (double fct : {2., 1.5})
                if (dmo.ram <= 0 || treepm_memory_gb(n3, pm_mesh(fct, o.particles)) <= 0.75 * dmo.ram) {
                    o.pm_factor = fct;
                    break;
                }
        }
    } else if (o.pm_arg == "auto") {
        // 2x when even the worst case leaves a quarter of the memory free, 1.5x when the likely use does at least
        // 15%, else 1x. (The 624^3 TNG300 DMO run on a 64 GB Mac: 1.5x.)
        o.pm_factor = 1.;
        if (dmo.ram > 0 && memory_gb(n3, pm_mesh(2., o.particles), dmo.mem_ranks).worst <= 0.75 * dmo.ram)
            o.pm_factor = 2.;
        else if (dmo.ram > 0 && memory_gb(n3, pm_mesh(1.5, o.particles), dmo.mem_ranks).likely <= 0.85 * dmo.ram)
            o.pm_factor = 1.5;
    }
    dmo.pm = o.code == "pm" ? pm_mesh_size(o.pm_factor, o.particles) : pm_mesh(o.pm_factor, o.particles);
    if (o.code == "tree" && TreePm::Params{}.rcut * TreePm::Params{}.asmth > 0.25 * dmo.pm)
        throw std::runtime_error("too few particles for the tree code: choose more");
    const double pm_gb = o.code == "pm" ? pm_memory_gb(n3, dmo.pm, o.threads) : o.code == "tree" ? treepm_memory_gb(n3, dmo.pm) : 0.;
    dmo.mem = o.built_in() ? MemoryEstimate{pm_gb, pm_gb} : memory_gb(n3, dmo.pm, dmo.mem_ranks);
}

// everything the settings are written from: the options settled, the folder held and looked through
void settle(Options& o, DmoRun& dmo) {
    settle_box(o);
    settle_universe(o);
    check_code(o);
    dmo.tol = settle_forces(o);
    dmo.cpus = usable_threads();
    settle_nodes(o);
    // the folder is this run's own while it goes (a restart file of a run that is still going is no stopped run's)
    if (std::error_code ec; o.plan) runs::refuse_running(o.folder);
    else if (fs::is_directory(o.folder, ec)) dmo.hold.emplace(o.folder, "lamina dmo");
    dmo.root = fs::absolute(o.folder);
    dmo.ics = dmo.root / "ics" / "ics.hdf5";
    dmo.pm_restart = dmo.root / "pm" / "restart.hdf5";
    dmo.tree_restart = dmo.root / "tree" / "restart.hdf5";
    dmo.ranks_file = dmo.root / "gadget4" / "ranks";
    take_pm_restart(o, dmo);
    take_tree_restart(o, dmo);
    settle_ranks(o, dmo);
    dmo.zs = asked_redshifts(o);
    if (dmo.stopped) {
        // (a stopped run that had itself gone on from a snapshot has the outputs after it)
        if (dmo.at.first_output > 0) drop_outputs_until(dmo.at.a_start, dmo.zs);
        dmo.zs = stopped_outputs(o, dmo.pm_restart, dmo.at.out_a, dmo.zs);
    }
    if (o.code == "tree" && o.resume) dmo.zs = stopped_outputs(o, dmo.tree_restart, dmo.tree_at.out_a, dmo.zs);
    go_on_from_snapshot(o, dmo);
    dmo.writes = !o.resume && !o.plan;
    refuse_another_run(o, dmo);
    if (!o.plan && !dmo.hold) fs::create_directories(dmo.root), dmo.hold.emplace(dmo.root.string(), "lamina dmo");
    if (!o.plan)
        for (const std::string& d : {std::string("ics"), dmo.writes || o.resume ? o.code : std::string("ics"), std::string("output")})
            fs::create_directories(dmo.root / d);
    choose_mesh(o, dmo);
    if (o.code == "gadget4") dmo.launch = mpi_launch(o.launcher, o.ranks);
}

// ------------------------------------------------------------------ the settings
std::string monofonic_conf(const Options& o, const DmoRun& dmo) {
    std::ostringstream conf;
    conf << "# written by lamina dmo: " << o.sim << " on a " << o.particles << "^3 lattice"
         << (o.invert ? ", the initial field's sign flipped (--invert)" : "") << "\n[setup]\nGridRes = " << o.particles << "\nBoxLength = " << f6(o.box) << "\nzstart = " << f6(o.zstart)
         << "\nLPTorder = " << o.lpt << "\nDoBaryons = no\nDoBaryonVrel = no\nDoFixing = no\nDoInversion = " << (o.invert ? "yes" : "no") << "\nParticleLoad = sc\n\n"
         << "[cosmology]\nParameterSet = none\nOmega_m = " << f9(o.om) << "\nOmega_b = " << kOb << "\nOmega_L = " << f9(o.omega_l())
         << "\nH0 = " << 100 * kH << "\nn_s = " << kNs << "\nsigma_8 = " << f9(o.s8)
         << "\nTcmb = 2.7255\nm_nu1 = 0.0\nN_ur = 3.046\nZeroRadiation = true\ntransfer = " << o.transfer << "\n"
         // CLASS's z = 0 transfer function scaled back to zstart with the linear growth (the N-body convention);
         // monofonIC's HDF5 output also stops without it when the transfer is CLASS
         << "ztarget = 0\n\n"
         << "[random]\ngenerator = NGENIC\nseed = " << o.seed << "\n\n[execution]\nNumThreads = " << o.threads << "\n\n"
         << "[output]\nformat = gadget_hdf5\nfilename = " << dmo.ics.string() << "\nUseLongids = "
         << (o.n3() >= 4294967295. ? "true" : "false") << "\n";
    return conf.str();
}

std::string gadget_params(const Options& o, const DmoRun& dmo) {
    // Gadget-4's MaxMemSize is per rank (MB), reserved at the start (pages are used only when touched): the worst-case
    // estimate without the fixed part, with 30% headroom, at least 2000
    const double eps = o.soft * o.spacing();
    const long maxmem = std::max(2000L, long(1.3 * (dmo.mem.worst - 0.35 * dmo.mem_ranks) * 1024. / o.ranks));
    std::ostringstream par;
    // paths relative to the run folder, where run_dmo.sh and lamina dmo start Gadget-4: its parameter reader keeps a
    // value only up to the first space, so absolute paths broke in folders like "Samsung T7"
    par << "% written by lamina dmo: Gadget-4, dark matter only, units Mpc/h (monofonIC's)\n"
        << "% paths are relative to the run folder: start Gadget-4 there (continue a stopped run with\n"
        << "% '" << shell_join(dmo.launch) << " Gadget4 gadget4/param.txt 1', or 'lamina dmo <folder> --continue')\n"
        << "InitCondFile ics/ics\nOutputDir output"
        << "\nSnapshotFileBase snapshot\nOutputListFilename gadget4/outputs.txt"
        << "\nICFormat 3\nSnapFormat 3\nTimeLimitCPU 1e9\nCpuTimeBetRestartFile 7200\nMaxMemSize " << maxmem << "\n"
        << "TimeBegin " << f6(1. / (1. + o.zstart)) << "\nTimeMax " << (dmo.zs.back() < 0 ? f6(1. / (1. + dmo.zs.back())) : "1.0") << "\nComovingIntegrationOn 1\n"
        << "Omega0 " << f9(o.om) << "\nOmegaLambda " << f9(o.omega_l()) << "\nOmegaBaryon " << kOb << "\nHubbleParam " << kH << "\nHubble 100.0\n"
        << "BoxSize " << f6(o.box) << "\nOutputListOn 1\nTimeBetSnapshot 0\nTimeOfFirstSnapshot 0\nTimeBetStatistics 0.05\n"
        << "NumFilesPerSnapshot 1\nMaxFilesWithConcurrentIO 1\nErrTolIntAccuracy " << dmo.tol->int_acc << "\nCourantFac 0.3\n"
        << "MaxSizeTimestep " << dmo.tol->max_step << "\nMinSizeTimestep 0.0\nTypeOfOpeningCriterion 1\nErrTolTheta 0.75\nErrTolThetaMax 1.0\n"
        << "ErrTolForceAcc " << dmo.tol->force_acc << "\nTopNodeFactor 3.0\nActivePartFracForNewDomainDecomp 0.01\n"
        << (o.timesplit == "off" ? "ActivePartFracForPMinsteadOfEwald 0.05\n" : "") << "DesNumNgb 64\n"
        << "MaxNumNgbDeviation 1\nUnitLength_in_cm 3.085678e24\nUnitMass_in_g 1.989e43\nUnitVelocity_in_cm_per_s 1e5\n"
        << "GravityConstantInternal 0\nSofteningComovingClass0 " << f6(eps) << "\nSofteningMaxPhysClass0 " << f6(eps) << "\n";
    for (int t = 0; t < 6; ++t) par << "SofteningClassOfPartType" << t << " 0\n";
    par << "ArtBulkViscConst 1.0\nMinEgySpec 0\nInitGasTemp 0\n";
    return par.str();
}

std::string gadget_config(const Options& o, const DmoRun& dmo) {
    return "# Gadget-4 compile options for lamina dmo runs (copy over Gadget-4's Config.sh, then make)\n"
           "PERIODIC\nSELFGRAVITY\nNTYPES=6\nNSOFTCLASSES=1\nPMGRID=" + std::to_string(dmo.pm) + "\n" +
           (o.rcut > 0 ? "RCUT=" + f6(o.rcut) + "\n" : "") +
           // off: the long-range (mesh) force on the largest step and the short-range tree force on each
           // particle's own step; on: both summed every step (the tree takes the whole force on small steps)
           (o.timesplit == "off" ? "TREEPM_NOTIMESPLIT\n" : "") + "RANDOMIZE_DOMAINCENTER\n" +
           (dmo.listeners ? "# " + std::to_string(dmo.ranks_per_node) + " ranks a node on " + std::to_string(o.nodes) +
                            " nodes: islands of at most 64 ranks, one listener each\nNUMBER_OF_MPI_LISTENERS_PER_NODE=" +
                            std::to_string(dmo.listeners) + "\n"
                         : std::string()) +
           std::string(o.n3() >= 4294967295. ? "IDS_64BIT\n" : "") +
           "# Gadget-4 writes each output at the nearest point of its largest-timestep grid (a = 0.5 came out as\n"
           "# 0.496): read the snapshot's Header/Time. Uncomment for outputs at the exact times (not tested here):\n"
           "#OUTPUT_NON_SYNCHRONIZED_ALLOWED\n";
}

std::string gadget_command(const Options& o, const DmoRun& dmo) {
    const std::string start = shell_join(dmo.launch) + " " + shell_quote(o.gadget);
    const std::string line = "\"${hold[@]}\" " + start + " gadget4/param.txt > gadget4/run.log 2>&1\n"
                             "# to continue a run stopped at a time limit: " + start + " gadget4/param.txt 1\n";
#if defined(__APPLE__)
    return std::string(kOmpiShmemNote) + "\nexport OMPI_MCA_shmem=\"${OMPI_MCA_shmem:-posix}\"\n" + line;
#else
    return line;
#endif
}

// (run_dmo.sh from an AppImage: this program's path there is gone once the app closes)
std::string own_program() { return in_appimage() ? "\"$LAMINA\"" : ""; }

// built in: the same command again, keeping the ICs run_dmo.sh has just made (from the run folder)
std::string same_command(const Options& o, int argc, char** argv) {
    auto quote = [](const std::string& a) {
        std::string q = "'";
        for (char c : a) q += c == '\'' ? std::string("'\\''") : std::string(1, c);
        return q + "'";
    };
    const std::string own = own_program();
    std::string line = (own.empty() ? quote(self_exe_path()) : own) + " dmo";
    bool folder_done = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--write-only" || a == "--ics-only" || a == "--reuse-ics") continue;
        if (a == "--check" || a == "--check-grid") { ++i; continue; }
        if (a.rfind("--check=", 0) == 0 || a.rfind("--check-grid=", 0) == 0) continue;
        if (!folder_done && a == o.folder) { line += " ."; folder_done = true; continue; }
        bool path = false;                   // (as they are from any folder: this command starts in the run's own)
        for (const auto& [name, value] : {std::pair<std::string, const std::string&>{"--monofonic", o.monofonic}, {"--redshifts-of", o.sim_dir}})
            if (a == name || a.rfind(name + "=", 0) == 0) {
                line += " " + quote(name) + " " + quote(value);
                i += a == name;
                path = true;
            }
        if (path) continue;
        line += " " + quote(a);
    }
    return line + " --reuse-ics > " + o.code + "/dmo.log 2>&1\n# to go on with a stopped run: the same command with --continue for "
                  "--reuse-ics\n";
}

std::string swift_params(const Options& o, const DmoRun& dmo) {
    const double eps = o.soft * o.spacing();
    // internal units h-free (SWIFT's convention: cleanup_h_factors converts monofonIC's Mpc/h ICs); snapshots
    // in Mpc/h and 1e10 Msun/h like Gadget-4's, so the PS-DTFE flags are the same
    std::ostringstream y;
    y << "# written by lamina dmo: SWIFT, dark matter only; run with --cosmology --self-gravity\n"
      << "InternalUnitSystem:\n  UnitMass_in_cgs: 1.98841e43\n  UnitLength_in_cgs: 3.08567758e24\n"
      << "  UnitVelocity_in_cgs: 1e5\n  UnitCurrent_in_cgs: 1\n  UnitTemp_in_cgs: 1\n"
      << "Cosmology:\n  Omega_cdm: " << f9(o.om - kOb) << "\n  Omega_b: " << kOb << "\n  Omega_lambda: " << f9(o.omega_l())
      << (o.de.lambda() ? std::string() : "\n  w_0: " + f6(o.de.w0) + "\n  w_a: " + f6(o.de.wa))
      << "\n  h: " << kH << "\n  a_begin: " << f6(1. / (1. + o.zstart)) << "\n  a_end: " << (dmo.zs.back() < 0 ? f6(1. / (1. + dmo.zs.back())) : "1.0") << "\n"
      << "TimeIntegration:\n  dt_min: 1e-10\n  dt_max: " << dmo.tol->max_step << "\n"
      << "Gravity:\n  eta: " << dmo.tol->int_acc << "\n  MAC: adaptive\n  theta_cr: 0.7\n  epsilon_fmm: " << dmo.tol->fmm_eps
      << "\n  comoving_DM_softening: " << f6(eps / kH) << "\n  max_physical_DM_softening: " << f6(eps / kH)
      << "\n  mesh_side_length: " << dmo.pm << "\n" << (o.rcut > 0 ? "  r_cut_max: " + f6(o.rcut) + "\n" : "")
      // paths relative to <folder>/swift, where SWIFT runs (as in param.txt for Gadget-4)
      << "Snapshots:\n  subdir: ../output\n  basename: snapshot\n  output_list_on: 1\n"
      << "  output_list: outputs.txt\n"
      << "  UnitMass_in_cgs: " << f6(1.98841e43 / kH) << "\n  UnitLength_in_cgs: " << f6(3.08567758e24 / kH)
      << "\n  UnitVelocity_in_cgs: 1e5\n  UnitCurrent_in_cgs: 1\n  UnitTemp_in_cgs: 1\n"
      << "Statistics:\n  delta_time: 1.05\n  scale_factor_first: " << f6(1.001 / (1. + o.zstart)) << "\n"
      << "Scheduler:\n  max_top_level_cells: " << std::max(4, std::min(16, o.particles / 8)) << "\n"
      << "Restarts:\n  delta_hours: 2.0\n"
      << "InitialConditions:\n  file_name: ../ics/ics.hdf5\n  periodic: 1\n  cleanup_h_factors: 1\n"
      << "  cleanup_velocity_factors: 1\n";
    return y.str();
}

std::string dmo_json_text(const Options& o, const DmoRun& dmo) {
    std::ostringstream js;
    js << "{\n  \"made_by\": \"lamina dmo\",\n  \"sim\": \"" << o.sim << "\",\n  \"box_mpc_h\": " << f6(o.box)
       << ",\n  \"seed\": " << o.seed << ",\n  \"particles\": " << o.particles << ",\n  \"zstart\": " << f6(o.zstart)
       << ",\n  \"inverted\": " << (o.invert ? "true" : "false") << ",\n  \"lpt_order\": " << o.lpt << ",\n  \"transfer\": \"" << o.transfer << "\",\n  \"code\": \"" << o.code
       << "\",\n  \"pm_mesh\": " << dmo.pm << ",\n  \"pm_factor\": " << f6(o.pm_factor) << ",\n  \"rcut\": " << f6(o.code == "tree" ? TreePm::Params{}.rcut * TreePm::Params{}.asmth : o.rcut)
       << ",\n  \"timesplit\": \"" << (o.code == "gadget4" ? o.timesplit : "on") << "\",\n  \"accuracy\": \"" << o.accuracy << "\",\n  \"softening\": " << f6(o.soft) << ",\n"
       << (o.code == "pm" ? "  \"pm_steps\": " + std::to_string(o.pm_steps) +
                              ",\n  \"pm_filter_a\": " + f6(o.pm_filter_a) +
                              ",\n  \"pm_offset\": " + f6(o.pm_offset) + ",\n  \"compact_snapshots\": " +
                              (o.full_snapshots ? "false" : "true") + ",\n" : std::string())
       << "  \"cosmology\": {\"Omega_m\": " << f9(o.om) << ", \"Omega_b\": " << kOb << ", \"Omega_L\": " << f9(o.omega_de())
       << ", \"h\": " << kH << ", \"sigma_8\": " << f9(o.s8) << ", \"n_s\": " << kNs
       << (o.lambda_run() ? std::string() : ", \"w0\": " + f9(o.de.w0) + ", \"wa\": " + f9(o.de.wa) +
                                             ", \"sigma_8_run\": " + f6(o.s8_today())) << "},\n"
       << "  \"lattice\": {\"ids\": \"(i n + j) n + k\", \"tiles\": 1},\n  \"length_unit\": \"Mpc/h\",\n"
       << "  \"redshifts\": [";
    for (size_t i = 0; i < dmo.zs.size(); ++i) js << (i ? ", " : "") << f9(dmo.zs[i]);
    js << "],\n  \"ps_dtfe\": \"--periodic --mpc-unit 1 --ps-elements quadratic --ps-lattice-ids --ps-lagrangian-input ics/ics.hdf5\"\n}\n";
    return js.str();
}

std::string run_script(const Options& o, const DmoRun& dmo, const std::string& command) {
    const std::string own = own_program();
    std::ostringstream sh;
    // (in braces: bash reads all of it first, and 'lamina dmo' writes this file again while it runs)
    sh << "#!/usr/bin/env bash\n# written by lamina dmo\nset -e\n{\n";
    if (!own.empty() && o.code != "gadget4")          // (before anything is made)
        sh << ": \"${LAMINA:?set LAMINA to a lamina program outside the AppImage}\"\n"
              "LAMINA=$(command -v -- \"$LAMINA\") || { echo 'run_dmo.sh: LAMINA is no program' >&2; exit 1; }\n"
              "case $LAMINA in /*) ;; *) LAMINA=$PWD/$LAMINA ;; esac\n";
    sh << "cd '" << dmo.root.string() << "'\n'" << o.monofonic << "' ics/monofonic.conf > ics/monofonic.log 2>&1\n";
    if (o.code == "swift") sh << (own.empty() ? "'" + self_exe_path() + "'" : own) << " dmo --swift-ics ics/ics.hdf5   # SWIFT reads per-particle masses\n";
    if (!o.built_in())                       // (lamina's own codes hold the folder themselves)
        sh << "hold=(); [ ! -x " << shell_quote(self_exe_path()) << " ] || hold=(" << shell_quote(self_exe_path()) << " dmo " << shell_quote(dmo.root.string())
           << " --hold)   # no second run starts in this folder meanwhile\n";
    sh << command << "exit 0\n}\n";
    return sh.str();
}

// the settings files; the text of dmo.json, written or not
std::string write_settings(const Options& o, const DmoRun& dmo, int argc, char** argv) {
    if (!o.resume && !o.plan) write_file(dmo.root / "ics" / "monofonic.conf", monofonic_conf(o, dmo));
    std::string command;
    if (o.code == "gadget4") {
        std::ostringstream outs;
        for (double z : dmo.zs) outs << f6(1. / (1. + z)) << "\n";   // z descending = ascending a, as Gadget-4 reads them
        dmo.put(dmo.root / "gadget4" / "outputs.txt", outs.str());
        dmo.put(dmo.root / "gadget4" / "param.txt", gadget_params(o, dmo));
        dmo.put(dmo.root / "gadget4" / "Config.sh", gadget_config(o, dmo));
        command = gadget_command(o, dmo);
    } else if (o.built_in()) {
        command = same_command(o, argc, argv);
    } else {
        std::ostringstream outs;
        outs << "# Redshift\n";
        for (double z : dmo.zs) outs << f6(z) << "\n";
        dmo.put(dmo.root / "swift" / "outputs.txt", outs.str());
        dmo.put(dmo.root / "swift" / "params.yml", swift_params(o, dmo));
        command = "(cd swift && \"${hold[@]}\" '" + o.swift + "' --cosmology --self-gravity --threads=" + std::to_string(o.threads) +
                  " params.yml > run.log 2>&1)\n";
    }
    const std::string settings = dmo_json_text(o, dmo);
    const fs::path file = dmo_settings(dmo.root), script = dmo.root / (file.filename() == "twin.json" ? "run_twin.sh" : "run_dmo.sh");
    dmo.put(file, settings);
    dmo.put(script, run_script(o, dmo, command));
    if (dmo.writes) fs::permissions(script, fs::perms::owner_exec, fs::perm_options::add);
    return settings;
}

// ------------------------------------------------------------------ what the run needs
struct Needs {
    std::string ics_form, ics_there;               // the initial conditions' form, and that of the ones made earlier ("" without)
    bool going_on = false;                         // from a restart file
    double snap_gb = 0, disk_gb = 0;               // one snapshot, all still to be written
    double ics_gb = 0, run_gb = 0;                 // the memory of monofonIC (on one node) and of the run
    double most_gb() const { return std::max(ics_gb, run_gb); }
};

Needs needs_of(const Options& o, const DmoRun& dmo, const json::object& asked) {
    Needs n;
    const double n3 = o.n3();
    // the disk: the snapshots still to come, the initial conditions (monofonIC's 28 bytes a particle, and with --code
    // pm the smaller copy that replaces them) and the restart files of lamina's own codes
    n.snap_gb = (o.code == "pm" ? pm_snapshot_bytes(!o.full_snapshots) : o.code == "tree" ? 28. : 32.) * n3 / 1e9;
    n.ics_form = dmo_ics::form_for(o.code, o.full_snapshots);
    if (!o.resume && !o.reuse_ics && !o.write_only) n.ics_there = dmo_ics::made_earlier(dmo.root, asked, n.ics_form);   // (run_dmo.sh makes them)
    const bool make_ics = !o.resume && n.ics_there.empty() && !(o.reuse_ics && fs::exists(dmo.ics));
    const bool shrinks = o.code == "pm" && !o.full_snapshots && !o.write_only;   // (run_dmo.sh keeps monofonIC's own file)
    const double ics_gb = make_ics ? (28. + (shrinks ? pm_snapshot_bytes(true) : 0.)) * n3 / 1e9
                                   : shrinks && n.ics_there == dmo_ics::kPlain ? pm_snapshot_bytes(true) * n3 / 1e9 : 0.;
    const double kept_gb = make_ics ? (shrinks ? pm_snapshot_bytes(true) : 28.) * n3 / 1e9 : 0.;
    n.going_on = dmo.stopped || (o.code == "tree" && o.resume);
    const double from_a = !n.going_on ? 0. : dmo.stopped ? dmo.at.a : dmo.tree_at.a;
    const long to_come = std::count_if(dmo.zs.begin(), dmo.zs.end(), [&](double z) { return 1. / (1. + z) > from_a * (1. + 1e-7); });
    const bool restarts = o.built_in() && !o.ics_only && (o.restart_minutes > 0 || (o.code == "tree" && to_come > 1));   // (tree: one with each output)
    const double restart_gb = (o.code == "tree" ? 56e-9 : 24e-9) * n3;
    n.disk_gb = std::max(ics_gb, kept_gb + (o.ics_only ? 0. : double(to_come) * n.snap_gb + (restarts && !n.going_on ? restart_gb : 0.)));
    n.ics_gb = make_ics || (o.ics_only && n.ics_there.empty()) ? monofonic_memory_gb(n3) : 0.;
    n.run_gb = o.ics_only ? 0. : dmo.mem.likely;
    return n;
}

// the run of another matter density or sigma_8: its clustering in the usual run's epochs
void say_universe(const Options& o, const std::vector<double>& zs) {
    const double d_lambda = growth_d(1., o.om, o.omega_l());
    auto universe = [&](const auto& digits) {
        return "  Omega_m = " + f6(o.om) + ", sigma_8 = " + f6(o.s8) +
               (o.given("zstart") ? "" : "; starts at z = " + digits(o.zstart) + ", as far grown as usual at z = 127");
    };
    say(universe(g3), universe(f6));
    for (double z : zs) {   // the usual run's epoch with the same sigma_8
        const double al = lambda_a_of_growth(o.s8 * growth_d(1. / (1. + z), o.om, o.omega_de(), o.de) / d_lambda / kS8 * growth_d(1., kOm, kOl), kOm);
        auto line = [&](const auto& digits) {
            return "  z = " + f6(z) + (al > 0 ? ": sigma_8 as in the usual run at z = " + digits(std::round(1e8 * (1. / al - 1.)) / 1e8)
                                              : std::string(": a larger sigma_8 than the usual run ever reaches"));
        };
        say(o.plan ? line(g3) : "", line(f6));
    }
}

void say_dark_energy(const Options& o, const std::vector<double>& zs) {
    const double s8_today = o.s8_today();
    auto dark = [&](const auto& digits) {
        return "  dark energy: " + (o.no_dark_energy ? "none (H today " + digits(100 * kH * std::sqrt(o.om)) + " km/s/Mpc)"
                                                     : "w0 = " + f6(o.de.w0) + ", wa = " + f6(o.de.wa)) +
               "; sigma_8 today " + digits(s8_today) + " (" + digits(o.s8) + " in LCDM)";
    };
    say(dark(g3), dark(f6));
    for (double z : zs) {   // the Lambda run's epoch with the same linear growth, to compare at equal clustering
        const double al = lambda_a_of_growth(growth_d(1. / (1. + z), o.om, o.omega_de(), o.de), o.om);
        auto line = [&](const auto& digits) {
            return "  z = " + f6(z) + (al > 0 ? ": growth as in LCDM at z = " + digits(1. / al - 1.)
                                              : std::string(": more growth than LCDM ever reaches"));
        };
        say(o.plan ? line(g3) : "", line(f6));
    }
}

void say_warnings(const Options& o, const DmoRun& dmo, const Needs& n) {
    if (o.code == "pm" && dmo.zs.back() < -0.67)
        say("  NOTE: below z = -0.67 the halos dissolve: use only the voids");      // (they shrink below the mesh, whose cells grow with the box)
    if (o.code == "gadget4")
        say("  Gadget-4: " + std::to_string(o.ranks) + " MPI ranks" + (o.nodes > 1 ? " on " + std::to_string(o.nodes) + " nodes" : "") +
            (dmo.listeners ? " (" + std::to_string(dmo.listeners) + " listener ranks a node)" : "") + ", started with '" +
            shell_join(dmo.launch) + "'");
    const bool ics_too_large = n.ics_gb > 0.9 * dmo.ram / o.nodes, too_large = dmo.ram > 0 && (ics_too_large || n.run_gb > 0.9 * dmo.ram);
    if (too_large)
        say(std::string("  WARNING: more than ") + dmo.ram_whose + "memory: lower --particles" + (ics_too_large ? "" : " or --pm-factor") +
            (batch_job::in_slurm() && o.memory_arg <= 0 ? ", or ask for more memory (--mem)" : ""));
    else if (const std::string w = o.nodes == 1 && o.memory_arg <= 0 ? plan_lines::little_free(n.most_gb()) : ""; !w.empty())
        say(w);
    if (o.code == "pm" && o.pm_factor < 2 && !o.ics_only && !too_large && (o.plan || o.pm_arg == "auto")) say(plan_lines::kCoarse);
    const double free_gb = disk_free_bytes(nearest_folder(dmo.root.string())) / 1e9;
    if (free_gb > 0. && n.disk_gb > free_gb && !o.write_only)
        say("  WARNING: only " + g3(free_gb) + " GB free on that disk: " +
            (n.going_on ? "make room" : o.ics_only ? "fewer --particles or another folder" : "fewer --redshifts or another folder"));
    if (o.code == "gadget4" && o.ranks > dmo.cpus * o.nodes)
        say("  WARNING: " + std::to_string(o.ranks) + " ranks on " + std::to_string(dmo.cpus * o.nodes) +
            " CPUs: Gadget-4 slows down a lot when ranks share CPUs");
    if (o.code == "gadget4" && batch_job::tasks() > 0 && o.ranks > batch_job::tasks())
        say("  WARNING: this job has " + std::to_string(batch_job::tasks()) + " MPI tasks (--ntasks): srun starts no more");
}

void say_plan(const Options& o, const DmoRun& dmo, const Needs& n, const times::Timing& work) {
    if (!o.plan) say(version_line());
    const std::string dmo_of = "lamina dmo: " + std::string(o.invert ? "the mirror universe of " : "") + o.sim + " (box " + f6(o.box) +
                                " Mpc/h, seed " + std::to_string(o.seed) + ")",
                      outputs = std::to_string(dmo.zs.size()) + (dmo.zs.size() == 1 ? " output at z = " + f6(dmo.zs.back())
                                                                : " outputs from z = " + f6(dmo.zs.front()) + " to " + f6(dmo.zs.back())),
                      steps = o.code == "pm" ? std::to_string(o.pm_steps) + " steps" : o.accuracy + " accuracy";
    say(dmo_of + ", " + std::to_string(o.particles) + "^3 particles, " + outputs + "; " + o.code + ", " + steps +
            (o.plan ? std::string() : "; in " + dmo.root.string()),
        dmo_of + " on a " + std::to_string(o.particles) + "^3 lattice, spacing " + f6(o.spacing()) + " Mpc/h, " + outputs + "; from " +
            (dmo.last.number >= 0 ? dmo.last.file.filename().string() + " (z = " + f6(1. / dmo.last.a - 1.) + "), "
                                 : "z = " + f6(o.zstart) + " (LPT order " + std::to_string(o.lpt) + "), ") +
            o.code + ", " + steps + (o.plan ? std::string() : "; settings in " + dmo.root.string()));
    if (!o.ics_only || n.ics_there.empty())
        say(plan_lines::memory(n.most_gb(), dmo.ram, dmo.ram_whose) + "; disk: " + g3(n.disk_gb) +
            (n.going_on ? " GB still to be written" : " GB in all") + (o.ics_only ? "" : ", " + g3(n.snap_gb) + " GB a snapshot"));
    if (!o.resume && !o.ics_only)
        if (const auto t = times::expect(work)) say("  time: " + times::about(*t));
    if (!o.ics_only) say(plan_lines::mesh(dmo.pm, o.pm_factor));
    if (!n.ics_there.empty()) say("  initial conditions: made earlier");
    if (o.own_universe()) say_universe(o, dmo.zs);
    if (!o.lambda_run()) say_dark_energy(o, dmo.zs);
    say_warnings(o, dmo, n);
}

// ------------------------------------------------------------------ the run
// Open MPI's shared memory for Gadget-4 (kOmpiShmemNote)
void choose_shared_memory(int ranks, double need_gb) {
    const char* shm_prefix = Env::value("LAMINA_OMPI_SHM_PREFIX");
    const bool test_prefix = shm_prefix != nullptr;
#if defined(__APPLE__)
    const bool posix_shm = !std::getenv("OMPI_MCA_shmem");   // a value already set is kept
#else
    const bool posix_shm = test_prefix && !std::getenv("OMPI_MCA_shmem");
#endif
    if (!posix_shm) return;
    const int free_names = ompi_posix_names_free(test_prefix ? shm_prefix : "/open_mpi.");
    std::string shm = "posix";
    if (free_names < ranks + 8) {   // a segment for each rank and a few for the shared windows
        const char* tmpdir = std::getenv("TMPDIR");
        std::error_code ec;
        const fs::path tmp = tmpdir && *tmpdir ? fs::path(tmpdir) : fs::temp_directory_path(ec);
        const double disk_gb = double(fs::space(tmp, ec).available) / 1e9;
        const std::string why = "Open MPI has only " + std::to_string(free_names) + " of its " +
                                std::to_string(kOmpiPosixNames) + " shared-memory names free (runs that "
                                "were stopped keep theirs until the computer restarts)";
        if (ec || disk_gb < 1.5 * need_gb + 10.)
            throw std::runtime_error(why + ": restart the computer, or set OMPI_MCA_shmem=mmap to keep "
                                     "Gadget-4's memory in a file in " + tmp.string() + " (about " +
                                     g3(need_gb) + " GB; " + g3(disk_gb) + " GB free there)");
        shm = "mmap";
        say("  " + why + ": Gadget-4's memory goes in a file in " + tmp.string() + " instead (about " +
            g3(need_gb) + " GB of its " + g3(disk_gb) + " GB free). Restart the computer to free them.");
    }
    setenv("OMPI_MCA_shmem", shm.c_str(), 1);
}

void run_logged(std::vector<std::string> argv, const fs::path& log, const std::string& what) {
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
    while (c.read_line(line)) std::fputs(line.c_str(), lf);
    const int rc = c.wait();
    std::fclose(lf);
    if (rc != 0) throw std::runtime_error(what + " failed (exit " + std::to_string(rc) + "), see " + log.string());
}

std::string swift_program(const std::string& swift) {
    const std::string exe = swift.find('/') == std::string::npos ? which(swift) : swift;
    if (exe.empty()) throw std::runtime_error("SWIFT not found ('" + swift + "'): install it or pass --swift PATH");
    if (is_apple_swift(exe)) throw std::runtime_error("'" + exe + "' is Apple's Swift compiler, not the SWIFT simulation code: pass --swift PATH");
    return exe;
}

// the initial conditions against what is asked (--reuse-ics can find another DMO run's)
void check_ics(const Options& o, const fs::path& ics) {
    if (const auto inv = ics_inverted(ics.string()); inv && *inv != o.invert)
        throw std::runtime_error(ics.string() + " holds the " + (*inv ? "inverted" : "uninverted") + " field: run without --reuse-ics" +
                                 (*inv ? ", or with --invert" : ""));
    if (const auto m = h5_attr(ics.string(), "Header", "Omega0"); m && !m->empty() && m->at(0) > 0. && std::abs(m->at(0) - o.om) > 1e-5)
        throw std::runtime_error(ics.string() + " is of Omega_m = " + f6(m->at(0)) + ": run without --reuse-ics, or with --omega-m " +
                                 f6(m->at(0)));
    if (const auto z = h5_attr(ics.string(), "Header", "Redshift"); z && !z->empty() && std::abs((1. + z->at(0)) / (1. + o.zstart) - 1.) > 1e-4)
        throw std::runtime_error(ics.string() + " starts at z = " + f6(z->at(0)) + ", not " + f6(o.zstart) + ": run without --reuse-ics, or "
                                 "with --zstart " + f6(z->at(0)));
}

// the initial conditions, made or kept, checked, and in the form the code reads
void make_ics(const Options& o, const DmoRun& dmo, const Needs& n, const json::object& asked) {
    bool fresh_ics = false;   // made by this run (kept ones, --reuse-ics, may be another DMO run's by a link: left alone)
    if (o.resume) {
        const fs::path from = o.code == "tree" ? dmo.tree_restart : o.code != "pm" ? dmo.root / "output" / "restartfiles"
                              : dmo.stopped ? dmo.pm_restart : dmo.last.file;
        say("  continuing from " + from.string());
    } else if (o.reuse_ics && fs::exists(dmo.ics)) {
        say("  keeping " + dmo.ics.string());
    } else if (n.ics_there.empty()) {
        fs::remove(dmo_ics::mark_of(dmo.root));
        run_logged({o.monofonic, (dmo.root / "ics" / "monofonic.conf").string()}, dmo.root / "ics" / "monofonic.log", "monofonIC");
        fresh_ics = true;
    }
    if (!o.resume && !fs::exists(dmo.ics)) throw std::runtime_error("monofonIC wrote no " + dmo.ics.string());
    if (!o.resume) check_ics(o, dmo.ics);
    const bool own_ics = fresh_ics || !n.ics_there.empty();
    if (o.code == "pm" && !o.full_snapshots && (fresh_ics || n.ics_there == dmo_ics::kPlain)) compact_ics(dmo.ics, say);
    if (own_ics) dmo_ics::mark(dmo.root, asked, o.code == "swift" ? dmo_ics::kPlain : n.ics_form);
    if (!o.resume && !o.check.empty() && seed_check(dmo.ics.string(), o.check, o.ng, o.invert) <= 0.9)
        throw std::runtime_error("the run's initial field does not match TNG's: the N-body run not started");
    if (o.code == "swift" && !o.resume) add_swift_fields(dmo.ics.string());
    if (o.code == "swift" && own_ics) dmo_ics::mark(dmo.root, asked, n.ics_form);
}

// what a run that stopped at a time limit goes on with
std::string continue_with(const Options& o, const std::string& code = "") { return "'lamina dmo " + o.folder + code + " --continue'"; }

// false: stopped at the time limit
bool run_gadget(const Options& o, const DmoRun& dmo) {
    // stop with restart files before the batch job's time limit (Gadget-4 re-reads TimeLimitCPU on a restart)
    const double left = batch_job::seconds_left();
    const double limit = time_limit_cpu(left, 60. * o.time_reserve);
    char lim[32];
    std::snprintf(lim, sizeof lim, "%.0f", limit);
    set_param(dmo.root / "gadget4" / "param.txt", "TimeLimitCPU", lim);
    if (left > 0)
        say("  the job ends in " + g3(left / 3600.) + " h: Gadget-4 stops after " + g3(0.85 * limit / 3600.) +
            " h with restart files (" + continue_with(o) + " resumes it)");
    std::error_code ec;
    const fs::path cont = dmo.root / "output" / "cont";   // Gadget-4's mark of a stop at the time limit
    fs::remove(cont, ec);
    write_file(dmo.ranks_file, std::to_string(o.ranks) + "\n");
    std::vector<std::string> cmd = dmo.launch;
    cmd.push_back(o.gadget);
    cmd.push_back((dmo.root / "gadget4" / "param.txt").string());
    if (o.resume) cmd.push_back("1");
    fs::path log = dmo.root / "gadget4" / "run.log";
    for (int k = 1; o.resume; ++k)   // each continuation its own log: run-continue-1.log, -2, ...
        if (!fs::exists(log = dmo.root / "gadget4" / ("run-continue-" + std::to_string(k) + ".log"))) break;
    try {
        run_logged(cmd, log, "Gadget-4");
    } catch (const std::runtime_error& e) {
        std::ifstream in(log);
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (text.find(kOmpiShmExhausted) == std::string::npos) throw;
        throw std::runtime_error(std::string(e.what()) + ": Open MPI found no free shared-memory name (runs "
                                 "that were stopped keep theirs until the computer restarts): restart it, or "
                                 "run with OMPI_MCA_shmem=mmap");
    }
    if (!fs::exists(cont)) return true;
    say("lamina dmo: Gadget-4 stopped at the time limit with restart files; continue with " + continue_with(o) + " (same options)");
    return false;
}

// lamina's own codes stop with a restart file before the batch job's time limit (seconds; 0: there is none)
double seconds_to_run(const Options& o, const std::string& code) {
    const double left = batch_job::seconds_left();
    if (!(left > 0)) return 0.;
    say("  the job ends in " + g3(left / 3600.) + " h: a run that is not done by then stops with a restart file (" + continue_with(o, code) +
        " goes on with it)");
    return std::max(1e-3, left - (o.time_reserve > 0 ? 60. * o.time_reserve : std::max(300., 0.02 * left)));   // (one step at least)
}

bool stopped_early(const Options& o, const std::string& code) {
    say("lamina dmo: stopped at the time limit with a restart file; continue with " + continue_with(o, code) + " (same options)");
    return false;
}

bool run_pm_code(const Options& o, DmoRun& dmo) {
    PmRun pr;
    pr.ics = dmo.ics;
    pr.outdir = dmo.root / "output";
    pr.compact = !o.full_snapshots;
    pr.omega_m = o.om, pr.omega_l = o.omega_de();
    pr.de = o.de;
    if (!o.lambda_run() || o.own_universe()) pr.sigma8 = o.s8_today();
    pr.mesh = dmo.pm;
    pr.steps = o.pm_steps;
    pr.a_lin = o.pm_a_lin;
    pr.a_filter = o.pm_filter_a;
    pr.offset = o.pm_offset;
    for (double z : dmo.zs) pr.out_a.push_back(1. / (1. + z));
    std::sort(pr.out_a.begin(), pr.out_a.end());
    if (dmo.stopped) pr.out_a = dmo.at.out_a;
    pr.threads = o.threads;
    pr.memory_gb = std::max(0., o.memory_arg);
    if (dmo.last.number >= 0) {
        pr.start = dmo.last.file;
        pr.a_ics = 1. / (1. + o.zstart);
        pr.first_output = dmo.last.number + 1;
        if (json::object* t = dmo.dmo_json ? dmo.dmo_json->if_object() : nullptr) {   // the outputs of both runs
            std::vector<double> all_z = dmo.zs;
            if (const json::value* v = t->if_contains("redshifts"); v && v->is_array())
                for (const json::value& z : v->as_array())
                    if (1. / (1. + z.to_number<double>()) <= dmo.last.a * (1. + kSameOutput)) all_z.push_back(z.to_number<double>());
            std::sort(all_z.begin(), all_z.end(), std::greater<double>());
            (*t)["redshifts"] = json::array(all_z.begin(), all_z.end());
            if (const json::value* v = t->if_contains("code"); v && *v != "pm") (*t)["continued_with"] = "pm";
            write_file(dmo_settings(dmo.root), py_json_dumps(*dmo.dmo_json, 2) + "\n");
        }
    }
    pr.restart_file = dmo.pm_restart;
    pr.restart_every = 60. * o.restart_minutes;
    pr.resume = dmo.stopped;
    pr.stop_after = seconds_to_run(o, "");
    std::ofstream log(dmo.root / "pm" / "run.log", std::ios::app);
    return run_pm(pr, RunLines{&log}) || stopped_early(o, " --code pm");
}

bool run_tree_code(const Options& o, const DmoRun& dmo, bool& on_gpu) {
    TreeRun tr;
    tr.ics = dmo.ics;
    tr.outdir = dmo.root / "output";
    tr.omega_m = o.om, tr.omega_l = o.omega_de();
    tr.de = o.de;
    if (!o.lambda_run() || o.own_universe()) tr.sigma8 = o.s8_today();
    tr.force.mesh = dmo.pm;
    tr.force.alpha = dmo.tol->force_acc;
    tr.softening = o.soft, tr.eta = dmo.tol->int_acc, tr.max_step = dmo.tol->max_step;
    if (o.resume) tr.force.alpha = dmo.tree_at.alpha, tr.eta = dmo.tree_at.eta, tr.max_step = dmo.tree_at.max_step;
    for (double z : dmo.zs) tr.out_a.push_back(1. / (1. + z));
    std::sort(tr.out_a.begin(), tr.out_a.end());
    if (o.resume) tr.out_a = dmo.tree_at.out_a;
    tr.threads = o.threads;
    tr.double_coords = false;
    tr.restart_file = dmo.tree_restart;
    tr.restart_every = o.restart_minutes > 0 ? 60. * o.restart_minutes : 1e18;
    tr.resume = o.resume;
    tr.stop_after = seconds_to_run(o, " --code tree");
    std::ofstream log(dmo.root / "tree" / "run.log", std::ios::app);
    tr.on_gpu = &on_gpu;
    return run_treepm(tr, RunLines{&log}) || stopped_early(o, " --code tree");
}

int make_dmo(Options& o, int argc, char** argv) {
    DmoRun dmo;
    settle(o, dmo);
    const json::object asked = json::parse(write_settings(o, dmo, argc, argv)).as_object();
    const Needs needs = needs_of(o, dmo, asked);
    const std::string how = o.code == "pm" ? "pm, " + std::to_string(o.pm_steps) + " steps" : o.code + ", " + o.accuracy + " accuracy";
    times::Timing work = times::simulation(how, o.n3(), o.built_in() ? dmo.pm : 0, dmo.zs.back());
    say_plan(o, dmo, needs, work);
    if (o.write_only || o.plan) return 0;
    if (!o.ics_only) mind_the_power(say);
    if (o.code == "gadget4" && !o.ics_only) choose_shared_memory(o.ranks, dmo.mem.likely);
    const std::string swift_exe = o.code == "swift" && !o.ics_only ? swift_program(o.swift) : "";
    const auto t0 = std::chrono::steady_clock::now();
    work.engine = "CPU";
    fs::current_path(dmo.root);
    make_ics(o, dmo, needs, asked);
    if (o.ics_only) return 0;
    if (!o.resume) set_aside(dmo.root / "output", say);
    bool finished = true, on_gpu = false;
    if (o.code == "gadget4") {
        finished = run_gadget(o, dmo);
    } else if (o.code == "pm") {
        finished = run_pm_code(o, dmo);
    } else if (o.code == "tree") {
        finished = run_tree_code(o, dmo, on_gpu);
        if (on_gpu) work.engine = "CPU + GPU";
    } else {
        fs::current_path(dmo.root / "swift");
        run_logged({swift_exe, "--cosmology", "--self-gravity", "--threads=" + std::to_string(o.threads), "params.yml"},
                   dmo.root / "swift" / "run.log", "SWIFT");
    }
    if (!finished) return kExitTimeLimit;
    drop_earlier(dmo.root / "output");
    if (!o.resume && o.nodes == 1) {
        work.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        work.peak_gb = std::max(times::own_peak_gb(), times::own_peak_gb(true));
        times::record(work);
    }
    say("lamina dmo: done; snapshots in " + (dmo.root / "output").string() + (o.code == "gadget4" ? "" : peak_memory()));   // (a rank's alone says little)
    return 0;
}
}  // namespace
int run_dmo(int argc, char** argv) {
    if (argc > 3 && std::string(argv[2]) == "--hold") return run_held(argv[1], argv + 3);
    Options o;
    const po::options_description opts = options_of(o);
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden_options_of(o));
    if (!cli_parse("dmo", argc, argv, all, pos, o.vm)) return 2;
    if (o.given("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (o.given("verbose")) verbose_output() = true;
    if (o.swift_ics.empty() && o.folder.empty()) return say("lamina dmo: give the folder to make the run in ('lamina dmo --help')"), 2;
    if (!o.given("code")) o.code = code_there(o.folder);
    h5::quiet();
    try {
        if (o.swift_ics.empty()) return make_dmo(o, argc, argv);
        add_swift_fields(o.swift_ics);
        return 0;
    } catch (const std::exception& e) {
        say(std::string("lamina dmo: ") + e.what());
        return 1;
    }
}

}  // namespace lamina
