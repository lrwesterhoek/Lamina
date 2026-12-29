// lamina twin: a lattice-start twin of a TNG box, for PS-DTFE's curved cells (--ps-elements quadratic), which need a
// simulation started from a cubic lattice (TNG starts from a glass). monofonIC's NGENIC generator with TNG's own GenIC
// seed rebuilds TNG's initial perturbations on a lattice (checked for TNG300: cross-correlation 1.00 on large scales,
// at an EVEN particle count only: monofonIC's field differs at odd sizes); Gadget-4 evolves it. Both are separate
// programs (GPL-3) that this command only writes settings for and starts, if they are installed.
//
// <folder>/twin.json            what the twin is (box, seed, particles, cosmology, lattice ID order)
// <folder>/ics/monofonic.conf   -> <folder>/ics/ics.hdf5 (positions in Mpc/h, IDs = (i n + j) n + k), and made.json: what
//                               they were made for (twin_ics.h)
// <folder>/gadget4/param.txt, outputs.txt, Config.sh (the compile options the run needs)
// <folder>/output/snapshot_NNN.hdf5 (Gadget-4's snapshots, one per redshift asked for)
// <folder>/run_twin.sh          the commands, to run by hand
// In a Slurm job the run takes the job's CPUs, memory, MPI tasks and nodes, starts Gadget-4 with srun, and stops it
// with restart files before the job's time limit (exit 75); '--continue' resumes it in the next job.
// --check <TNG ICs>: the cross-correlation of the twin's initial density with TNG's own, per |k| band.
// --invert: the mirror universe, the same random field with its sign flipped (Pontzen et al. 2016): every void of the
// twin starts as a proto-cluster there and every cluster as a proto-void; 'lamina anti-halos' compares the two.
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

#include "batch_job.h"
#include "cli.h"
#include "expansion.h"
#include "groupcat.h"
#include "h5util.h"
#include "keep_awake.h"
#include "plan_lines.h"
#include "proc.h"
#include "run_layout.h"
#include "run_times.h"
#include "tools.h"
#include "treepm.h"
#include "twin_ics.h"
#include "twin_pm.h"
#include "twin_presets.h"
#include "util.h"

namespace lamina {

namespace {
namespace fs = std::filesystem;
const RunLines say;

// TNG's cosmology (Planck 2015)
constexpr double kSameOutput = 1e-5;       // relative, in the scale factor: twin.json used to keep six digits of a redshift
bool snapshot_name(const fs::path& p) { return p.filename().string().rfind("snapshot_", 0) == 0 && p.extension() == ".hdf5"; }

// --reuse-ics over an earlier run of the same twin: its snapshots (and Gadget-4's restart files) are out of the way while
// the new run goes, since one that is cut off would look finished with them among its own; they go once it is done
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
constexpr double kOm = kTwinOmegaM, kOb = kTngOmegaB, kOl = kTngOmegaL, kH = kTngH, kS8 = kTwinSigma8, kNs = kTngNs;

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
// (a mirror universe's, --invert, is -1 where the twin's is 1: times -1 then).
double seed_check(const std::string& twin_ics, const std::string& tng_ics, int ng, bool inverted) {
    say.detail("seed check: the twin's initial density against TNG's own (cloud-in-cell, " + std::to_string(ng) + "^3)");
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

// What decides a twin's initial field beside its box and particles, where its twin.json differs from this run: the option
// that it was made with; '' where all is the same
std::string other_field(const json::value* twin, long seed, double om, double s8) {
    const json::object* t = twin ? twin->if_object() : nullptr;
    if (!t) return "";
    if (const json::value* v = t->if_contains("seed"); v && v->to_number<int64_t>() != seed) return "--seed " + std::to_string(v->to_number<int64_t>());
    const json::value* c = t->if_contains("cosmology");
    for (const auto& [option, key, asked] : {std::tuple{"--omega-m ", "Omega_m", om}, std::tuple{"--sigma-8 ", "sigma_8", s8}})
        if (const json::value* v = c && c->is_object() ? c->as_object().if_contains(key) : nullptr; v && std::abs(v->to_number<double>() - asked) > 1e-6)
            return option + fmt_g(v->to_number<double>(), 9);
    return "";
}

// What `lamina twin` starts from unless told otherwise, and why (measured on 64^3 and 128^3 twins at the TNG300
// twin's spacing: docs/tng.md "A lattice twin for curved cells")
// z = 127 stays: later starts (z = 49 or 24 with 3LPT) ran 13-22% faster but grew the multi-stream volume at z = 0
// by 1.1 and 2.1 points and the 20-40 particle FoF haloes by 7%, so the twin would differ from TNG's own z = 127 start
constexpr double kZstartDefault = kTwinStart;
constexpr const char* kZstartHelp = "the starting redshift (default 127, as TNG)";
constexpr const char* kPmFactorDefault = "auto";
constexpr const char* kPmFactorHelp =
    "mesh cells per particle spacing, 0.5 to 4, or auto (default: 2, 1.5 or 1, as fits in memory)";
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
// so a large twin would write its whole working memory to the disk and fail when the disk fills; 'posix' keeps it in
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

// The last snapshot in a twin's output folder ('--code pm --continue'): its file, number and scale factor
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
        throw std::runtime_error(l.file.string() + " is not of this twin (its box is " + std::to_string(b) + " with " +
                                 std::to_string(int64_t(n)) + " particles): give the options the twin was made with");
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
}  // namespace

// 'lamina twin <folder> --hold COMMAND...' (run_twin.sh): the command in this program's place, with the folder held for as
// long as it goes, as lamina's own runs hold theirs
static int run_held(const std::string& folder, char** command) {
    try {
        const runs::FolderHold hold(folder, "run_twin.sh");
        ::execvp(command[0], command);
        throw std::runtime_error(std::string(command[0]) + " did not start: " + std::strerror(errno));
    } catch (const std::exception& e) {
        return say(std::string("lamina twin: ") + e.what()), 1;
    }
}

// whether a simulation folder's snapdir_NNN (or groups_NNN) of number s holds an HDF5 file with a redshift in its header
static bool redshift_on_disk(const std::string& sim, const std::string& kind, int64_t s) {
    char name[64];
    std::snprintf(name, sizeof name, "%s_%03lld", kind.c_str(), static_cast<long long>(s));
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(fs::path(sim) / name, ec))
        if (e.path().extension() == ".hdf5" && h5_attr(e.path().generic_string(), "Header", "Redshift")) return true;
    return false;
}

int run_twin(int argc, char** argv) {
    if (argc > 3 && std::string(argv[2]) == "--hold") return run_held(argv[1], argv + 3);
    std::string folder, sim = "TNG300", redshifts = "0", sim_dir, snaps, monofonic = "monofonIC", gadget = "Gadget4",
                swift = "swift", code = "gadget4", check, transfer = "CLASS", accuracy = kAccuracyDefault,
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
    po::options_description opts(
        "lamina twin <folder> [--sim TNG300|TNG100|TNG50|Gpc] [--particles N] [--redshifts LIST | --redshifts-of DIR]\n\n"
        "A twin of a TNG box that starts from a cubic lattice, for PS-DTFE's curved cells: monofonIC makes the initial "
        "conditions from the box's seed, and an N-body code evolves them. The settings go into <folder>.\n\n"
        "Options");
    opts.add_options()("help,h", "this help")
        ("sim", po::value(&sim), "TNG300 (default), TNG100, TNG50, Gpc (680 Mpc/h, a seed of its own) or custom (--box, --seed)")
        ("box", po::value(&box), "the box in Mpc/h (with --sim custom)")
        ("seed", po::value(&seed), "the GenIC seed (custom), or another realisation of the Gpc box")
        ("particles", po::value(&particles), "particles per axis, even (default 624, 456, 540; Gpc 624)")
        ("redshifts", po::value(&redshifts), "output redshifts, comma separated (default 0; below 0 is the future, "
                                             "--redshifts=-0.5)")
        ("redshifts-of", po::value(&sim_dir), "take the output redshifts from a simulation folder's snapshots on disk")
        ("snaps", po::value(&snaps), "with --redshifts-of: these snapshot numbers instead (comma separated); a redshift "
                                       "that the folder lacks is interpolated")
        ("zstart", po::value(&zstart), kZstartHelp)
        ("lpt", po::value(&lpt), "monofonIC's LPT order, 1 to 3 (default 3 from z <= 100, else 2)")
        ("invert", po::bool_switch(&invert), "the mirror universe: the random field with its sign flipped ('lamina anti-halos')")
        ("transfer", po::value(&transfer), "monofonIC's transfer plugin: CLASS (default) or eisenstein")
        ("softening", po::value(&soft), "comoving softening in mean particle spacings (default 1/40; 1/20 with --accuracy loose)")
        ("code", po::value(&code), "gadget4 (default), swift, tree (built in) or pm (built in, a particle-mesh run; the Gpc "
                                   "box's default)")
        ("omega-m", po::value(&om), "Omega_m today, in a flat universe (default 0.3089)")
        ("sigma-8", po::value(&s8), "sigma_8 today, as with a cosmological constant (default 0.8159)")
        ("w0", po::value(&de.w0), "w(a) = w0 + wa (1 - a) (default -1); with pm, tree or swift, from the same initial conditions")
        ("wa", po::value(&de.wa), "how the equation of state changes with the scale factor (default 0)")
        ("no-dark-energy", po::bool_switch(&no_dark_energy), "pm or tree: matter alone, an Einstein-de Sitter universe")
        ("pm-steps", po::value(&pm_steps), "pm: the steps to z = 0 (default 80)")
        ("pm-factor", po::value(&pm_arg), kPmFactorHelp)
        ("timesplit", po::value(&timesplit), kTimesplitHelp)
        ("rcut", po::value(&rcut), kRcutHelp)
        ("accuracy", po::value(&accuracy), kAccuracyHelp)
        ("monofonic", po::value(&monofonic), "the monofonIC program (default 'monofonIC' in PATH)")
        ("gadget4", po::value(&gadget), "the Gadget-4 program, built with gadget4/Config.sh (default 'Gadget4' in PATH)")
        ("swift", po::value(&swift), "the SWIFT program (default 'swift' in PATH)")
        ("ranks", po::value(&ranks), kRanksHelp)
        ("threads", po::value(&threads), "threads (default: the CPUs of this computer or batch job)")
        ("launcher", po::value(&launcher), "how Gadget-4's ranks start: auto (default), mpirun, srun, or a command ({ranks} in "
                                           "it is their number)")
        ("nodes", po::value(&nodes), "the nodes Gadget-4 runs on (default: the Slurm job's, else 1)")
        ("memory-gb", po::value(&memory_arg), "the memory to plan for, all nodes together (default: this computer's or job's)")
        ("continue", po::bool_switch(&resume), "go on with a stopped run from its restart files, or (pm) from its last snapshot")
        ("full-snapshots", po::bool_switch(&full_snapshots), "pm: positions and velocities as plain float32 instead of rounded "
                                                             "and compressed")
        ("restart-minutes", po::value(&restart_minutes), "pm or tree: minutes between restart files (default 30; 0: only at a "
                                                         "job's time limit)")
        ("check", po::value(&check), "TNG's own IC file: check the twin's initial field against it (cross-correlation)")
        ("check-grid", po::value(&ng), "the check's grid (default 64)")
        ("ics-only", po::bool_switch(&ics_only), "make (and check) the initial conditions, do not run the N-body code")
        ("reuse-ics", po::bool_switch(&reuse_ics), "keep an existing ics/ics.hdf5 instead of running monofonIC again")
        ("write-only", po::bool_switch(&write_only), "write the settings and run_twin.sh only")
        ("plan", po::bool_switch(&plan), "say what the run needs (memory, disk) and stop: nothing is written")
        ("verbose", kVerboseHelp)
        ("swift-ics", po::value(&swift_ics), "add what SWIFT needs to this initial-conditions file, then stop");
    po::options_description hidden;
    hidden.add_options()("path", po::value(&folder))
        ("pm-a-lin", po::value(&pm_a_lin), "pm: steps uniform in log a before this scale factor, in a after")
        ("pm-filter-a", po::value(&pm_filter_a), "pm: forces from the lattice's Nyquist cube only before this a")
        ("time-reserve", po::value(&time_reserve), "minutes before a Slurm job's end at which the run stops (default: 2% of the "
                                                   "time left, at least 5 or 20)")
        ("pm-offset", po::value(&pm_offset), "pm: the mesh's offset from the lattice in cells (default -1: another each step)");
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
    if (vm.count("verbose")) verbose_output() = true;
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
    if (sim == "Gpc" && !vm.count("code")) {   // (its particles are far too many for a tree code on one machine)
        const fs::path f = folder;                // (... unless it is one that goes on)
        code = resume && fs::exists(f / "tree" / "restart.hdf5") && !fs::exists(f / "pm" / "restart.hdf5") ? "tree" : "pm";
    }
    try {
        h5::quiet();
        if (sim == "custom") {
            if (box <= 0 || seed <= 0 || particles <= 0) throw std::runtime_error("--sim custom needs --box, --seed and --particles");
        } else {
            const TwinPreset* p = twin_preset(sim);
            if (!p) throw std::runtime_error("unknown --sim '" + sim + "' (TNG300, TNG100, TNG50, Gpc or custom)");
            const bool own_seed = sim == "Gpc";   // (not a TNG box: any realisation will do)
            if (vm.count("box") || (vm.count("seed") && !own_seed)) throw std::runtime_error("--box and --seed go with --sim custom");
            if (vm.count("seed") && seed <= 0) throw std::runtime_error("--seed takes a whole number above 0");
            box = p->box;
            if (!vm.count("seed")) seed = p->seed;
            if (!particles) particles = p->particles;
        }
        // (run_twin.sh and the steps below start them from the twin's folder)
        for (std::string* p : {&monofonic, &gadget, &swift})
            if (fs::path(*p).has_parent_path()) *p = fs::absolute(*p).generic_string();
        for (std::string* p : {&check, &sim_dir})                      // (the run goes on in the twin's folder)
            if (!p->empty()) *p = fs::absolute(*p).generic_string();
        if (particles < 8 || particles % 2)
            throw std::runtime_error("--particles must be even (monofonIC's NGENIC field matches TNG's only at even sizes)");
        if (!(om >= 0.1 && om <= 1.)) throw std::runtime_error("--omega-m takes 0.1 to 1");
        if (!(s8 >= 0.3 && s8 <= 1.5)) throw std::runtime_error("--sigma-8 takes 0.3 to 1.5");
        om = std::stod(fmt_g(om, 9)), s8 = std::stod(fmt_g(s8, 9));   // (as twin.json has them, for --continue)
        if (!lpt) lpt = vm.count("zstart") && zstart <= 100. ? 3 : 2;
        const bool own_universe = om != kOm || s8 != kS8;
        const double ol = om == kOm ? kOl : 1. - om;
        if (own_universe) {   // (and the scale factors at which the first steps change over)
            const double z = twin_start(om, s8), sooner = (1. + kZstartDefault) / (1. + z);
            if (!vm.count("zstart")) zstart = z;
            if (!vm.count("pm-a-lin")) pm_a_lin = std::min(1., pm_a_lin * sooner);
            if (!vm.count("pm-filter-a")) pm_filter_a *= sooner;
        }
        if (lpt < 1 || lpt > 3) throw std::runtime_error("--lpt takes 1, 2 or 3");
        if (code != "gadget4" && code != "swift" && code != "pm" && code != "tree") throw std::runtime_error("--code takes gadget4, swift, tree or pm");
        const bool built_in = code == "pm" || code == "tree";
        if (code == "pm") {
            for (const char* o : {"timesplit", "rcut", "ranks", "accuracy"})
                if (vm.count(o)) throw std::runtime_error(std::string("--") + o + " is not for --code pm (its accuracy: --pm-steps, --pm-factor)");
            if (pm_steps < 2 || pm_steps > 10000) throw std::runtime_error("--pm-steps takes 2 to 10000");
            if (!(pm_a_lin > 0. && pm_a_lin <= 1.)) throw std::runtime_error("--pm-a-lin takes a scale factor in (0, 1]");
            if (!(restart_minutes >= 0.)) throw std::runtime_error("--restart-minutes takes 0 or more");
        } else {
            if (vm.count("pm-steps")) throw std::runtime_error("--pm-steps goes with --code pm");
            if (vm.count("restart-minutes") && code != "tree") throw std::runtime_error("--restart-minutes goes with --code pm or tree");
            if (full_snapshots) throw std::runtime_error("--full-snapshots goes with --code pm");
        }
        if (code == "tree") {
            for (const char* o : {"timesplit", "rcut", "ranks"})
                if (vm.count(o)) throw std::runtime_error(std::string("--") + o + " is not for --code tree (its accuracy: --accuracy, --softening, --pm-factor)");
            if (accuracy == "loose") throw std::runtime_error("--accuracy loose is for Gadget-4 (not measured with --code tree)");
            if (!(restart_minutes >= 0.)) throw std::runtime_error("--restart-minutes takes 0 or more");
            if (!(soft > 0. && soft < 1.)) throw std::runtime_error("--softening with --code tree takes a fraction of the particle spacing between 0 and 1");
        }
        if (no_dark_energy && !de.lambda()) throw std::runtime_error("--no-dark-energy goes without --w0 and --wa");
        if (no_dark_energy && !built_in) throw std::runtime_error("--no-dark-energy goes with --code pm or tree");
        if (!de.lambda() && code == "gadget4")
            throw std::runtime_error("--w0 and --wa go with --code pm, tree or swift (Gadget-4 has the cosmological constant only)");
        if (!(de.w0 >= -3. && de.w0 <= -1. / 3) || !(de.w0 + de.wa >= -5. && de.w0 + de.wa <= -0.4))
            throw std::runtime_error("--w0 takes -3 to -1/3, and w0 + wa -5 to -0.4 (above it the dark energy would already "
                                     "slow the growth before the start, which the initial conditions leave out)");
        const double omega_de = no_dark_energy ? 0. : ol;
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
            if (code == "pm" && pm_factor != std::round(pm_factor))
                throw std::runtime_error("--pm-factor with --code pm takes 1, 2, 3 or 4 (whole mesh cells per particle spacing)");
        }
        if (rcut != 0. && !(rcut >= 3. && rcut <= 8.)) throw std::runtime_error("--rcut takes 3 to 8 mesh cells (0: the code's default)");
        const Tolerances* tol = nullptr;
        for (const auto& t : kTolerances)
            if (accuracy == t.name) tol = &t;
        if (!tol) throw std::runtime_error("--accuracy takes fast, standard, high or loose");
        if (accuracy == "loose") {
            if (code == "swift") throw std::runtime_error("--accuracy loose is for Gadget-4 (not measured with SWIFT)");
            if (!vm.count("softening")) soft = kSoftLoose;
        }
        if (code == "swift" && vm.count("timesplit")) throw std::runtime_error("--timesplit is a Gadget-4 option (SWIFT always splits)");
        if (code == "swift" && vm.count("ranks")) throw std::runtime_error("--ranks is for Gadget-4 (MPI); SWIFT takes --threads");
        // the CPUs, MPI tasks and nodes of this machine or batch job
        const int cpus = usable_threads();
        if (vm.count("nodes") && nodes < 1) throw std::runtime_error("--nodes takes 1 or more");
        if (code != "gadget4" && vm.count("nodes")) throw std::runtime_error("--nodes is for --code gadget4 (MPI)");
        if (!nodes) nodes = code == "gadget4" ? batch_job::nodes() : 1;
        if (vm.count("memory-gb") && !(memory_arg > 0)) throw std::runtime_error("--memory-gb takes a size in GB");
        if (resume && code == "swift") throw std::runtime_error("--continue is for --code gadget4, pm and tree (SWIFT: its own --restart)");
        // the folder is this run's own while it goes (a restart file of a run that is still going is no stopped run's)
        std::optional<runs::FolderHold> hold;
        if (std::error_code ec; plan) runs::refuse_running(folder);
        else if (fs::is_directory(folder, ec)) hold.emplace(folder, "lamina twin");
        // (the restart files do not hold the seed and sigma_8: twin.json has them)
        const auto same_field = [&](const fs::path& restart) {
            const auto t = read_json_file((restart.parent_path().parent_path() / "twin.json").string());
            if (const std::string other = other_field(t ? &*t : nullptr, seed, om, s8); !other.empty())
                throw std::runtime_error(restart.string() + " is of a run with other settings: " + other + " (delete it to start over)");
        };
        // the particle-mesh run's restart file: --continue takes its settings, and refuses other ones given with it
        const fs::path pm_restart = fs::absolute(folder) / "pm" / "restart.hdf5";
        PmRestart at;
        const bool stopped = code == "pm" && resume && fs::exists(pm_restart);   // else --continue: from the last snapshot
        if (stopped) {
            at = read_pm_restart(pm_restart);
            auto other = [&](const std::string& what) {
                return std::runtime_error(pm_restart.string() + " is of a run with other settings: " + what +
                                          " (delete it to start over)");
            };
            if (at.n != particles || std::abs(at.box - box) > 1e-5 * box)   // (the initial conditions hold the box to 6 digits)
                throw other(std::to_string(at.n) + "^3 particles in " + std::to_string(at.box) + " Mpc/h (--sim, --particles, --box)");
            same_field(pm_restart);
            if (vm.count("pm-steps") && pm_steps != at.steps) throw other("--pm-steps " + std::to_string(at.steps));
            if (pm_arg != "auto" && pm_mesh_size(pm_factor, particles) != at.mesh)
                throw other("--pm-factor " + std::to_string(at.mesh / particles));
            for (const auto& [name, given, had] : {std::tuple{"pm-a-lin", pm_a_lin, at.a_lin},
                                                   std::tuple{"pm-filter-a", pm_filter_a, at.a_filter},
                                                   std::tuple{"pm-offset", pm_offset, at.offset}})
                if (vm.count(name) && std::abs(given - had) > 1e-9) throw other(std::string("--") + name + " " + std::to_string(had));
            if (std::abs(at.omega_m - om) > 1e-9) throw other("--omega-m " + fmt_g(at.omega_m, 9));
            if (std::abs(at.omega_l - omega_de) > 1e-9 || !same_dark_energy(at.de, de))
                throw other("the dark energy (--w0 " + std::to_string(at.de.w0) + " --wa " + std::to_string(at.de.wa) +
                            (at.omega_l > 0 ? ")" : " --no-dark-energy)"));
            pm_steps = at.steps, pm_a_lin = at.a_lin, pm_filter_a = at.a_filter, pm_offset = at.offset;
            de = at.de;                      // (twin.json has it rounded)
        } else if (code == "pm" && !write_only && !ics_only && fs::exists(pm_restart)) {
            throw std::runtime_error("a stopped run's restart file is there (" + pm_restart.string() + "): --continue goes on "
                                     "from it; delete it to start over");
        }
        // the tree run's: the same
        const fs::path tree_restart = fs::absolute(folder) / "tree" / "restart.hdf5";
        TreeRestart tree_at;
        if (code == "tree" && resume) {
            if (!fs::exists(tree_restart))
                throw std::runtime_error("no " + tree_restart.string() + " to continue from (--code pm --continue goes on from the last snapshot)");
            tree_at = read_tree_restart(tree_restart);
            if (tree_at.particles != int64_t(particles) * particles * particles || std::abs(tree_at.box - box) > 1e-5 * box ||
                (vm.count("softening") && std::abs(tree_at.softening - soft) > 1e-9) || (pm_arg != "auto" && pm_mesh(pm_factor, particles) != tree_at.mesh))
                throw std::runtime_error(tree_restart.string() + " is of a run with other settings (delete it to start over)");
            same_field(tree_restart);
            if (vm.count("accuracy") && (tree_at.alpha != tol->force_acc || tree_at.eta != tol->int_acc || tree_at.max_step != tol->max_step))
                throw std::runtime_error(tree_restart.string() + " is of a run with another --accuracy (delete it to start over)");
            if (std::abs(tree_at.omega_m - om) > 1e-9)
                throw std::runtime_error(tree_restart.string() + " is of a run with other settings: --omega-m " + fmt_g(tree_at.omega_m, 9) + " (delete it to start over)");
            if (std::abs(tree_at.omega_l - omega_de) > 1e-9 || !same_dark_energy(tree_at.de, de))
                throw std::runtime_error(tree_restart.string() + " is of a run with other dark energy (--w0 " + std::to_string(tree_at.de.w0) + " --wa " +
                                         std::to_string(tree_at.de.wa) + (tree_at.omega_l > 0. ? ")" : " --no-dark-energy)"));
            soft = tree_at.softening;
            de = tree_at.de;
        } else if (code == "tree" && !write_only && !ics_only && fs::exists(tree_restart)) {
            throw std::runtime_error("a stopped run's restart file is there (" + tree_restart.string() + "): --continue goes on from it; delete it to start over");
        }
        const fs::path ranks_file = fs::absolute(folder) / "gadget4" / "ranks";
        int ranks_before = 0;
        if (resume && code == "gadget4") {
            std::ifstream rf(ranks_file);
            rf >> ranks_before;
        }
        if (!ranks) ranks = ranks_before > 0 ? ranks_before : batch_job::tasks() > 0 ? batch_job::tasks() : default_ranks(cpus);
        if (!threads) threads = cpus;
        if (resume && ranks_before > 0 && ranks != ranks_before)
            throw std::runtime_error("the restart files were written by " + std::to_string(ranks_before) +
                                     " ranks: Gadget-4 resumes only with the same number (--ranks " +
                                     std::to_string(ranks_before) + ")");
        const int ranks_per_node = (ranks + nodes - 1) / nodes;
        // Gadget-4 shares memory between at most 64 ranks; on more nodes than one, a node with more ranks is split
        // into islands of at most 64, each with its own listener rank (a single node needs none)
        const int listeners = nodes > 1 && ranks_per_node > 64 ? (ranks_per_node + 63) / 64 : 0;

        char num[64];
        auto g3 = [&](double v) { std::snprintf(num, sizeof num, "%.3g", v); return std::string(num); };
        auto f6 = [&](double v) { std::snprintf(num, sizeof num, "%.6g", v); return std::string(num); };
        auto f9 = [&](double v) { std::snprintf(num, sizeof num, "%.9g", v); return std::string(num); };   // (what --continue is given again)
        // the output redshifts, high to low
        std::vector<double> zs;
        if (!sim_dir.empty()) {
            const auto table = redshift_table(sim_dir);
            const std::vector<double> want = parse_list(snaps);
            std::string between;
            for (const auto& [s, z] : table) {
                const bool there = redshift_on_disk(sim_dir, "snapdir", s);
                if (want.empty() ? !there : std::find(want.begin(), want.end(), double(s)) == want.end()) continue;
                zs.push_back(z);
                if (!there && !redshift_on_disk(sim_dir, "groups", s)) between += (between.empty() ? "" : ", ") + std::to_string(s);
            }
            if (!between.empty()) say("lamina twin: not in " + sim_dir + ", redshift interpolated: snapshot " + between);
            if (zs.empty()) throw std::runtime_error("no snapshot redshifts found in " + sim_dir);
        } else {
            zs = parse_list(redshifts);
            if (zs.empty()) throw std::runtime_error("--redshifts takes one or more redshifts, comma separated");
        }
        for (double z : zs)
            if (!(z >= -0.99 && z < zstart))
                throw std::runtime_error("redshifts must lie between -0.99 and " + g3(zstart) + ", where the run starts");
        std::sort(zs.begin(), zs.end(), std::greater<double>());
        zs.erase(std::unique(zs.begin(), zs.end()), zs.end());
        if (stopped) {
            // (a stopped run that had itself gone on from a snapshot has the outputs after it)
            if (at.first_output > 0)
                zs.erase(std::remove_if(zs.begin(), zs.end(), [&](double z) { return 1. / (1. + z) <= at.a_start * (1. + kSameOutput); }), zs.end());
            std::vector<double> had;   // the stopped run's outputs, high z to low
            for (double a : at.out_a) had.push_back(1. / a - 1.);
            std::sort(had.begin(), had.end(), std::greater<double>());
            bool same = had.size() == zs.size();
            for (size_t i = 0; same && i < zs.size(); ++i) same = std::abs(had[i] - zs[i]) < kSameOutput * (1. + had[i]);
            if ((vm.count("redshifts") || vm.count("redshifts-of")) && !same)
                throw std::runtime_error(pm_restart.string() + " is of a run with other output redshifts (delete it to start over)");
            zs = had;
        }

        if (code == "tree" && resume) {
            std::vector<double> had;
            for (double a : tree_at.out_a) had.push_back(1. / a - 1.);
            std::sort(had.begin(), had.end(), std::greater<double>());
            bool same = had.size() == zs.size();
            for (size_t i = 0; same && i < zs.size(); ++i) same = std::abs(had[i] - zs[i]) < kSameOutput * (1. + had[i]);
            if ((vm.count("redshifts") || vm.count("redshifts-of")) && !same)
                throw std::runtime_error(tree_restart.string() + " is of a run with other output redshifts (delete it to start over)");
            zs = had;
        }

        const fs::path root = fs::absolute(folder);
        // --code pm --continue: from the last snapshot to the redshifts after it, with the steps and the mesh of the
        // run that made it (twin.json) unless given
        LastSnapshot last;
        std::optional<json::value> twin_json;
        if (stopped && at.first_output > 0) {   // the stopped run had gone on from this snapshot
            char name[64];
            std::snprintf(name, sizeof name, "snapshot_%03d.hdf5", at.first_output - 1);
            last.file = root / "output" / name, last.number = at.first_output - 1, last.a = at.a_start;
            zstart = 1. / at.a_ics - 1.;
            if (!fs::exists(last.file)) throw std::runtime_error("the run in " + pm_restart.string() + " began at " + last.file.string() + ", which is gone");
            twin_json = read_json_file((root / "twin.json").string());
        } else if (resume && code == "pm" && !stopped) {
            twin_json = read_json_file((root / "twin.json").string());
            if (const json::object* t = twin_json ? twin_json->if_object() : nullptr) {
                if (const json::value* v = t->if_contains("zstart"); v && !vm.count("zstart")) zstart = v->to_number<double>();
                if (const json::value* v = t->if_contains("pm_steps"); v && !vm.count("pm-steps")) pm_steps = v->to_number<int>();
                if (const json::value* v = t->if_contains("pm_factor"); v && !vm.count("pm-factor") && t->contains("pm_steps"))
                    pm_factor = v->to_number<double>(), pm_arg = "the twin's";
                if (const std::string other = other_field(&*twin_json, seed, om, s8); !other.empty())
                    throw std::runtime_error("the twin in " + root.string() + " was made with " + other + ": give the options it was made with");
            }
            last = last_snapshot(root / "output", box, double(particles) * particles * particles, om, omega_de, de);
            zs.erase(std::remove_if(zs.begin(), zs.end(), [&](double z) { return 1. / (1. + z) <= last.a * (1. + kSameOutput); }), zs.end());
            if (zs.empty())
                throw std::runtime_error("no output redshift after the last snapshot, " + last.file.string() + " (z = " +
                                         std::to_string(1. / last.a - 1.) + "): give later ones with --redshifts");
        }
        if (resume && code == "pm") {   // the snapshots in the form of the ones before them
            const auto own = twin_json ? twin_json : read_json_file((root / "twin.json").string());
            if (const json::object* t = own ? own->if_object() : nullptr)
                if (const json::value* v = t->if_contains("compact_snapshots"); v && v->is_bool() && !v->as_bool()) full_snapshots = true;
        }
        if (resume && code == "gadget4" && !fs::is_directory(root / "output" / "restartfiles"))
            throw std::runtime_error("no restart files in " + (root / "output" / "restartfiles").string() + " to continue from");
        // the settings are written once: a run that continues keeps them (Gadget-4 was compiled with its Config.sh)
        bool keep_settings = false;
        auto put = [&](const fs::path& p, const std::string& text) {
            if (!resume && !plan && !keep_settings) write_file(p, text);
        };
        // a twin and its mirror each keep a folder of their own: the second would overwrite the first's ICs and snapshots
        if (const auto old = read_json_file((root / "twin.json").string()); old && old->is_object()) {
            const auto* o = old->as_object().if_contains("inverted");
            if ((o && o->is_bool() && o->as_bool()) != invert)
                throw std::runtime_error(root.string() + " holds " + (invert ? "a twin that is not inverted" : "an inverted twin (--invert)") +
                                         ": give the " + (invert ? "mirror" : "twin") + " a folder of its own");
        }
        // (as lamina zoom: a finished run is not written over, unless --reuse-ics asks for the same twin once more)
        std::string there;
        if (std::error_code ec; !resume && !plan && fs::is_directory(root / "output", ec))
            for (const auto& e : fs::directory_iterator(root / "output", ec))
                if (snapshot_name(e.path())) there = e.path().filename().string();
        if (!there.empty() && !ics_only && !reuse_ics)
            throw std::runtime_error(root.string() + " holds a twin's snapshots already (output/" + there + "): give the new one another folder, or delete them" +
                                     (code == "pm" || (code == "gadget4" && fs::is_directory(root / "output" / "restartfiles")) ? "; --continue goes on with a run that stopped" : "") +
                                     "; --reuse-ics runs it again from its own initial conditions and replaces them");
        const bool stopped_one = fs::exists(pm_restart) || fs::exists(tree_restart) || fs::is_directory(root / "output" / "restartfiles");
        if (!resume && !plan && (!there.empty() || (ics_only && stopped_one))) {       // the same twin only
            const auto own = read_json_file((root / "twin.json").string());
            const json::object* t = own ? own->if_object() : nullptr;
            auto same = [&](const char* k, double v, double digits = 0) {
                const json::value* had = t ? t->if_contains(k) : nullptr;
                return had && had->is_number() && std::abs(had->to_number<double>() - v) <= digits * std::abs(v);
            };
            const json::value* tr = t ? t->if_contains("transfer") : nullptr;
            // (twin.json has w0 and wa only where they are not the cosmological constant's; the initial conditions are the same
            // for any dark energy, but not for another matter density or sigma_8)
            const json::value* c = t ? t->if_contains("cosmology") : nullptr;
            auto had = [&](const char* k, double none) {
                const json::value* v = c && c->is_object() ? c->as_object().if_contains(k) : nullptr;
                return v && v->is_number() ? v->to_number<double>() : none;
            };
            const bool same_universe = std::abs(had("Omega_m", kOm) - om) < 1e-6 && std::abs(had("sigma_8", kS8) - s8) < 1e-6 &&
                                       (ics_only || (same_dark_energy({had("w0", -1.), had("wa", 0.)}, de) && std::abs(had("Omega_L", kOl) - omega_de) < 1e-5));
            if ((t || ics_only) && !(same("box_mpc_h", box, 1e-5) && same("seed", double(seed)) && same("particles", particles) && same("zstart", zstart, 1e-5) && same("lpt_order", lpt) &&
                                     same_universe && (!tr || *tr == json::string(transfer))))
                throw std::runtime_error(root.string() + " holds a run of another twin (twin.json): give the options it was made with (--sim, --box, --seed, "
                                         "--particles, --zstart, --lpt, --transfer, --omega-m, --sigma-8, --w0, --wa, --no-dark-energy), or another folder");
            keep_settings = ics_only;          // (its own initial conditions once more: its settings stay as they are)
        }
        if (!plan && !hold) fs::create_directories(root), hold.emplace(root.string(), "lamina twin");
        if (!plan)
            for (const std::string& d : {std::string("ics"), keep_settings ? std::string("ics") : code, std::string("output")}) fs::create_directories(root / d);
        const fs::path ics = root / "ics" / "ics.hdf5";
        const double spacing = box / particles;
        const double n3 = double(particles) * particles * particles;
        // the memory planned for: given, or this machine's (a batch job's limit on this node, times its nodes)
        const double ram = memory_arg > 0 ? memory_arg : physical_ram_gb() * nodes;
        const char* ram_whose = memory_arg > 0 ? "the " : batch_job::in_slurm() ? (nodes > 1 ? "this job's nodes' " : "this job's ")
                                                                                : "this computer's ";
        const int mem_ranks = code == "gadget4" ? ranks : 1;
        if (code == "pm") {
            pm_factor = stopped ? double(at.mesh) / particles : pm_arg == "auto" ? pm_mesh_factor(particles, ram) : pm_factor;
        } else if (code == "tree") {
            if (resume) {
                pm_factor = double(tree_at.mesh) / particles;
            } else if (pm_arg == "auto") {   // 2x: the tree reaches 3.1 particle spacings
                pm_factor = 1.;
                for (double fct : {2., 1.5})
                    if (ram <= 0 || treepm_memory_gb(n3, pm_mesh(fct, particles)) <= 0.75 * ram) {
                        pm_factor = fct;
                        break;
                    }
            }
        } else if (pm_arg == "auto") {
            // 2x when even the worst case leaves a quarter of the memory free, 1.5x when the likely use does at least
            // 15%, else 1x. (The 624^3 TNG300 twin on a 64 GB Mac: 1.5x.)
            pm_factor = 1.;
            if (ram > 0 && memory_gb(n3, pm_mesh(2., particles), mem_ranks).worst <= 0.75 * ram)
                pm_factor = 2.;
            else if (ram > 0 && memory_gb(n3, pm_mesh(1.5, particles), mem_ranks).likely <= 0.85 * ram)
                pm_factor = 1.5;
        }
        const int pm = code == "pm" ? pm_mesh_size(pm_factor, particles) : pm_mesh(pm_factor, particles);
        if (code == "tree" && TreePm::Params{}.rcut * TreePm::Params{}.asmth > 0.25 * pm)
            throw std::runtime_error("too few particles for the tree code: choose more");

        std::ostringstream conf;
        conf << "# written by lamina twin: " << sim << " on a " << particles << "^3 lattice"
             << (invert ? ", the initial field's sign flipped (--invert)" : "") << "\n[setup]\nGridRes = " << particles << "\nBoxLength = " << f6(box) << "\nzstart = " << f6(zstart)
             << "\nLPTorder = " << lpt << "\nDoBaryons = no\nDoBaryonVrel = no\nDoFixing = no\nDoInversion = " << (invert ? "yes" : "no") << "\nParticleLoad = sc\n\n"
             << "[cosmology]\nParameterSet = none\nOmega_m = " << f9(om) << "\nOmega_b = " << kOb << "\nOmega_L = " << f9(ol)
             << "\nH0 = " << 100 * kH << "\nn_s = " << kNs << "\nsigma_8 = " << f9(s8)
             << "\nTcmb = 2.7255\nm_nu1 = 0.0\nN_ur = 3.046\nZeroRadiation = true\ntransfer = " << transfer << "\n"
             // CLASS's z = 0 transfer function scaled back to zstart with the linear growth (the N-body convention);
             // monofonIC's HDF5 output also stops without it when the transfer is CLASS
             << "ztarget = 0\n\n"
             << "[random]\ngenerator = NGENIC\nseed = " << seed << "\n\n[execution]\nNumThreads = " << threads << "\n\n"
             << "[output]\nformat = gadget_hdf5\nfilename = " << ics.string() << "\nUseLongids = "
             << (n3 >= 4294967295. ? "true" : "false") << "\n";
        if (!resume && !plan) write_file(root / "ics" / "monofonic.conf", conf.str());

        const double eps = soft * spacing;
        const MemoryEstimate mem = code == "pm"   ? MemoryEstimate{pm_memory_gb(n3, pm, threads), pm_memory_gb(n3, pm, threads)}
                                   : code == "tree" ? MemoryEstimate{treepm_memory_gb(n3, pm), treepm_memory_gb(n3, pm)}
                                                : memory_gb(n3, pm, mem_ranks);
        const double need_gb = mem.likely;
        std::string runline;
        // (run_twin.sh from an AppImage: this program's path there is gone once the app closes)
        const std::string own = in_appimage() ? "\"$LAMINA\"" : "";
        const std::vector<std::string> launch = code == "gadget4" ? mpi_launch(launcher, ranks) : std::vector<std::string>();
        const std::string launch_text = shell_join(launch);
        if (code == "gadget4") {
            std::ostringstream outs;
            for (double z : zs) outs << f6(1. / (1. + z)) << "\n";   // z descending = ascending a, as Gadget-4 reads them
            put(root / "gadget4" / "outputs.txt", outs.str());
            // Gadget-4's MaxMemSize is per rank (MB), reserved at the start (pages are used only when touched): the
            // worst-case estimate without the fixed part, with 30% headroom, at least 2000
            const long maxmem = std::max(2000L, long(1.3 * (mem.worst - 0.35 * mem_ranks) * 1024. / ranks));
            std::ostringstream par;
            // paths relative to the twin folder, where run_twin.sh and lamina twin start Gadget-4: its parameter
            // reader keeps a value only up to the first space, so absolute paths broke in folders like "Samsung T7"
            par << "% written by lamina twin: Gadget-4, dark matter only, units Mpc/h (monofonIC's)\n"
                << "% paths are relative to the twin folder: start Gadget-4 there (continue a stopped run with\n"
                << "% '" << launch_text << " Gadget4 gadget4/param.txt 1', or 'lamina twin <folder> --continue')\n"
                << "InitCondFile ics/ics\nOutputDir output"
                << "\nSnapshotFileBase snapshot\nOutputListFilename gadget4/outputs.txt"
                << "\nICFormat 3\nSnapFormat 3\nTimeLimitCPU 1e9\nCpuTimeBetRestartFile 7200\nMaxMemSize " << maxmem << "\n"
                << "TimeBegin " << f6(1. / (1. + zstart)) << "\nTimeMax " << (zs.back() < 0 ? f6(1. / (1. + zs.back())) : "1.0") << "\nComovingIntegrationOn 1\n"
                << "Omega0 " << f9(om) << "\nOmegaLambda " << f9(ol) << "\nOmegaBaryon " << kOb << "\nHubbleParam " << kH << "\nHubble 100.0\n"
                << "BoxSize " << f6(box) << "\nOutputListOn 1\nTimeBetSnapshot 0\nTimeOfFirstSnapshot 0\nTimeBetStatistics 0.05\n"
                << "NumFilesPerSnapshot 1\nMaxFilesWithConcurrentIO 1\nErrTolIntAccuracy " << tol->int_acc << "\nCourantFac 0.3\n"
                << "MaxSizeTimestep " << tol->max_step << "\nMinSizeTimestep 0.0\nTypeOfOpeningCriterion 1\nErrTolTheta 0.75\nErrTolThetaMax 1.0\n"
                << "ErrTolForceAcc " << tol->force_acc << "\nTopNodeFactor 3.0\nActivePartFracForNewDomainDecomp 0.01\n"
                << (timesplit == "off" ? "ActivePartFracForPMinsteadOfEwald 0.05\n" : "") << "DesNumNgb 64\n"
                << "MaxNumNgbDeviation 1\nUnitLength_in_cm 3.085678e24\nUnitMass_in_g 1.989e43\nUnitVelocity_in_cm_per_s 1e5\n"
                << "GravityConstantInternal 0\nSofteningComovingClass0 " << f6(eps) << "\nSofteningMaxPhysClass0 " << f6(eps) << "\n";
            for (int t = 0; t < 6; ++t) par << "SofteningClassOfPartType" << t << " 0\n";
            par << "ArtBulkViscConst 1.0\nMinEgySpec 0\nInitGasTemp 0\n";
            put(root / "gadget4" / "param.txt", par.str());
            put(root / "gadget4" / "Config.sh",
                       "# Gadget-4 compile options for lamina twin runs (copy over Gadget-4's Config.sh, then make)\n"
                       "PERIODIC\nSELFGRAVITY\nNTYPES=6\nNSOFTCLASSES=1\nPMGRID=" + std::to_string(pm) + "\n" +
                       (rcut > 0 ? "RCUT=" + f6(rcut) + "\n" : "") +
                       // off: the long-range (mesh) force on the largest step and the short-range tree force on each
                       // particle's own step; on: both summed every step (the tree takes the whole force on small steps)
                       (timesplit == "off" ? "TREEPM_NOTIMESPLIT\n" : "") + "RANDOMIZE_DOMAINCENTER\n" +
                       (listeners ? "# " + std::to_string(ranks_per_node) + " ranks a node on " + std::to_string(nodes) +
                                        " nodes: islands of at most 64 ranks, one listener each\nNUMBER_OF_MPI_LISTENERS_PER_NODE=" +
                                        std::to_string(listeners) + "\n"
                                  : std::string()) +
                       std::string(n3 >= 4294967295. ? "IDS_64BIT\n" : "") +
                       "# Gadget-4 writes each output at the nearest point of its largest-timestep grid (a = 0.5 came out as\n"
                       "# 0.496): read the snapshot's Header/Time. Uncomment for outputs at the exact times (not tested here):\n"
                       "#OUTPUT_NON_SYNCHRONIZED_ALLOWED\n");
            runline = "\"${hold[@]}\" " + launch_text + " " + shell_quote(gadget) + " gadget4/param.txt > gadget4/run.log 2>&1\n"
                      "# to continue a run stopped at a time limit: " + launch_text + " " + shell_quote(gadget) +
                      " gadget4/param.txt 1\n";
#if defined(__APPLE__)
            runline = std::string(kOmpiShmemNote) + "\nexport OMPI_MCA_shmem=\"${OMPI_MCA_shmem:-posix}\"\n" + runline;
#endif
        } else if (built_in) {
            // built in: the same command again, keeping the ICs run_twin.sh has just made (from the twin folder)
            auto quote = [](const std::string& a) {
                std::string q = "'";
                for (char c : a) q += c == '\'' ? std::string("'\\''") : std::string(1, c);
                return q + "'";
            };
            runline = (own.empty() ? quote(self_exe_path()) : own) + " twin";
            bool folder_done = false;
            for (int i = 1; i < argc; ++i) {
                const std::string a = argv[i];
                if (a == "--write-only" || a == "--ics-only" || a == "--reuse-ics") continue;
                if (a == "--check" || a == "--check-grid") { ++i; continue; }
                if (a.rfind("--check=", 0) == 0 || a.rfind("--check-grid=", 0) == 0) continue;
                if (!folder_done && a == folder) { runline += " ."; folder_done = true; continue; }
                bool path = false;                   // (as they are from any folder: this command starts in the twin's own)
                for (const auto& [name, value] : {std::pair<std::string, const std::string&>{"--monofonic", monofonic}, {"--redshifts-of", sim_dir}})
                    if (a == name || a.rfind(name + "=", 0) == 0) {
                        runline += " " + quote(name) + " " + quote(value);
                        i += a == name;
                        path = true;
                    }
                if (path) continue;
                runline += " " + quote(a);
            }
            runline += " --reuse-ics > " + code + "/twin.log 2>&1\n# to go on with a stopped run: the same command with --continue for "
                       "--reuse-ics\n";
        } else {
            std::ostringstream outs;
            outs << "# Redshift\n";
            for (double z : zs) outs << f6(z) << "\n";
            put(root / "swift" / "outputs.txt", outs.str());
            // internal units h-free (SWIFT's convention: cleanup_h_factors converts monofonIC's Mpc/h ICs); snapshots
            // in Mpc/h and 1e10 Msun/h like Gadget-4's, so the PS-DTFE flags are the same
            std::ostringstream y;
            y << "# written by lamina twin: SWIFT, dark matter only; run with --cosmology --self-gravity\n"
              << "InternalUnitSystem:\n  UnitMass_in_cgs: 1.98841e43\n  UnitLength_in_cgs: 3.08567758e24\n"
              << "  UnitVelocity_in_cgs: 1e5\n  UnitCurrent_in_cgs: 1\n  UnitTemp_in_cgs: 1\n"
              << "Cosmology:\n  Omega_cdm: " << f9(om - kOb) << "\n  Omega_b: " << kOb << "\n  Omega_lambda: " << f9(ol)
              << (de.lambda() ? std::string() : "\n  w_0: " + f6(de.w0) + "\n  w_a: " + f6(de.wa))
              << "\n  h: " << kH << "\n  a_begin: " << f6(1. / (1. + zstart)) << "\n  a_end: " << (zs.back() < 0 ? f6(1. / (1. + zs.back())) : "1.0") << "\n"
              << "TimeIntegration:\n  dt_min: 1e-10\n  dt_max: " << tol->max_step << "\n"
              << "Gravity:\n  eta: " << tol->int_acc << "\n  MAC: adaptive\n  theta_cr: 0.7\n  epsilon_fmm: " << tol->fmm_eps
              << "\n  comoving_DM_softening: " << f6(eps / kH) << "\n  max_physical_DM_softening: " << f6(eps / kH)
              << "\n  mesh_side_length: " << pm << "\n" << (rcut > 0 ? "  r_cut_max: " + f6(rcut) + "\n" : "")
              // paths relative to <folder>/swift, where SWIFT runs (as in param.txt for Gadget-4)
              << "Snapshots:\n  subdir: ../output\n  basename: snapshot\n  output_list_on: 1\n"
              << "  output_list: outputs.txt\n"
              << "  UnitMass_in_cgs: " << f6(1.98841e43 / kH) << "\n  UnitLength_in_cgs: " << f6(3.08567758e24 / kH)
              << "\n  UnitVelocity_in_cgs: 1e5\n  UnitCurrent_in_cgs: 1\n  UnitTemp_in_cgs: 1\n"
              << "Statistics:\n  delta_time: 1.05\n  scale_factor_first: " << f6(1.001 / (1. + zstart)) << "\n"
              << "Scheduler:\n  max_top_level_cells: " << std::max(4, std::min(16, particles / 8)) << "\n"
              << "Restarts:\n  delta_hours: 2.0\n"
              << "InitialConditions:\n  file_name: ../ics/ics.hdf5\n  periodic: 1\n  cleanup_h_factors: 1\n"
              << "  cleanup_velocity_factors: 1\n";
            put(root / "swift" / "params.yml", y.str());
            runline = "(cd swift && \"${hold[@]}\" '" + swift + "' --cosmology --self-gravity --threads=" + std::to_string(threads) +
                      " params.yml > run.log 2>&1)\n";
        }

        // the twin with other dark energy starts from the Lambda twin's initial conditions (its 'sigma_8' is theirs):
        // the clustering it reaches
        const bool lambda_twin = de.lambda() && !no_dark_energy;
        const double d_lambda = growth_d(1., om, ol);
        const double s8_today = s8 * growth_d(1., om, omega_de, de) / d_lambda;

        std::ostringstream js;
        js << "{\n  \"made_by\": \"lamina twin\",\n  \"sim\": \"" << sim << "\",\n  \"box_mpc_h\": " << f6(box)
           << ",\n  \"seed\": " << seed << ",\n  \"particles\": " << particles << ",\n  \"zstart\": " << f6(zstart)
           << ",\n  \"inverted\": " << (invert ? "true" : "false") << ",\n  \"lpt_order\": " << lpt << ",\n  \"transfer\": \"" << transfer << "\",\n  \"code\": \"" << code
           << "\",\n  \"pm_mesh\": " << pm << ",\n  \"pm_factor\": " << f6(pm_factor) << ",\n  \"rcut\": " << f6(code == "tree" ? TreePm::Params{}.rcut * TreePm::Params{}.asmth : rcut)
           << ",\n  \"timesplit\": \"" << (code == "gadget4" ? timesplit : "on") << "\",\n  \"accuracy\": \"" << accuracy << "\",\n  \"softening\": " << f6(soft) << ",\n"
           << (code == "pm" ? "  \"pm_steps\": " + std::to_string(pm_steps) +
                                  ",\n  \"pm_filter_a\": " + f6(pm_filter_a) +
                                  ",\n  \"pm_offset\": " + f6(pm_offset) + ",\n  \"compact_snapshots\": " +
                                  (full_snapshots ? "false" : "true") + ",\n" : std::string())
           << "  \"cosmology\": {\"Omega_m\": " << f9(om) << ", \"Omega_b\": " << kOb << ", \"Omega_L\": " << f9(omega_de)
           << ", \"h\": " << kH << ", \"sigma_8\": " << f9(s8) << ", \"n_s\": " << kNs
           << (lambda_twin ? std::string() : ", \"w0\": " + f9(de.w0) + ", \"wa\": " + f9(de.wa) +
                                                 ", \"sigma_8_run\": " + f6(s8_today)) << "},\n"
           << "  \"lattice\": {\"ids\": \"(i n + j) n + k\", \"tiles\": 1},\n  \"length_unit\": \"Mpc/h\",\n"
           << "  \"redshifts\": [";
        for (size_t i = 0; i < zs.size(); ++i) js << (i ? ", " : "") << f9(zs[i]);
        js << "],\n  \"ps_dtfe\": \"--periodic --mpc-unit 1 --ps-elements quadratic --ps-lattice-ids --ps-lagrangian-input ics/ics.hdf5\"\n}\n";
        put(root / "twin.json", js.str());
        const json::object asked = json::parse(js.str()).as_object();

        std::ostringstream sh;
        // (in braces: bash reads all of it first, and 'lamina twin' writes this file again while it runs)
        sh << "#!/usr/bin/env bash\n# written by lamina twin\nset -e\n{\n";
        if (!own.empty() && code != "gadget4")          // (before anything is made)
            sh << ": \"${LAMINA:?set LAMINA to a lamina program outside the AppImage}\"\n"
                  "LAMINA=$(command -v -- \"$LAMINA\") || { echo 'run_twin.sh: LAMINA is no program' >&2; exit 1; }\n"
                  "case $LAMINA in /*) ;; *) LAMINA=$PWD/$LAMINA ;; esac\n";
        sh << "cd '" << root.string() << "'\n'" << monofonic << "' ics/monofonic.conf > ics/monofonic.log 2>&1\n";
        if (code == "swift") sh << (own.empty() ? "'" + self_exe_path() + "'" : own) << " twin --swift-ics ics/ics.hdf5   # SWIFT reads per-particle masses\n";
        if (!built_in)                       // (lamina's own codes hold the folder themselves)
            sh << "hold=(); [ ! -x " << shell_quote(self_exe_path()) << " ] || hold=(" << shell_quote(self_exe_path()) << " twin " << shell_quote(root.string())
               << " --hold)   # no second run starts in this folder meanwhile\n";
        sh << runline << "exit 0\n}\n";
        put(root / "run_twin.sh", sh.str());
        if (!resume && !plan) fs::permissions(root / "run_twin.sh", fs::perms::owner_exec, fs::perm_options::add);

        if (!plan) say(version_line());
        const std::string twin_of = "lamina twin: " + std::string(invert ? "the mirror universe of " : "") + sim + " (box " + f6(box) + " Mpc/h, seed " +
                                    std::to_string(seed) + ")",
                          outputs = std::to_string(zs.size()) + (zs.size() == 1 ? " output at z = " + f6(zs.back()) : " outputs from z = " + f6(zs.front()) + " to " + f6(zs.back())),
                          steps = code == "pm" ? std::to_string(pm_steps) + " steps" : accuracy + " accuracy";
        say(twin_of + ", " + std::to_string(particles) + "^3 particles, " + outputs + "; " + code + ", " + steps +
                (plan ? std::string() : "; in " + root.string()),
            twin_of + " on a " +
            std::to_string(particles) + "^3 lattice, spacing " + f6(spacing) + " Mpc/h, " + outputs + "; from " +
            (last.number >= 0 ? last.file.filename().string() + " (z = " + f6(1. / last.a - 1.) + "), "
                              : "z = " + f6(zstart) + " (LPT order " + std::to_string(lpt) + "), ") + code + ", " + steps + (plan ? std::string() : "; settings in " + root.string()));
        // the disk: the snapshots still to come, the initial conditions (monofonIC's 28 bytes a particle, and with --code
        // pm the smaller copy that replaces them) and the restart files of lamina's own codes
        const double snap_gb = (code == "pm" ? pm_snapshot_bytes(!full_snapshots) : code == "tree" ? 28. : 32.) * n3 / 1e9;
        const std::string ics_form = twin_ics::form_for(code, full_snapshots);
        const std::string ics_there = resume || reuse_ics || write_only ? "" : twin_ics::made_earlier(root, asked, ics_form);     // (run_twin.sh makes them)
        const bool make_ics = !resume && ics_there.empty() && !(reuse_ics && fs::exists(ics));
        const bool shrinks = code == "pm" && !full_snapshots && !write_only;   // (run_twin.sh keeps monofonIC's own file)
        const double ics_gb = make_ics ? (28. + (shrinks ? pm_snapshot_bytes(true) : 0.)) * n3 / 1e9 : shrinks && ics_there == twin_ics::kPlain ? pm_snapshot_bytes(true) * n3 / 1e9 : 0.;
        const double kept_gb = make_ics ? (shrinks ? pm_snapshot_bytes(true) : 28.) * n3 / 1e9 : 0.;
        const bool going_on = stopped || (code == "tree" && resume);   // from this scale factor
        const double from_a = stopped ? at.a : tree_at.a;
        const long to_come = going_on ? std::count_if(zs.begin(), zs.end(), [&](double z) { return 1. / (1. + z) > from_a * (1. + 1e-7); }) : long(zs.size());
        const bool restarts = built_in && !ics_only && (restart_minutes > 0 || (code == "tree" && to_come > 1));   // (tree: one with each output)
        const double restart_gb = (code == "tree" ? 56e-9 : 24e-9) * n3;
        const double disk_gb = std::max(ics_gb, kept_gb + (ics_only ? 0. : double(to_come) * snap_gb + (restarts && !going_on ? restart_gb : 0.)));
        // the memory: the larger of the initial conditions' (made on one node) and the run's own
        const double ics_need_gb = make_ics || (ics_only && ics_there.empty()) ? monofonic_memory_gb(n3) : 0., run_need_gb = ics_only ? 0. : need_gb;
        const double most_gb = std::max(ics_need_gb, run_need_gb);
        if (!ics_only || ics_there.empty())
            say(plan_lines::memory(most_gb, ram, ram_whose) + "; disk: " + g3(disk_gb) +
                (going_on ? " GB still to be written" : " GB in all") + (ics_only ? "" : ", " + g3(snap_gb) + " GB a snapshot"));
        auto work = times::simulation(code == "pm" ? "pm, " + std::to_string(pm_steps) + " steps" : code + ", " + accuracy + " accuracy",
                                      n3, code == "pm" || code == "tree" ? pm : 0, zs.back());
        if (!resume && !ics_only)
            if (const auto t = times::expect(work)) say("  time: " + times::about(*t));
        if (!ics_only) say(plan_lines::mesh(pm, pm_factor));
        if (!ics_there.empty()) say("  initial conditions: made earlier");
        if (own_universe) {
            auto universe = [&](const auto& digits) {
                return "  Omega_m = " + f6(om) + ", sigma_8 = " + f6(s8) + (vm.count("zstart") ? "" : "; starts at z = " + digits(zstart) + ", as far grown as usual at z = 127");
            };
            say(universe(g3), universe(f6));
            for (double z : zs) {   // the usual twin's epoch with the same sigma_8
                const double al = lambda_a_of_growth(s8 * growth_d(1. / (1. + z), om, omega_de, de) / d_lambda / kS8 * growth_d(1., kOm, kOl), kOm);
                auto line = [&](const auto& digits) {
                    return "  z = " + f6(z) + (al > 0 ? ": sigma_8 as in the usual twin at z = " + digits(std::round(1e8 * (1. / al - 1.)) / 1e8) : std::string(": a larger sigma_8 than the usual twin ever reaches"));
                };
                say(plan ? line(g3) : "", line(f6));
            }
        }
        if (!lambda_twin) {
            auto dark = [&](const auto& digits) {
                return "  dark energy: " + (no_dark_energy ? "none (H today " + digits(100 * kH * std::sqrt(om)) + " km/s/Mpc)" : "w0 = " + f6(de.w0) + ", wa = " + f6(de.wa)) +
                       "; sigma_8 today " + digits(s8_today) + " (" + digits(s8) + " in LCDM)";
            };
            say(dark(g3), dark(f6));
            for (double z : zs) {   // the Lambda twin's epoch with the same linear growth, to compare at equal clustering
                const double al = lambda_a_of_growth(growth_d(1. / (1. + z), om, omega_de, de), om);
                auto line = [&](const auto& digits) {
                    return "  z = " + f6(z) + (al > 0 ? ": growth as in LCDM at z = " + digits(1. / al - 1.) : std::string(": more growth than LCDM ever reaches"));
                };
                say(plan ? line(g3) : "", line(f6));
            }
        }
        if (code == "pm" && zs.back() < -0.67)
            say("  NOTE: below z = -0.67 the halos dissolve: use only the voids");      // (they shrink below the mesh, whose cells grow with the box)
        if (code == "gadget4")
            say("  Gadget-4: " + std::to_string(ranks) + " MPI ranks" + (nodes > 1 ? " on " + std::to_string(nodes) + " nodes" : "") +
                (listeners ? " (" + std::to_string(listeners) + " listener ranks a node)" : "") + ", started with '" +
                launch_text + "'");
        const bool ics_too_large = ics_need_gb > 0.9 * ram / nodes, too_large = ram > 0 && (ics_too_large || run_need_gb > 0.9 * ram);
        if (too_large)
            say(std::string("  WARNING: more than ") + ram_whose + "memory: lower --particles" + (ics_too_large ? "" : " or --pm-factor") +
                (batch_job::in_slurm() && memory_arg <= 0 ? ", or ask for more memory (--mem)" : ""));
        else if (const std::string w = nodes == 1 && memory_arg <= 0 ? plan_lines::little_free(most_gb) : ""; !w.empty())
            say(w);
        if (code == "pm" && pm_factor < 2 && !ics_only && !too_large && (plan || pm_arg == "auto")) say(plan_lines::kCoarse);
        {
            const double free_gb = disk_free_bytes(nearest_folder(root.string())) / 1e9;
            if (free_gb > 0. && disk_gb > free_gb && !write_only)
                say("  WARNING: only " + g3(free_gb) + " GB free on that disk: " +
                    (going_on ? "make room" : ics_only ? "fewer --particles or another folder" : "fewer --redshifts or another folder"));
        }
        if (code == "gadget4" && ranks > cpus * nodes)
            say("  WARNING: " + std::to_string(ranks) + " ranks on " + std::to_string(cpus * nodes) +
                " CPUs: Gadget-4 slows down a lot when ranks share CPUs");
        if (code == "gadget4" && batch_job::tasks() > 0 && ranks > batch_job::tasks())
            say("  WARNING: this job has " + std::to_string(batch_job::tasks()) + " MPI tasks (--ntasks): srun starts no more");
        if (write_only || plan) return 0;
        if (!ics_only) mind_the_power(say);

        if (code == "gadget4" && !ics_only) {   // Open MPI's shared memory for Gadget-4 (kOmpiShmemNote)
            const char* shm_prefix = std::getenv("LAMINA_OMPI_SHM_PREFIX");
            const bool test_prefix = shm_prefix && *shm_prefix;
#if defined(__APPLE__)
            const bool posix_shm = !std::getenv("OMPI_MCA_shmem");   // a value already set is kept
#else
            const bool posix_shm = test_prefix && !std::getenv("OMPI_MCA_shmem");
#endif
            if (posix_shm) {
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
        }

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
            while (c.read_line(line)) std::fputs(line.c_str(), lf);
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
        const auto t0 = std::chrono::steady_clock::now();
        work.engine = "CPU";
        fs::current_path(root);
        bool fresh_ics = false;   // made by this run (kept ones, --reuse-ics, may be another twin's by a link: left alone)
        if (resume)
            say("  continuing from " + (code == "tree" ? tree_restart : code != "pm" ? root / "output" / "restartfiles" : stopped ? pm_restart : last.file).string());
        else if (reuse_ics && fs::exists(ics))
            say("  keeping " + ics.string());
        else if (ics_there.empty())
            fs::remove(twin_ics::mark_of(root)), run_logged({monofonic, (root / "ics" / "monofonic.conf").string()}, root / "ics" / "monofonic.log", "monofonIC"), fresh_ics = true;
        if (!resume && !fs::exists(ics)) throw std::runtime_error("monofonIC wrote no " + ics.string());
        if (const auto inv = ics_inverted(ics.string()); !resume && inv && *inv != invert)
            throw std::runtime_error(ics.string() + " holds the " + (*inv ? "inverted" : "uninverted") + " field: run without --reuse-ics" +
                                     (*inv ? ", or with --invert" : ""));
        if (const auto m = h5_attr(ics.string(), "Header", "Omega0"); !resume && m && !m->empty() && m->at(0) > 0. && std::abs(m->at(0) - om) > 1e-5)
            throw std::runtime_error(ics.string() + " is of Omega_m = " + f6(m->at(0)) + ": run without --reuse-ics, or with --omega-m " + f6(m->at(0)));
        if (const auto z = h5_attr(ics.string(), "Header", "Redshift"); !resume && z && !z->empty() && std::abs((1. + z->at(0)) / (1. + zstart) - 1.) > 1e-4)
            throw std::runtime_error(ics.string() + " starts at z = " + f6(z->at(0)) + ", not " + f6(zstart) + ": run without --reuse-ics, or with --zstart " + f6(z->at(0)));
        const bool own_ics = fresh_ics || !ics_there.empty();
        if (code == "pm" && !full_snapshots && (fresh_ics || ics_there == twin_ics::kPlain)) compact_ics(ics, say);
        if (own_ics) twin_ics::mark(root, asked, code == "swift" ? twin_ics::kPlain : ics_form);
        if (!resume && !check.empty() && seed_check(ics.string(), check, ng, invert) <= 0.9)
            throw std::runtime_error("the twin's initial field does not match TNG's: the N-body run not started");
        if (code == "swift" && !resume) add_swift_fields(ics.string());
        if (code == "swift" && own_ics) twin_ics::mark(root, asked, ics_form);
        if (ics_only) return 0;
        if (!resume) set_aside(root / "output", say);
        if (code == "gadget4") {
            // stop with restart files before the batch job's time limit (Gadget-4 re-reads TimeLimitCPU on a restart)
            const double left = batch_job::seconds_left();
            const double limit = time_limit_cpu(left, 60. * time_reserve);
            char lim[32];
            std::snprintf(lim, sizeof lim, "%.0f", limit);
            set_param(root / "gadget4" / "param.txt", "TimeLimitCPU", lim);
            if (left > 0)
                say("  the job ends in " + g3(left / 3600.) + " h: Gadget-4 stops after " + g3(0.85 * limit / 3600.) +
                    " h with restart files ('lamina twin " + folder + " --continue' resumes it)");
            std::error_code ec;
            const fs::path cont = root / "output" / "cont";   // Gadget-4's mark of a stop at the time limit
            fs::remove(cont, ec);
            write_file(ranks_file, std::to_string(ranks) + "\n");
            std::vector<std::string> cmd = launch;
            cmd.push_back(gadget);
            cmd.push_back((root / "gadget4" / "param.txt").string());
            if (resume) cmd.push_back("1");
            fs::path log = root / "gadget4" / "run.log";
            for (int k = 1; resume; ++k)   // each continuation its own log: run-continue-1.log, -2, ...
                if (!fs::exists(log = root / "gadget4" / ("run-continue-" + std::to_string(k) + ".log"))) break;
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
            if (fs::exists(cont)) {
                say("lamina twin: Gadget-4 stopped at the time limit with restart files; continue with 'lamina twin " +
                    folder + " --continue' (same options)");
                return kExitTimeLimit;
            }
        }
        else if (code == "pm") {
            PmRun pr;
            pr.ics = ics;
            pr.outdir = root / "output";
            pr.compact = !full_snapshots;
            pr.omega_m = om, pr.omega_l = omega_de;
            pr.de = de;
            if (!lambda_twin || own_universe) pr.sigma8 = s8_today;
            pr.mesh = pm;
            pr.steps = pm_steps;
            pr.a_lin = pm_a_lin;
            pr.a_filter = pm_filter_a;
            pr.offset = pm_offset;
            for (double z : zs) pr.out_a.push_back(1. / (1. + z));
            std::sort(pr.out_a.begin(), pr.out_a.end());
            if (stopped) pr.out_a = at.out_a;
            pr.threads = threads;
            pr.memory_gb = std::max(0., memory_arg);
            if (last.number >= 0) {
                pr.start = last.file;
                pr.a_ics = 1. / (1. + zstart);
                pr.first_output = last.number + 1;
                if (json::object* t = twin_json ? twin_json->if_object() : nullptr) {   // the outputs of both runs
                    std::vector<double> all_z = zs;
                    if (const json::value* v = t->if_contains("redshifts"); v && v->is_array())
                        for (const json::value& z : v->as_array())
                            if (1. / (1. + z.to_number<double>()) <= last.a * (1. + kSameOutput)) all_z.push_back(z.to_number<double>());
                    std::sort(all_z.begin(), all_z.end(), std::greater<double>());
                    (*t)["redshifts"] = json::array(all_z.begin(), all_z.end());
                    if (const json::value* v = t->if_contains("code"); v && *v != "pm") (*t)["continued_with"] = "pm";
                    write_file(root / "twin.json", py_json_dumps(*twin_json, 2) + "\n");
                }
            }
            pr.restart_file = pm_restart;
            pr.restart_every = 60. * restart_minutes;
            pr.resume = stopped;
            // stop with a restart file before the batch job's time limit
            if (const double left = batch_job::seconds_left(); left > 0) {
                const double reserve = time_reserve > 0 ? 60. * time_reserve : std::max(300., 0.02 * left);
                pr.stop_after = std::max(1e-3, left - reserve);   // (one step at least)
                say("  the job ends in " + g3(left / 3600.) + " h: a run that is not done by then stops with a restart file "
                    "('lamina twin " + folder + " --continue' goes on with it)");
            }
            std::ofstream log(root / "pm" / "run.log", std::ios::app);
            const bool finished = run_pm(pr, RunLines{&log});
            if (!finished) {
                say("lamina twin: stopped at the time limit with a restart file; continue with 'lamina twin " + folder +
                    " --code pm --continue' (same options)");
                return kExitTimeLimit;
            }
        }
        else if (code == "tree") {
            TreeRun tr;
            tr.ics = ics;
            tr.outdir = root / "output";
            tr.omega_m = om, tr.omega_l = omega_de;
            tr.de = de;
            if (!lambda_twin || own_universe) tr.sigma8 = s8_today;
            tr.force.mesh = pm;
            tr.force.alpha = tol->force_acc;
            tr.softening = soft, tr.eta = tol->int_acc, tr.max_step = tol->max_step;
            if (resume) tr.force.alpha = tree_at.alpha, tr.eta = tree_at.eta, tr.max_step = tree_at.max_step;
            for (double z : zs) tr.out_a.push_back(1. / (1. + z));
            std::sort(tr.out_a.begin(), tr.out_a.end());
            if (resume) tr.out_a = tree_at.out_a;
            tr.threads = threads;
            tr.double_coords = false;
            tr.restart_file = tree_restart;
            tr.restart_every = restart_minutes > 0 ? 60. * restart_minutes : 1e18;
            tr.resume = resume;
            if (const double left = batch_job::seconds_left(); left > 0) {
                tr.stop_after = std::max(1e-3, left - (time_reserve > 0 ? 60. * time_reserve : std::max(300., 0.02 * left)));
                say("  the job ends in " + g3(left / 3600.) + " h: a run that is not done by then stops with a restart file "
                    "('lamina twin " + folder + " --code tree --continue' goes on with it)");
            }
            std::ofstream log(root / "tree" / "run.log", std::ios::app);
            bool on_gpu = false;
            tr.on_gpu = &on_gpu;
            const bool finished = run_treepm(tr, RunLines{&log});
            if (on_gpu) work.engine = "CPU + GPU";
            if (!finished) {
                say("lamina twin: stopped at the time limit with a restart file; continue with 'lamina twin " + folder +
                    " --code tree --continue' (same options)");
                return kExitTimeLimit;
            }
        }
        else {
            fs::current_path(root / "swift");
            run_logged({swift_exe, "--cosmology", "--self-gravity", "--threads=" + std::to_string(threads), "params.yml"},
                       root / "swift" / "run.log", "SWIFT");
        }
        drop_earlier(root / "output");
        if (!resume && nodes == 1) {
            work.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            work.peak_gb = std::max(times::own_peak_gb(), times::own_peak_gb(true));
            times::record(work);
        }
        say("lamina twin: done; snapshots in " + (root / "output").string() + (code == "gadget4" ? "" : peak_memory()));   // (a rank's alone says little)
        return 0;
    } catch (const std::exception& e) {
        say(std::string("lamina twin: ") + e.what());
        return 1;
    }
}

}  // namespace lamina
