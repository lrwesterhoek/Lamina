// lamina twin --code pm (twin_pm.h): a particle-mesh N-body run with FastPM's kick and drift factors.
//
// Units: comoving x in Mpc/h, time in 1/H0, momentum p = a^2 dx/dt in (Mpc/h) H0 = 100 km/s. Gadget's snapshot
// velocity w = v_pec / sqrt(a) gives p = a^1.5 w / 100. The force is F = -grad lap^-1 delta (Mpc/h), so that
// dp/da = 1.5 Omega_m F / (a^2 E) and, in linear theory, F = D psi. FastPM's factors (Feng et al. 2016, eqs. 13-17):
//   drift  x += p (D(a1) - D(a0)) / g_p(a_half)            g_p = a^3 E dD/da
//   kick   p += F(a_r) (g_p(a1) - g_p(a0)) / D(a_r)        (d g_p / da = 1.5 Omega_m D / (a^2 E): the growth equation)
// so the Zel'dovich motion x = q + D psi comes out exact whatever the step. E(a) and D(a) are expansion.h's: the dark
// energy acts on the particles through them alone.
#include "twin_pm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <new>
#include <stdexcept>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

#include <omp.h>

#include "../h5_rows.h"
#include "h5util.h"
#include "pm_force.h"
#include "util.h"
#include "../gb_units.h"

namespace fs = std::filesystem;

namespace lamina {

namespace {

struct Clock {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    double lap() {
        const auto t = std::chrono::steady_clock::now();
        const double s = std::chrono::duration<double>(t - t0).count();
        t0 = t;
        return s;
    }
};

std::string fmt(const char* f, double v) {
    char b[64];
    std::snprintf(b, sizeof b, f, v);
    return b;
}

double redshift(double a) {
    const double z = 1. / a - 1.;
    return std::abs(z) < 1e-9 ? 0. : z;      // (a sum of steps ends at 1 to rounding)
}

// the file's data on the disk before it takes the place of an older one (a power cut must leave one whole file)
void sync_file(const fs::path& file) {
#if !defined(_WIN32)
    const int fd = ::open(file.c_str(), O_RDONLY);
    if (fd < 0) return;
    ::fsync(fd);
    ::close(fd);
#else
    (void)file;
#endif
}

// everything of an open file handed to the system, or an error: closing it hides a full disk while its groups are open
void on_disk(const h5::Id& file, const fs::path& name) {
    if (H5Fflush(file, H5F_SCOPE_GLOBAL) < 0) throw h5::Error("cannot write " + name.string() + " (disk full?)");
}

constexpr double kMemoryShare = 0.65;   // of the memory, for a run that is planned to fit
constexpr double kBaseGb = 0.15;         // the program and its write buffers, whatever the size (measured 0.06 to 0.08 on Linux)
constexpr int kRestartVersion = 2;      // 1: a run from its ICs with the cosmological constant
constexpr double kRestartBytes = 24.;   // a particle: displacement and momentum (the force is worked out again)

// rows of a compressed chunk: enough for the filter to work on, few enough for a lattice's positions to stay close
constexpr hsize_t kCompactRows = 1 << 15;

// the largest power of two at most x (a rounding step whose multiples are exact in float32)
double step_below(double x) { return std::exp2(std::floor(std::log2(x))); }

inline float rounded(double x, double step) { return float(step * std::nearbyint(x / step)); }

h5::Id create_compact(hid_t loc, const char* name, hid_t type, hsize_t rows, hsize_t cols, double step) {
    h5::Id d(h5rows::createCompressed(loc, name, type, rows, cols, kCompactRows));
    if (!d.ok()) throw h5::Error(std::string("cannot make the dataset ") + name + ": " + h5::error_text());
    if (step > 0.) h5::set_attr_f64(d, "RoundedTo", step);
    return d;
}

void write_compact(hid_t ds, hsize_t lo, hsize_t m, const void* data) {
    if (!h5rows::writeCompressed(ds, lo, m, data)) throw h5::Error("cannot write the snapshot (disk full?): " + h5::error_text());
}

bool same(double a, double b) { return std::abs(a - b) <= 1e-9 * std::max(std::abs(a), std::abs(b)); }

}  // namespace

int pm_mesh_size(double factor, int particles) {
    // a whole number of cells per particle spacing: a mesh that does not divide the lattice gave beat patterns in the
    // multi-stream field (1.5 and 2.5 x: stream volume +5 to 7 points on a 64^3 twin)
    return std::max(1, int(std::lround(factor))) * particles;
}

double pm_memory_gb(double n3, int mesh, int threads) {
    // the force's mesh and buffers; displacement and momentum a particle (float)
    return (PmForce::bytes(n3, mesh, threads) + 24. * n3) / gb::kMemory + kBaseGb;
}

double monofonic_memory_gb(double n3) { return 60. * n3 / gb::kMemory; }

double pm_mesh_factor(int particles, double ram_gb) {
    const double n3 = double(particles) * particles * particles;
    for (double f : {3., 2.})
        if (ram_gb <= 0 || pm_memory_gb(n3, pm_mesh_size(f, particles), 1) <= kMemoryShare * ram_gb) return f;
    return 1.;
}

std::vector<double> pm_steps(double a0, int steps, double a_lin, const std::vector<double>& out_a) {
    std::vector<double> b;
    steps = std::max(1, steps);
    if (a0 < a_lin && a_lin < 1.) {
        // log steps up to a_lin as long (in ln a) as the first linear step there
        const double ratio = std::log(a_lin / a0) * a_lin / (1. - a_lin);
        int n_lin = std::max(1, int(std::lround(steps / (1. + ratio))));
        int n_log = std::max(1, steps - n_lin);
        for (int i = 0; i < n_log; ++i) b.push_back(a0 * std::pow(a_lin / a0, double(i) / n_log));
        for (int i = 0; i <= n_lin; ++i) b.push_back(a_lin + (1. - a_lin) * i / n_lin);
    } else {
        for (int i = 0; i <= steps; ++i) b.push_back(a0 + (1. - a0) * i / steps);
    }
    // past a = 1 (outputs in the future): steps uniform in log a, as long as the last step before a = 1
    const double a_end = out_a.empty() ? 1. : std::max(1., *std::max_element(out_a.begin(), out_a.end()));
    if (a_end > 1.) {
        const double h = b.back() - b[b.size() - 2];
        for (int i = 1; std::exp(i * h) < a_end; ++i) b.push_back(std::exp(i * h));
        if (b.back() > 1. && std::log(a_end / b.back()) < 0.3 * h) b.pop_back();
        b.push_back(a_end);
    }
    // an output time takes the place of a step boundary within 30% of a step of it (no sliver steps)
    for (double a : out_a) {
        if (!(a > a0 && a < a_end)) continue;
        const auto hi = std::lower_bound(b.begin(), b.end(), a);
        if (hi == b.begin() || hi == b.end()) continue;
        auto near = (a - *(hi - 1) < *hi - a) ? hi - 1 : hi;
        const double step = near == b.begin() ? *(near + 1) - *near : *near - *(near - 1);
        if (near != b.begin() && near + 1 != b.end() && std::abs(*near - a) < 0.3 * step) b.erase(near);
    }
    for (double a : out_a)
        if (a > a0 && a < a_end) b.push_back(a);
    std::sort(b.begin(), b.end());
    std::vector<double> out;
    for (double a : b)
        if (out.empty() || a - out.back() > 1e-7 * a) out.push_back(a);
        else if (std::find_if(out_a.begin(), out_a.end(), [&](double o) { return std::abs(o - a) <= 1e-7 * a; }) != out_a.end())
            out.back() = a;   // an output time wins over a step boundary next to it
    return out;
}

PmRestart read_pm_restart(const fs::path& file) {
    h5::Id f = h5::open_file(file.string());
    h5::Id g = h5::open_group(f, "Run");
    auto i = [&](const char* k) { return int(h5::attr_ints(g, k).at(0)); };
    auto d = [&](const char* k) { return h5::attr_doubles(g, k).at(0); };
    const int version = i("Version");
    if (version < 1 || version > kRestartVersion) throw std::runtime_error(file.generic_string() + ": another version's restart file");
    PmRestart r;
    r.n = i("ParticlesPerAxis"), r.mesh = i("Mesh"), r.steps = i("Steps"), r.done = i("StepsDone"), r.total = i("StepsTotal");
    r.box = d("BoxSize"), r.a = d("Time"), r.a_lin = d("LogStepsUntil"), r.a_filter = d("FilterUntil"), r.offset = d("MeshOffset");
    r.out_a = h5::attr_doubles(g, "OutputTimes");
    r.a_start = h5::attr_doubles(g, "StepTimes").at(0), r.a_ics = r.a_start;
    if (version >= 2) {
        r.a_ics = d("ICTime"), r.first_output = i("FirstOutput");
        if (h5::has_attr(g, "OmegaMatter")) r.omega_m = d("OmegaMatter");   // (files of before 27 Dec 2026: always 0.3089)
        r.omega_l = d("OmegaLambda"), r.de.w0 = d("DarkEnergyW0"), r.de.wa = d("DarkEnergyWa");
    }
    return r;
}

void compact_ics(const fs::path& ics, const RunLines& say) {
    Clock clock;
    const fs::path tmp = ics.string() + ".part";
    std::error_code ec;
    const double before = double(fs::file_size(ics, ec));
    try {
        h5::Id in = h5::open_file(ics.string());
        // (float64 positions hold more than a compact file keeps: left as they are)
        if (!h5::exists(in, "PartType1/Coordinates") || h5::type_size(h5::type_of(h5::open_dataset(in, "PartType1/Coordinates"))) > 4) return;
        h5::Id of = h5::create_file(tmp.string());
        for (const std::string& name : h5::members(in))
            if (name != "PartType1") h5::copy_object(in, name, of, name);
        h5::copy_attrs(in, of);
        h5::Id g = h5::open_group(in, "PartType1"), grp = h5::create_group(of, "PartType1");
        h5::copy_attrs(g, grp);
        h5::Id hdr = h5::open_group(in, "Header");
        const double box = h5::attr_doubles(hdr, "BoxSize").at(0);
        for (const std::string& name : h5::members(g)) {
            h5::Id d = h5::open_dataset(g, name);
            const h5::Shape sh = h5::shape_of(d);
            h5::Id type = h5::type_of(d);
            if (sh.dims.empty() || sh.dims.size() > 2) {
                h5::copy_object(g, name, grp, name);
                continue;
            }
            const hsize_t np = sh.rows(), cols = sh.dims.size() == 2 ? sh.dims[1] : 0, nc = std::max<hsize_t>(1, cols);
            const bool real = h5::is_float(type), wide = !real && h5::type_size(type) > 4;
            const double step = !real ? 0. : name == "Coordinates" ? std::exp2(std::ceil(std::log2(box)) - 24.) : name == "Velocities" ? 1. / 64. : 0.;
            const hid_t mem = real ? H5T_NATIVE_FLOAT : wide ? H5T_NATIVE_UINT64 : H5T_NATIVE_UINT32;
            h5::Id o = create_compact(grp, name.c_str(), mem, np, cols, step);
            const hsize_t chunk = 1 << 22;
            std::vector<uint64_t> buf(size_t((std::min(chunk, np) * nc * (wide ? 8 : 4) + 7) / 8));
            for (hsize_t lo = 0; lo < np; lo += chunk) {
                const hsize_t m = std::min(chunk, np - lo);
                h5::read_rows(d, lo, m, mem, buf.data());
                if (step > 0.) {
                    float* x = reinterpret_cast<float*>(buf.data());
                    const float top = name == "Coordinates" ? float(box) : INFINITY;   // (rounded up to it: the box's other side)
#pragma omp parallel for schedule(static)
                    for (int64_t i = 0; i < int64_t(m * nc); ++i) {
                        x[i] = rounded(x[i], step);
                        if (x[i] >= top) x[i] = 0.f;
                    }
                }
                write_compact(o, lo, m, buf.data());
            }
        }
        on_disk(of, tmp);
    } catch (...) {   // (monofonIC's own file stays)
        fs::remove(tmp, ec);
        throw;
    }
    sync_file(tmp);
    put_in_place(tmp.string(), ics.string());
    say.detail("  initial conditions compressed: " + gb::disk(before) + " to " + gb::disk(double(fs::file_size(ics, ec))) +
        " (" + fmt("%.0f", clock.lap()) + " s)");
}

bool run_pm(const PmRun& r, const RunLines& say) {
    const int threads = r.threads > 0 ? r.threads : usable_threads();   // (a batch job's CPUs, not the node's)
    omp_set_num_threads(threads);
    const double om = r.omega_m, ol = r.omega_l;
    Clock total;
    const auto began = total.t0;
    auto since_start = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count(); };

    // ---- the ICs, or the snapshot to go on from, in lattice order (a stopped run takes only their header: its particles
    // come from the restart file)
    const bool from_snapshot = !r.start.empty();
    h5::Id icf = h5::open_file((from_snapshot ? r.start : r.ics).string());
    h5::Id ihdr = h5::open_group(icf, "Header");
    const double box = h5::attr_doubles(ihdr, "BoxSize").at(0);
    const double a0 = h5::attr_doubles(ihdr, "Time").at(0);
    h5::Id dpos = h5::open_dataset(icf, "PartType1/Coordinates");
    h5::Id dvel = h5::open_dataset(icf, "PartType1/Velocities");
    h5::Id did = h5::open_dataset(icf, "PartType1/ParticleIDs");
    const hsize_t np = h5::shape_of(dpos).rows();
    const int n = int(std::lround(std::cbrt(double(np))));
    const std::string whose = from_snapshot ? r.start.filename().string() + "'s" : "the ICs'";
    if (size_t(n) * n * n != np) throw std::runtime_error(whose + " particles (" + std::to_string(np) + ") are not a cube");
    const bool long_ids = h5::type_size(h5::type_of(did)) > 4;
    const hsize_t chunk = 1 << 22;
    std::vector<uint64_t> ids(std::min<hsize_t>(chunk, np));
    uint64_t idmin = UINT64_MAX;
    for (hsize_t lo = 0; lo < np && !r.resume; lo += chunk) {
        const hsize_t m = std::min(chunk, np - lo);
        h5::read_rows(did, lo, m, H5T_NATIVE_UINT64, ids.data());
        for (hsize_t i = 0; i < m; ++i) idmin = std::min(idmin, ids[i]);
    }
    std::vector<float> s(3 * np), p(3 * np);   // displacement from the lattice site, momentum
    std::vector<char> seen(r.resume ? 0 : np, 0);
    const double cell = box / n, pfac = std::pow(a0, 1.5) / 100.;
    if (!r.resume) {
        std::vector<double> x(3 * std::min<hsize_t>(chunk, np)), w(x.size());
        for (hsize_t lo = 0; lo < np; lo += chunk) {
            const hsize_t m = std::min(chunk, np - lo);
            h5::read_rows(did, lo, m, H5T_NATIVE_UINT64, ids.data());
            h5::read_rows(dpos, lo, m, H5T_NATIVE_DOUBLE, x.data());
            h5::read_rows(dvel, lo, m, H5T_NATIVE_DOUBLE, w.data());
            for (hsize_t i = 0; i < m; ++i) {
                const uint64_t q = ids[i] - idmin;
                if (q >= np || seen[q]) throw std::runtime_error(whose + " IDs are not a lattice's (i n + j) n + k");
                seen[q] = 1;
                const uint64_t qi[3] = {q / (uint64_t(n) * n), (q / n) % n, q % n};
                for (int d = 0; d < 3; ++d) {
                    double dx = x[3 * i + d] - qi[d] * cell;
                    dx -= box * std::round(dx / box);
                    s[3 * q + d] = float(dx);
                    p[3 * q + d] = float(w[3 * i + d] * pfac);
                }
            }
        }
    }
    std::vector<char>().swap(seen);
    std::vector<uint64_t>().swap(ids);

    // ---- kick-drift-kick, one force a step: the steps of a run to a = 1, up to the last output
    // (or past it)
    std::vector<double> b;
    int n_force = 0;   // forces made
    if (from_snapshot) {
        // the steps the run from the ICs takes after this snapshot, with the mesh offsets it takes there
        std::vector<double> marks = r.out_a;
        marks.push_back(a0);
        for (double a : pm_steps(r.a_ics, r.steps, r.a_lin, marks))
            if (a < a0 * (1. - 1e-7)) ++n_force;
            else b.push_back(a);
        if (b.size() < 2) throw std::runtime_error("no output after " + r.start.filename().string() + " to run to");
        b.front() = a0;
    } else {
        b = pm_steps(a0, r.steps, r.a_lin, r.out_a);
    }
    if (!r.out_a.empty()) {
        const double last = *std::max_element(r.out_a.begin(), r.out_a.end());
        while (b.size() > 2 && b[b.size() - 2] >= last * (1. - 1e-7)) b.pop_back();
    }
    const int nsteps = int(b.size()) - 1;

    // ---- a stopped run's state
    int first = 0, out_no = r.first_output;   // steps made, and the next output's NNN
    if (r.resume) {
        const std::string file = r.restart_file.string();
        const PmRestart at = read_pm_restart(r.restart_file);
        h5::Id rf = h5::open_file(file);
        h5::Id g = h5::open_group(rf, "Run");
        const std::vector<double> rb = h5::attr_doubles(g, "StepTimes");
        bool ok = at.n == n && same(at.box, box) && at.mesh == r.mesh && same(at.offset, r.offset) &&
                  same(at.a_filter, r.a_filter) && at.first_output == r.first_output && same(at.omega_m, om) && same(at.omega_l, ol) &&
                  at.de.w0 == r.de.w0 && at.de.wa == r.de.wa && rb.size() == b.size() && at.done > 0 && at.done < nsteps;
        for (size_t i = 0; ok && i < b.size(); ++i) ok = same(rb[i], b[i]);
        if (!ok) throw std::runtime_error(file + " is of a run with other settings (particles, box, mesh, steps or outputs)");
        first = at.done;
        n_force = int(h5::attr_ints(g, "Forces").at(0)) - 1;   // (its last force is made again below, on the same mesh offset)
        out_no = int(h5::attr_ints(g, "Outputs").at(0));
        idmin = uint64_t(h5::attr_ints(g, "FirstID").at(0));
        h5::Id ds = h5::open_dataset(rf, "Displacement"), dp = h5::open_dataset(rf, "Momentum");
        for (hsize_t lo = 0; lo < np; lo += chunk) {
            const hsize_t m = std::min(chunk, np - lo);
            h5::read_rows(ds, lo, m, H5T_NATIVE_FLOAT, s.data() + 3 * lo);
            h5::read_rows(dp, lo, m, H5T_NATIVE_FLOAT, p.data() + 3 * lo);
        }
        say("  pm: going on after step " + std::to_string(first) + " of " + std::to_string(nsteps) + " (z = " +
            fmt("%.4g", 1. / b[first] - 1.) + ") from " + file);
    }
    say.detail("  pm: " + std::to_string(n) + "^3 particles from a = " + fmt("%.6g", a0) + " (z = " + fmt("%.4g", 1. / a0 - 1.) +
        "), box " + fmt("%.6g", box) + " Mpc/h, mesh " + std::to_string(r.mesh) + "^3, " + std::to_string(threads) +
        " threads; " + (r.resume ? "restart file" : from_snapshot ? r.start.filename().string() : "ICs") + " read in " +
        fmt("%.1f", total.lap()) + " s");

    // ---- the mesh and the force on it
    PmForce mesh(n, r.mesh, box);
    const int64_t n2 = int64_t(n) * n;
    // The force at a_now, put on the momenta as it is interpolated: the kick to the end of the step (ka), then the one that
    // opens the next step (kb), so no force is kept (12 bytes a particle). An output or a restart file has the momenta at
    // its own time, between the two: 'later' then takes those after both, for the steps to go on from. Without room for that
    // array kb is 0, and after the file comes the last force once more, on the same mesh offset ('again').
    double a_now = 0.;
    int made = 0;   // forces made by this process
    auto kick = [&](float ka, float kb, bool again = false, float* later = nullptr) {
        // the mesh's offset from the lattice in cells; r.offset < 0: a new one each force (R3 quasi-random sequence)
        double off[3] = {r.offset, r.offset, r.offset};
        if (again) --n_force;
        if (r.offset < 0.) {
            static const double alpha[3] = {0.8191725133961645, 0.6710436067037893, 0.5497004779019703};
            for (int d = 0; d < 3; ++d) off[d] = std::fmod(0.5 + n_force * alpha[d], 1.);
        }
        ++n_force;
        // Before r.a_filter only the modes inside the particle lattice's Nyquist cube: on a finer mesh the nearly
        // regular lattice itself aliases into spurious forces there (the force on a 64^3 lattice with 1e-3 of the
        // real displacements correlated 0.78 with the true one on a 2x mesh, 0.998 with the cut); later the
        // small-scale force of the collapsed regions counts more.
        mesh.kick(s.data(), p.data(), off, ka, kb, a_now < r.a_filter, later);
        ++made;
    };
    // whether the momenta fit twice: in the share of the memory a run is planned with, and beside what is in use now
    const double twice_gb = 12. * double(np) / gb::kMemory, ram_gb = r.memory_gb > 0. ? r.memory_gb : physical_memory_bytes() / gb::kMemory;
    const bool roomy = pm_memory_gb(double(np), r.mesh, threads) + twice_gb <= kMemoryShare * ram_gb;
    auto second_momenta = [&]() -> std::unique_ptr<float[]> {
        if (!roomy || available_memory_bytes() < 2. * twice_gb * gb::kMemory) return nullptr;
        return std::unique_ptr<float[]>(new (std::nothrow) float[3 * np]);
    };

    // ---- outputs
    fs::create_directories(r.outdir);
    double snapshot_s = pm_snapshot_bytes(r.compact) * double(np) / 1e8;   // the seconds one takes, once one is timed
    auto write_snapshot = [&](double a) {
        Clock clock;
        char name[64];
        std::snprintf(name, sizeof name, "snapshot_%03d.hdf5", out_no++);
        const fs::path file = r.outdir / name, tmp = r.outdir / (std::string(name) + ".part");
        {
            h5::Id of = h5::create_file(tmp.string());
            h5::Id hdr = h5::create_group(of, "Header");
            h5::copy_attrs(ihdr, hdr);
            h5::set_attr_f64(hdr, "Time", a);
            h5::set_attr_f64(hdr, "Redshift", 1. / a - 1.);
            h5::set_attr_f64(hdr, "Omega0", om);
            h5::set_attr_f64(hdr, "OmegaLambda", ol);   // (the dark energy's, whatever its equation of state)
            if (!r.de.lambda()) {
                h5::set_attr_f64(hdr, "DarkEnergyW0", r.de.w0);
                h5::set_attr_f64(hdr, "DarkEnergyWa", r.de.wa);
            }
            if (r.sigma8 > 0.) h5::set_attr_f64(hdr, "Sigma8", r.sigma8);
            if (ol == 0.) h5::set_attr_f64(hdr, "OmegaCurvature", 0.);   // E^2 = Omega0 / a^3 alone
            if (h5::has_attr(hdr, "Flag_DoublePrecision")) h5::set_attr_i64(hdr, "Flag_DoublePrecision", 0);   // float32 below
            h5::Id grp = h5::create_group(of, "PartType1");
            const hid_t id_type = long_ids ? H5T_NATIVE_UINT64 : H5T_NATIVE_UINT32;
            const double qx = step_below(cell / 1000.), qv = 1. / 16.;
            h5::Id cx = r.compact ? create_compact(grp, "Coordinates", H5T_NATIVE_FLOAT, np, 3, qx)
                                  : h5::create_dataset(grp, "Coordinates", H5T_NATIVE_FLOAT, {np, 3});
            h5::Id cv = r.compact ? create_compact(grp, "Velocities", H5T_NATIVE_FLOAT, np, 3, qv)
                                  : h5::create_dataset(grp, "Velocities", H5T_NATIVE_FLOAT, {np, 3});
            h5::Id ci = r.compact ? create_compact(grp, "ParticleIDs", id_type, np, 0, 0.)
                                  : h5::create_dataset(grp, "ParticleIDs", id_type, {np});
            const double vfac = 100. / std::pow(a, 1.5);
            const float fbox = float(box);
            const hsize_t rows = std::max<hsize_t>(1 << 20, 2 * threads * kCompactRows);   // written at a time, beside the mesh
            std::vector<float> xb(3 * std::min<hsize_t>(rows, np)), vb(xb.size());
            std::vector<uint64_t> ib(std::min<hsize_t>(rows, np));
            std::vector<uint32_t> i32(long_ids ? 0 : ib.size());
            for (hsize_t lo = 0; lo < np; lo += rows) {
                const hsize_t m = std::min(rows, np - lo);
#pragma omp parallel for schedule(static)
                for (int64_t i = 0; i < int64_t(m); ++i) {
                    const int64_t q = int64_t(lo) + i;
                    const int64_t qi[3] = {q / n2, (q / n) % n, q % n};
                    for (int d = 0; d < 3; ++d) {
                        double x = qi[d] * cell + s[3 * q + d];
                        x -= box * std::floor(x / box);
                        float xf = r.compact ? rounded(x, qx) : float(x);
                        if (xf >= fbox) xf = 0.f;   // just below the box in double can round up to it in float
                        xb[3 * i + d] = xf;
                        vb[3 * i + d] = r.compact ? rounded(p[3 * q + d] * vfac, qv) : float(p[3 * q + d] * vfac);
                    }
                    ib[i] = uint64_t(q) + idmin;
                    if (!long_ids) i32[i] = uint32_t(ib[i]);
                }
                if (r.compact) {
                    write_compact(cx, lo, m, xb.data());
                    write_compact(cv, lo, m, vb.data());
                    write_compact(ci, lo, m, long_ids ? static_cast<const void*>(ib.data()) : i32.data());
                    continue;
                }
                h5::write_rows(cx, lo, m, H5T_NATIVE_FLOAT, xb.data());
                h5::write_rows(cv, lo, m, H5T_NATIVE_FLOAT, vb.data());
                h5::write_rows(ci, lo, m, H5T_NATIVE_UINT64, ib.data());
            }
            on_disk(of, tmp);
        }
        put_in_place(tmp.string(), file.string());
        snapshot_s = clock.lap();
        say("  pm: wrote " + file.string() + " (z = " + fmt("%.4g", redshift(a)) + ")");
    };
    auto is_output = [&](double a) {
        return std::find_if(r.out_a.begin(), r.out_a.end(), [&](double o) { return std::abs(o - a) <= 1e-7 * a; }) != r.out_a.end();
    };

    // ---- the restart file: written beside the old one, then put in its place
    double write_s = kRestartBytes * double(np) / 1e8;   // the seconds one takes (100 MB/s until one has been timed)
    auto write_restart = [&](int done, bool stop) {
        Clock c;
        fs::create_directories(r.restart_file.parent_path());
        const fs::path tmp = r.restart_file.string() + ".part";
        const double need = kRestartBytes * double(np) * 1.01 + 1e6;
        std::error_code ec;
        fs::remove(tmp, ec);
        auto room = fs::space(r.restart_file.parent_path(), ec);
        // no room for two: when the run stops here the old one goes first (nothing else would be left of the steps since
        // it); on the way the old one stays and this one is left out
        bool gone = false;
        if (stop && !ec && double(room.available) < need) {
            std::error_code e2;
            const auto old = fs::file_size(r.restart_file, e2);
            if (!e2 && double(room.available) + double(old) >= need) {
                gone = fs::remove(r.restart_file, e2);
                room = fs::space(r.restart_file.parent_path(), ec);
            }
        }
        try {
            if (!ec && double(room.available) < need)
                throw std::runtime_error("no room for the restart file (" + gb::disk(need) + ", " +
                                         gb::disk(double(room.available)) + " free)");
            h5::Id of = h5::create_file(tmp.string());
            h5::Id g = h5::create_group(of, "Run");
            const std::pair<const char*, int64_t> ints[] = {{"Version", kRestartVersion}, {"ParticlesPerAxis", n},
                {"Mesh", r.mesh}, {"Steps", r.steps}, {"StepsDone", done}, {"StepsTotal", nsteps}, {"Forces", n_force},
                {"Outputs", out_no}, {"FirstOutput", r.first_output}, {"FirstID", int64_t(idmin)}};
            for (const auto& [k, v] : ints) h5::set_attr_i64(g, k, v);
            const std::pair<const char*, double> reals[] = {{"BoxSize", box}, {"Time", b[done]}, {"LogStepsUntil", r.a_lin},
                {"FilterUntil", r.a_filter}, {"MeshOffset", r.offset}, {"ICTime", from_snapshot ? r.a_ics : a0},
                {"OmegaMatter", om}, {"OmegaLambda", ol}, {"DarkEnergyW0", r.de.w0}, {"DarkEnergyWa", r.de.wa}};
            for (const auto& [k, v] : reals) h5::set_attr_f64(g, k, v);
            h5::set_attr_f64(g, "OutputTimes", r.out_a, {hsize_t(r.out_a.size())});
            h5::set_attr_f64(g, "StepTimes", b, {hsize_t(b.size())});
            h5::Id ds = h5::create_dataset(of, "Displacement", H5T_NATIVE_FLOAT, {np, 3});
            h5::Id dp = h5::create_dataset(of, "Momentum", H5T_NATIVE_FLOAT, {np, 3});
            for (hsize_t lo = 0; lo < np; lo += chunk) {
                const hsize_t m = std::min(chunk, np - lo);
                h5::write_rows(ds, lo, m, H5T_NATIVE_FLOAT, s.data() + 3 * lo);
                h5::write_rows(dp, lo, m, H5T_NATIVE_FLOAT, p.data() + 3 * lo);
            }
            on_disk(of, tmp);
        } catch (const std::exception& e) {
            fs::remove(tmp, ec);
            if (gone) throw std::runtime_error(std::string(e.what()) + "; the restart file before it had to make room and is gone, so "
                                               "the run " + (out_no > 0 ? "can only go on from its last snapshot"
                                                                        : "starts again from its initial conditions"));
            throw;
        }
        sync_file(tmp);
        put_in_place(tmp.string(), fs::path(r.restart_file).string());
        write_s = c.lap();
        say.detail("  pm: restart file after step " + std::to_string(done) + " (" + gb::disk(kRestartBytes * double(np)) +
            ", " + fmt("%.1f", write_s) + " s)");
    };

    if (!r.resume && !from_snapshot && is_output(a0)) write_snapshot(a0);
    // step i's factors: the kicks over its first and second half and the drift between them
    auto open_kick = [&](int i) {
        return float((growth_gp(0.5 * (b[i] + b[i + 1]), om, ol, r.de) - growth_gp(b[i], om, ol, r.de)) / growth_d(b[i], om, ol, r.de));
    };
    auto close_kick = [&](int i) {
        return float((growth_gp(b[i + 1], om, ol, r.de) - growth_gp(0.5 * (b[i] + b[i + 1]), om, ol, r.de)) /
                     growth_d(b[i + 1], om, ol, r.de));
    };
    // steps [from, to) in later steps, for the time left: before a_filter a force transforms fewer modes and the particles
    // are not clustered yet (half as long at 910^3 on a 1820^3 mesh)
    const double early = r.mesh >= 2 * n ? 0.5 : 1.;
    auto work = [&](int from, int to) {
        double w = 0.;
        for (int i = from; i < to; ++i) w += b[i + 1] < r.a_filter ? early : 1.;
        return w;
    };
    a_now = b[first];
    Clock opening;
    kick(open_kick(first), 0.f);
    double longest = opening.lap(), saved_at = since_start();   // (a step is one force and little else)
    Clock wall;
    bool finished = true;
    for (int st = first; st < nsteps; ++st) {
        const double t_step = since_start();
        const double an = b[st + 1];
        const float dr = float((growth_d(an, om, ol, r.de) - growth_d(b[st], om, ol, r.de)) /
                               growth_gp(0.5 * (b[st] + an), om, ol, r.de));
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < int64_t(3 * np); ++i) s[i] += p[i] * dr;
        a_now = an;
        const int done = st + 1;
        const bool last = done == nsteps, output = is_output(an);
        // a restart file after this step: when one is due, or the time left holds no other step (this one's own rest
        // included, with the snapshot or the file due now and the kick made again after them, if it has to be). Decided
        // before the kick, which stops at this step's end then, as it does at an output.
        const double now = since_start();
        const bool due = !last && !r.restart_file.empty() && r.restart_every > 0. && now - saved_at >= r.restart_every;
        const double rest_s = 2.3 * longest + (output || due ? longest : 0.) + 1.5 * ((output ? snapshot_s : 0.) + (due ? write_s : 0.));
        const bool stop = !last && !r.restart_file.empty() && r.stop_after > 0. && now + rest_s + 1.5 * write_s > r.stop_after;
        const bool save = stop || due;
        const bool halt = last || output || save;
        const std::unique_ptr<float[]> later = halt && !last && !stop ? second_momenta() : nullptr;
        kick(close_kick(st), halt && !later ? 0.f : open_kick(done), false, later.get());
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall.t0).count();
        say("  pm: step " + std::to_string(done) + " of " + std::to_string(nsteps) + ", a = " + fmt("%.4f", an) + " (z = " +
            fmt("%.3g", redshift(an)) + "), " + fmt("%.0f", el) + " s so far, about " +
            fmt("%.0f", el / work(first, done) * work(done, nsteps)) + " s left");
        if (output) write_snapshot(an);
        longest = std::max(longest, since_start() - t_step);
        if (stop) {
            write_restart(done, true);
            finished = false;
            break;
        }
        if (save) {
            try {
                write_restart(done, false);
            } catch (const std::exception& e) {   // (the run itself goes on)
                say(std::string("  pm: WARNING: ") + e.what() + ": a stop now would lose the steps since the last one");
            }
            saved_at = since_start();
        }
        if (later) {
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < int64_t(3 * np); ++i) p[i] = later[i];
        } else if (halt && !last) {
            kick(open_kick(done), 0.f, true);
        }
    }
    if (finished && !r.restart_file.empty()) {
        std::error_code ec;
        fs::remove(r.restart_file, ec);
        fs::remove(r.restart_file.string() + ".part", ec);   // (of a write that a crash cut off)
    }
    if (finished) {
        const std::string done = "  pm: " + std::to_string(nsteps - first) + " steps in " + fmt("%.0f", total.lap()) + " s";
        say(done, done + " (" + std::to_string(made) + " forces: deposit " +
            fmt("%.0f", mesh.t_deposit) + " s, transforms " + fmt("%.0f", mesh.t_fft) + " s, interpolation " +
            fmt("%.0f", mesh.t_interpolate) + " s)");
    }
    return finished;
}

}  // namespace lamina
