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
#include <stdexcept>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

#include <fftw3.h>
#include <omp.h>

#include "h5util.h"
#include "spectral.h"
#include "util.h"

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

constexpr int kRestartVersion = 2;      // 1: a run from its ICs with the cosmological constant
constexpr double kRestartBytes = 24.;   // a particle: displacement and momentum (the force is worked out again)

bool same(double a, double b) { return std::abs(a - b) <= 1e-9 * std::max(std::abs(a), std::abs(b)); }

}  // namespace

int pm_mesh_size(double factor, int particles) {
    // a whole number of cells per particle spacing: a mesh that does not divide the lattice gave beat patterns in the
    // multi-stream field (1.5 and 2.5 x: stream volume +5 to 7 points on a 64^3 twin)
    return std::max(1, int(std::lround(factor))) * particles;
}

double pm_memory_gb(double n3, int mesh, int meshes) {
    const double cells = double(mesh) * mesh * 2. * (mesh / 2 + 1);
    return (meshes * 4. * cells + 36. * n3) / 1e9;   // the meshes; displacement, momentum and force a particle (float)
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
    if (version < 1 || version > kRestartVersion) throw std::runtime_error(file.string() + ": another version's restart file");
    PmRestart r;
    r.n = i("ParticlesPerAxis"), r.mesh = i("Mesh"), r.steps = i("Steps"), r.done = i("StepsDone"), r.total = i("StepsTotal");
    r.box = d("BoxSize"), r.a = d("Time"), r.a_lin = d("LogStepsUntil"), r.a_filter = d("FilterUntil"), r.offset = d("MeshOffset");
    r.out_a = h5::attr_doubles(g, "OutputTimes");
    r.a_start = h5::attr_doubles(g, "StepTimes").at(0), r.a_ics = r.a_start;
    if (version >= 2) {
        r.a_ics = d("ICTime"), r.first_output = i("FirstOutput");
        r.omega_l = d("OmegaLambda"), r.de.w0 = d("DarkEnergyW0"), r.de.wa = d("DarkEnergyWa");
    }
    return r;
}

bool run_pm(const PmRun& r, const std::function<void(const std::string&)>& say) {
    const int threads = r.threads > 0 ? r.threads : usable_threads();   // (a batch job's CPUs, not the node's)
    omp_set_num_threads(threads);
    fftw_threads(threads);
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
    std::vector<float> s(3 * np), p(3 * np), f(3 * np, 0.f);   // displacement from the lattice site, momentum, force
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
                  same(at.a_filter, r.a_filter) && at.first_output == r.first_output && same(at.omega_l, ol) &&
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
    say("  pm: " + std::to_string(n) + "^3 particles from a = " + fmt("%.6g", a0) + " (z = " + fmt("%.4g", 1. / a0 - 1.) +
        "), box " + fmt("%.6g", box) + " Mpc/h, mesh " + std::to_string(r.mesh) + "^3, " + std::to_string(threads) +
        " threads; " + (r.resume ? "restart file" : from_snapshot ? r.start.filename().string() : "ICs") + " read in " +
        fmt("%.1f", total.lap()) + " s");

    // ---- the mesh: in-place real-to-complex transforms
    const int nm = r.mesh, nz = nm / 2 + 1;
    const size_t cells = size_t(nm) * nm * 2 * nz;
    const bool two = r.meshes >= 2;   // two meshes: one density transform a step; one mesh: one for each component
    float* g0 = fftwf_alloc_real(cells);              // the density, then its transform
    float* g1 = two ? fftwf_alloc_real(cells) : g0;   // one force component
    if (!g0 || !g1) throw std::runtime_error("not enough memory for the " + std::to_string(nm) + "^3 mesh");
    fftwf_plan fwd = fftwf_plan_dft_r2c_3d(nm, nm, nm, g0, reinterpret_cast<fftwf_complex*>(g0), FFTW_ESTIMATE);
    fftwf_plan inv = fftwf_plan_dft_c2r_3d(nm, nm, nm, reinterpret_cast<fftwf_complex*>(g1), g1, FFTW_ESTIMATE);
    const double inv_h = nm / box;
    const float wmass = float(double(nm) * nm * nm / double(np));   // a particle's mass in mean cell densities
    const int64_t n2 = int64_t(n) * n;
    const double kf = 2. * M_PI / box, norm = 1. / (double(nm) * nm * nm);
    std::vector<double> kv(nm);
    for (int i = 0; i < nm; ++i) kv[i] = kf * (i <= nm / 2 ? i : i - nm);

    // the mesh's offset from the lattice in cells; r.offset < 0: a new one each force (R3 quasi-random sequence)
    double off[3] = {r.offset, r.offset, r.offset};
    // the 8 cloud-in-cell cells and weights of particle q
    // the lower cloud-in-cell node and the fractions of particle q
    auto node = [&](int64_t q, int* i0, float* fr) {
        const int64_t qi[3] = {q / n2, (q / n) % n, q % n};
        for (int d = 0; d < 3; ++d) {
            double u = (qi[d] * cell + s[3 * q + d]) * inv_h + off[d];
            u -= nm * std::floor(u / nm);
            const double fl = std::floor(u);
            i0[d] = int(fl) % nm;
            fr[d] = float(u - fl);
        }
    };
    auto cic = [&](int64_t q, int64_t* idx, float* wt) {
        int i0[3];
        float fr[3];
        node(q, i0, fr);
        int ip[2][3];
        for (int d = 0; d < 3; ++d) {
            ip[0][d] = i0[d];
            ip[1][d] = i0[d] + 1 == nm ? 0 : i0[d] + 1;
        }
        for (int c = 0; c < 8; ++c) {
            const int bx = c & 1, by = (c >> 1) & 1, bz = (c >> 2) & 1;
            idx[c] = (int64_t(ip[bx][0]) * nm + ip[by][1]) * (2 * nz) + ip[bz][2];
            wt[c] = (bx ? fr[0] : 1.f - fr[0]) * (by ? fr[1] : 1.f - fr[1]) * (bz ? fr[2] : 1.f - fr[2]);
        }
    };

    double a_now = 0.;
    double t_dep = 0., t_fft = 0., t_int = 0.;
    auto deposit = [&](Clock& c) {
        std::fill(g0, g0 + cells, 0.f);
#pragma omp parallel for schedule(static)
        for (int64_t q = 0; q < int64_t(np); ++q) {
            int64_t idx[8];
            float wt[8];
            cic(q, idx, wt);
            for (int k = 0; k < 8; ++k) {
#pragma omp atomic
                g0[idx[k]] += wt[k] * wmass;
            }
        }
        t_dep += c.lap();
        fftwf_execute(fwd);
        t_fft += c.lap();
    };
    auto force = [&]() {
        Clock c;
        // Before r.a_filter only the modes inside the particle lattice's Nyquist cube: on a finer mesh the nearly
        // regular lattice itself aliases into spurious forces there (the force on a 64^3 lattice with 1e-3 of the
        // real displacements correlated 0.78 with the true one on a 2x mesh, 0.998 with the cut); later the
        // small-scale force of the collapsed regions counts more.
        const double kny = M_PI * n / box * 1.0000001;
        const bool use_filter = a_now < r.a_filter;
        auto* d0 = reinterpret_cast<fftwf_complex*>(g0);
        auto* d1 = reinterpret_cast<fftwf_complex*>(g1);
        if (r.offset < 0.) {
            static const double alpha[3] = {0.8191725133961645, 0.6710436067037893, 0.5497004779019703};
            for (int d = 0; d < 3; ++d) off[d] = std::fmod(0.5 + n_force * alpha[d], 1.);
        }
        ++n_force;
        if (two) deposit(c);
        for (int dim = 0; dim < 3; ++dim) {
            if (!two) deposit(c);
            // F_d(k) = i k_d delta(k) / k^2 (in place when d0 and d1 are the same mesh)
#pragma omp parallel for schedule(static)
            for (int i = 0; i < nm; ++i)
                for (int j = 0; j < nm; ++j)
                    for (int k = 0; k < nz; ++k) {
                        const size_t id = (size_t(i) * nm + j) * nz + k;
                        const int kk[3] = {i, j, k};
                        const double k2 = kv[i] * kv[i] + kv[j] * kv[j] + kv[k] * kv[k];
                        // no gradient along an axis at its Nyquist plane (the sine there is not a real field's)
                        if (k2 == 0. || kk[dim] == nm / 2 ||
                            (use_filter && (std::abs(kv[i]) > kny || std::abs(kv[j]) > kny || std::abs(kv[k]) > kny))) {
                            d1[id][0] = d1[id][1] = 0.f;
                            continue;
                        }
                        // no window deconvolution: dividing by the cloud-in-cell windows amplified the lattice's
                        // aliased modes (a 64^3 twin's power came out 4x too high)
                        const double fac = kv[kk[dim]] / k2 * norm;
                        // i * fac * (re + i im) = (-fac im, fac re)
                        const float re = d0[id][0], im = d0[id][1];
                        d1[id][0] = float(-fac * im);
                        d1[id][1] = float(fac * re);
                    }
            t_dep += c.lap();
            fftwf_execute(inv);
            t_fft += c.lap();
#pragma omp parallel for schedule(static)
            for (int64_t q = 0; q < int64_t(np); ++q) {
                int64_t idx[8];
                float wt[8];
                cic(q, idx, wt);
                float v = 0.f;
                for (int k = 0; k < 8; ++k) v += wt[k] * g1[idx[k]];
                f[3 * q + dim] = v;
            }
            t_int += c.lap();
        }
    };

    // ---- outputs
    fs::create_directories(r.outdir);
    auto write_snapshot = [&](double a) {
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
            h5::Id cx = h5::create_dataset(grp, "Coordinates", H5T_NATIVE_FLOAT, {np, 3});
            h5::Id cv = h5::create_dataset(grp, "Velocities", H5T_NATIVE_FLOAT, {np, 3});
            h5::Id ci = h5::create_dataset(grp, "ParticleIDs", long_ids ? H5T_NATIVE_UINT64 : H5T_NATIVE_UINT32, {np});
            const double vfac = 100. / std::pow(a, 1.5);
            const float fbox = float(box);
            std::vector<float> xb(3 * std::min<hsize_t>(chunk, np)), vb(xb.size());
            std::vector<uint64_t> ib(std::min<hsize_t>(chunk, np));
            for (hsize_t lo = 0; lo < np; lo += chunk) {
                const hsize_t m = std::min(chunk, np - lo);
#pragma omp parallel for schedule(static)
                for (int64_t i = 0; i < int64_t(m); ++i) {
                    const int64_t q = int64_t(lo) + i;
                    const int64_t qi[3] = {q / n2, (q / n) % n, q % n};
                    for (int d = 0; d < 3; ++d) {
                        double x = qi[d] * cell + s[3 * q + d];
                        x -= box * std::floor(x / box);
                        float xf = float(x);
                        if (xf >= fbox) xf = 0.f;   // just below the box in double can round up to it in float
                        xb[3 * i + d] = xf;
                        vb[3 * i + d] = float(p[3 * q + d] * vfac);
                    }
                    ib[i] = uint64_t(q) + idmin;
                }
                h5::write_rows(cx, lo, m, H5T_NATIVE_FLOAT, xb.data());
                h5::write_rows(cv, lo, m, H5T_NATIVE_FLOAT, vb.data());
                h5::write_rows(ci, lo, m, H5T_NATIVE_UINT64, ib.data());
            }
        }
        fs::rename(tmp, file);
        say("  pm: wrote " + file.string() + " (z = " + fmt("%.4g", 1. / a - 1.) + ")");
    };
    auto is_output = [&](double a) {
        return std::find_if(r.out_a.begin(), r.out_a.end(), [&](double o) { return std::abs(o - a) <= 1e-7 * a; }) != r.out_a.end();
    };

    // ---- the restart file: written beside the old one, then put in its place
    double write_s = kRestartBytes * double(np) / 1e8;   // the seconds one takes (100 MB/s until one has been timed)
    auto write_restart = [&](int done) {
        Clock c;
        fs::create_directories(r.restart_file.parent_path());
        const fs::path tmp = r.restart_file.string() + ".part";
        const double need = kRestartBytes * double(np) * 1.01 + 1e6;
        std::error_code ec;
        fs::remove(tmp, ec);
        const auto room = fs::space(r.restart_file.parent_path(), ec);
        if (!ec && double(room.available) < need)
            throw std::runtime_error("no room for the restart file (" + fmt("%.3g", need / 1e9) + " GB, " +
                                     fmt("%.3g", double(room.available) / 1e9) + " GB free)");
        {
            h5::Id of = h5::create_file(tmp.string());
            h5::Id g = h5::create_group(of, "Run");
            const std::pair<const char*, int64_t> ints[] = {{"Version", kRestartVersion}, {"ParticlesPerAxis", n},
                {"Mesh", r.mesh}, {"Steps", r.steps}, {"StepsDone", done}, {"StepsTotal", nsteps}, {"Forces", n_force},
                {"Outputs", out_no}, {"FirstOutput", r.first_output}, {"FirstID", int64_t(idmin)}};
            for (const auto& [k, v] : ints) h5::set_attr_i64(g, k, v);
            const std::pair<const char*, double> reals[] = {{"BoxSize", box}, {"Time", b[done]}, {"LogStepsUntil", r.a_lin},
                {"FilterUntil", r.a_filter}, {"MeshOffset", r.offset}, {"ICTime", from_snapshot ? r.a_ics : a0},
                {"OmegaLambda", ol}, {"DarkEnergyW0", r.de.w0}, {"DarkEnergyWa", r.de.wa}};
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
        }
        sync_file(tmp);
        fs::rename(tmp, r.restart_file);
        write_s = c.lap();
        say("  pm: restart file after step " + std::to_string(done) + " (" + fmt("%.3g", kRestartBytes * double(np) / 1e9) +
            " GB, " + fmt("%.1f", write_s) + " s)");
    };

    if (!r.resume && !from_snapshot && is_output(a0)) write_snapshot(a0);
    a_now = b[first];
    force();
    Clock wall;
    bool finished = true;
    double longest = 0., saved_at = since_start();
    for (int st = first; st < nsteps; ++st) {
        const double t_step = since_start();
        const double ai = b[st], an = b[st + 1], ah = 0.5 * (ai + an);
        const double di = growth_d(ai, om, ol, r.de), dn = growth_d(an, om, ol, r.de);
        const double gi = growth_gp(ai, om, ol, r.de), gh = growth_gp(ah, om, ol, r.de), gn = growth_gp(an, om, ol, r.de);
        const float k1 = float((gh - gi) / di), dr = float((dn - di) / gh), k2 = float((gn - gh) / dn);
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < int64_t(3 * np); ++i) {
            p[i] += f[i] * k1;
            s[i] += p[i] * dr;
        }
        a_now = an;
        force();
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < int64_t(3 * np); ++i) p[i] += f[i] * k2;
        const int done = st + 1, here = done - first;
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall.t0).count();
        say("  pm: step " + std::to_string(done) + " of " + std::to_string(nsteps) + ", a = " + fmt("%.4f", an) + " (z = " +
            fmt("%.3g", 1. / an - 1.) + "), " + fmt("%.0f", el) + " s so far, about " +
            fmt("%.0f", el / here * (nsteps - done)) + " s left");
        if (is_output(an)) write_snapshot(an);
        if (r.restart_file.empty() || done == nsteps) continue;
        const double now = since_start();
        longest = std::max(longest, now - t_step);
        if (r.stop_after > 0. && now + 1.3 * longest + 1.5 * write_s > r.stop_after) {   // no time for another step
            write_restart(done);
            finished = false;
            break;
        }
        if (r.restart_every > 0. && now - saved_at >= r.restart_every) {
            try {
                write_restart(done);
            } catch (const std::exception& e) {   // (the run itself goes on)
                say(std::string("  pm: WARNING: ") + e.what() + ": a stop now would lose the steps since the last one");
            }
            saved_at = since_start();
        }
    }
    fftwf_destroy_plan(fwd);
    fftwf_destroy_plan(inv);
    fftwf_free(g0);
    if (two) fftwf_free(g1);
    if (finished && !r.restart_file.empty()) {
        std::error_code ec;
        fs::remove(r.restart_file, ec);
    }
    if (finished)
        say("  pm: " + std::to_string(nsteps - first) + " steps in " + fmt("%.0f", total.lap()) + " s (deposit and k-space " +
            fmt("%.0f", t_dep) + " s, FFTs " + fmt("%.0f", t_fft) + " s, interpolation " + fmt("%.0f", t_int) + " s)");
    return finished;
}

}  // namespace lamina
