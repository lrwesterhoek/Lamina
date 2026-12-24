// A run with the TreePM solver (treepm.h): particles from Gadget HDF5 initial conditions, kick-drift-kick, snapshots in
// the same layout, a restart file.
//
// A base step (in ln a) carries one mesh force, kicked in at both its ends. Inside it each particle has a step of the
// base step / 2^bin for the tree force; all particles drift from one synchronisation point to the next, and those whose
// step ends there get a new tree force. With p = a^2 dx/dt and time in 1/H0:
//   kick  p += g int d ln a / (a E),   drift  x += p int d ln a / (a^2 E),   step  d ln a = E sqrt(2 eta eps a^3 / |g|)
#include "treepm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

#include <omp.h>

#include "../env_knobs.h"
#include "h5util.h"
#include "spectral.h"
#include "treepm_gpu_tree.h"
#include "util.h"
#include "../gb_units.h"

namespace fs = std::filesystem;

namespace lamina {

namespace {

constexpr int kVersion = 1;
constexpr int kShare = 8192;                 // particles a thread takes at a time: a Mac's cores run at two speeds
constexpr double kRestartBytes = 56.;   // a particle: place 24, momentum 12, tree force 12, mass 4, order 4
constexpr hsize_t kChunk = 1 << 21;
constexpr int kMaxBin = 16;
constexpr double kSplineH = 2.8;        // Gadget's spline softening is Newtonian from 2.8 x the Plummer softening

double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::string fmt(const char* f, double v) {
    char b[64];
    std::snprintf(b, sizeof b, f, v);
    return b;
}
std::string secs(double t) { return fmt(t < 100. ? "%.1f s" : "%.0f s", t); }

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

// int f(a) d ln a from ln a = u to v: Gauss-Legendre with 6 points (the steps are at most a few percent long)
template <class F>
double gauss(double u, double v, F f) {
    static const double x[3] = {0.2386191860831969, 0.6612093864662645, 0.9324695142031521};
    static const double w[3] = {0.4679139345726910, 0.3607615730481386, 0.1713244923791704};
    const double c = 0.5 * (u + v), h = 0.5 * (v - u);
    double s = 0.;
    for (int i = 0; i < 3; ++i) s += w[i] * (f(std::exp(c - h * x[i])) + f(std::exp(c + h * x[i])));
    return s * h;
}

struct TypeBlock {   // a particle type's place in the initial conditions' order
    int type;
    size_t first, count;
    double table_mass;    // 0: the masses are in PartTypeN/Masses
    bool long_ids;
};

}  // namespace

double treepm_memory_gb(double n, int mesh) {
    const double nm = mesh;
    // particles 70 bytes, the sort's keys and copies 40, the tree about 20; the GPU's particles, tree, forces and re-sorting 80;
    // the mesh and one force component
    return ((gravity_gpu_built() && Env::tristate("LAMINA_GPU") != 0 ? 210. : 130.) * n + 4. * nm * nm * (2. * (std::floor(nm / 2.) + 1.) + nm)) / gb::kMemory;
}

TreeRestart read_tree_restart(const fs::path& file) {
    h5::Id f = h5::open_file(file.string());
    h5::Id g = h5::open_group(f, "Run");
    if (h5::attr_ints(g, "Version").at(0) != kVersion || !h5::has_attr(g, "TreeSolver"))
        throw std::runtime_error(file.generic_string() + ": another version's restart file");
    TreeRestart r;
    r.particles = h5::attr_ints(g, "Particles").at(0);
    r.mesh = int(h5::attr_ints(g, "Mesh").at(0));
    r.box = h5::attr_doubles(g, "BoxSize").at(0);
    r.a = h5::attr_doubles(g, "Time").at(0);
    r.out_a = h5::attr_doubles(g, "OutputTimes");
    const std::pair<const char*, double*> own[] = {{"Softening", &r.softening}, {"OmegaMatter", &r.omega_m}, {"OmegaLambda", &r.omega_l}, {"DarkEnergyW0", &r.de.w0},
        {"DarkEnergyWa", &r.de.wa}, {"ForceAccuracy", &r.alpha}, {"StepAccuracy", &r.eta}, {"MaxStep", &r.max_step}};
    for (const auto& [k, v] : own) *v = h5::attr_doubles(g, k).at(0);
    return r;
}

// (here, as it always was: treepm.cc is compiled with fused multiply-adds, which would round it otherwise)
void TreePm::push(int first_bin, const float* kick, double dr) {
    const double t0 = seconds();
    if (gpu_) {
        gpu_->push(*this, first_bin, kick, dr);
    } else {
#pragma omp parallel for schedule(guided, kShare)
        for (int64_t i = 0; i < int64_t(size()); ++i) {
            const int b = bin[size_t(i)];
            for (int d = 0; d < 3; ++d) {
                const size_t c = 3 * size_t(i) + d;
                if (b >= first_bin) p[c] += as[c] * kick[b];
                x[c] += p[c] * dr;
            }
        }
    }
    stats.t_move += seconds() - t0;
}

bool run_treepm(const TreeRun& r, const RunLines& say) {
    const int threads = r.threads > 0 ? r.threads : usable_threads();
    omp_set_num_threads(threads);
    fftw_threads(threads);
    const double om = r.omega_m, ol = r.omega_l, began = seconds();
    if (r.out_a.empty()) throw std::runtime_error("no outputs asked for");

    // ---- the particles
    h5::Id icf = h5::open_file(r.ics.string());
    h5::Id ihdr = h5::open_group(icf, "Header");
    const double box = h5::attr_doubles(ihdr, "BoxSize").at(0), a_ics = h5::attr_doubles(ihdr, "Time").at(0);
    const std::vector<double> table = h5::has_attr(ihdr, "MassTable") ? h5::attr_doubles(ihdr, "MassTable") : std::vector<double>(6, 0.);
    if (r.out_a.front() < a_ics * (1. - 1e-6))
        throw std::runtime_error("an output at z = " + fmt("%.4g", 1. / r.out_a.front() - 1.) + " lies before the initial conditions (z = " + fmt("%.4g", 1. / a_ics - 1.) + ")");
    std::vector<TypeBlock> blocks;
    size_t np = 0;
    for (int t = 0; t < 6; ++t) {
        const std::string g = "PartType" + std::to_string(t);
        if (!h5::exists(icf, g)) continue;
        const size_t n = size_t(h5::shape_of(h5::open_dataset(icf, g + "/Coordinates")).rows());
        if (!n) continue;
        const double mt = size_t(t) < table.size() ? table[size_t(t)] : 0.;
        if (!(mt > 0.) && !h5::exists(icf, g + "/Masses")) throw std::runtime_error(r.ics.string() + ": no mass for " + g);
        blocks.push_back({t, np, n, mt, h5::type_size(h5::type_of(h5::open_dataset(icf, g + "/ParticleIDs"))) > 4});
        np += n;
    }
    if (!np) throw std::runtime_error(r.ics.string() + " holds no particles");
    if (!(r.softening > 0. && r.softening < 1.)) throw std::runtime_error("the softening takes a fraction of the particle spacing");
    if (np >= size_t(4294967295)) throw std::runtime_error("the tree solver takes at most 4.29e9 particles");
    TreePm::Params fp = r.force;
    fp.box = box, fp.omega_m = om;
    std::unique_ptr<GravityGpu> gpu;
    if (const int ask = Env::tristate("LAMINA_GPU"); ask != 0) {
        std::string why;
        bool broken = false;
        gpu = open_gravity_gpu(why, broken);
        if (!gpu && (ask > 0 || broken)) say("  tree: WARNING: the GPU cannot be used (" + why + "): the CPU makes the tree forces");
    }
    TreePm s(fp, std::move(gpu));
    s.x.resize(3 * np), s.p.resize(3 * np), s.m.resize(np), s.h.resize(np), s.orig.resize(np);
    s.bin.assign(np, 0);
    s.as.assign(3 * np, 0.f), s.al.assign(3 * np, 0.f);
    double mass_sum = 0.;
    for (const TypeBlock& b : blocks) {
        const std::string g = "PartType" + std::to_string(b.type);
        h5::Id dm = b.table_mass > 0. ? h5::Id() : h5::open_dataset(icf, g + "/Masses");
        for (hsize_t lo = 0; lo < b.count; lo += kChunk) {
            const hsize_t n = std::min<hsize_t>(kChunk, b.count - lo);
            float* mm = &s.m[b.first + lo];
            if (dm.ok()) h5::read_rows(dm, lo, n, H5T_NATIVE_FLOAT, mm);
            else std::fill(mm, mm + n, float(b.table_mass));
            for (hsize_t i = 0; i < n; ++i) mass_sum += mm[i];
        }
    }
    // a mass is the volume it fills at the mean density (the header's Omega0 only fixes its unit)
    const double mean = 27.7536627 * om * box * box * box;   // 1e10 Msun/h
    if (std::abs(mass_sum / mean - 1.) > 1e-2)
        say("  tree: WARNING: the particles' total mass is " + fmt("%.4f", mass_sum / mean) + " of Omega_m's (scaled to it)");
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(np); ++i) s.m[size_t(i)] = float(s.m[size_t(i)] / mass_sum * (box * box * box));

    double lna = std::log(a_ics);
    int out_no = r.first_output, n_mesh = 0;
    int64_t base_steps = 0, sub_steps = 0;
    size_t next_out = 0;
    if (r.resume) {
        const TreeRestart at = read_tree_restart(r.restart_file);
        if (at.particles != int64_t(np) || at.mesh != fp.mesh || std::abs(at.box / box - 1.) > 1e-9 || std::abs(at.softening / r.softening - 1.) > 1e-9)
            throw std::runtime_error(r.restart_file.string() + " is of a run with other particles, box, mesh or softening");
        if (std::abs(at.omega_m - om) > 1e-9 || std::abs(at.omega_l - ol) > 1e-9 || at.de.w0 != r.de.w0 || at.de.wa != r.de.wa)
            throw std::runtime_error(r.restart_file.string() + " is of a run in another cosmology");
        h5::Id f = h5::open_file(r.restart_file.string());
        h5::Id g = h5::open_group(f, "Run");
        lna = h5::attr_doubles(g, "LogTime").at(0);
        out_no = int(h5::attr_ints(g, "Outputs").at(0));
        next_out = size_t(h5::attr_ints(g, "OutputsDone").at(0));
        n_mesh = int(h5::attr_ints(g, "MeshForces").at(0));
        base_steps = h5::attr_ints(g, "Steps").at(0);
        sub_steps = h5::attr_ints(g, "SubSteps").at(0);
        h5::read_rows(h5::open_dataset(f, "Coordinates"), 0, np, H5T_NATIVE_DOUBLE, s.x.data());
        h5::read_rows(h5::open_dataset(f, "Momentum"), 0, np, H5T_NATIVE_FLOAT, s.p.data());
        h5::read_rows(h5::open_dataset(f, "Mass"), 0, np, H5T_NATIVE_FLOAT, s.m.data());
        h5::read_rows(h5::open_dataset(f, "Order"), 0, np, H5T_NATIVE_UINT32, s.orig.data());
        h5::read_rows(h5::open_dataset(f, "Force"), 0, 3 * np, H5T_NATIVE_FLOAT, s.as.data());
        say("  tree: going on at z = " + fmt("%.4g", std::exp(-lna) - 1.) + " (after " + std::to_string(base_steps) + " mesh steps) from " +
            r.restart_file.string());
    } else {
        const double pf = std::pow(a_ics, 1.5) / 100.;   // Gadget's velocity is v_pec / sqrt(a)
        for (const TypeBlock& b : blocks) {
            const std::string g = "PartType" + std::to_string(b.type);
            h5::Id dx = h5::open_dataset(icf, g + "/Coordinates"), dv = h5::open_dataset(icf, g + "/Velocities");
            for (hsize_t lo = 0; lo < b.count; lo += kChunk) {
                const hsize_t n = std::min<hsize_t>(kChunk, b.count - lo);
                h5::read_rows(dx, lo, n, H5T_NATIVE_DOUBLE, &s.x[3 * (b.first + lo)]);
                h5::read_rows(dv, lo, n, H5T_NATIVE_FLOAT, &s.p[3 * (b.first + lo)]);
            }
        }
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < int64_t(np); ++i) {
            s.orig[size_t(i)] = uint32_t(i);
            for (int d = 0; d < 3; ++d) s.p[3 * size_t(i) + d] = float(s.p[3 * size_t(i) + d] * pf);
        }
    }
    // the softening goes with the particle's size at the mean density: its spacing on the initial lattice
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(np); ++i) s.h[size_t(i)] = float(kSplineH * r.softening * std::cbrt(double(s.m[size_t(i)])));
    if (r.on_gpu) *r.on_gpu = s.gpu() != nullptr;
    std::string kinds;
    for (const TypeBlock& b : blocks) kinds += (kinds.empty() ? "" : ", ") + std::to_string(b.count) + " of type " + std::to_string(b.type);
    const float h_min = *std::min_element(s.h.begin(), s.h.end());
    say.detail("  tree: " + std::to_string(np) + " particles from z = " + fmt("%.4g", std::exp(-lna) - 1.) + ": " + kinds + "; softening " +
        fmt("%.3g", 1e3 * h_min / kSplineH) + " kpc/h (comoving, the smallest); box " +
        fmt("%.6g", box) + " Mpc/h, mesh " + std::to_string(fp.mesh) + "^3 (tree force within " + fmt("%.3g", fp.rcut * s.r_s()) +
        " Mpc/h), " + std::to_string(threads) + " threads" + (s.gpu() ? ", tree forces on the GPU (" + s.gpu()->name() + ")" : std::string()) + "; read in " + fmt("%.1f", seconds() - began) + " s");

    const auto kick = [&](double u, double v) { return gauss(u, v, [&](double a) { return 1. / (a * expansion_e(a, om, ol, r.de)); }); };
    const auto drift = [&](double u, double v) { return gauss(u, v, [&](double a) { return 1. / (a * a * expansion_e(a, om, ol, r.de)); }); };
    const auto mesh_force = [&] {
        // the mesh somewhere else each time (R3 quasi-random sequence), so that its errors do not add up
        static const double alpha[3] = {0.8191725133961645, 0.6710436067037893, 0.5497004779019703};
        std::array<double, 3> off;
        for (int d = 0; d < 3; ++d) off[size_t(d)] = std::fmod(0.5 + n_mesh * alpha[d], 1.);
        ++n_mesh;
        s.long_forces(off);
    };
    // the largest step a particle's force allows, ln a
    const auto wanted = [&](size_t i, double a, double e) {
        double g2 = 0.;
        for (int d = 0; d < 3; ++d) {
            const double g = double(s.as[3 * i + d]) + s.al[3 * i + d];
            g2 += g * g;
        }
        return e * std::sqrt(2. * r.eta * (s.h[i] / kSplineH) * a * a * a / std::sqrt(g2 + 1e-60));
    };

    // ---- outputs, in the initial conditions' order
    fs::create_directories(r.outdir);
    const auto write_snapshot = [&](double a) {
        char name[64];
        std::snprintf(name, sizeof name, "snapshot_%03d.hdf5", out_no++);
        const fs::path file = r.outdir / name, tmp = r.outdir / (std::string(name) + ".part");
        std::vector<uint32_t> place(np);
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < int64_t(np); ++i) place[s.orig[size_t(i)]] = uint32_t(i);
        {
            h5::Id of = h5::create_file(tmp.string());
            h5::Id hdr = h5::create_group(of, "Header");
            h5::copy_attrs(ihdr, hdr);
            h5::set_attr_f64(hdr, "Time", a);
            h5::set_attr_f64(hdr, "Redshift", 1. / a - 1.);
            h5::set_attr_f64(hdr, "Omega0", om);
            h5::set_attr_f64(hdr, "OmegaLambda", ol);
            if (!r.de.lambda()) {
                h5::set_attr_f64(hdr, "DarkEnergyW0", r.de.w0);
                h5::set_attr_f64(hdr, "DarkEnergyWa", r.de.wa);
            }
            if (r.sigma8 > 0.) h5::set_attr_f64(hdr, "Sigma8", r.sigma8);
            if (ol == 0.) h5::set_attr_f64(hdr, "OmegaCurvature", 0.);
            if (h5::has_attr(hdr, "Flag_DoublePrecision")) h5::set_attr_i64(hdr, "Flag_DoublePrecision", r.double_coords ? 1 : 0);
            if (h5::exists(icf, "Zoom")) h5::copy_object(icf, "Zoom", of, "Zoom");
            const double vfac = 100. / std::pow(a, 1.5);
            const float fbox = float(box);
            for (const TypeBlock& b : blocks) {
                const std::string g = "PartType" + std::to_string(b.type);
                h5::Id grp = h5::create_group(of, g);
                h5::Id cx = h5::create_dataset(grp, "Coordinates", r.double_coords ? H5T_NATIVE_DOUBLE : H5T_NATIVE_FLOAT, {b.count, 3});
                h5::Id cv = h5::create_dataset(grp, "Velocities", H5T_NATIVE_FLOAT, {b.count, 3});
                h5::Id ci = h5::create_dataset(grp, "ParticleIDs", b.long_ids ? H5T_NATIVE_UINT64 : H5T_NATIVE_UINT32, {b.count});
                h5::Id cm = b.table_mass > 0. ? h5::Id() : h5::create_dataset(grp, "Masses", H5T_NATIVE_FLOAT, {b.count});
                h5::Id ids = h5::open_dataset(icf, g + "/ParticleIDs");
                h5::Id ims = b.table_mass > 0. ? h5::Id() : h5::open_dataset(icf, g + "/Masses");
                // the lattice sites go along: PS-DTFE's Lagrangian positions, so that it needs no second file
                h5::Id iq = h5::exists(icf, g + "/LatticeCoordinates") ? h5::open_dataset(icf, g + "/LatticeCoordinates") : h5::Id();
                h5::Id cq = iq.ok() ? h5::create_dataset(grp, "InitialCoordinates", H5T_NATIVE_FLOAT, {b.count, 3}) : h5::Id();
                std::vector<double> xb(r.double_coords ? 3 * std::min<hsize_t>(kChunk, b.count) : 0);
                std::vector<float> xf(r.double_coords ? 0 : 3 * std::min<hsize_t>(kChunk, b.count)), vb(3 * std::min<hsize_t>(kChunk, b.count));
                std::vector<uint64_t> ib(std::min<hsize_t>(kChunk, b.count));
                for (hsize_t lo = 0; lo < b.count; lo += kChunk) {
                    const hsize_t n = std::min<hsize_t>(kChunk, b.count - lo);
#pragma omp parallel for schedule(static)
                    for (int64_t i = 0; i < int64_t(n); ++i) {
                        const size_t q = place[b.first + lo + size_t(i)];
                        for (int d = 0; d < 3; ++d) {
                            double v = s.x[3 * q + d];
                            v -= box * std::floor(v / box);
                            if (v >= box) v = 0.;
                            if (r.double_coords) {
                                xb[3 * size_t(i) + d] = v;
                            } else {
                                const float w = float(v);
                                xf[3 * size_t(i) + d] = w >= fbox ? 0.f : w;
                            }
                            vb[3 * size_t(i) + d] = float(s.p[3 * q + d] * vfac);
                        }
                    }
                    if (r.double_coords) h5::write_rows(cx, lo, n, H5T_NATIVE_DOUBLE, xb.data());
                    else h5::write_rows(cx, lo, n, H5T_NATIVE_FLOAT, xf.data());
                    h5::write_rows(cv, lo, n, H5T_NATIVE_FLOAT, vb.data());
                    h5::read_rows(ids, lo, n, H5T_NATIVE_UINT64, ib.data());
                    h5::write_rows(ci, lo, n, H5T_NATIVE_UINT64, ib.data());
                    if (cm.ok()) {
                        h5::read_rows(ims, lo, n, H5T_NATIVE_FLOAT, vb.data());
                        h5::write_rows(cm, lo, n, H5T_NATIVE_FLOAT, vb.data());
                    }
                    if (cq.ok()) {
                        h5::read_rows(iq, lo, n, H5T_NATIVE_FLOAT, vb.data());
                        h5::write_rows(cq, lo, n, H5T_NATIVE_FLOAT, vb.data());
                    }
                }
            }
            on_disk(of, tmp);
        }
        put_in_place(tmp.string(), file.string());
        say("  tree: wrote " + file.string() + " (z = " + fmt("%.4g", 1. / a - 1.) + ")");
    };

    // ---- the restart file, written at the end of a base step beside the old one, then put in its place
    double write_s = kRestartBytes * double(np) / 1e8;
    const auto write_restart = [&](bool stop) {
        const double t = seconds();
        fs::create_directories(r.restart_file.parent_path());
        const fs::path tmp = r.restart_file.string() + ".part";
        std::error_code ec;
        fs::remove(tmp, ec);
        const double need = kRestartBytes * double(np) * 1.01 + 1e6;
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
            h5::Id f = h5::create_file(tmp.string());
            h5::Id g = h5::create_group(f, "Run");
            const std::pair<const char*, int64_t> ints[] = {{"Version", kVersion}, {"TreeSolver", 1}, {"Particles", int64_t(np)}, {"Mesh", fp.mesh},
                {"Steps", base_steps}, {"SubSteps", sub_steps}, {"MeshForces", n_mesh}, {"Outputs", out_no}, {"OutputsDone", int64_t(next_out)}};
            for (const auto& [k, v] : ints) h5::set_attr_i64(g, k, v);
            h5::set_attr_f64(g, "BoxSize", box);
            h5::set_attr_f64(g, "Time", std::exp(lna));
            h5::set_attr_f64(g, "LogTime", lna);
            h5::set_attr_f64(g, "OutputTimes", r.out_a, {hsize_t(r.out_a.size())});
            const std::pair<const char*, double> own[] = {{"Softening", r.softening}, {"OmegaMatter", om}, {"OmegaLambda", ol}, {"DarkEnergyW0", r.de.w0},
                {"DarkEnergyWa", r.de.wa}, {"ForceAccuracy", fp.alpha}, {"StepAccuracy", r.eta}, {"MaxStep", r.max_step}};
            for (const auto& [k, v] : own) h5::set_attr_f64(g, k, v);
            h5::write_rows(h5::create_dataset(f, "Coordinates", H5T_NATIVE_DOUBLE, {np, 3}), 0, np, H5T_NATIVE_DOUBLE, s.x.data());
            h5::write_rows(h5::create_dataset(f, "Momentum", H5T_NATIVE_FLOAT, {np, 3}), 0, np, H5T_NATIVE_FLOAT, s.p.data());
            h5::write_rows(h5::create_dataset(f, "Mass", H5T_NATIVE_FLOAT, {np}), 0, np, H5T_NATIVE_FLOAT, s.m.data());
            h5::write_rows(h5::create_dataset(f, "Order", H5T_NATIVE_UINT32, {np}), 0, np, H5T_NATIVE_UINT32, s.orig.data());
            h5::write_rows(h5::create_dataset(f, "Force", H5T_NATIVE_FLOAT, {3 * np}), 0, 3 * np, H5T_NATIVE_FLOAT, s.as.data());
            on_disk(f, tmp);
        } catch (const std::exception& e) {
            fs::remove(tmp, ec);
            if (gone) throw std::runtime_error(std::string(e.what()) + "; the restart file before it had to make room and is gone, so the "
                                               "run starts again from its initial conditions");
            throw;
        }
        sync_file(tmp);
        put_in_place(tmp.string(), fs::path(r.restart_file).string());
        write_s = seconds() - t;
        say.detail("  tree: restart file at z = " + fmt("%.4g", std::exp(-lna) - 1.) + " (" + fmt("%.1f", write_s) + " s)");
    };

    // ---- the run
    while (!r.resume && next_out < r.out_a.size() && r.out_a[next_out] <= a_ics * (1. + 1e-6)) {
        write_snapshot(r.out_a[next_out]);
        ++next_out;
    }
    if (next_out >= r.out_a.size()) return true;
    s.build();
    mesh_force();
    s.short_forces(0);
    if (!r.resume) s.short_forces(0);   // again, now that the size of the force is known
    s.stats = {};
    const double loop = seconds(), lna0 = lna, lna_end = std::log(r.out_a.back()), busy0 = s.gpu() ? s.gpu()->busy : 0.;
    const int64_t base0 = base_steps, sub0 = sub_steps;   // (of a run that goes on)
    double saved_at = seconds(), longest = 0., said = 0.;
    int bin_top = 0;
    bool finished = false, told_lost = false;
    while (true) {
        const double t_base = seconds(), a0 = std::exp(lna), e0 = expansion_e(a0, om, ol, r.de);
        // the base step: at most max_step, at most a quarter of r_s of rms motion, a whole number of them to the output
        double v2 = 0.;
#pragma omp parallel for schedule(static) reduction(+ : v2)
        for (int64_t i = 0; i < int64_t(np); ++i)
            for (int d = 0; d < 3; ++d) v2 += double(s.p[3 * size_t(i) + d]) * s.p[3 * size_t(i) + d];
        const double rms = std::sqrt(v2 / double(np)) / (a0 * a0 * e0);   // the motion per ln a, Mpc/h
        const double step = std::min(r.max_step, 0.25 * s.r_s() / std::max(rms, 1e-30));
        const double target = std::log(r.out_a[next_out]);
        const double steps = std::max(1., std::ceil((target - lna) / step * (1. - 1e-9)));
        const double lna1 = steps == 1. ? target : lna + (target - lna) / steps, base = lna1 - lna;

        const float half_long = float(kick(lna, lna + 0.5 * base));
        int deepest = 0;
#pragma omp parallel for schedule(guided, kShare) reduction(max : deepest)
        for (int64_t i = 0; i < int64_t(np); ++i) {
            const double w = wanted(size_t(i), a0, e0);
            int b = 0;
            while (b < kMaxBin && base / double(1 << b) > w) ++b;
            s.bin[size_t(i)] = uint8_t(b);
            deepest = std::max(deepest, b);
            for (int d = 0; d < 3; ++d) s.p[3 * size_t(i) + d] += s.al[3 * size_t(i) + d] * half_long;
        }
        const int64_t ticks = int64_t(1) << kMaxBin;
        const double tick = base / double(ticks);
        int64_t at = 0;
        while (at < ticks) {
            const int64_t len = ticks >> deepest;
            // the first half kick of the steps that start here, by bin
            std::array<float, kMaxBin + 1> k1{}, k2{};
            int low = kMaxBin + 1;   // the longest steps that start here
            for (int b = 0; b <= kMaxBin; ++b)
                if (at % (ticks >> b) == 0) {
                    low = std::min(low, b);
                    k1[size_t(b)] = float(kick(lna + at * tick, lna + (at + 0.5 * double(ticks >> b)) * tick));
                }
            const double dr = drift(lna + at * tick, lna + (at + len) * tick);
            s.push(low, k1.data(), dr);
            at += len;
            ++sub_steps;
            int first = kMaxBin + 1;   // the longest steps that end here
            for (int b = kMaxBin; b >= 0; --b)
                if (at % (ticks >> b) == 0) {
                    first = b;
                    k2[size_t(b)] = float(kick(lna + (at - 0.5 * double(ticks >> b)) * tick, lna + at * tick));
                }
            if (at == ticks) s.build();
            else s.renew(first);
            s.begin_short_forces(first);
            if (at == ticks) mesh_force();   // the base step's end: the smooth part anew (while a GPU is at the rest)
            s.end_short_forces();
            const double a = std::exp(lna + at * tick), e = expansion_e(a, om, ol, r.de);
            deepest = s.finish(first, [&](const uint32_t* which, size_t lo, size_t hi) {
                int top = 0;
                for (size_t j = lo; j < hi; ++j) {
                    const size_t i = which ? which[j] : j;
                    int b = s.bin[i];
                    if (b >= first) {
                        for (size_t d = 0; d < 3; ++d) s.p[3 * i + d] += s.as[3 * i + d] * k2[size_t(b)];
                        if (at < ticks) {   // the next step: shorter whenever needed, longer where the longer steps start
                            const double w = wanted(i, a, e);
                            while (b < kMaxBin && base / double(1 << b) > w) ++b;
                            while (b > first && base / double(1 << (b - 1)) <= w) --b;
                            s.bin[i] = uint8_t(b);
                        }
                    }
                    top = std::max(top, b);
                }
                return top;
            });
            bin_top = std::max(bin_top, deepest);
        }
        if (!s.gpu_lost.empty() && !told_lost) {
            told_lost = true;
            say("  tree: WARNING: the GPU gave up (" + s.gpu_lost + "): the CPU goes on alone");
        }
        const float half_long2 = float(kick(lna + 0.5 * base, lna1));
#pragma omp parallel for schedule(static)
        for (int64_t c = 0; c < int64_t(3 * np); ++c) s.p[size_t(c)] += s.al[size_t(c)] * half_long2;
        lna = lna1;
        ++base_steps;
        const double t = seconds();
        longest = std::max(longest, t - t_base);
        const bool out = steps == 1.;
        if (out || t - said > 20. || base_steps == 1) {
            said = t;
            const std::string step = "  tree: step " + std::to_string(base_steps) + ", z = " + fmt("%.4g", std::exp(-lna) - 1.) + ", ",
                              way = fmt("%.0f", 100. * (lna - lna0) / (lna_end - lna0)) + "% of ln a";
            say(step + secs(t - loop) + " so far, " + way, step +
                std::to_string(sub_steps) + " substeps, shortest 1/" + std::to_string(1 << bin_top) + "; " + secs(t - loop) + ", " +
                fmt("%.3g", s.stats.targets / double(np)) + " forces a particle (" + fmt("%.0f", s.stats.pp / std::max(1., s.stats.targets)) + " + " +
                fmt("%.0f", s.stats.pc / std::max(1., s.stats.targets)) + " interactions), " + way);
            bin_top = 0;
        }
        if (out) {
            write_snapshot(r.out_a[next_out]);
            if (++next_out >= r.out_a.size()) {
                finished = true;
                break;
            }
        }
        if (r.restart_file.empty()) continue;
        // (with an output as well: from then on only a restart file goes on with the run)
        if (r.stop_after > 0. && seconds() - began + 1.3 * longest + 1.5 * write_s > r.stop_after) {
            write_restart(true);
            break;
        }
        if (out || (r.restart_every > 0. && seconds() - saved_at >= r.restart_every)) {
            try {
                write_restart(false);
            } catch (const std::exception& ex) {   // (the run itself goes on)
                say(std::string("  tree: WARNING: ") + ex.what() + ": a stop now would lose the steps since the last one");
            }
            saved_at = seconds();
        }
    }
    if (finished && !r.restart_file.empty()) {
        std::error_code ec;
        fs::remove(r.restart_file, ec);
        fs::remove(r.restart_file.string() + ".part", ec);   // (of a write that a crash cut off)
    }
    const TreePm::Stats& c = s.stats;
    if (finished && s.gpu())
        say.detail("  tree: the GPU's groups had " + fmt("%.1f", c.targets / std::max(1., c.groups)) + " of 32 particles, " + fmt("%.3g", c.mended) +
            " trees' worth of particles were sorted again between the mesh steps; it was busy for " + secs(s.gpu()->busy - busy0));
    if (finished) {
        const std::string done = "  tree: done in " + secs(seconds() - began) + (base0 ? " since the restart: " : ": ") + std::to_string(base_steps - base0) + " mesh steps";
        say(done, done + ", " + std::to_string(sub_steps - sub0) + " substeps, " + fmt("%.3g", c.targets / double(np)) + " forces a particle; tree " + secs(c.t_sort) + " (" +
            std::to_string(c.builds) + " built), moments " + secs(c.t_moments) + ", short-range forces " + secs(c.t_walk) +
            ", mesh " + secs(c.t_mesh) + ", moving the particles " + secs(c.t_move));
    }
    return finished;
}

}  // namespace lamina
