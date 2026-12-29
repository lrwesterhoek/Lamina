// lamina zoom: a cluster (or any other place) of a DMO run simulated again with 2, 4 or 8 times its particles per
// axis, the rest of the box in ever larger particles. The parent is a run folder ('lamina dmo'): its initial
// conditions, its last snapshot and nothing else. Everything is built in: the region is traced back to the parent's
// lattice, refined (zoom_ics.h) and evolved with the tree solver (treepm.h); Gadget-4's settings on request.
//
// <parent>/clusters_NNN.json        the clusters of snapshot NNN ('--list')
// <folder>/zoom.json                what the zoom is
// <folder>/ics/ics.hdf5             PartType1 the finest particles, 2 to 5 ever larger ones; LatticeCoordinates
// <folder>/output/snapshot_NNN.hdf5
// <folder>/tree/restart.hdf5        while a run is under way
// <folder>/gadget4/...              with --code gadget4
// <folder>/cluster.json             the cluster in the zoom and in its parent ('--report')
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <omp.h>

#include "../base/batch_job.h"
#include "../base/cli.h"
#include "../halos/halo_so.h"
#include "../base/h5util.h"
#include "../base/keep_awake.h"
#include "../base/plan_lines.h"
#include "../runs/run_layout.h"
#include "../runs/run_times.h"
#include "../grids/spectral.h"
#include "../grids/theory.h"
#include "tools.h"
#include "../grids/tess_cache.h"
#include "../sim/treepm.h"
#include "../base/util.h"
#include "../sim/zoom_ics.h"

namespace lamina {

namespace {

namespace fs = std::filesystem;
const RunLines say;

constexpr int kExitTimeLimit = 75;               // stopped at a batch job's time limit with a restart file
constexpr int64_t kMinParticles = 100;           // of a cluster in the parent
constexpr double kIcsBytes = 68., kSnapshotBytes = 56., kRestartBytes = 56.;   // a particle, on the disk

std::string gn(double v, int digits = 4) { return fmt_g(v, digits); }

// a number of particles in two digits, written out: 36000
std::string round_count(double n) {
    const double unit = std::pow(10., std::max(0., std::floor(std::log10(std::max(n, 1.))) - 1.));
    return std::to_string(std::llround(n / unit) * std::llround(unit));
}

// "1.02e15" for a mass in 1e10 Msun/h, in Msun
std::string msun(double m, double h) {
    char b[32];
    std::snprintf(b, sizeof b, "%.2e", m * 1e10 / h);
    return b;
}

int number_of(const fs::path& file) {
    int k = -1, end = 0;
    const std::string n = file.filename().string();
    return std::sscanf(n.c_str(), "snapshot_%d.hdf5%n", &k, &end) == 1 && end == int(n.size()) ? k : -1;
}

std::vector<fs::path> snapshots_in(const fs::path& output) {
    std::vector<fs::path> v;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(output, ec))
        if (number_of(e.path()) >= 0) v.push_back(e.path());
    std::sort(v.begin(), v.end(), [](const fs::path& a, const fs::path& b) { return number_of(a) < number_of(b); });
    return v;
}

double time_of(const fs::path& file) {
    const auto a = h5::header_value(h5::open_file(file.string()), "Time");
    if (!a) throw std::runtime_error(file.string() + ": no Header/Time");
    return *a;
}

// the parent's snapshot of a number, or (-1) the one closest to today
fs::path pick_snapshot(const fs::path& parent, int number) {
    const auto all = snapshots_in(parent / "output");
    if (all.empty()) throw std::runtime_error("no snapshot_NNN.hdf5 in " + (parent / "output").string() + ": the parent is a finished 'lamina dmo' folder");
    fs::path best;
    double off = 1e300;
    for (const fs::path& f : all) {
        if (number >= 0) {
            if (number_of(f) == number) return f;
            continue;
        }
        if (const double d = std::abs(std::log(time_of(f))); d < off) off = d, best = f;
    }
    if (best.empty()) throw std::runtime_error("no snapshot " + std::to_string(number) + " in " + (parent / "output").string());
    return best;
}

json::object halo_json(const SoHalo& h, double hubble) {
    json::object o;
    o["m200c_msun"] = h.m200 * 1e10 / hubble;
    o["r200c_mpc_h"] = h.r200;
    o["m500c_msun"] = h.m500 * 1e10 / hubble;
    o["r500c_mpc_h"] = h.r500;
    o["x_mpc_h"] = json::array{h.centre[0], h.centre[1], h.centre[2]};
    if (h.particles) o["fof_particles"] = h.particles;
    if (h.next > 0.) o["next_heavier_mpc_h"] = h.next;
    return o;
}
SoHalo halo_from(const json::object& o, double hubble) {
    SoHalo h;
    h.m200 = json_num(o.at("m200c_msun")) * hubble / 1e10, h.r200 = json_num(o.at("r200c_mpc_h"));
    h.m500 = json_num(o.at("m500c_msun")) * hubble / 1e10, h.r500 = json_num(o.at("r500c_mpc_h"));
    for (size_t d = 0; d < 3; ++d) h.centre[d] = json_num(o.at("x_mpc_h").as_array().at(d));
    if (const json::value* v = o.if_contains("fof_particles")) h.particles = json_int(*v);
    if (const json::value* v = o.if_contains("next_heavier_mpc_h")) h.next = json_num(*v);
    return h;
}

// The clusters of a parent's snapshot, at least 'most' and all above a mass (1e10 Msun/h) if it has them: found once,
// kept in a small file beside the parent run's settings.
std::vector<SoHalo> clusters_of(const fs::path& parent, const fs::path& snapshot, size_t most, double hubble, double down_to = 0.) {
    const auto cut = [&](std::vector<SoHalo> l) {
        size_t k = std::min(most, l.size());
        while (k < l.size() && down_to > 0. && l[k - 1].m200 > down_to) ++k;
        l.resize(k);
        return l;
    };
    char name[64];
    std::snprintf(name, sizeof name, "clusters_%03d.json", number_of(snapshot));
    const fs::path file = parent / name;
    const std::string stamp = cache_file_stamp(snapshot.string());
    if (const auto j = read_json_file(file.string()); j && j->is_object()) {
        const json::object& o = j->as_object();
        const json::value *s = o.if_contains("snapshot_stamp"), *l = o.if_contains("clusters"), *w = o.if_contains("asked_for");
        if (s && l && w && s->is_string() && json_str(*s) == stamp && l->is_array()) {
            std::vector<SoHalo> out;
            for (const json::value& v : l->as_array()) out.push_back(halo_from(v.as_object(), hubble));
            const bool whole = int64_t(out.size()) < json_int(*w);     // the snapshot has no more
            if (whole || (size_t(json_int(*w)) >= most && (down_to <= 0. || (!out.empty() && out.back().m200 <= down_to)))) return cut(std::move(out));
        }
    }
    say("lamina zoom: looking for clusters in " + snapshot.string());
    const SoSnapshot s = read_so_snapshot(snapshot, theory::dmo_cosmology(snapshot.string(), (parent / "ics" / "ics.hdf5").string()));
    const std::vector<SoHalo> found = find_clusters(s, most, kMinParticles, down_to);
    json::object o;
    o["made_by"] = "lamina zoom --list";
    o["snapshot"] = snapshot.filename().string();
    o["snapshot_stamp"] = stamp;
    o["redshift"] = 1. / s.a - 1.;
    o["asked_for"] = int64_t(std::max(most, found.size()));
    json::array l;
    for (const SoHalo& h : found) l.push_back(halo_json(h, hubble));
    o["clusters"] = l;
    try {
        write_text_atomic(file.string(), py_json_dumps(o, 1) + "\n");
    } catch (const std::exception&) {   // (a parent on a read-only disk: found again next time)
    }
    return cut(found);
}

// the lattice sites (ID - id0) of the particles within r of a point
std::vector<int64_t> traced_sites(const fs::path& snapshot, const ZoomParent& p, const std::array<double, 3>& c, double r) {
    h5::Id f = h5::open_file(snapshot.string());
    h5::Id dx = h5::open_dataset(f, "PartType1/Coordinates"), di = h5::open_dataset(f, "PartType1/ParticleIDs");
    const hsize_t np = h5::shape_of(dx).rows(), chunk = 1 << 21;
    if (int64_t(np) != p.n * p.n * p.n) throw std::runtime_error(snapshot.string() + " and " + p.ics.string() + " hold different numbers of particles");
    std::vector<float> x(3 * size_t(std::min(chunk, np)));
    std::vector<uint64_t> id(size_t(std::min(chunk, np)));
    std::vector<int64_t> out;
    for (hsize_t lo = 0; lo < np; lo += chunk) {
        const hsize_t n = std::min(chunk, np - lo);
        h5::read_rows(dx, lo, n, H5T_NATIVE_FLOAT, x.data());
        std::vector<hsize_t> in;
        for (hsize_t i = 0; i < n; ++i) {
            double d2 = 0.;
            for (size_t d = 0; d < 3; ++d) {
                double e = double(x[3 * i + d]) - c[d];
                e -= p.box * std::nearbyint(e / p.box);
                d2 += e * e;
            }
            if (d2 < r * r) in.push_back(i);
        }
        if (in.empty()) continue;
        h5::read_rows(di, lo, n, H5T_NATIVE_UINT64, id.data());
        for (hsize_t i : in) {
            const uint64_t s = id[i] - p.id0;
            if (s >= uint64_t(np)) throw std::runtime_error(snapshot.string() + ": particle IDs that the initial conditions do not have");
            out.push_back(int64_t(s));
        }
    }
    return out;
}

// the parent's linear power (its shape is all that is used: the amplitude is measured in the parent's own waves)
std::function<double(double)> linear_power(const ZoomParent& p) {
    theory::Cosmo c;
    c.h = p.h, c.omega_m = p.omega_m, c.omega_l = p.omega_l, c.omega_b = kTngOmegaB, c.n_s = kTngNs;     // (lamina dmo's: they shape the power beyond the parent's)
    return [c](double k) {
        const double t = theory::transfer(k * c.h, c);
        return std::pow(k, c.n_s) * t * t;
    };
}

// a mean radial profile: the density in shells of equal log width, in critical densities, and the coarse part of the mass
json::object profile_of(const std::vector<SoShell>& p, double r200, double rho_crit) {
    constexpr int kPerDex = 10;
    json::array radius, density, coarse, count;
    size_t at = 0;
    for (int b = -3 * kPerDex; b < kPerDex / 2; ++b) {
        const double lo = r200 * std::pow(10., double(b) / kPerDex), hi = r200 * std::pow(10., double(b + 1) / kPerDex);
        double m = 0., big = 0.;
        int64_t n = 0;
        for (; at < p.size() && p[at].r < hi; ++at) {
            if (p[at].r < lo) continue;   // (inside the first shell)
            m += p[at].m, ++n;
            if (p[at].type != 1) big += p[at].m;
        }
        radius.push_back(std::sqrt(lo * hi) / r200);
        density.push_back(m / (4. / 3. * M_PI * (hi * hi * hi - lo * lo * lo) * rho_crit));
        coarse.push_back(m > 0. ? big / m : 0.);
        count.push_back(n);
    }
    json::object o;
    o["r_over_r200c"] = radius, o["density_over_critical"] = density, o["coarse_mass_fraction"] = coarse, o["particles"] = count;
    return o;
}

// Where the cluster's own matter is in a snapshot: the densest place among the particles whose lattice site is one of
// 'core' (the parent's sites, ascending). 'site' gives a particle ID's parent site. With 'around': among those within
// 'reach' of it, if any (before a merger the matter is in several clumps: the one meant).
std::array<double, 3> matter_place(const fs::path& snapshot, double box, const std::vector<int64_t>& core, const std::function<int64_t(uint64_t)>& site,
                                   const std::optional<std::array<double, 3>>& around = {}, double reach = 0.) {
    h5::Id f = h5::open_file(snapshot.string());
    h5::Id dx = h5::open_dataset(f, "PartType1/Coordinates"), di = h5::open_dataset(f, "PartType1/ParticleIDs");
    const hsize_t np = h5::shape_of(dx).rows(), chunk = 1 << 21;
    std::vector<float> x(3 * size_t(std::min(chunk, np)));
    std::vector<uint64_t> id(size_t(std::min(chunk, np)));
    SoSnapshot s;
    s.box = box;
    for (hsize_t lo = 0; lo < np; lo += chunk) {
        const hsize_t n = std::min(chunk, np - lo);
        h5::read_rows(di, lo, n, H5T_NATIVE_UINT64, id.data());
        std::vector<uint8_t> in(n, 0);
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < int64_t(n); ++i) in[size_t(i)] = std::binary_search(core.begin(), core.end(), site(id[size_t(i)]));
        if (std::find(in.begin(), in.end(), 1) == in.end()) continue;
        h5::read_rows(dx, lo, n, H5T_NATIVE_FLOAT, x.data());
        for (hsize_t i = 0; i < n; ++i)
            if (in[i]) s.x.insert(s.x.end(), &x[3 * i], &x[3 * i] + 3);
    }
    if (s.x.empty()) throw std::runtime_error(snapshot.string() + " has none of the cluster's particles");
    for (size_t t = 2; t < 7; ++t) s.first[t] = int64_t(s.x.size() / 3);
    if (around) {
        int64_t in = 0;
        for (size_t i = 0; i < s.x.size(); i += 3) {
            double d2 = 0.;
            for (size_t d = 0; d < 3; ++d) {
                double e = double(s.x[i + d]) - (*around)[d];
                e -= box * std::nearbyint(e / box);
                d2 += e * e;
            }
            in += d2 < reach * reach;
        }
        if (in >= 10) return shrinking_centre(s, *around, reach);
    }
    std::array<double, 3> c{s.x[0], s.x[1], s.x[2]}, sum{};
    reach = 0.;
    for (const bool second : {false, true})
        for (size_t i = 0; i < s.x.size(); i += 3) {
            double d2 = 0.;
            for (size_t d = 0; d < 3; ++d) {
                double e = double(s.x[i + d]) - c[d];
                e -= box * std::nearbyint(e / box);
                if (!second) sum[d] += e;
                else d2 += e * e;
            }
            reach = std::max(reach, std::sqrt(d2));
            if (!second && i + 3 == s.x.size())
                for (size_t d = 0; d < 3; ++d) c[d] += 3. * sum[d] / double(s.x.size());
        }
    return shrinking_centre(s, c, 1.01 * reach);
}

// The cluster as the zoom has it beside the parent's, and how clean its surroundings are.
void report(const fs::path& root, int number, bool as_json) {
    const auto j = read_json_file((root / "zoom.json").string());
    if (!j || !j->is_object()) throw std::runtime_error("no zoom.json in " + root.string());
    const json::object& z = j->as_object();
    const auto all = snapshots_in(root / "output");
    if (all.empty()) throw std::runtime_error("no snapshots in " + (root / "output").string() + " yet");
    fs::path file = all.back();
    if (number >= 0) {
        file.clear();
        for (const fs::path& f : all)
            if (number_of(f) == number) file = f;
        if (file.empty()) throw std::runtime_error("no snapshot " + std::to_string(number) + " in " + (root / "output").string());
    }
    const double hubble = json_num(z.at("cosmology").as_object().at("h"));
    const json::object& target = z.at("target").as_object();
    std::array<double, 3> c{};
    for (size_t d = 0; d < 3; ++d) c[d] = json_num(target.at("x_mpc_h").as_array().at(d));
    const double r = json_num(target.at("radius_mpc_h"));
    const fs::path ics = root / "ics" / "ics.hdf5";
    const SoSnapshot s = read_so_snapshot(file, theory::dmo_cosmology(file.string(), ics.string()));
    json::object out;
    out["snapshot"] = file.filename().string();
    out["redshift"] = 1. / s.a - 1.;
    if (const json::value* v = z.if_contains("cluster")) {
        const SoHalo chosen = halo_from(v->as_object(), hubble);     // in the parent, at the time it was chosen
        // the cluster is where its matter is: at another time than the parent's it was somewhere else
        std::vector<int64_t> core;
        int64_t n = 0, m = 1;
        {
            h5::Id f = h5::open_file(ics.string());
            h5::Id g = h5::open_group(f, "Zoom"), d = h5::open_dataset(g, "CoreSites");
            core.resize(size_t(h5::shape_of(d).rows()));
            h5::read_rows(d, 0, core.size(), H5T_NATIVE_INT64, core.data());
            n = h5::attr_ints(g, "ParentLattice").at(0), m = h5::attr_ints(g, "Refinement").at(0);
        }
        const auto place = matter_place(file, s.box, core, [&](uint64_t id) {
            const uint64_t nf = uint64_t(n * m), um = uint64_t(m);
            return int64_t((id / nf / nf / um * uint64_t(n) + id / nf % nf / um) * uint64_t(n) + id % nf / um);
        });
        const double near = 0.3 * chosen.r200, far = std::max(1.2 * r, 3. * chosen.r200);
        const SoHalo h = so_halo(s, place, near, far);
        if (!(h.m200 > 0.)) throw std::runtime_error("the cluster's matter has not formed one yet in " + file.string() + " (nothing there reaches 200 times the critical density)");
        const double rc = s.rho_crit(), fine = s.mass[1];
        const std::vector<SoShell> p = so_particles(s, h.centre, std::max(4. * h.r200, r * 1.2));
        double coarse[4] = {0., 0., 0., 0.}, inside[4] = {0., 0., 0., 0.};
        for (const SoShell& q : p)
            for (int k = 1; k < 4; ++k)
                if (q.r < k * h.r200) inside[k] += q.m, coarse[k] += q.type == 1 ? 0. : q.m;
        json::object zoom = halo_json(h, hubble);
        zoom["particles_in_r200c"] = int64_t(std::llround((h.m200 - h.m200_coarse) / fine));
        zoom["nearest_coarse_particle_r200c"] = h.nearest_coarse / h.r200;
        zoom["coarse_mass_within_1_2_3_r200c"] = json::array{coarse[1] / inside[1], coarse[2] / inside[2], coarse[3] / inside[3]};
        zoom["profile"] = profile_of(p, h.r200, rc);
        out["zoom"] = zoom;
        // the same matter in the parent's snapshot of this time, when there is one
        std::optional<SoHalo> parent;
        std::string why = "it has no snapshot of this time";
        double off = 0.;
        try {
            const json::object& pj = z.at("parent").as_object();
            const fs::path from = json_str(pj.at("snapshot")), pics = json_str(pj.at("ics"));
            fs::path at;
            double best = 0.01;
            for (const fs::path& f : snapshots_in(from.parent_path()))
                if (const double d = std::abs(time_of(f) / s.a - 1.); d < (f == from ? 0.01 : best)) at = f, best = f == from ? -1. : d;
            if (!at.empty()) {
                const SoSnapshot ps = read_so_snapshot(at, theory::dmo_cosmology(at.string(), pics.string()));
                if (at == from) {
                    parent = chosen;
                } else {
                    const ZoomParent lattice = read_zoom_parent(pics);
                    const auto site = [&](uint64_t id) { return int64_t(id - lattice.id0); };
                    parent = so_halo(ps, matter_place(at, ps.box, core, site, h.centre, std::max(1.5 * h.r200, 2. * lattice.spacing())), near, far);
                }
                for (size_t d = 0; d < 3; ++d) {
                    double e = h.centre[d] - parent->centre[d];
                    e -= s.box * std::nearbyint(e / s.box);
                    off += e * e;
                }
                off = std::sqrt(off);
                json::object po = halo_json(*parent, hubble);
                po["snapshot"] = at.filename().string();
                if (parent->m200 > 0.) po["profile"] = profile_of(so_particles(ps, parent->centre, 4. * parent->r200), parent->r200, ps.rho_crit());
                out["parent"] = po;
                out["offset_mpc_h"] = off;
            }
        } catch (const std::exception& e) {
            parent.reset();
            why = e.what();
        }
        if (as_json) {
            std::cout << py_json_dumps(out, 1) << std::endl;
        } else {
            say("lamina zoom: the cluster at z = " + gn(1. / s.a - 1.) + " (" + file.filename().string() + ")");
            const auto beside = [&](const std::string& text) { return parent ? " (" + text + ")" : std::string(); };
            say("  M200c " + msun(h.m200, hubble) + " Msun" + (parent ? beside("the parent's " + msun(parent->m200, hubble)) : "") + ", R200c " + gn(h.r200 / hubble) +
                " Mpc" + (parent ? beside(gn(parent->r200 / hubble)) : "") + ", " + std::to_string(json_int(zoom.at("particles_in_r200c"))) + " particles inside" +
                (parent ? beside("the parent's " + std::to_string(std::llround(parent->m200 / json_num(z.at("parent").as_object().at("particle_mass_1e10_msun_h"))))) +
                              ", its centre " + gn(off / hubble, 3) + " Mpc from the parent's"
                        : "; the parent is left out: " + why));
            say(h.nearest_coarse < far ? "  the nearest larger particle is " + gn(h.nearest_coarse / h.r200, 3) + " R200c from the centre; of the mass within 1, 2 and 3 R200c " +
                    gn(100. * coarse[1] / inside[1], 2) + "%, " + gn(100. * coarse[2] / inside[2], 2) + "% and " + gn(100. * coarse[3] / inside[3], 2) + "% is in larger particles"
                                       : "  no larger particle within " + gn(far / h.r200, 3) + " R200c");
        }
    } else {
        const std::vector<SoShell> p = so_particles(s, c, 1.5 * r);
        double near = 1.5 * r, m = 0., big = 0.;
        for (const SoShell& q : p) {
            if (q.type != 1) near = std::min(near, double(q.r));
            if (q.r < r) m += q.m, big += q.type == 1 ? 0. : q.m;
        }
        out["nearest_coarse_particle_mpc_h"] = near;
        out["coarse_mass_within_radius"] = m > 0. ? big / m : 0.;
        out["density_over_mean"] = m / (4. / 3. * M_PI * r * r * r * kRhoCrit10 * s.c.omega_m);
        if (as_json) std::cout << py_json_dumps(out, 1) << std::endl;
        else say("lamina zoom: at z = " + gn(1. / s.a - 1.) + " the nearest larger particle is " + gn(near) + " Mpc/h from the centre; within " + gn(r) +
                 " Mpc/h " + gn(m > 0. ? 100. * big / m : 0., 2) + "% of the mass is in larger particles");
    }
    write_text_atomic((root / "cluster.json").string(), py_json_dumps(out, 1) + "\n");
}

// Gadget-4's compile options and parameters for these initial conditions
void write_gadget(const fs::path& root, const ZoomParent& p, const ZoomTiles& t, int refine, double soft, const std::vector<double>& zs, double extent, int mesh, int ranks) {
    fs::create_directories(root / "gadget4");
    const bool fine_mesh = extent < p.box / 9.;   // (Gadget-4 stops when the finest particles span an eighth of the box)
    // MB a rank, reserved at the start: the particles and their tree, the meshes (the fine one is padded to twice its side),
    // and half as much again for ranks that hold more than others
    const double cells = double(mesh) * mesh * mesh, bytes = 210. * double(t.count()) + 12. * cells + (fine_mesh ? 96. * cells : 0.);
    const long maxmem = std::max(2000L, long(1.5 * bytes / ranks / 1e6));
    std::ofstream c(root / "gadget4" / "Config.sh");
    c << "# written by lamina zoom: Gadget-4's compile options for ics/ics.hdf5\n"
      << "PERIODIC\nSELFGRAVITY\nRANDOMIZE_DOMAINCENTER\nNTYPES=6\nNSOFTCLASSES=5\nINDIVIDUAL_GRAVITY_SOFTENING=32\n"
      << "PMGRID=" << mesh << "\n" << (fine_mesh ? "PLACEHIGHRESREGION=2\nHRPMGRID=" + std::to_string(mesh) + "\n" : std::string())
      << "TREEPM_NOTIMESPLIT\nPOSITIONS_IN_64BIT\nIDS_64BIT\nDOUBLEPRECISION=2\n";
    std::ofstream o(root / "gadget4" / "outputs.txt");
    for (double z : zs) o << fmt_g(1. / (1. + z), 10) << " 1\n";
    std::ofstream q(root / "gadget4" / "param.txt");
    const double spacing = p.spacing() / refine;
    q << "% written by lamina zoom (paths from the zoom's folder, where run_zoom.sh starts Gadget-4: it reads a\n"
         "% value up to its first space)\nInitCondFile ics/ics\nOutputDir output\nSnapshotFileBase snapshot\nOutputListFilename gadget4/outputs.txt"
      << "\nICFormat 3\nSnapFormat 3\nTimeLimitCPU 1e9\nCpuTimeBetRestartFile 7200\nMaxMemSize " << maxmem << "\nTimeBegin " << fmt_g(p.a, 12)
      << "\nTimeMax " << fmt_g(1. / (1. + zs.back()), 12) << "\nComovingIntegrationOn 1\nOmega0 " << fmt_g(p.omega_m, 10) << "\nOmegaLambda "
      << fmt_g(p.omega_l, 10) << "\nOmegaBaryon 0\nHubbleParam " << fmt_g(p.h, 10) << "\nHubble 100\nBoxSize " << fmt_g(p.box, 12)
      << "\nOutputListOn 1\nTimeBetSnapshot 0\nTimeOfFirstSnapshot 0\nTimeBetStatistics 0.05\nNumFilesPerSnapshot 1\n"
         "MaxFilesWithConcurrentIO 1\nErrTolIntAccuracy 0.012\nCourantFac 0.3\nMaxSizeTimestep 0.01\nMinSizeTimestep 0\n"
         "TypeOfOpeningCriterion 1\nErrTolTheta 0.7\nErrTolThetaMax 1.0\nErrTolForceAcc 0.0025\nTopNodeFactor 5\n"
         "ActivePartFracForNewDomainDecomp 0.01\nActivePartFracForPMinsteadOfEwald 0.05\nDesNumNgb 64\nMaxNumNgbDeviation 1\n"
         "UnitLength_in_cm 3.08567758e24\nUnitMass_in_g 1.989e43\nUnitVelocity_in_cm_per_s 1e5\nGravityConstantInternal 0\nArtBulkViscConst 1.0\nMinEgySpec 0\nInitGasTemp 0\n";
    double last = soft * spacing;
    for (int k = 0; k < 5; ++k) {
        double side = k < 4 ? t.side[size_t(k) + 1] : 0.;   // in finest spacings
        if (k == 4 && !t.type[5].empty()) {
            double m = 0.;
            for (const auto& v : t.type[5]) m += double(v.sx) * v.sy * v.sz;
            side = std::cbrt(m / double(t.type[5].size()));
        }
        if (side > 0.) last = soft * spacing * side;
        q << "SofteningComovingClass" << k << " " << fmt_g(last, 6) << "\nSofteningMaxPhysClass" << k << " " << fmt_g(last, 6) << "\n";
    }
    q << "SofteningClassOfPartType0 0\n";
    for (int k = 1; k < 6; ++k) q << "SofteningClassOfPartType" << k << " " << k - 1 << "\n";
}

std::array<double, 3> three_numbers(const std::string& s, const char* what) {
    std::array<double, 3> v{};
    char tail = 0;
    if (std::sscanf(s.c_str(), "%lf,%lf,%lf%c", &v[0], &v[1], &v[2], &tail) != 3) throw std::runtime_error(std::string(what) + " takes x,y,z in Mpc/h");
    return v;
}

std::vector<double> redshift_list(const std::string& s) {
    std::vector<double> z;
    std::stringstream in(s);
    std::string w;
    while (std::getline(in, w, ',')) {
        size_t used = 0;
        double v = 0.;
        try {
            v = std::stod(w, &used);
        } catch (const std::exception&) {
            used = 0;
        }
        if (!used || used != w.size() || !(v >= -0.99)) throw std::runtime_error("--redshifts takes numbers, comma separated (from -0.99 on)");
        z.push_back(v);
    }
    if (z.empty()) throw std::runtime_error("--redshifts is empty");
    std::sort(z.begin(), z.end(), std::greater<double>());
    z.erase(std::unique(z.begin(), z.end()), z.end());
    return z;
}

struct Options {
    std::string folder, out, at, redshifts = "0", code = "tree";
    int number = 20, halo = 0, snapshot = -1, refine = 4, grow = 2, coarsest = 0, mesh = 0, threads = 0;
    double mass = 0., radius = 0., trace = 5., pad = 6., soft = 1. / 60, eta = 0.025, max_step = 0.03, alpha = 0.005, restart_minutes = 30., time_reserve = 0.;
    uint64_t seed = 1;
    bool list = false, as_json = false, ics_only = false, write_only = false, resume = false, report = false;
};

times::Timing zoom_work(double particles, int mesh, double z) { return times::simulation("zoom, tree", particles, mesh, z); }

// the run itself: from the initial conditions, or from the restart file
int evolve(const fs::path& root, const json::object& z, const Options& o, bool resume) {
    TreeRun r;
    r.ics = root / "ics" / "ics.hdf5";
    r.outdir = root / "output";
    r.restart_file = root / "tree" / "restart.hdf5";
    const json::object& c = z.at("cosmology").as_object();
    r.omega_m = json_num(c.at("Omega_m")), r.omega_l = json_num(c.at("Omega_L"));
    r.de.w0 = json_num(c.at("w0")), r.de.wa = json_num(c.at("wa"));
    const json::object& t = z.at("tree").as_object();
    r.force.mesh = int(json_int(t.at("mesh")));
    r.force.alpha = json_num(t.at("alpha"));
    r.softening = json_num(t.at("softening")), r.eta = json_num(t.at("eta")), r.max_step = json_num(t.at("max_step"));
    for (const json::value& v : z.at("redshifts").as_array()) r.out_a.push_back(1. / (1. + json_num(v)));
    std::sort(r.out_a.begin(), r.out_a.end());
    r.threads = o.threads;
    r.restart_every = o.restart_minutes > 0. ? 60. * o.restart_minutes : 1e18;
    r.resume = resume;
    const double left = batch_job::seconds_left();
    if (left > 0.) r.stop_after = std::max(60., left - (o.time_reserve > 0. ? 60. * o.time_reserve : std::max(300., 0.02 * left)));
    mind_the_power(say);
    const auto t0 = std::chrono::steady_clock::now();
    const auto cost = server_cost(r.ics.string(), false);
    auto work = zoom_work(cost ? double(cost->particles) : 0, r.force.mesh, 1. / r.out_a.back() - 1.);
    bool on_gpu = false;
    r.on_gpu = &on_gpu;
    if (!run_treepm(r, say)) {
        say("lamina zoom: stopped before the job's time limit; 'lamina zoom " + root.string() + " --continue' goes on");
        return kExitTimeLimit;
    }
    if (!resume && cost) {
        work.engine = on_gpu ? "CPU + GPU" : "CPU";
        work.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), work.peak_gb = times::own_peak_gb();
        times::record(work);
    }
    say("lamina zoom: done; snapshots in " + (root / "output").string() + peak_memory());
    try {
        report(root, -1, false);
    } catch (const std::exception& e) {      // (the run is done all the same)
        say(std::string("lamina zoom: the run is done, but its cluster could not be measured: ") + e.what());
    }
    return 0;
}

po::options_description options_of(Options& o) {
    po::options_description opts(
        "lamina zoom <parent folder> --list\n"
        "lamina zoom <parent folder> --halo N [--refine 4] [-o FOLDER] [--redshifts LIST]\n"
        "lamina zoom <zoom folder> --continue | --report\n\n"
        "A cluster of a dark-matter-only (DMO) run ('lamina dmo'), its parent, simulated again with 2, 4 or 8 times the "
        "particles per axis, in the same surroundings.\n\n"
        "Options");
    opts.add_options()("help,h", "this help")
        ("list", po::bool_switch(&o.list), "the parent run's most massive clusters: number, mass, radius, place")
        ("number", po::value(&o.number), "how many clusters to list (default 20)")
        ("snapshot", po::value(&o.snapshot), "find clusters in this snapshot of the parent run (default: closest to z = 0); --report: "
                                             "of the zoom")
        ("halo", po::value(&o.halo), "zoom in on this cluster of the list (1: the most massive)")
        ("mass", po::value(&o.mass), "zoom in on the cluster whose M200c in Msun is closest to this")
        ("at", po::value(&o.at), "zoom in on a place, x,y,z in Mpc/h, with --radius")
        ("radius", po::value(&o.radius), "refine all matter that ends within this distance, in Mpc/h (default: --trace)")
        ("trace", po::value(&o.trace), "the same in R200c of the cluster (default 5)")
        ("refine", po::value(&o.refine), "times the parent run's particles per axis: 2, 4 (default) or 8")
        ("redshifts", po::value(&o.redshifts), "output redshifts, comma separated (default 0)")
        ("out,o", po::value(&o.out), "the zoom's folder (default beside the parent run: <parent folder>-zoom-halo<N>-<refine>x)")
        ("softening", po::value(&o.soft), "comoving softening in mean spacings of each kind of particle (default 1/60)")
        ("mesh", po::value(&o.mesh), "the gravity mesh's cells a side (default: by size)")
        ("zoom-seed", po::value(&o.seed), "the seed of the added small-scale waves (default 1)")
        ("code", po::value(&o.code), "tree (default, built in) or gadget4 (writes its settings and run_zoom.sh, runs nothing)")
        ("ics-only", po::bool_switch(&o.ics_only), "make the initial conditions, do not run them")
        ("write-only", po::bool_switch(&o.write_only), "say what the zoom would take, write nothing")
        ("continue", po::bool_switch(&o.resume), "go on with a run that stopped, from its restart file")
        ("restart-minutes", po::value(&o.restart_minutes), "minutes between restart files (default 30; 0: only with each output)")
        ("report", po::bool_switch(&o.report), "the cluster in the zoom's last snapshot beside the parent's (also in "
                                               "cluster.json)")
        ("json", po::bool_switch(&o.as_json), "print --list and --report as JSON")
        ("verbose", kVerboseHelp)
        ("threads", po::value(&o.threads), "threads (default: the CPUs of this computer or batch job)");
    return opts;
}

po::options_description hidden_options(Options& o) {
    po::options_description hidden;
    hidden.add_options()("path", po::value(&o.folder))
        ("grow", po::value(&o.grow), "parent sites added around the traced ones (default 2)")
        ("pad", po::value(&o.pad), "the least thickness of each particle kind's shell, in its own sides (default 6)")
        ("coarsest", po::value(&o.coarsest), "the largest particles' side in parent spacings, a power of 2")
        ("eta", po::value(&o.eta), "the time steps: sqrt(2 eta softening / acceleration) (default 0.025)")
        ("max-step", po::value(&o.max_step), "the longest step in ln a (default 0.03)")
        ("force-error", po::value(&o.alpha), "the tree's error allowed, of a particle's force (default 0.005)")
        ("time-reserve", po::value(&o.time_reserve), "minutes before a batch job's end at which the run has stopped");
    return hidden;
}

fs::path folder_of(const std::string& p) { return fs::path(lamina_folder(fs::absolute(p).lexically_normal().generic_string())); }

// a zoom's own folder: its cluster described, or its run gone on with
int go_on(const fs::path& root, const Options& o) {
    if (o.list || o.halo || o.mass > 0. || !o.at.empty())
        throw std::runtime_error(root.string() + " is a zoom: a new one starts from a DMO run's folder");
    const auto j = read_json_file((root / "zoom.json").string());
    if (!j || !j->is_object()) throw std::runtime_error((root / "zoom.json").string() + " cannot be read");
    if (o.report) {
        report(root, o.snapshot, o.as_json);
        return 0;
    }
    if (!o.resume) throw std::runtime_error(root.string() + " is a zoom: --report describes its cluster, --continue goes on with its run");
    if (const json::value* code = j->as_object().if_contains("code"); code && json_str(*code) == "gadget4")
        throw std::runtime_error(root.string() + " is a zoom for Gadget-4: run_zoom.sh runs it, and Gadget-4 goes on from its own restart files");
    const bool stopped = fs::exists(root / "tree" / "restart.hdf5");
    const size_t had = snapshots_in(root / "output").size();
    if (!stopped && had >= j->as_object().at("redshifts").as_array().size())
        throw std::runtime_error("the run in " + root.string() + " is done: all its snapshots are there");
    if (!stopped && had) say("lamina zoom: no restart file in " + (root / "tree").string() + ": the run starts again from its initial conditions");
    if (!fs::exists(root / "ics" / "ics.hdf5")) throw std::runtime_error("no ics/ics.hdf5 in " + root.string());
    const runs::FolderHold hold(root.string(), "lamina zoom");
    return evolve(root, j->as_object(), o, stopped);
}

// a new zoom's options against its parent's initial conditions; throws what is wrong
void check_options(const Options& o, const fs::path& parent_ics, const std::vector<double>& zs) {
    if (const auto t = h5_attr(parent_ics.string(), "Header", "Time"); t && !t->empty())
        for (double z : zs)
            if (1. / (1. + z) < t->at(0) * (1. - 1e-6)) throw std::runtime_error("the zoom starts at z = " + gn(1. / t->at(0) - 1., 4) + ": give lower redshifts");
    if (o.code != "tree" && o.code != "gadget4") throw std::runtime_error("--code takes tree or gadget4");
    if (o.number < 1) throw std::runtime_error("--number takes 1 or more");
    if (!(o.soft > 0. && o.soft <= 0.2)) throw std::runtime_error("--softening takes a fraction of the particle spacing, up to 0.2");
    if (!(o.trace > 0.) || !(o.radius >= 0.)) throw std::runtime_error("--trace and --radius take positive sizes");
    if (o.grow < 0 || !(o.pad >= 1.)) throw std::runtime_error("--grow takes 0 or more, --pad 1 or more");
    if (int(o.halo != 0) + int(o.mass > 0.) + int(!o.at.empty()) + int(o.list) != 1)
        throw std::runtime_error("give one of --list, --halo N, --mass M and --at x,y,z");
    if (!o.at.empty() && !(o.radius > 0.)) throw std::runtime_error("--at goes with --radius");
}

void list_clusters(const fs::path& root, const fs::path& snapshot, const Options& o, double hubble) {
    const auto l = clusters_of(root, snapshot, size_t(o.number), hubble);
    if (o.as_json) {
        json::object out;
        out["snapshot"] = snapshot.string();
        const double z = 1. / time_of(snapshot) - 1.;
        out["redshift"] = std::abs(z) < 1e-6 ? 0. : z;
        out["h"] = hubble;
        json::array a;
        for (const SoHalo& h : l) a.push_back(halo_json(h, hubble));
        out["clusters"] = a;
        std::cout << py_json_dumps(out, 1) << std::endl;
        return;
    }
    std::printf("%s, z = %s: %zu clusters by M200c\n", snapshot.string().c_str(), gn(1. / time_of(snapshot) - 1., 3).c_str(), l.size());
    std::printf("  no.   M200c [Msun]   R200c [Mpc]   FoF particles   x, y, z [Mpc/h]               nearest heavier one [Mpc]\n");
    for (size_t i = 0; i < l.size(); ++i)
        std::printf("%5zu   %12s   %11.2f   %13lld   %8.2f %8.2f %8.2f   %s\n", i + 1, msun(l[i].m200, hubble).c_str(), l[i].r200 / hubble,
                    (long long)l[i].particles, l[i].centre[0], l[i].centre[1], l[i].centre[2],
                    l[i].next > 0. ? gn(l[i].next / hubble, 3).c_str() : "-");
}

// what is refined: all matter that ends within 'radius' of 'centre' (Mpc/h), around a cluster of the parent or a place
struct Target {
    std::optional<SoHalo> cluster;
    int rank = 0;                                // the cluster's number in the list
    std::array<double, 3> centre{};
    double radius = 0;
};

Target target_of(const fs::path& root, const fs::path& snapshot, const Options& o, double hubble) {
    Target t;
    if (!o.at.empty()) {
        t.centre = three_numbers(o.at, "--at");
        t.radius = o.radius;
        return t;
    }
    const double wanted = o.mass * hubble / 1e10;      // all clusters above it
    const auto l = clusters_of(root, snapshot, size_t(std::max(o.number, o.halo)), hubble, wanted);
    if (l.empty()) throw std::runtime_error("no clusters of " + std::to_string(kMinParticles) + " particles or more in " + snapshot.string());
    if (o.halo) {
        if (o.halo < 1 || size_t(o.halo) > l.size()) throw std::runtime_error("--halo takes 1 to " + std::to_string(l.size()));
        t.rank = o.halo;
    } else {
        const auto off = [&](const SoHalo& h) { return std::abs(std::log(h.m200 * 1e10 / hubble / o.mass)); };
        for (size_t i = 0; i < l.size(); ++i)
            if (!t.rank || off(l[i]) < off(l[size_t(t.rank) - 1])) t.rank = int(i) + 1;
        if (const double m = l[size_t(t.rank) - 1].m200; std::abs(m / wanted - 1.) > 0.1)
            say("  WARNING: the cluster closest to " + msun(wanted, hubble) + " Msun has " + msun(m, hubble));
    }
    t.cluster = l[size_t(t.rank) - 1];
    t.centre = t.cluster->centre;
    t.radius = o.radius > 0. ? o.radius : o.trace * t.cluster->r200;
    return t;
}

// the region at the parent's start, the particles it takes and the gravity mesh
struct Plan {
    ZoomParent p;
    ZoomLevels levels;
    std::vector<int64_t> sites;
    ZoomRegion region;
    ZoomTiles tiles;
    int mesh = 0;
    double extent = 0;                           // of the region, Mpc/h
    double fine_mass = 0;                        // 1e10 Msun/h
    double particles() const { return double(tiles.count()); }
};

Plan plan_of(const fs::path& parent_ics, const fs::path& snapshot, const Target& t, const Options& o, const theory::Cosmo& universe) {
    Plan z;
    ZoomParent& p = z.p;
    p = read_zoom_parent(parent_ics);
    p.omega_l = universe.omega_l;
    if (o.code == "gadget4" && (!universe.de.lambda() || p.omega_l == 0.))
        throw std::runtime_error("the parent's dark energy is not Gadget-4's cosmological constant: use the built-in solver (--code tree)");
    if (t.radius > 0.25 * p.box) throw std::runtime_error(std::string("the region would span over half the box: ") + (t.cluster ? "choose another cluster" : "lower --radius"));
    z.levels.refine = o.refine, z.levels.pad = o.pad, z.levels.coarsest = o.coarsest ? o.coarsest : zoom_coarsest(p.n);
    z.sites = traced_sites(snapshot, p, t.centre, t.radius);
    z.region = make_zoom_region(p.n, z.sites, o.grow, zoom_reach(z.levels, p.n));
    z.tiles = make_zoom_tiles(p.n, z.region, z.levels);
    z.fine_mass = p.site_mass / std::pow(double(o.refine), 3);
    // the mesh: about one cell per mean spacing of all particles, 256 to 1024 a side, a good size for the transform
    z.mesh = o.mesh;
    if (!z.mesh) {
        z.mesh = 128;
        while (z.mesh < 1024 && z.mesh < 1.5 * std::cbrt(z.particles())) z.mesh *= 2;
    }
    if (z.mesh < 32 || z.mesh > 4096 || z.mesh % 2) throw std::runtime_error("--mesh takes an even number from 32 to 4096");
    z.extent = double(*std::max_element(z.region.size.begin(), z.region.size.end())) * p.spacing();
    return z;
}

double disk_gb(const Plan& z, const Options& o, size_t snapshots) {
    return 1e-9 * z.particles() * (kIcsBytes + kSnapshotBytes * double(snapshots) + (o.code == "tree" ? 2. * kRestartBytes : 0.));
}

// the zoom in words: what is refined, how many particles, the memory, the disk and the time it takes
void say_plan(const Plan& plan, const Target& target, const Options& o, const fs::path& snapshot, const std::vector<double>& zs, double hubble) {
    const ZoomParent& p = plan.p;
    const ZoomTiles& tiles = plan.tiles;
    const std::optional<SoHalo>& cluster = target.cluster;
    const std::array<double, 3>& centre = target.centre;
    const double np = plan.particles(), hm = plan.fine_mass;
    if (!o.write_only) say(version_line());
    if (cluster) {
        say("lamina zoom: cluster " + std::to_string(target.rank) + " of " + snapshot.string() + " (z = " + gn(1. / time_of(snapshot) - 1., 3) + "): M200c " +
            msun(cluster->m200, hubble) + " Msun, R200c " + gn(cluster->r200 / hubble, 3) + " Mpc, " + std::to_string(std::llround(cluster->m200 / p.site_mass)) + " particles inside");
    } else {
        say("lamina zoom: the matter that ends within " + gn(target.radius) + " Mpc/h of (" + gn(centre[0]) + ", " + gn(centre[1]) + ", " + gn(centre[2]) + ") Mpc/h");
    }
    say.detail("  " + std::to_string(plan.sites.size()) + kZoomSites + gn(target.radius / hubble, 3) + " Mpc; the region refined holds " + std::to_string(plan.region.sites) +
        " parent sites, " + gn(plan.extent / hubble, 3) + " Mpc across at the start");
    std::string kinds;
    size_t coarser = 0;
    for (size_t k = 2; k < 6; ++k)
        if (const size_t n = tiles.type[k].size()) coarser += n, kinds += ", " + std::to_string(n) + (k < 5 ? " of " + gn(std::pow(double(tiles.side[k]), 3)) + " times their mass" : " larger still");
    const std::string fine = "  particles: " + std::to_string(tiles.type[1].size()) + " fine (" + msun(hm, hubble) + " Msun" + (cluster ? ", about " + round_count(cluster->m200 / hm) + " inside R200c)" : ")"),
                      soft = "; softening " + gn(1e3 * o.soft * p.spacing() / o.refine / hubble, 3) + " kpc";
    const double gb = treepm_memory_gb(np, plan.mesh), ram = physical_memory_bytes() / gb::kMemory,
                 ics_gb = zoom_ics_memory_gb(p.n, plan.region, plan.levels, np);
    say(plan_lines::memory(std::max(gb, ics_gb), ram) + "; disk: " + gn(disk_gb(plan, o, zs.size()), 3) + " GB in all, " +
        gn(1e-9 * np * kSnapshotBytes, 3) + " GB a snapshot");
    if (o.code == "tree" && !o.ics_only)
        if (const auto t = times::expect(zoom_work(np, plan.mesh, *std::min_element(zs.begin(), zs.end())))) say("  time: " + times::about(*t));
    if (!o.ics_only) say(plan_lines::mesh(plan.mesh));
    say(fine + (coarser ? ", " + std::to_string(coarser) + " coarser" : "") + soft, fine + kinds + soft);
    if (ram > 0. && std::max(gb, ics_gb) > 0.9 * ram) say("  WARNING: more than this computer's memory: a smaller --refine or --trace");
    else if (const std::string w = plan_lines::little_free(std::max(gb, ics_gb)); !w.empty()) say(w);
    if (cluster && cluster->m200 / p.site_mass < 500.)
        say("  WARNING: under 500 parent particles within R200c: the region it forms from is uncertain");
}

// throws when the folder holds something this zoom would write over
void check_folder(const fs::path& dir, const Plan& plan, const Target& target, const Options& o) {
    const double radius = target.radius;
    const ZoomRegion& region = plan.region;
    if (fs::exists(dir / "output") && !snapshots_in(dir / "output").empty())
        throw std::runtime_error(dir.string() + " holds a zoom's snapshots already: another folder with -o, or delete it");
    if (fs::exists(dir / "tree" / "restart.hdf5"))
        throw std::runtime_error(dir.string() + " holds a stopped run: 'lamina zoom " + dir.string() + " --continue', or delete it");
    // (its initial conditions made again are fine, another zoom's in their place are not)
    if (const auto old = read_json_file((dir / "zoom.json").string()); old && old->is_object()) {
        const json::object& w = old->as_object();
        const json::object& t = w.at("target").as_object();
        bool same = json_int(w.at("refine")) == o.refine && json_int(w.at("zoom_seed")) == int64_t(o.seed) && json_int(w.at("region_sites")) == region.sites &&
                    std::abs(json_num(t.at("radius_mpc_h")) - radius) < 1e-9 * radius;
        for (size_t d = 0; d < 3; ++d) same = same && std::abs(json_num(t.at("x_mpc_h").as_array().at(d)) - target.centre[d]) < 1e-6;
        if (!same) throw std::runtime_error(dir.string() + " holds another zoom: another folder with -o, or delete it");
    }
}

// the fields around the cluster: a window of the box's grid (cells of about 1/50 R200c, or 1/200 of the region)
void add_window(json::object& z, const Plan& plan, const Target& t, const std::string& code) {
    int species = 0;
    for (size_t k = 0; k < 6; ++k)
        if (!plan.tiles.type[k].empty()) species |= 1 << k;
    const double half = t.cluster ? 2.5 * t.cluster->r200 : t.radius;
    const int64_t grid = std::min<int64_t>(65536, std::llround(plan.p.box / (half / 128.)));
    std::vector<double> edges;
    for (size_t d = 0; d < 3; ++d) {
        const double lo = t.centre[d] - half < 0. ? t.centre[d] - half + plan.p.box : t.centre[d] - half;
        edges.push_back(lo), edges.push_back(lo + 2. * half);
    }
    std::string w;
    for (const double e : runs::cube_window(edges, plan.p.box, grid)) w += " " + gn(e, 9);
    // (a zoom's own snapshots carry the lattice sites; Gadget-4's do not)
    json::array wj;
    std::istringstream ws(w);
    for (double v; ws >> v;) wj.push_back(v);
    z["window"] = json::object{{"grid", grid}, {"mpc_h", wj}};
    z["ps_dtfe"] = "--input-format 105 7 " + std::to_string(species) + " --periodic --mpc-unit 1 " +
                   (code == "tree" ? "" : "--ps-lagrangian-input ics/ics.hdf5 ") + "--grid " + std::to_string(grid) + " --grid-window" + w;
}

// zoom.json: what the zoom is
json::object describe(const Plan& plan, const Target& t, const Options& o, const fs::path& root, const fs::path& snapshot,
                      const std::vector<double>& zs, const theory::Cosmo& universe) {
    const fs::path parent_ics = root / "ics" / "ics.hdf5";
    const ZoomParent& p = plan.p;
    const double hubble = universe.h;
    json::object z;
    z["made_by"] = "lamina zoom";
    json::object pj;
    pj["folder"] = root.string(), pj["snapshot"] = snapshot.string(), pj["ics"] = parent_ics.string(), pj["particles"] = p.n, pj["particle_mass_1e10_msun_h"] = p.site_mass;
    z["parent"] = pj;
    z["box_mpc_h"] = p.box;
    json::object tj;
    tj["x_mpc_h"] = json::array{t.centre[0], t.centre[1], t.centre[2]}, tj["radius_mpc_h"] = t.radius;
    if (t.rank) tj["halo"] = t.rank;
    z["target"] = tj;
    if (t.cluster) z["cluster"] = halo_json(*t.cluster, hubble);
    z["refine"] = o.refine;
    z["zoom_seed"] = int64_t(o.seed);
    z["zstart"] = 1. / p.a - 1.;
    z["region_sites"] = plan.region.sites;
    json::array counts;
    for (size_t k = 0; k < 6; ++k) counts.push_back(int64_t(plan.tiles.type[k].size()));
    z["particles_by_type"] = counts;
    z["fine_particle_mass_msun"] = plan.fine_mass * 1e10 / hubble;
    json::object cj;
    cj["Omega_m"] = p.omega_m, cj["Omega_b"] = kTngOmegaB, cj["Omega_L"] = p.omega_l, cj["w0"] = universe.de.w0, cj["wa"] = universe.de.wa, cj["h"] = p.h, cj["n_s"] = kTngNs;
    z["cosmology"] = cj;
    json::object s;
    s["mesh"] = plan.mesh, s["softening"] = o.soft, s["eta"] = o.eta, s["max_step"] = o.max_step, s["alpha"] = o.alpha;
    z["tree"] = s;
    z["code"] = o.code;
    z["length_unit"] = "Mpc/h";
    json::array zj;
    for (double v : zs) zj.push_back(v);
    z["redshifts"] = zj;
    add_window(z, plan, t, o.code);
    return z;
}

// Gadget-4's settings and the script that runs it
void write_gadget_run(const fs::path& dir, const Plan& plan, const Target& t, const Options& o, const std::vector<double>& zs) {
    constexpr int kRanks = 8;
    write_gadget(dir, plan.p, plan.tiles, o.refine, o.soft, zs, std::max(plan.extent, 2. * t.radius), plan.mesh, kRanks);
    std::ofstream sh(dir / "run_zoom.sh");
    sh << "#!/usr/bin/env bash\n# written by lamina zoom. Gadget-4 built with gadget4/Config.sh (make DIR=<build folder>); GADGET4 as wanted, RANKS too\n"
          "# (MaxMemSize in gadget4/param.txt is for " << kRanks << "). A stopped run goes on with a 1 after gadget4/param.txt\nset -eo pipefail\ncd \"$(dirname \"$0\")\"\n"
#if defined(__APPLE__)
          "export OMPI_MCA_shmem=\"${OMPI_MCA_shmem:-posix}\"      # Gadget-4's memory pool in RAM, not in a file on the disk\n"
#endif
          "mpirun -n \"${RANKS:-" << kRanks << "}\" \"${GADGET4:-Gadget4}\" gadget4/param.txt | tee gadget4/run.log\n";
    sh.close();
    fs::permissions(dir / "run_zoom.sh", fs::perms::owner_exec, fs::perm_options::add);
    say("  Gadget-4's settings are in " + (dir / "gadget4").string() + ": build it with that Config.sh, then run " + (dir / "run_zoom.sh").string());
}

int make_zoom(const fs::path& root, const Options& o) {
    const fs::path parent_ics = root / "ics" / "ics.hdf5";
    if (!fs::exists(parent_ics)) throw std::runtime_error("no ics/ics.hdf5 in " + root.string() + ": the parent is a 'lamina dmo' folder with its initial conditions");
    const std::vector<double> zs = redshift_list(o.redshifts);
    check_options(o, parent_ics, zs);
    const fs::path snapshot = pick_snapshot(root, o.snapshot);
    // the parent's own expansion: a DMO run with other dark energy starts from the Lambda run's initial conditions
    const theory::Cosmo universe = theory::dmo_cosmology(snapshot.string(), parent_ics.string());
    const double hubble = universe.h;
    if (o.list) {
        list_clusters(root, snapshot, o, hubble);
        return 0;
    }
    const Target target = target_of(root, snapshot, o, hubble);
    Plan plan = plan_of(parent_ics, snapshot, target, o, universe);
    say_plan(plan, target, o, snapshot, zs, hubble);
    const std::array<double, 3>& c = target.centre;
    const std::string name = target.rank ? "halo" + std::to_string(target.rank) : "x" + gn(c[0]) + "_y" + gn(c[1]) + "_z" + gn(c[2]);
    const fs::path dir = o.out.empty() ? fs::path(root.string() + "-zoom-" + name + "-" + std::to_string(o.refine) + "x")
                                       : folder_of(o.out);
    const double room = disk_free_bytes(nearest_folder(dir.string())) / 1e9, need = disk_gb(plan, o, zs.size());
    const bool full = room > 0. && room < need;
    if (o.write_only) {
        if (full) say("  WARNING: only " + gn(room, 3) + " GB free on that disk: fewer --redshifts or another folder");
        return 0;
    }
    if (dir == root) throw std::runtime_error("the zoom needs a folder of its own");
    std::optional<runs::FolderHold> hold;
    if (fs::is_directory(dir)) hold.emplace(dir.string(), "lamina zoom");       // (a run that is going there is no stopped one)
    check_folder(dir, plan, target, o);
    if (full) throw std::runtime_error(dir.string() + " has " + gn(room, 3) + " GB free; this zoom needs about " + gn(need, 3) + " GB");
    fs::create_directories(dir / "ics");
    fs::create_directories(dir / "output");
    if (!hold) hold.emplace(dir.string(), "lamina zoom");

    ZoomIcs how;
    how.out = dir / "ics" / "ics.hdf5";
    how.levels = plan.levels;
    how.seed = o.seed;
    how.power = linear_power(plan.p);
    if (target.cluster) {
        how.core = traced_sites(snapshot, plan.p, c, target.cluster->r200);
        std::sort(how.core.begin(), how.core.end());
    }
    const ZoomIcsInfo info = write_zoom_ics(plan.p, plan.region, plan.tiles, how, say);
    say("  initial conditions: " + how.out.string(), "  initial conditions: " + how.out.string() + "; rms displacement " + gn(1e3 * info.rms_parent, 3) + " kpc/h of the parent's waves and " +
        gn(1e3 * info.rms_small, 3) + " kpc/h of the added ones");

    const json::object z = describe(plan, target, o, root, snapshot, zs, universe);
    write_text_atomic((dir / "zoom.json").string(), py_json_dumps(z, 1) + "\n");
    if (o.code == "gadget4") {
        write_gadget_run(dir, plan, target, o, zs);
        return 0;
    }
    if (o.ics_only) {
        say("  'lamina zoom " + dir.string() + " --continue' runs it");
        return 0;
    }
    plan = {};                                   // (gigabytes in a large zoom)
    return evolve(dir, z, o, false);
}

}  // namespace

int run_zoom(int argc, char** argv) {
    h5::quiet();
    Options o;
    const po::options_description opts = options_of(o);
    po::options_description all;
    all.add(opts).add(hidden_options(o));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::variables_map vm;
    if (!cli_parse("zoom", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (vm.count("verbose")) verbose_output() = true;
    if (o.folder.empty()) {
        std::cerr << "lamina zoom: error: give a DMO run's folder (or a zoom's, with --continue or --report)" << std::endl;
        return 2;
    }
    try {
        if (o.threads > 0) omp_set_num_threads(o.threads);
        else omp_set_num_threads(usable_threads());
        fftw_threads(omp_get_max_threads());
        const fs::path root = folder_of(o.folder);
        if (fs::exists(root / "zoom.json")) return go_on(root, o);
        if (o.resume || o.report) throw std::runtime_error("no zoom.json in " + root.string() + ": --continue and --report take a zoom's folder");
        return make_zoom(root, o);
    } catch (const std::exception& e) {
        std::cerr << "lamina zoom: " << e.what() << std::endl;
        return 1;
    }
}

}  // namespace lamina
