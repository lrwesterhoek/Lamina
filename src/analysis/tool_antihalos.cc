// lamina anti-halos: a lattice twin against its mirror universe (lamina twin --invert: the same random field with its
// sign flipped), matched particle by particle. The mirror's friends-of-friends halos are found; the same particles
// (lattice IDs) in the twin fill an expanding region there, the halo's anti-halo (Pontzen et al. 2016; Shim et al.
// 2021; Stopyra et al. 2021). Per halo: its mass; its Lagrangian patch, the halo and the anti-halo as centres and
// second-moment ellipsoids; the anti-halo's volume and mean density. The region an anti-halo occupies is the part of
// the box nearer to one of its particles than to any other particle (a Voronoi volume, sampled on a grid), so the
// regions never overlap and a sparse interior weighs as much as a dense wall. Also: the cross-correlation of the two
// density fields per |k| (-1 in linear theory), the volume the anti-halos fill above each mass, the spherical model's
// density of a void whose mirror just collapsed, and, with --voids, the void catalogue of the twin matched to the
// anti-halos by the volume they share, against the same catalogue moved by random offsets. With two twin folders the
// same particles are also followed through the earlier snapshots. Swap the two arguments for the opposite pairing (the
// twin's clusters, voids in the mirror). One HDF5 table (-o); plot_anti_halos.py draws it.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include <fftw3.h>
#include <omp.h>

#include "cli.h"
#include "counting_order.h"
#include "fieldset.h"
#include "fof.h"
#include "h5util.h"
#include "halo_env.h"
#include "nearest_grid.h"
#include "npstats.h"
#include "region_map.h"
#include "spectral.h"
#include "table_io.h"
#include "tools.h"
#include "util.h"

namespace lamina {

namespace {

namespace fs = std::filesystem;
void say(const std::string& s) { std::cerr << s << std::endl; }
const double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kRhoCrit = 2.77536627e11;   // h^2 Msun / Mpc^3
constexpr double kStrainMinZ = 3.;           // the patches' strain comes from a snapshot at least this early
using V3 = std::array<double, 3>;

// a snapshot of a lattice twin: its particles' positions in lattice (ID) order, in box units
struct Lattice {
    std::string file;
    int n = 0;
    double box = 0, a = 0, h = 0, om = 0;    // box in Mpc/h
    std::vector<float> x;                    // (n^3, 3), Mpc/h
    int64_t np() const { return int64_t(x.size() / 3); }
    double z() const { return 1. / a - 1.; }
};

// A header value by Gadget's name, wherever the code of the twin keeps it: SWIFT's own places, the Header, or Gadget-4's
// Parameters group
std::optional<double> stored_value(const std::string& file, const char* k) {
    h5::Id f = h5::open_file(file);
    if (const auto v = h5::swift_header_value(f, k)) return v;
    for (const char* g : {"Header", "Parameters"})
        if (h5::is_group(f, g))
            if (h5::Id at = h5::open_group(f, g); h5::has_attr(at, k)) return h5::attr_doubles(at, k).at(0);
    return std::nullopt;
}

// ... and the cosmology that a snapshot does not hold from its twin's initial conditions or twin.json
double header_value(const std::string& file, const char* k) {
    if (const auto v = stored_value(file, k)) return *v;
    const fs::path twin = fs::absolute(file).parent_path().parent_path(), ics = twin / "ics" / "ics.hdf5";
    const std::string name = k, own = name == "HubbleParam" ? "h" : name == "Omega0" ? "Omega_m" : "";
    if (!own.empty()) {
        if (std::error_code ec; fs::exists(ics, ec))
            if (const auto v = stored_value(ics.string(), k)) return *v;
        const auto t = read_json_file((twin / "twin.json").string());
        const json::object* o = t ? t->if_object() : nullptr;
        const json::value* c = o ? o->if_contains("cosmology") : nullptr;
        if (const json::value* v = c && c->is_object() ? c->get_object().if_contains(own) : nullptr) return v->to_number<double>();
    }
    throw std::runtime_error(file + ": no " + name + " in its header");
}

Lattice read_lattice(const std::string& file) {
    Lattice s;
    s.file = file;
    s.box = header_value(file, "BoxSize");
    s.a = header_value(file, "Time");
    s.h = header_value(file, "HubbleParam");
    s.om = header_value(file, "Omega0");
    h5::Id f = h5::open_file(file);
    h5::Id dx = h5::open_dataset(f, "PartType1/Coordinates"), di = h5::open_dataset(f, "PartType1/ParticleIDs");
    const hsize_t np = h5::shape_of(dx).rows();
    s.n = int(std::lround(std::cbrt(double(np))));
    if (hsize_t(s.n) * hsize_t(s.n) * hsize_t(s.n) != np)
        throw std::runtime_error(file + ": " + std::to_string(np) + " particles, not a cubic lattice's (a lamina twin snapshot is needed)");
    // one thread reads the next rows while the others put the last ones in place. A site the IDs leave empty stays NaN:
    // np consecutive IDs without a gap are the lattice's, whichever the first of them is
    const hsize_t chunk = std::min<hsize_t>(1 << 22, np);
    s.x.resize(size_t(3 * np));
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(3 * np); i++) s.x[size_t(i)] = std::numeric_limits<float>::quiet_NaN();
    const bool narrow = H5Tget_size(h5::Id(H5Dget_type(di))) <= 4;     // read as stored, not widened by HDF5
    struct Rows {
        std::vector<uint64_t> wide;
        std::vector<uint32_t> id;
        std::vector<float> x;
        hsize_t lo = 0, n = 0;
    } buf[2];
    for (Rows& r : buf) {
        r.x.resize(3 * size_t(chunk));
        if (narrow) r.id.resize(size_t(chunk));
        else r.wide.resize(size_t(chunk));
    }
    auto read = [&, team = omp_get_max_threads()](Rows* r, hsize_t lo) {
        omp_set_num_threads(team);        // (a thread of its own takes every core else)
        r->lo = lo;
        r->n = lo < np ? std::min(chunk, np - lo) : 0;
        if (!r->n) return;
        h5::read_rows(di, lo, r->n, narrow ? H5T_NATIVE_UINT32 : H5T_NATIVE_UINT64, narrow ? static_cast<void*>(r->id.data()) : r->wide.data());
        h5::read_rows(dx, lo, r->n, H5T_NATIVE_FLOAT, r->x.data());
    };
    const float fbox = float(s.box);
    uint64_t lo_id = UINT64_MAX, hi_id = 0;
    const uint64_t guess = 1;             // the first ID of Gadget's files
    read(&buf[0], 0);
    for (int now = 0; buf[now].n; now = 1 - now) {
        const Rows& r = buf[now];
        std::future<void> next = std::async(std::launch::async, read, &buf[1 - now], r.lo + r.n);
#pragma omp parallel for schedule(static) reduction(min : lo_id) reduction(max : hi_id)
        for (int64_t i = 0; i < int64_t(r.n); i++) {
            const uint64_t id = narrow ? uint64_t(r.id[size_t(i)]) : r.wide[size_t(i)];
            lo_id = std::min(lo_id, id);
            hi_id = std::max(hi_id, id);
            uint64_t q = id - guess;
            if (q >= np) q = id < guess ? np - 1 : q % np;
            for (size_t d = 0; d < 3; d++) {
                float v = r.x[3 * size_t(i) + d];
                if (!(v >= 0.f && v < fbox)) v -= fbox * std::floor(v / fbox);
                s.x[3 * q + d] = v >= 0.f && v < fbox ? v : 0.f;
            }
        }
        next.get();
    }
    int64_t empty = 0;
#pragma omp parallel for schedule(static) reduction(+ : empty)
    for (int64_t i = 0; i < int64_t(np); i++) empty += std::isnan(s.x[size_t(3 * i)]);
    if (empty || hi_id - lo_id != np - 1) throw std::runtime_error(file + ": the IDs are not a lattice's (i n + j) n + k");
    const uint64_t shift = lo_id >= guess ? (lo_id - guess) % np : np - 1;     // where the first ID went
    if (shift) std::rotate(s.x.begin(), s.x.begin() + std::ptrdiff_t(3 * shift), s.x.end());
    return s;
}

// a twin folder's snapshots (<folder>/output/snapshot_NNN.hdf5), or the one file given
std::vector<std::string> snapshots_of(const std::string& path) {
    if (!fs::is_directory(path)) {
        if (!fs::exists(path)) throw std::runtime_error(path + " does not exist");
        return {path};
    }
    std::vector<std::string> v;
    for (const fs::path& d : {fs::path(path) / "output", fs::path(path)}) {
        if (!v.empty() || !fs::is_directory(d)) continue;
        for (const auto& e : fs::directory_iterator(d)) {
            const std::string name = e.path().filename().string();
            if (starts_with(name, "snapshot_") && ends_with(name, ".hdf5")) v.push_back(e.path().string());
        }
    }
    if (v.empty()) throw std::runtime_error("no snapshot_NNN.hdf5 in " + path);
    std::sort(v.begin(), v.end());
    return v;
}

// The members of each group: 'list' holds them group after group, ascending within one
struct Members {
    std::vector<int64_t> start;
    std::vector<uint32_t> list;
};
Members members_of(const std::vector<int32_t>& label, size_t ngroups) {
    Members m;
    counting_order(int64_t(label.size()), int64_t(ngroups), m.start, [&](int64_t i) { return int64_t(label[size_t(i)]); },
                   [&](int64_t n) { m.list.resize(size_t(n)); }, [&](int64_t at, int64_t i) { m.list[size_t(at)] = uint32_t(i); });
    return m;
}

// A set of points as an ellipsoid: its centre and the semi-axes (descending) and directions of the uniform ellipsoid
// with the set's second moments (semi-axis = sqrt(5 x the moment's eigenvalue))
struct Ellipsoid {
    V3 centre{kNan, kNan, kNan}, axes{kNan, kNan, kNan};
    double vec[3][3] = {{kNan, kNan, kNan}, {kNan, kNan, kNan}, {kNan, kNan, kNan}};
};
template <class PointAt>
Ellipsoid ellipsoid_of(int64_t count, double box, PointAt at) {     // at(i, double[3])
    Ellipsoid e;
    if (count < 1) return e;
    double ref[3], p[3], s[3] = {0, 0, 0}, q[6] = {0, 0, 0, 0, 0, 0};
    at(0, ref);
    // two passes about a point of the set (the set must span less than half the box per axis)
    for (int pass = 0; pass < 2; pass++) {
        s[0] = s[1] = s[2] = 0;
        std::fill(q, q + 6, 0.);
        for (int64_t i = 0; i < count; i++) {
            at(i, p);
            const double d[3] = {min_image(p[0] - ref[0], box), min_image(p[1] - ref[1], box), min_image(p[2] - ref[2], box)};
            for (int a = 0, m = 0; a < 3; a++) {
                s[a] += d[a];
                for (int b = a; b < 3; b++) q[m++] += d[a] * d[b];
            }
        }
        if (pass == 0)
            for (int a = 0; a < 3; a++) {
                ref[a] += s[a] / double(count);
                ref[a] -= box * std::floor(ref[a] / box);
            }
    }
    double h6[6];
    for (int a = 0, m = 0; a < 3; a++)
        for (int b = a; b < 3; b++, m++) h6[m] = q[m] / double(count) - s[a] * s[b] / double(count) / double(count);
    double ev[3];
    sym3_eigen(h6, ev, e.vec);
    for (size_t a = 0; a < 3; a++) {
        e.centre[a] = ref[a] + s[a] / double(count);
        e.centre[a] -= box * std::floor(e.centre[a] / box);
        e.axes[a] = std::sqrt(std::max(0., 5. * ev[a]));
    }
    return e;
}

// The strain of a patch of lattice sites: psi = displacement at one time, fitted as psi_a = c_a + D_ab q_b over the
// sites q; the eigenvalues (descending) and eigenvectors (rows) of D's symmetric part. False when the sites are flat.
bool patch_strain(const std::vector<float>& x, double box, int n, const uint32_t* site, int64_t count, double* val, double vec[3][3]) {
    const double spacing = box / n;
    double sq[3] = {0, 0, 0}, sp[3] = {0, 0, 0}, qq[3][3] = {}, qp[3][3] = {}, q0[3];
    for (int64_t i = 0; i < count; i++) {
        const int64_t s = int64_t(site[i]);
        const double q[3] = {double(s / (int64_t(n) * n)) * spacing, double((s / n) % n) * spacing, double(s % n) * spacing};
        if (!i) std::copy(q, q + 3, q0);
        double dq[3], psi[3];
        for (size_t d = 0; d < 3; d++) {
            dq[d] = min_image(q[d] - q0[d], box);
            psi[d] = min_image(double(x[3 * size_t(s) + d]) - q[d], box);
            sq[d] += dq[d];
            sp[d] += psi[d];
        }
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) {
                qq[a][b] += dq[a] * dq[b];
                qp[a][b] += dq[a] * psi[b];
            }
    }
    const double c = double(count);
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) {
            qq[a][b] = qq[a][b] / c - sq[a] * sq[b] / c / c;
            qp[a][b] = qp[a][b] / c - sq[a] * sp[b] / c / c;
        }
    // the inverse of the sites' moments, through their eigenvectors
    const double m6[6] = {qq[0][0], qq[0][1], qq[0][2], qq[1][1], qq[1][2], qq[2][2]};
    double w[3], u[3][3], d6[6];
    sym3_eigen(m6, w, u);
    if (!(w[2] > 1e-6 * w[0])) return false;
    double D[3][3] = {};
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++)
            for (int k = 0; k < 3; k++)
                for (int l = 0; l < 3; l++) D[a][b] += u[k][a] * u[k][l] / w[k] * qp[l][b];
    for (int a = 0, m = 0; a < 3; a++)
        for (int b = a; b < 3; b++) d6[m++] = 0.5 * (D[a][b] + D[b][a]);
    sym3_eigen(d6, val, vec);
    return true;
}

// 1 + delta of a spherical underdensity (matter only) whose linear contrast is delta_l < 0, from the open solution
// 1 + delta = 9/2 (sinh t - t)^2 / (cosh t - 1)^3, delta_l = -(3/20) (6 (sinh t - t))^(2/3)
double spherical_void_density(double delta_l) {
    double lo = 1e-3, hi = 20.;
    for (int i = 0; i < 200; i++) {
        const double t = 0.5 * (lo + hi);
        (-0.15 * std::pow(6. * (std::sinh(t) - t), 2. / 3.) > delta_l ? lo : hi) = t;
    }
    const double t = 0.5 * (lo + hi), s = std::sinh(t) - t, c = std::cosh(t) - 1.;
    return 4.5 * s * s / (c * c * c);
}

// cloud-in-cell density contrast on an m^3 mesh, padded for an in-place transform; the weights are added as integers,
// so the sum does not depend on the order. x: in lattice order, n^3 sites
std::vector<float> contrast_mesh(const std::vector<float>& x, double box, int64_t m) {
    const int64_t np = int64_t(x.size() / 3), nz = 2 * (m / 2 + 1);
    const std::unique_ptr<int64_t[]> w(new int64_t[size_t(m * m * m)]);
    const double scale = 1073741824.;     // 2^30 a particle
    auto cell = [&](float v, double* f) {
        const double u = double(v) / box * double(m) - 0.5, fl = std::floor(u);
        *f = u - fl;
        return (int64_t(fl) + m) % m;
    };
    // the planes of the mesh that each run of lattice neighbours reaches: a thread fills planes of its own, from the runs
    // that come near them
    const int64_t run = std::max<int64_t>(256, np / 4096), nrun = (np + run - 1) / run, ns = std::min<int64_t>(m, 2 * omp_get_max_threads());
    std::vector<uint8_t> near(size_t(nrun * ns), 0);
    std::vector<int32_t> slab(static_cast<size_t>(m));
    for (int64_t s = 0; s < ns; s++) std::fill(slab.begin() + s * m / ns, slab.begin() + (s + 1) * m / ns, int32_t(s));
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < nrun; r++)
        for (int64_t i = r * run; i < std::min(np, (r + 1) * run); i++) {
            double f;
            const int64_t lo = cell(x[size_t(3 * i)], &f);
            near[size_t(r * ns + slab[size_t(lo)])] = near[size_t(r * ns + slab[size_t(lo + 1 == m ? 0 : lo + 1)])] = 1;
        }
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t s = 0; s < ns; s++) {
        std::fill(&w[size_t(s * m / ns * m * m)], &w[0] + (s + 1) * m / ns * m * m, int64_t(0));
        for (int64_t r = 0; r < nrun; r++) {
            if (!near[size_t(r * ns + s)]) continue;
            for (int64_t i = r * run; i < std::min(np, (r + 1) * run); i++) {
                double f[3];
                const int64_t x0 = cell(x[size_t(3 * i)], &f[0]), x1 = x0 + 1 == m ? 0 : x0 + 1;
                const bool in0 = slab[size_t(x0)] == s, in1 = slab[size_t(x1)] == s;
                if (!in0 && !in1) continue;
                const int64_t y0 = cell(x[size_t(3 * i) + 1], &f[1]), z0 = cell(x[size_t(3 * i) + 2], &f[2]);
                const int64_t y1 = y0 + 1 == m ? 0 : y0 + 1, z1 = z0 + 1 == m ? 0 : z0 + 1;
                for (int c = 0; c < 8; c++) {
                    if (!(c & 1 ? in1 : in0)) continue;
                    const double v = (c & 1 ? f[0] : 1. - f[0]) * (c & 2 ? f[1] : 1. - f[1]) * (c & 4 ? f[2] : 1. - f[2]) * scale;
                    const int64_t whole = int64_t(v);
                    w[size_t(((c & 1 ? x1 : x0) * m + (c & 2 ? y1 : y0)) * m + (c & 4 ? z1 : z0))] += whole + (v - double(whole) >= 0.5);
                }
            }
        }
    }
    const double to_rho = double(m) * double(m) * double(m) / double(np) / scale;
    std::vector<float> out(size_t(m * m * nz));
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < m; i++)
        for (int64_t j = 0; j < m; j++)
            for (int64_t k = 0; k < m; k++)
                out[size_t((i * m + j) * nz + k)] = float(double(w[size_t((i * m + j) * m + k)]) * to_rho - 1.);
    return out;
}

struct CrossSpectrum {
    std::vector<double> k, pa, pb, r;      // k in h/Mpc, P in (Mpc/h)^3
    std::vector<int64_t> modes;
};
CrossSpectrum cross_spectrum(const std::vector<float>& xa, const std::vector<float>& xb, double box, int64_t m) {
    std::vector<float> a = contrast_mesh(xa, box, m), b = contrast_mesh(xb, box, m);
    for (std::vector<float>* g : {&a, &b}) {
        fftwf_plan p = fftwf_plan_dft_r2c_3d(int(m), int(m), int(m), g->data(), reinterpret_cast<fftwf_complex*>(g->data()), FFTW_ESTIMATE);
        fftwf_execute(p);
        fftwf_destroy_plan(p);
    }
    const int64_t nk = m / 2, nz = m / 2 + 1;
    // logarithmic bins: whole shells up to 8 fundamental modes, then 12 bins a decade
    std::vector<double> edge;
    for (int i = 0; i <= 8; i++) edge.push_back(0.5 + i);
    while (edge.back() < double(nk)) edge.push_back(edge.back() * std::pow(10., 1. / 12.));
    edge.back() = double(nk) + 0.5;
    const size_t nb = edge.size() - 1;
    std::vector<double> sinc(static_cast<size_t>(m));
    for (int64_t i = 0; i < m; i++) {
        const double t = M_PI * double(i <= nk ? i : i - m) / double(m);
        sinc[size_t(i)] = t == 0. ? 1. : std::sin(t) / t;
    }
    std::vector<std::array<double, 5>> plane(size_t(m) * nb, std::array<double, 5>{});   // per plane, summed in order
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < m; i++)
        for (int64_t j = 0; j < m; j++)
            for (int64_t l = 0; l < nz; l++) {
                const double ki = double(i <= nk ? i : i - m), kj = double(j <= nk ? j : j - m), kl = double(l);
                const double q = std::sqrt(ki * ki + kj * kj + kl * kl);
                if (q < edge[0] || q >= edge[nb]) continue;
                const size_t bin = size_t(std::upper_bound(edge.begin(), edge.end(), q) - edge.begin()) - 1;
                const double win = std::pow(sinc[size_t(i)] * sinc[size_t(j)] * sinc[size_t(l)], 4);     // the cloud-in-cell window squared
                const size_t c = size_t((i * m + j) * nz + l) * 2;
                const double ar = a[c], ai = a[c + 1], br = b[c], bi = b[c + 1], w = l == 0 || l == nk ? 1. : 2.;
                auto& s = plane[size_t(i) * nb + bin];
                s[0] += w;
                s[1] += w * q;
                s[2] += w * (ar * ar + ai * ai) / win;
                s[3] += w * (br * br + bi * bi) / win;
                s[4] += w * (ar * br + ai * bi) / win;
            }
    CrossSpectrum out;
    const double cells = double(m) * double(m) * double(m), norm = box * box * box / cells / cells;
    for (size_t b2 = 0; b2 < nb; b2++) {
        std::array<double, 5> s{};
        for (int64_t i = 0; i < m; i++)
            for (size_t t = 0; t < 5; t++) s[t] += plane[size_t(i) * nb + b2][t];
        if (s[0] == 0) continue;
        out.modes.push_back(int64_t(s[0]));
        out.k.push_back(2. * M_PI / box * s[1] / s[0]);
        out.pa.push_back(norm * s[2] / s[0]);
        out.pb.push_back(norm * s[3] / s[0]);
        out.r.push_back(s[4] / std::sqrt(s[2] * s[3]));
    }
    return out;
}

// the mean density of a slab |x_axis - at| < depth/2 on an m^2 image (nearest cell), rows the first other axis
std::vector<float> slab_image(const std::vector<float>& x, double box, int axis, double at, double depth, int64_t m) {
    std::vector<int64_t> count(size_t(m * m), 0);
    const size_t u = axis == 0 ? 1 : 0, v = axis == 2 ? 1 : 2;
#pragma omp parallel
    {
        std::vector<int64_t> mine(count.size(), 0);
#pragma omp for schedule(static)
        for (int64_t t = 0; t < int64_t(x.size() / 3); t++) {
            const size_t i = size_t(t);
            if (std::fabs(min_image(double(x[3 * i + size_t(axis)]) - at, box)) >= 0.5 * depth) continue;
            const int64_t a = std::min(m - 1, int64_t(double(x[3 * i + u]) / box * double(m))), b = std::min(m - 1, int64_t(double(x[3 * i + v]) / box * double(m)));
            mine[size_t(a * m + b)]++;
        }
#pragma omp critical
        for (size_t c = 0; c < count.size(); c++) count[c] += mine[c];
    }
    const double mean = double(x.size() / 3) * depth / box / double(m * m);
    std::vector<float> out(count.size());
    for (size_t i = 0; i < out.size(); i++) out[i] = float(double(count[i]) / mean);
    return out;
}

// the twin's void catalogue: its voids as spheres of R_v and their fitted ellipsoids, lengths as fractions of the box
struct Voids {
    std::vector<int64_t> row;
    std::vector<V3> centre, axes;
    std::vector<double> r, delta;
    std::vector<std::array<double, 9>> vec;       // rows: major, intermediate, minor
    std::vector<V3> minima;                       // every underdense minimum, also those the catalogue leaves unresolved
};
Voids read_voids(const std::string& file, bool overlaps, double twin_box_mpc) {
    const TableReader t(file);
    const double box = t.attr_f64("box_mpc"), cell = t.attr_f64("cell_mpc");
    // a grid without a sidecar has cells of 1 Mpc for 'lamina voids' unless it is told the box
    if (std::fabs(box - twin_box_mpc) > 1e-3 * twin_box_mpc)
        throw std::runtime_error(file + ": its box is " + fmt_g(box) + " Mpc, the twin's " + fmt_g(twin_box_mpc) +
                                 ": make the catalogue with 'lamina voids <grids> --box-mpc " + fmt_g(twin_box_mpc) + " --periodic'");
    const std::vector<double> c = t.f64("voids/coords"), r = t.f64("voids/r_v_cells"), ax = t.f64("voids/semi_axes"),
                              o = t.f64("voids/orientations"), ok = t.f64("voids/well_resolved"),
                              di = t.f64("voids/distinct"), dl = t.f64("voids/delta_values");
    if (c.size() != 3 * r.size()) throw std::runtime_error(file + ": not a 3D void catalogue");
    Voids v;
    for (size_t i = 0; i < r.size(); i++) {
        if (dl[i] < 0) v.minima.push_back({(c[3 * i] + 0.5) * cell / box, (c[3 * i + 1] + 0.5) * cell / box, (c[3 * i + 2] + 0.5) * cell / box});
        if (ok[i] == 0. || !std::isfinite(r[i]) || !(r[i] > 0) || (!overlaps && di[i] == 0.)) continue;
        v.row.push_back(int64_t(i));
        v.r.push_back(r[i] * cell / box);
        v.delta.push_back(dl[i]);
        V3 p, a;
        std::array<double, 9> m;
        for (size_t d = 0; d < 3; d++) {
            p[d] = (c[3 * i + d] + 0.5) * cell / box;
            a[d] = ax[3 * i + d] / box;
            for (size_t e = 0; e < 3; e++) m[e * 3 + d] = o[9 * i + d * 3 + e];   // the catalogue keeps them as columns
        }
        v.centre.push_back(p);
        v.axes.push_back(a);
        v.vec.push_back(m);
    }
    return v;
}

// The snapshot that a catalogue's grid was made from, by the settings beside the grid (.gui.json): refused when it is of
// another time or of the mirror, and named where nothing says it
void check_catalogue(const std::string& file, const Lattice& twin, const Lattice& mirror, double max_z_step) {
    const TableReader t(file);
    fs::path grid = h5::has_attr(t.id(), "grid") ? t.attr_str("grid") : std::string();
    std::error_code ec;
    if (!fs::exists(grid, ec)) grid = fs::path(file).parent_path() / grid.filename();     // a run that was moved
    const auto side = read_json_file(fs::path(grid).replace_extension(".gui.json").string());
    const json::object* o = side ? side->if_object() : nullptr;
    const json::value* in = o ? o->if_contains("input_file") : nullptr;
    const json::value* zv = o ? o->if_contains("redshift") : nullptr;
    const std::string input = in && in->is_string() ? json_str(*in) : std::string();
    std::optional<double> z;
    if (zv && zv->is_number()) z = json_num(*zv);
    for (const std::string& f : {input, first_combined_in(grid.parent_path().string())})
        if (!z && !f.empty())
            if (const auto v = h5_attr(f, "Header", "Redshift"); v && !v->empty()) z = v->at(0);
    if (z && std::fabs(1. / (1. + *z) - twin.a) > max_z_step * twin.a)
        throw std::runtime_error(file + ": its grid is of z = " + fmt_g(*z, 3) + ", the twin's snapshot of z = " + fmt_g(twin.z(), 3) +
                                 ": give the catalogue of that snapshot, or the two snapshots of the catalogue's redshift");
    // a run's folder: its snapshots are in <folder>/output, its grids in <folder>/snapdir_NNN
    auto run_of = [](const std::string& snapshot) {
        const fs::path d = fs::weakly_canonical(snapshot).parent_path();
        return d.filename() == "output" ? d.parent_path() : d;
    };
    const fs::path a = run_of(twin.file), b = run_of(mirror.file);
    auto whose = [&](const fs::path& p) {                  // 1: the twin's, -1: the mirror's, 0: not known
        if (p.empty()) return 0;
        const fs::path q = fs::weakly_canonical(p);
        if (q == fs::weakly_canonical(twin.file)) return 1;
        if (q == fs::weakly_canonical(mirror.file)) return -1;
        auto depth = [&](const fs::path& d) {              // (one run's folder may be in the other's: the nearer one)
            return std::mismatch(d.begin(), d.end(), q.begin(), q.end()).first == d.end() ? std::distance(d.begin(), d.end()) : 0;
        };
        const auto of_a = depth(a), of_b = depth(b);
        return of_a > of_b ? 1 : of_a < of_b ? -1 : 0;
    };
    int who = whose(input);
    if (!who) who = whose(grid);
    if (who < 0)
        throw std::runtime_error(file + ": its grid is the mirror's (" + (input.empty() ? grid.string() : input) +
                                 "): give a catalogue of the twin");
    if (!z || !who)
        say("  could not check " + std::string(z ? "" : "the redshift") + (z || who ? "" : " and ") + (who ? "" : "the run") +
            " of the void catalogue's grid: " + (input.empty() ? "nothing is recorded beside it" : "it was made from " + input));
}

// the anti-halo sharing the largest part of a sphere, by Jaccard index: volume in both / volume in either
struct Overlap {
    int32_t halo = -1;
    double jaccard = 0, of_void = 0, of_anti = 0, any = 0;    // any: the sphere's share in anti-halos of any halo
};
Overlap best_overlap(const std::vector<int32_t>& lab, int64_t g, const std::vector<int64_t>& cells, const V3& c, double r) {
    std::map<int32_t, int64_t> in;
    int64_t total = 0;
    const double u[3] = {c[0] * double(g) - 0.5, c[1] * double(g) - 0.5, c[2] * double(g) - 0.5}, rg = r * double(g);
    for (int64_t i = int64_t(std::ceil(u[0] - rg)); double(i) <= u[0] + rg; i++)
        for (int64_t j = int64_t(std::ceil(u[1] - rg)); double(j) <= u[1] + rg; j++) {
            const double rest = rg * rg - (double(i) - u[0]) * (double(i) - u[0]) - (double(j) - u[1]) * (double(j) - u[1]);
            if (rest < 0) continue;
            const double hz = std::sqrt(rest);
            auto w = [&](int64_t t) { return ((t % g) + g) % g; };
            const int32_t* row = &lab[size_t((w(i) * g + w(j)) * g)];
            int64_t k = int64_t(std::ceil(u[2] - hz)), at = w(k), run = 0;
            int32_t of = -1;                               // the label of the last 'run' cells
            for (; double(k) <= u[2] + hz; k++, at = at + 1 == g ? 0 : at + 1) {
                total++;
                const int32_t l = row[at];
                if (l != of) {
                    if (of >= 0) in[of] += run;
                    of = l;
                    run = 0;
                }
                run++;
            }
            if (of >= 0) in[of] += run;
        }
    Overlap o;
    int64_t any = 0;
    for (const auto& [l, n] : in) {
        any += n;
        const double jac = double(n) / double(total + cells[size_t(l)] - n);
        if (jac > o.jaccard) o = {l, jac, double(n) / double(total), double(n) / double(cells[size_t(l)]), 0.};
    }
    o.any = total ? double(any) / double(total) : 0.;
    return o;
}

std::vector<double> finite(const std::vector<double>& v) {
    std::vector<double> o;
    for (double x : v)
        if (std::isfinite(x)) o.push_back(x);
    return o;
}

}  // namespace

int run_anti_halos(int argc, char** argv) {
    std::string twin, mirror, out, voids_file, labels_out;
    double link = 0.2, map_depth = 0.;
    int64_t min_particles = 100, shape_particles = 300, grid = 0, mesh = 0, min_count = 5;
    int n_random = 20, threads = 0, map_axis = 2;
    uint64_t seed = 0;
    double min_jaccard = 0.2, max_z_step = 1e-3;
    bool overlaps = false, no_history = false;
    std::vector<double> mass_edges;
    po::options_description opts(
        "lamina anti-halos <twin> <mirror> -o <table.h5> [options]\n\n"
        "The halos of a mirror universe ('lamina twin --invert') and the regions the same particles fill in its twin, the "
        "anti-halos: their volume, density and shape. <twin> and <mirror> are snapshots of one redshift or the two twins' "
        "folders.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("voids", po::value(&voids_file), "match the voids of this catalogue of the twin ('lamina voids') to the anti-halos")
        ("overlaps", po::bool_switch(&overlaps), "with --voids: also voids that overlap a deeper one")
        ("min-jaccard", po::value(&min_jaccard), "the least shared fraction of the joint volume for a match (default 0.2)")
        ("n-random", po::value(&n_random), "with --voids: random offsets of the catalogue for the matches chance gives (default "
                                           "20)")
        ("seed", po::value(&seed), "the random offsets' seed (default 0)")
        ("link", po::value(&link), "the linking length in mean particle spacings (default 0.2)")
        ("min-particles", po::value(&min_particles), "the smallest halo (default 100 particles)")
        ("shape-particles", po::value(&shape_particles), "shapes only for halos of at least this many particles (default 300)")
        ("mass-edges", po::value(&mass_edges)->multitoken(), "lower edges of the mass bins in Msun, the last open (default: "
                                                             "half decades)")
        ("min-count", po::value(&min_count), "halos a mass bin needs for its medians (default 5)")
        ("grid", po::value(&grid), "points per axis that sample the regions (default: the particles per axis)")
        ("mesh", po::value(&mesh), "the density mesh of the cross-correlation (default: the particles per axis)")
        ("labels", po::value(&labels_out), "also write the regions, a raw int32 grid of halo numbers (-1: none)")
        ("no-history", po::bool_switch(&no_history), "with two twin folders: the last snapshots only")
        ("map-axis", po::value(&map_axis), "the maps' line of sight, 0 to 2 (default 2), through the largest anti-halo")
        ("map-depth", po::value(&map_depth), "their depth in Mpc (default: a thirtieth of the box)")
        ("threads", po::value(&threads), "threads (default: all cores)");
    po::options_description hidden;
    hidden.add_options()("twin", po::value(&twin))("mirror", po::value(&mirror));
    po::positional_options_description pos;
    pos.add("twin", 1).add("mirror", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("anti-halos", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    auto refuse = [](const std::string& why) { return say("lamina anti-halos: " + why), 2; };
    if (twin.empty() || mirror.empty() || out.empty())
        return refuse("give the twin, its mirror and -o <table.h5> ('lamina anti-halos --help')");
    if (!(link > 0) || link > 1) return refuse("--link takes a fraction of the mean spacing, above 0 and at most 1");
    if (min_particles < 2 || shape_particles < min_particles) return refuse("--min-particles takes 2 or more, --shape-particles at least that");
    if (grid < 0 || mesh < 0 || (mesh && (mesh < 8 || mesh % 2))) return refuse("--grid takes a positive size, --mesh an even one of 8 or more");
    if (map_axis < 0 || map_axis > 2) return refuse("--map-axis takes 0, 1 or 2");
    if (n_random < 0 || min_count < 1 || !(min_jaccard > 0 && min_jaccard < 1)) return refuse("--n-random, --min-count or --min-jaccard out of range");
    for (size_t i = 0; i < mass_edges.size(); i++)
        if (!(mass_edges[i] > (i ? mass_edges[i - 1] : 0.))) return refuse("--mass-edges takes increasing positive masses in Msun");
    if (threads > 0) omp_set_num_threads(threads);
    fftw_threads(omp_get_max_threads());
    h5::quiet();
    try {
        StageClock clock;
        std::vector<std::string> fa = snapshots_of(twin), fb = snapshots_of(mirror);
        // up to the last time that both have: a twin continued past z = 0 has later snapshots than its mirror
        auto drop_later = [&](std::vector<std::string>& v, const std::string& end) {
            while (v.size() > 1 && header_value(v.back(), "Time") > header_value(end, "Time") * (1. + max_z_step)) v.pop_back();
        };
        drop_later(fa, fb.back());
        drop_later(fb, fa.back());
        Lattice a = read_lattice(fa.back()), b = read_lattice(fb.back());
        if (a.n != b.n || std::fabs(a.box - b.box) > 1e-6 * a.box)
            throw std::runtime_error("the twin and the mirror are not the same box and lattice (" + std::to_string(a.n) + "^3 in " +
                                     fmt_g(a.box) + " Mpc/h, " + std::to_string(b.n) + "^3 in " + fmt_g(b.box) + " Mpc/h)");
        if (std::fabs(a.a - b.a) > max_z_step * a.a)
            throw std::runtime_error("the snapshots are not of one time: z = " + fmt_g(a.z()) + " and " + fmt_g(b.z()));
        const int n = a.n;
        const int64_t np = a.np();
        const double box = a.box, mpc = 1. / a.h;                       // Mpc a Mpc/h
        const double rho_mean = a.om * kRhoCrit * a.h * a.h;             // Msun / Mpc^3
        const double m_part = rho_mean * std::pow(box * mpc, 3) / double(np);
        const double spacing = box / n;
        const int64_t g = grid ? grid : n, m = mesh ? mesh : n - n % 2;
        say("lamina anti-halos: " + std::to_string(n) + "^3 particles of " + fmt_g(m_part, 3) + " Msun in " + fmt_g(box * mpc) + " Mpc, z = " + fmt_g(a.z(), 3));
        Voids v;
        if (!voids_file.empty()) {
            v = read_voids(voids_file, overlaps, box * mpc);
            check_catalogue(voids_file, a, b, max_z_step);
        }
        clock.mark("read");
        const CrossSpectrum cs = cross_spectrum(a.x, b.x, box, m);
        // the same field with the sign flipped anticorrelates on large scales: refuse two unrelated (or equal) runs
        if (cs.r.at(0) > -0.5)
            throw std::runtime_error("the two density fields are not mirror images (correlation " + fmt_g(cs.r[0], 3) +
                                     " at the largest scales, -1 expected): is " + mirror + " the run made with --invert?");
        clock.mark("cross spectrum");
        const FofGroups halos = fof_groups(b.x, box, link * spacing, min_particles);
        const size_t nh = halos.size.size();
        if (!nh) throw std::runtime_error("no halo of " + std::to_string(min_particles) + " particles in " + b.file);
        const Members mem = members_of(halos.group, nh);
        clock.mark("friends of friends");
        say("  the mirror has " + std::to_string(nh) + " halos of " + std::to_string(min_particles) + " particles or more, the largest " +
            fmt_g(double(halos.size[0]) * m_part, 3) + " Msun");

        auto particle_ellipsoid = [&](const std::vector<float>& x, size_t h) {
            const uint32_t* q = &mem.list[size_t(mem.start[h])];
            return ellipsoid_of(halos.size[h], box, [&](int64_t i, double* p) {
                for (size_t d = 0; d < 3; d++) p[d] = double(x[3 * size_t(q[i]) + d]);
            });
        };
        auto lattice_ellipsoid = [&](size_t h) {
            const uint32_t* q = &mem.list[size_t(mem.start[h])];
            return ellipsoid_of(halos.size[h], box, [&](int64_t i, double* p) {
                const int64_t s = int64_t(q[i]);
                p[0] = double(s / (int64_t(n) * n)) * spacing;
                p[1] = double((s / n) % n) * spacing;
                p[2] = double(s % n) * spacing;
            });
        };
        struct Regions {
            std::vector<int32_t> label;
            std::vector<int64_t> cells;
            std::vector<Ellipsoid> e;
        };
        auto regions = [&](const std::vector<float>& x) {
            Regions r;
            r.label = nearest_label_grid(x, box, halos.group, g);
            const Members in = members_of(r.label, nh);
            r.cells.resize(nh);
            r.e.resize(nh);
            const double step = box / double(g);
#pragma omp parallel for schedule(dynamic, 8)
            for (int64_t h = 0; h < int64_t(nh); h++) {
                const int64_t lo = in.start[size_t(h)];
                r.cells[size_t(h)] = in.start[size_t(h) + 1] - lo;
                r.e[size_t(h)] = ellipsoid_of(r.cells[size_t(h)], box, [&](int64_t i, double* p) {
                    sample_point(int64_t(in.list[size_t(lo + i)]), g, step, p);
                });
            }
            return r;
        };
        const Regions anti = regions(a.x);
        std::vector<Ellipsoid> halo(nh), patch(nh);
#pragma omp parallel for schedule(dynamic, 8)
        for (int64_t h = 0; h < int64_t(nh); h++) {
            halo[size_t(h)] = particle_ellipsoid(b.x, size_t(h));
            patch[size_t(h)] = lattice_ellipsoid(size_t(h));
        }
        clock.mark("anti-halo regions");
        if (!labels_out.empty()) {
            FILE* f = std::fopen(labels_out.c_str(), "wb");
            const bool ok = f && std::fwrite(anti.label.data(), 4, anti.label.size(), f) == anti.label.size();
            if (f && std::fclose(f) != 0) throw std::runtime_error("cannot write " + labels_out);
            if (!ok) throw std::runtime_error("cannot write " + labels_out);
        }

        // ---- the table
        const double vbox = std::pow(box * mpc, 3), vcell = vbox / std::pow(double(g), 3);
        std::vector<double> mass(nh), vol(nh), dens(nh), r_anti(nh), r_lag(nh);
        std::vector<int64_t> npart(nh);
        std::vector<uint8_t> shaped(nh);
        for (size_t h = 0; h < nh; h++) {
            npart[h] = halos.size[h];
            mass[h] = double(npart[h]) * m_part;
            vol[h] = double(anti.cells[h]) * vcell;
            dens[h] = anti.cells[h] ? mass[h] / rho_mean / vol[h] : kNan;
            r_anti[h] = std::cbrt(3. * vol[h] / (4. * M_PI));
            r_lag[h] = std::cbrt(3. * mass[h] / rho_mean / (4. * M_PI));
            shaped[h] = npart[h] >= shape_particles && anti.cells[h] >= shape_particles;
        }
        fs::create_directories(fs::absolute(out).parent_path());
        TableWriter t(out);
        t.attr("format", "lamina-anti-halos-1");
        t.attr("twin", fs::absolute(a.file).string());
        t.attr("mirror", fs::absolute(b.file).string());
        t.attr("particles_per_axis", n);
        t.attr("box_mpc", box * mpc);
        t.attr("h", a.h);
        t.attr("omega_m", a.om);
        t.attr("redshift", a.z());
        t.attr("particle_mass_msun", m_part);
        t.attr("mean_density_msun_mpc3", rho_mean);
        t.attr("link", link);
        t.attr("min_particles", min_particles);
        t.attr("shape_particles", shape_particles);
        t.attr("region_grid", g);
        // a halo of the mirror has just collapsed: linear contrast 1.686 there, -1.686 in the twin
        const double delta_c = 3. / 20. * std::pow(12. * M_PI, 2. / 3.), rho_sph = spherical_void_density(-delta_c);
        t.attr("delta_collapse", delta_c);
        t.attr("spherical_density", rho_sph);
        t.attr("spherical_radius_ratio", std::cbrt(1. / rho_sph));
        t.f64("mass_msun", mass);
        t.i64("n_particles", npart);
        t.f64("anti_volume_mpc3", vol);
        t.f64("anti_density", dens);             // mean density in units of the box's
        t.f64("anti_radius_mpc", r_anti);        // of the sphere of its volume
        t.f64("lagrangian_radius_mpc", r_lag);
        t.u8("shaped", shaped);
        auto put = [&](const std::string& name, const std::vector<Ellipsoid>& e) {
            std::vector<double> c, ax, v;
            for (const Ellipsoid& x : e) {
                for (size_t d = 0; d < 3; d++) {
                    c.push_back(x.centre[d] * mpc);
                    ax.push_back(x.axes[d] * mpc);
                }
                for (const auto& row : x.vec) v.insert(v.end(), row, row + 3);
            }
            t.f64(name + "_centre_mpc", c, {nh, 3});
            t.f64(name + "_axes_mpc", ax, {nh, 3});
            t.f64(name + "_directions", v, {nh, 3, 3});     // rows: major, intermediate, minor
        };
        put("anti", anti.e);
        put("halo", halo);
        put("patch", patch);

        // alignments |cos| of the major and of the minor axes, for each pair of the three shapes
        const struct { const char* name; const std::vector<Ellipsoid>*x, *y; } pairs[] = {
            {"anti_halo", &anti.e, &halo}, {"anti_patch", &anti.e, &patch}, {"halo_patch", &halo, &patch}};
        std::map<std::string, std::vector<double>> cosines;
        for (const auto& p : pairs)
            for (int ax : {0, 2}) {
                std::vector<double> v(nh, kNan);
                for (size_t h = 0; h < nh; h++)
                    if (shaped[h]) v[h] = abs_cos((*p.x)[h].vec[ax], (*p.y)[h].vec[ax]);
                const std::string name = std::string("cos_") + (ax ? "minor_" : "major_") + p.name;
                t.f64(name, v);
                cosines[name] = v;
            }

        // the strain of each patch, from the twin's earliest snapshot while growth is still linear: the symmetric part of
        // the least-squares gradient of its particles' displacements; the axes from the strongest expansion of the twin
        // (the mirror's strongest compression) to the weakest
        if (fa.size() > 1 && 1. / header_value(fa.front(), "Time") - 1. >= kStrainMinZ) {
            const Lattice e0 = read_lattice(fa.front());
            if (e0.n != n) throw std::runtime_error(fa.front() + ": another lattice than the last snapshot's");
            std::vector<double> ev(3 * nh, kNan), dir(9 * nh, kNan), sa(nh, kNan), sp(nh, kNan), sh(nh, kNan);
#pragma omp parallel for schedule(dynamic, 8)
            for (int64_t i = 0; i < int64_t(nh); i++) {
                const size_t h = size_t(i);
                double vec[3][3], val[3];
                if (!shaped[h] || !patch_strain(e0.x, box, n, &mem.list[size_t(mem.start[h])], halos.size[h], val, vec)) continue;
                for (size_t d = 0; d < 3; d++) {
                    ev[3 * h + d] = val[d];
                    std::copy(vec[d], vec[d] + 3, &dir[9 * h + 3 * d]);
                }
                sa[h] = abs_cos(vec[0], anti.e[h].vec[0]);
                sp[h] = abs_cos(vec[0], patch[h].vec[0]);
                sh[h] = abs_cos(vec[0], halo[h].vec[2]);
            }
            t.attr("strain_redshift", e0.z());
            t.f64("strain", ev, {nh, 3});
            t.f64("strain_directions", dir, {nh, 3, 3});
            const std::pair<const char*, std::vector<double>*> with[] = {{"cos_strain_anti_major", &sa}, {"cos_strain_patch_major", &sp}, {"cos_strain_halo_minor", &sh}};
            for (const auto& [name, v] : with) {
                t.f64(name, *v);
                cosines[name] = *v;
            }
            clock.mark("strain");
        }

        // medians per mass bin
        if (mass_edges.empty()) {
            const double top = mass[0];
            double e = double(shape_particles) * m_part;
            do {
                mass_edges.push_back(e);
                e *= std::sqrt(10.);
            } while (e < top);
        }
        const size_t nb = mass_edges.size();
        auto bin_of = [&](double v) { return int64_t(std::upper_bound(mass_edges.begin(), mass_edges.end(), v) - mass_edges.begin()) - 1; };
        t.f64("mass_edges_msun", mass_edges);
        std::vector<int64_t> bcount(nb, 0);
        for (size_t h = 0; h < nh; h++)
            if (bin_of(mass[h]) >= 0) bcount[size_t(bin_of(mass[h]))]++;
        t.i64("bin_count", bcount);
        auto binned = [&](const std::string& name, const std::vector<double>& v) {     // 16, 50, 84 per cent of the halos
            std::vector<double> q;
            for (size_t k = 0; k < nb; k++) {
                std::vector<double> w;
                for (size_t h = 0; h < nh; h++)
                    if (bin_of(mass[h]) == int64_t(k) && std::isfinite(v[h])) w.push_back(v[h]);
                if (int64_t(w.size()) < min_count) q.insert(q.end(), 3, kNan);
                else {
                    const std::vector<double> p = np_percentiles(w, {16., 50., 84.});
                    q.insert(q.end(), p.begin(), p.end());
                }
            }
            t.f64("bin_" + name, q, {nb, 3});
        };
        binned("mass_msun", mass);
        binned("anti_density", dens);
        binned("anti_radius_mpc", r_anti);
        auto ratio = [&](const std::vector<Ellipsoid>& e, size_t ax) {
            std::vector<double> v(nh, kNan);
            for (size_t h = 0; h < nh; h++)
                if (shaped[h]) v[h] = e[h].axes[ax] / e[h].axes[0];
            return v;
        };
        const std::pair<const char*, const std::vector<Ellipsoid>*> shapes[] = {{"anti", &anti.e}, {"halo", &halo}, {"patch", &patch}};
        for (const auto& [name, e] : shapes) {
            binned(std::string(name) + "_ba", ratio(*e, 1));
            binned(std::string(name) + "_ca", ratio(*e, 2));
        }
        for (const auto& [name, v] : cosines) binned(name, v);

        // the box's volume and mass in anti-halos above each mass (at every half decade)
        std::vector<double> cm, cv, cf;
        for (double e = double(min_particles) * m_part; e <= mass[0]; e *= std::pow(10., 0.25)) {
            double v = 0, mm = 0;
            for (size_t h = 0; h < nh && mass[h] >= e; h++) v += vol[h], mm += mass[h];
            cm.push_back(e);
            cv.push_back(v / vbox);
            cf.push_back(mm / (rho_mean * vbox));
        }
        t.f64("cumulative_mass_msun", cm);
        t.f64("cumulative_volume_fraction", cv);
        t.f64("cumulative_mass_fraction", cf);

        std::vector<double> kk, pa, pb;
        for (size_t i = 0; i < cs.k.size(); i++) {
            kk.push_back(cs.k[i] / mpc);
            pa.push_back(cs.pa[i] * mpc * mpc * mpc);
            pb.push_back(cs.pb[i] * mpc * mpc * mpc);
        }
        t.f64("k_per_mpc", kk);
        t.f64("power_twin_mpc3", pa);
        t.f64("power_mirror_mpc3", pb);
        t.f64("cross_correlation", cs.r);
        t.i64("k_modes", cs.modes);

        // ---- the maps through the largest anti-halo's centre
        const double depth = (map_depth > 0 ? map_depth / mpc : box / 30.), at = anti.e[0].centre[size_t(map_axis)];
        const hsize_t nm = hsize_t(n);
        t.f32("map_twin", slab_image(a.x, box, map_axis, at, depth, n), {nm, nm});
        t.f32("map_mirror", slab_image(b.x, box, map_axis, at, depth, n), {nm, nm});
        std::vector<int64_t> lab(size_t(g * g));
        const int64_t sl = std::min(g - 1, int64_t(at / box * double(g)));
        for (int64_t i = 0; i < g; i++)
            for (int64_t j = 0; j < g; j++) {
                const int64_t c = map_axis == 0 ? (sl * g + i) * g + j : map_axis == 1 ? (i * g + sl) * g + j : (i * g + j) * g + sl;
                lab[size_t(i * g + j)] = anti.label[size_t(c)];
            }
        t.i64("map_label", lab, {hsize_t(g), hsize_t(g)});
        // the same for outlines: without the crumbs smaller than a disc of a fiftieth of the box, the holes closed
        t.i64("map_outline", clean_region_map(std::move(lab), g, disc_cells(box / 50., box, g)), {hsize_t(g), hsize_t(g)});
        t.attr("map_axis", map_axis);
        t.attr("map_position_mpc", at * mpc);
        t.attr("map_depth_mpc", depth * mpc);

        // ---- the twin's own voids
        size_t matched = 0;
        if (!voids_file.empty()) {
            const size_t nv = v.r.size();
            if (!nv) throw std::runtime_error(voids_file + ": no resolved void with a radius");
            auto match = [&](const V3& shift) {
                std::vector<Overlap> o(nv);
#pragma omp parallel for schedule(dynamic, 1)
                for (int64_t i = 0; i < int64_t(nv); i++) {
                    V3 c = v.centre[size_t(i)];
                    for (size_t d = 0; d < 3; d++) c[d] += shift[d];
                    o[size_t(i)] = best_overlap(anti.label, g, anti.cells, c, v.r[size_t(i)]);
                }
                // each the other's best: of the voids that prefer one anti-halo, the one that shares most with it
                std::map<int32_t, size_t> best;
                for (size_t i = 0; i < nv; i++)
                    if (o[i].halo >= 0) {
                        const auto it = best.find(o[i].halo);
                        if (it == best.end() || o[i].jaccard > o[it->second].jaccard) best[o[i].halo] = i;
                    }
                std::vector<uint8_t> yes(nv, 0);
                for (const auto& [h, i] : best) yes[i] = o[i].jaccard >= min_jaccard;
                return std::pair{o, yes};
            };
            const auto [o, yes] = match({0, 0, 0});
            std::vector<int64_t> who(nv);
            std::vector<double> jac(nv), ov(nv), oa(nv), any(nv), dist(nv), rv(nv), c(3 * nv), ax(3 * nv), cma(nv, kNan), cmi(nv, kNan),
                hma(nv, kNan), hmi(nv, kNan);
            for (size_t i = 0; i < nv; i++) {
                who[i] = o[i].halo;
                jac[i] = o[i].jaccard;
                ov[i] = o[i].of_void;
                oa[i] = o[i].of_anti;
                any[i] = o[i].any;
                rv[i] = v.r[i] * box * mpc;
                matched += yes[i];
                double d2 = 0;
                for (size_t d = 0; d < 3; d++) {
                    c[3 * i + d] = v.centre[i][d] * box * mpc;
                    ax[3 * i + d] = v.axes[i][d] * box * mpc;
                    if (o[i].halo >= 0) d2 += std::pow(min_image(v.centre[i][d] * box - anti.e[size_t(o[i].halo)].centre[d], box), 2);
                }
                dist[i] = o[i].halo >= 0 ? std::sqrt(d2) / (v.r[i] * box) : kNan;
                if (o[i].halo >= 0 && shaped[size_t(o[i].halo)]) {
                    const size_t h = size_t(o[i].halo);
                    cma[i] = abs_cos(&v.vec[i][0], anti.e[h].vec[0]);
                    cmi[i] = abs_cos(&v.vec[i][6], anti.e[h].vec[2]);
                    hma[i] = abs_cos(&v.vec[i][0], halo[h].vec[0]);
                    hmi[i] = abs_cos(&v.vec[i][6], halo[h].vec[2]);
                }
            }
            // the anti-halo that holds each void's minimum, and the deepest of the voids that share one
            auto region_at = [&](const V3& c) {
                int64_t at3[3];
                for (size_t d = 0; d < 3; d++) at3[d] = ((int64_t(std::floor(c[d] * double(g))) % g) + g) % g;
                return int64_t(anti.label[size_t((at3[0] * g + at3[1]) * g + at3[2])]);
            };
            std::vector<int64_t> home(nv);
            std::vector<double> hm(nv, 0.), ca(nv, kNan), ci(nv, kNan), ha(nv, kNan), hi(nv, kNan), hc;
            std::map<int64_t, size_t> deepest;
            size_t homes = 0;
            for (size_t i = 0; i < nv; i++) {
                home[i] = region_at(v.centre[i]);
                if (home[i] < 0) continue;
                homes++;
                hm[i] = mass[size_t(home[i])];
                const auto it = deepest.find(home[i]);
                if (it == deepest.end() || v.delta[i] < v.delta[it->second]) deepest[home[i]] = i;
            }
            std::vector<uint8_t> primary(nv, 0);
            for (const auto& [h, i] : deepest) {
                primary[i] = 1;
                if (!shaped[size_t(h)]) continue;
                ca[i] = abs_cos(&v.vec[i][0], anti.e[size_t(h)].vec[0]);
                ci[i] = abs_cos(&v.vec[i][6], anti.e[size_t(h)].vec[2]);
                ha[i] = abs_cos(&v.vec[i][0], halo[size_t(h)].vec[0]);
                hi[i] = abs_cos(&v.vec[i][6], halo[size_t(h)].vec[2]);
            }
            for (double e : cm) hc.push_back(double(std::count_if(hm.begin(), hm.end(), [&](double x) { return x >= e; })) / double(nv));
            // the anti-halos of each mass that hold an underdense minimum, and a void of the catalogue
            std::vector<uint8_t> has_min(nh, 0), has_void(nh, 0);
            for (const V3& c : v.minima)
                if (const int64_t h = region_at(c); h >= 0) has_min[size_t(h)] = 1;
            for (int64_t h : home)
                if (h >= 0) has_void[size_t(h)] = 1;
            std::vector<int64_t> in_bin(cm.size(), 0);
            std::vector<double> fmin(cm.size(), 0.), fvoid(cm.size(), 0.);
            for (size_t h = 0; h < nh; h++) {
                const size_t k = size_t(std::max<int64_t>(0, std::upper_bound(cm.begin(), cm.end(), mass[h]) - cm.begin() - 1));
                in_bin[k]++;
                fmin[k] += has_min[h];
                fvoid[k] += has_void[h];
            }
            for (size_t k = 0; k < cm.size(); k++) {
                fmin[k] = in_bin[k] ? fmin[k] / double(in_bin[k]) : kNan;
                fvoid[k] = in_bin[k] ? fvoid[k] / double(in_bin[k]) : kNan;
            }
            t.group("voids");
            t.i64("voids/anti_halos_per_bin", in_bin);     // between the masses of cumulative_mass_msun, the last bin open
            t.f64("voids/anti_halos_with_minimum", fmin);
            t.f64("voids/anti_halos_with_void", fvoid);
            t.i64("voids/home", home);                     // -1: in no anti-halo
            t.f64("voids/home_mass_msun", hm);
            t.u8("voids/home_deepest", primary);
            t.f64("voids/cumulative_home_fraction", hc);   // at cumulative_mass_msun; cumulative_volume_fraction for random points
            t.f64("voids/cos_major_home_anti", ca);
            t.f64("voids/cos_minor_home_anti", ci);
            t.f64("voids/cos_major_home_halo", ha);
            t.f64("voids/cos_minor_home_halo", hi);
            t.attr("home_fraction", double(homes) / double(nv));
            t.i64("voids/catalogue_row", v.row);
            t.f64("voids/centre_mpc", c, {nv, 3});
            t.f64("voids/radius_mpc", rv);
            t.f64("voids/delta", v.delta);
            t.f64("voids/axes_mpc", ax, {nv, 3});
            t.i64("voids/anti_halo", who);
            t.u8("voids/matched", yes);
            t.f64("voids/jaccard", jac);
            t.f64("voids/share_of_void", ov);
            t.f64("voids/share_of_anti_halo", oa);
            t.f64("voids/share_in_any_anti_halo", any);
            t.f64("voids/centre_distance_rv", dist);
            t.f64("voids/cos_major_anti", cma);
            t.f64("voids/cos_minor_anti", cmi);
            t.f64("voids/cos_major_halo", hma);
            t.f64("voids/cos_minor_halo", hmi);
            std::mt19937_64 rng(seed);
            std::vector<double> rj;
            std::vector<double> rf;
            for (int s = 0; s < n_random; s++) {
                V3 shift;
                for (double& d : shift) d = double(rng() >> 11) * 0x1p-53;
                const auto [ro, ry] = match(shift);
                for (const Overlap& q : ro) rj.push_back(q.jaccard);
                rf.push_back(double(std::accumulate(ry.begin(), ry.end(), int64_t(0))) / double(nv));
            }
            t.f64("voids/random_jaccard", rj, {hsize_t(n_random), nv});
            t.f64("voids/random_matched_fraction", rf);
            t.attr("void_catalogue", fs::absolute(voids_file).string());
            t.attr("min_jaccard", min_jaccard);
            t.attr("matched_fraction", double(matched) / double(nv));
            say("  voids: " + fmt_g(100. * double(homes) / double(nv), 3) + "% have their minimum in an anti-halo (random points: " +
                fmt_g(100. * cv[0], 3) + "%), " + std::to_string(deepest.size()) + " anti-halos hold one");
            say("  voids: " + std::to_string(matched) + " of " + std::to_string(nv) + " match an anti-halo (" +
                fmt_g(100. * double(matched) / double(nv), 3) + "%; moved at random " +
                fmt_g(rf.empty() ? kNan : 100. * std::accumulate(rf.begin(), rf.end(), 0.) / double(rf.size()), 3) + "%)");
            clock.mark("voids");
        }

        // ---- the same particles through the earlier snapshots
        std::vector<std::pair<std::string, std::string>> steps;
        if (!no_history)
            for (const std::string& p : fa)
                for (const std::string& q : fb)
                    if (p != fa.back() && q != fb.back() && std::fabs(header_value(p, "Time") - header_value(q, "Time")) <= max_z_step * header_value(p, "Time"))
                        steps.emplace_back(p, q);
        if (!steps.empty()) {
            std::vector<double> zs, r1;
            std::vector<float> va, aa, ha, da, dh;
            auto add = [&](double z, double r, const Regions& reg, const std::vector<Ellipsoid>& hh) {
                zs.push_back(z);
                r1.push_back(r);
                for (size_t h = 0; h < nh; h++) {
                    va.push_back(float(double(reg.cells[h]) * vcell));
                    for (size_t d = 0; d < 3; d++) {
                        aa.push_back(float(reg.e[h].axes[d] * mpc));
                        ha.push_back(float(hh[h].axes[d] * mpc));
                    }
                    for (int ax : {0, 2}) {       // the axes' directions against the last snapshot's
                        da.push_back(float(abs_cos(reg.e[h].vec[ax], anti.e[h].vec[ax])));
                        dh.push_back(float(abs_cos(hh[h].vec[ax], halo[h].vec[ax])));
                    }
                }
            };
            for (const auto& [p, q] : steps) {
                a = Lattice();
                b = Lattice();
                a = read_lattice(p);
                b = read_lattice(q);
                if (a.n != n || b.n != n) throw std::runtime_error(p + ": another lattice than the last snapshot's");
                const CrossSpectrum c = cross_spectrum(a.x, b.x, box, m);
                const Regions reg = regions(a.x);
                std::vector<Ellipsoid> hh(nh);
#pragma omp parallel for schedule(dynamic, 8)
                for (int64_t h = 0; h < int64_t(nh); h++) hh[size_t(h)] = particle_ellipsoid(b.x, size_t(h));
                add(a.z(), c.r.at(0), reg, hh);
                t.f64("cross_correlation_z" + std::to_string(zs.size() - 1), c.r);
                say("  z = " + fmt_g(a.z(), 3) + " done");
            }
            add(1. / header_value(fa.back(), "Time") - 1., cs.r.at(0), anti, halo);
            t.f64("cross_correlation_z" + std::to_string(zs.size() - 1), cs.r);
            const hsize_t ns = zs.size();
            t.f64("history_redshift", zs);
            t.f64("history_large_scale_correlation", r1);
            t.f32("history_anti_volume_mpc3", va, {ns, nh});
            t.f32("history_anti_axes_mpc", aa, {ns, nh, 3});
            t.f32("history_halo_axes_mpc", ha, {ns, nh, 3});
            t.f32("history_anti_turn", da, {ns, nh, 2});       // |cos| of the major and minor axes with the last ones
            t.f32("history_halo_turn", dh, {ns, nh, 2});
            // the 16, 50 and 84% points over the halos with shapes, per snapshot: c/a of the anti-halo and of the halo, and
            // the anti-halo's comoving volume over that of the same matter at the start
            std::vector<double> qa, qh, qv;
            for (size_t s = 0; s < zs.size(); s++) {
                std::vector<double> ra, rh, rv;
                for (size_t h = 0; h < nh; h++) {
                    if (!shaped[h]) continue;
                    const size_t i = s * nh + h;
                    ra.push_back(double(aa[3 * i + 2]) / double(aa[3 * i]));
                    rh.push_back(double(ha[3 * i + 2]) / double(ha[3 * i]));
                    rv.push_back(double(va[i]) / (mass[h] / rho_mean));
                }
                for (const auto& [x, q] : {std::pair{&ra, &qa}, std::pair{&rh, &qh}, std::pair{&rv, &qv}})
                    for (double v : np_nanpercentiles(*x, {16., 50., 84.})) q->push_back(v);
            }
            t.f64("history_anti_ca_pct", qa, {ns, 3});
            t.f64("history_halo_ca_pct", qh, {ns, 3});
            t.f64("history_anti_growth_pct", qv, {ns, 3});
            clock.mark("history");
        }
        t.attr("lamina", "anti-halos");
        t.close();
        std::vector<double> d = finite(dens);
        say("  anti-halos fill " + fmt_g(100. * cv[0], 3) + "% of the twin's volume with " + fmt_g(100. * cf[0], 3) +
            "% of its mass; median density " + fmt_g(np_median(d), 3) + " (spherical model " + fmt_g(rho_sph, 3) + ")");
        std::cout << out << std::endl;
        return 0;
    } catch (const std::exception& e) {
        say(std::string("lamina anti-halos: ") + e.what());
        return 1;
    }
}

}  // namespace lamina
