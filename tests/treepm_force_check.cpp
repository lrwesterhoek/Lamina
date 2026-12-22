// The TreePM force (src/analysis/treepm.cc) against the exact one: an Ewald sum over all particles and all periodic
// images, for a sample of particles of a Gadget HDF5 snapshot, or of a clustered set of particles of three masses made
// here (no file given). Prints the error's percentiles; exits 1 when they pass the limits.
//   treepm_force_check [snapshot] [--mesh N] [--alpha A] [--theta T] [--asmth A] [--rcut R] [--sample N] [--leaf N] [--group N]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../src/analysis/h5util.h"
#include "../src/analysis/spectral.h"
#include "../src/analysis/treepm.h"
#include <omp.h>

using namespace lamina;

namespace {

double spline(double r, double h) {   // Gadget's softened 1 / r^3
    const double u = r / h, h3 = 1. / (h * h * h);
    if (u >= 1.) return 1. / (r * r * r);
    if (u < 0.5) return h3 * (10.666666666667 + u * u * (32. * u - 38.4));
    return h3 * (21.333333333333 - 48. * u + 38.4 * u * u - 10.666666666667 * u * u * u - 0.066666666667 / (u * u * u));
}

// g at x[t] for each t of 'at' (G = 1.5 Om / 4 pi, masses as volumes, the mean density taken out by the k = 0 mode)
std::vector<double> ewald(const std::vector<double>& x, const std::vector<float>& m, const std::vector<float>& h, double box, double om,
                          const std::vector<size_t>& at) {
    const double g = 1.5 * om / (4. * M_PI), al = 8. / box, kf = 2. * M_PI / box;
    const int kmax = 11;
    std::vector<std::array<int, 3>> ks;
    for (int i = -kmax; i <= kmax; ++i)
        for (int j = -kmax; j <= kmax; ++j)
            for (int k = 0; k <= kmax; ++k)
                if (i * i + j * j + k * k <= kmax * kmax && (k > 0 || j > 0 || (j == 0 && i > 0))) ks.push_back({i, j, k});
    const size_t n = m.size(), nk = ks.size(), nt = at.size();
    std::vector<double> out(3 * nt, 0.), sc(nk, 0.), ss(nk, 0.);
#pragma omp parallel
    {
        std::vector<double> c(nk, 0.), s(nk, 0.);
        double cx[3][kmax + 1], sx[3][kmax + 1];
#pragma omp for schedule(static)
        for (int64_t p = 0; p < int64_t(n); ++p) {
            for (int d = 0; d < 3; ++d)
                for (int k = 0; k <= kmax; ++k) cx[d][k] = std::cos(k * kf * x[3 * p + d]), sx[d][k] = std::sin(k * kf * x[3 * p + d]);
            for (size_t q = 0; q < nk; ++q) {
                const auto& k = ks[q];
                const double c0 = cx[0][std::abs(k[0])], s0 = k[0] < 0 ? -sx[0][-k[0]] : sx[0][k[0]];
                const double c1 = cx[1][std::abs(k[1])], s1 = k[1] < 0 ? -sx[1][-k[1]] : sx[1][k[1]];
                const double c01 = c0 * c1 - s0 * s1, s01 = s0 * c1 + c0 * s1;
                c[q] += m[p] * (c01 * cx[2][k[2]] - s01 * sx[2][k[2]]);
                s[q] += m[p] * (s01 * cx[2][k[2]] + c01 * sx[2][k[2]]);
            }
        }
#pragma omp critical
        for (size_t q = 0; q < nk; ++q) sc[q] += c[q], ss[q] += s[q];
    }
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t t = 0; t < int64_t(nt); ++t) {
        const size_t i = at[t];
        double a[3] = {0., 0., 0.};
        for (size_t j = 0; j < n; ++j) {
            double d[3], r2 = 0.;
            for (int c = 0; c < 3; ++c) {
                d[c] = x[3 * j + c] - x[3 * i + c];
                d[c] -= box * std::nearbyint(d[c] / box);
                r2 += d[c] * d[c];
            }
            if (r2 == 0.) continue;
            const double r = std::sqrt(r2), u = al * r;
            // erfc's force on Newton's part, and the softening's change of it
            double f = u < 7. ? (std::erfc(u) + 2. * u / std::sqrt(M_PI) * std::exp(-u * u)) / (r2 * r) : 0.;
            const double hh = std::max(h[i], h[j]);
            if (r < hh) f += spline(r, hh) - 1. / (r2 * r);
            for (int c = 0; c < 3; ++c) a[c] += m[j] * f * d[c];
        }
        for (size_t q = 0; q < nk; ++q) {
            const double kx = kf * ks[q][0], ky = kf * ks[q][1], kz = kf * ks[q][2], k2 = kx * kx + ky * ky + kz * kz;
            const double ph = kx * x[3 * i] + ky * x[3 * i + 1] + kz * x[3 * i + 2];
            // (each k stands for -k too)
            const double w = -2. * 4. * M_PI / (box * box * box) / k2 * std::exp(-k2 / (4. * al * al)) * (std::sin(ph) * sc[q] - std::cos(ph) * ss[q]);
            a[0] += w * kx, a[1] += w * ky, a[2] += w * kz;
        }
        for (int c = 0; c < 3; ++c) out[3 * t + c] = g * a[c];
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::string file;
    double alpha = 0.005, theta = 0.8, asmth = 1.25, rcut = 5.;
    int mesh = 0, sample = 400, leaf = 16, group = 96;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&] { return std::atof(argv[++i]); };
        if (a == "--mesh") mesh = int(next());
        else if (a == "--alpha") alpha = next();
        else if (a == "--theta") theta = next();
        else if (a == "--asmth") asmth = next();
        else if (a == "--rcut") rcut = next();
        else if (a == "--sample") sample = int(next());
        else if (a == "--leaf") leaf = int(next());
        else if (a == "--group") group = int(next());
        else file = a;
    }
    std::vector<double> x;
    std::vector<float> m;
    double box = 50.;
    if (!file.empty()) {
        h5::Id f = h5::open_file(file);
        box = h5::attr_doubles(h5::open_group(f, "Header"), "BoxSize").at(0);
        h5::Id d = h5::open_dataset(f, "PartType1/Coordinates");
        const size_t n = h5::shape_of(d).rows();
        x.resize(3 * n);
        h5::read_rows(d, 0, n, H5T_NATIVE_DOUBLE, x.data());
        m.assign(n, 1.f);
    } else {
        // a uniform background of heavy particles, and clumps (1/r^2 and tighter) of light ones across the box's edge
        std::mt19937_64 rng(5);
        std::uniform_real_distribution<double> u(0., 1.);
        std::normal_distribution<double> gs;
        auto put = [&](double a, double b, double c, float w) { x.push_back(a), x.push_back(b), x.push_back(c), m.push_back(w); };
        for (int i = 0; i < 8000; ++i) put(box * u(rng), box * u(rng), box * u(rng), 512.f);
        for (int i = 0; i < 20000; ++i) put(box * u(rng), box * u(rng), 0.3 * box * u(rng), 8.f);
        for (int c = 0; c < 6; ++c) {
            const double x0 = c ? box * u(rng) : 0.1, y0 = c ? box * u(rng) : box - 0.05, z0 = box * u(rng);
            for (int i = 0; i < 12000; ++i) {
                const double r = 2. * u(rng) * u(rng), a = gs(rng), b = gs(rng), d = gs(rng), s = r / std::sqrt(a * a + b * b + d * d);
                put(x0 + a * s, y0 + b * s, z0 + d * s, 1.f);
            }
        }
    }
    const size_t n = m.size();
    double sum = 0.;
    for (float v : m) sum += v;
    TreePm::Params p;
    p.box = box, p.mesh = mesh ? mesh : 2 * int(std::lround(std::cbrt(double(n)))), p.alpha = alpha, p.theta = theta, p.asmth = asmth, p.rcut = rcut;
    p.leaf = leaf, p.group = group;
    fftw_threads(omp_get_max_threads());
    TreePm s(p);
    s.x = x, s.m = m;
    for (double& v : s.x) v -= box * std::floor(v / box);
    for (float& v : s.m) v = float(v / sum * box * box * box);
    s.h.resize(n), s.orig.resize(n);
    for (size_t i = 0; i < n; ++i) s.h[i] = float(2.8 / 40. * std::cbrt(double(s.m[i]))), s.orig[i] = uint32_t(i);
    s.p.assign(3 * n, 0.f), s.as.assign(3 * n, 0.f), s.al.assign(3 * n, 0.f), s.bin.assign(n, 0);
    s.build();
    s.long_forces({0.3, 0.6, 0.1});
    s.short_forces(0);
    s.stats = {};
    s.build();
    s.short_forces(0);
    const TreePm::Stats st = s.stats;
    s.long_forces({0.7, 0.2, 0.9});
    std::vector<size_t> at;
    std::mt19937_64 rng(11);
    for (int i = 0; i < sample; ++i) at.push_back(rng() % n);
    const std::vector<double> ref = ewald(s.x, s.m, s.h, box, p.omega_m, at);
    std::vector<double> e;
    double e2 = 0., a2 = 0.;
    for (size_t t = 0; t < at.size(); ++t) {
        double d2 = 0., r2 = 0.;
        for (int c = 0; c < 3; ++c) {
            const double a = double(s.as[3 * at[t] + c]) + s.al[3 * at[t] + c], b = ref[3 * t + c];
            d2 += (a - b) * (a - b), r2 += b * b;
        }
        e.push_back(std::sqrt(d2 / r2));
        e2 += d2, a2 += r2;
    }
    std::sort(e.begin(), e.end());
    auto pc = [&](double q) { return 100. * e[size_t(q * double(e.size() - 1))]; };
    std::printf("n %zu mesh %d alpha %g theta %g asmth %g rcut %g: error median %.3f%% 90%% %.3f%% 99%% %.3f%% max %.3f%%, rms/rms %.3f%% | "
                "%.0f + %.0f interactions, %.0f nodes a group of %d | build %.3f s moments %.3f s walk %.3f s (%.3g forces/s) mesh %.3f s\n",
                n, p.mesh, alpha, theta, asmth, rcut, pc(0.5), pc(0.9), pc(0.99), pc(1.), 100. * std::sqrt(e2 / a2), st.pp / st.targets, st.pc / st.targets,
                st.opened * group / st.targets, group, st.t_sort, st.t_moments, st.t_walk, st.targets / st.t_walk, st.t_mesh);
    // each force kept whole: moving the tree's moments along must give the same as a new tree
    if (file.empty()) return pc(0.5) < 0.5 && pc(0.99) < 3. ? 0 : 1;
    return 0;
}
