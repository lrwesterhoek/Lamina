// The TreePM force (src/analysis/sim/treepm.cc) against the exact one: an Ewald sum over all particles and all periodic
// images, for a sample of particles of a Gadget HDF5 snapshot, or of a clustered set of particles of three masses made
// here (no file given). Prints the error's percentiles; exits 1 when they pass the limits.
//   treepm_force_check [snapshot] [--mesh N] [--alpha A] [--theta T] [--asmth A] [--rcut R] [--sample N] [--leaf N] [--group N]
//                      [--softening E] [--size F] [--gpu | --gpu-only]
// --gpu: the GPU's forces too (metal/treepm.metal), against the exact ones and the CPU's, and a base step of short and
// long steps with it. --size: that share of the particles made here.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <memory>
#include <string>
#include <vector>

#include "../src/analysis/base/h5util.h"
#include "../src/analysis/grids/spectral.h"
#include "../src/analysis/sim/treepm.h"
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

struct Particles {
    double box = 50.;
    std::vector<double> x;
    std::vector<float> m;
    size_t clump[2] = {0, 0};   // the first clump's
};

// a uniform background of heavy particles, and clumps (1/r^2 and tighter) of light ones, the first across the box's edge
Particles made(double size) {
    Particles q;
    std::mt19937_64 rng(5);
    std::uniform_real_distribution<double> u(0., 1.);
    std::normal_distribution<double> gs;
    const double box = q.box;
    auto put = [&](double a, double b, double c, float w) { q.x.push_back(a), q.x.push_back(b), q.x.push_back(c), q.m.push_back(w); };
    for (int i = 0; i < int(8000 * size); ++i) put(box * u(rng), box * u(rng), box * u(rng), 512.f);
    for (int i = 0; i < int(20000 * size); ++i) put(box * u(rng), box * u(rng), 0.3 * box * u(rng), 8.f);
    q.clump[0] = q.m.size(), q.clump[1] = q.clump[0] + size_t(int(12000 * size));
    for (int c = 0; c < 6; ++c) {
        const double x0 = c ? box * u(rng) : 0.1, y0 = c ? box * u(rng) : box - 0.05, z0 = box * u(rng);
        for (int i = 0; i < int(12000 * size); ++i) {
            const double r = 2. * u(rng) * u(rng), a = gs(rng), b = gs(rng), d = gs(rng), s = r / std::sqrt(a * a + b * b + d * d);
            put(x0 + a * s, y0 + b * s, z0 + d * s, 1.f);
        }
    }
    return q;
}

// a solver with these particles, their masses as volumes, at rest
std::unique_ptr<TreePm> solver(const TreePm::Params& p, std::unique_ptr<GravityGpu> device, const std::vector<double>& x, const std::vector<float>& m, double soft) {
    auto s = std::make_unique<TreePm>(p, std::move(device));
    const size_t n = m.size();
    double sum = 0.;
    for (float v : m) sum += v;
    s->x = x, s->m = m;
    for (double& v : s->x) v -= p.box * std::floor(v / p.box);
    for (float& v : s->m) v = float(v / sum * p.box * p.box * p.box);
    s->h.resize(n), s->orig.resize(n);
    for (size_t i = 0; i < n; ++i) s->h[i] = float(2.8 * soft * std::cbrt(double(s->m[i]))), s->orig[i] = uint32_t(i);
    s->p.assign(3 * n, 0.f), s->as.assign(3 * n, 0.f), s->al.assign(3 * n, 0.f), s->bin.assign(n, 0);
    return s;
}

// A GPU that fails on purpose: LAMINA_TEST_GPU_FAIL (tests/treepm_gpu_emulated.cc), LAMINA_GPU_FAULT_AT (Metal)
bool may_give_up() { return std::getenv("LAMINA_TEST_GPU_FAIL") || std::getenv("LAMINA_GPU_FAULT_AT"); }

// A base step of 16 ticks as treepm_run.cc makes it, on the GPU: the first clump on the shortest steps, the others on
// long ones, all of them on the move. Beside it a plain model, every particle moved at every tick: whatever the solver has
// left behind must lie out of reach of the forces wanted, these are to be those of a new tree on the CPU, and in the end
// all particles are where the model has them.
bool base_step(const TreePm::Params& p, std::unique_ptr<GravityGpu> device, const Particles& q, double soft) {
    const size_t n = q.m.size();
    const std::unique_ptr<TreePm> own = solver(p, std::move(device), q.x, q.m, soft);
    TreePm& s = *own;
    s.build();
    s.short_forces(0), s.short_forces(0);
    double a2 = 0.;
    for (float a : s.as) a2 += double(a) * a;
    const double speed = 2. * s.r_s(), unit = 0.1 * s.r_s() / std::sqrt(a2 / double(n));   // the way and the kick of the base step
    const auto in_clump = [&](size_t o) { return o >= q.clump[0] && o < q.clump[1]; };
    // the model, by the particles' places in q
    std::vector<double> x(3 * n);
    std::vector<float> v(3 * n), h(n), m(n);
    std::vector<uint8_t> bin(n);
    std::mt19937_64 rng(7);
    std::normal_distribution<double> gs;
    for (float& c : v) c = float(speed * gs(rng));
    for (size_t o = 0; o < n; ++o) bin[o] = in_clump(o) ? (o % 4 ? 4 : 3) : o % 50 == 0 ? 1 : 0;
    for (size_t i = 0; i < n; ++i) {
        const size_t o = s.orig[i];
        s.bin[i] = bin[o], h[o] = s.h[i], m[o] = s.m[i];
        for (size_t d = 0; d < 3; ++d) x[3 * o + d] = s.x[3 * i + d], s.p[3 * i + d] = v[3 * o + d];
    }
    const auto away = [&](double a, double b) { return std::abs(a - b - p.box * std::nearbyint((a - b) / p.box)); };
    const double reach = p.rcut * s.r_s();
    constexpr int kTicks = 16;
    s.stats = {};
    size_t behind = 0, missed = 0, wrong = 0;
    std::vector<double> err;
    for (int at = 0, deepest = 4; at < kTicks;) {
        const int len = kTicks >> deepest;
        std::array<float, 5> k{};
        int low = 5, first = 5;   // the longest steps that start here, and that end after this one
        for (int b = 4; b >= 0; --b) {
            k[size_t(b)] = float(unit / (2 << b));
            if (at % (kTicks >> b) == 0) low = b;
            if ((at + len) % (kTicks >> b) == 0) first = b;
        }
        const double dr = double(len) / kTicks;
        for (size_t i = 0; i < n; ++i) {
            const size_t o = s.orig[i];
            for (size_t d = 0; d < 3; ++d) {
                if (bin[o] >= low) v[3 * o + d] += s.as[3 * i + d] * k[bin[o]];
                x[3 * o + d] += v[3 * o + d] * dr;
            }
        }
        s.push(low, k.data(), dr);
        at += len;
        if (at == kTicks) s.build();
        else s.renew(first);
        std::vector<size_t> late, want;
        for (size_t i = 0; i < n; ++i) {
            const size_t o = s.orig[i];
            double d = 0.;
            for (size_t c = 0; c < 3; ++c) d = std::max(d, away(s.x[3 * i + c], x[3 * o + c]));
            if (d > 1e-7 * p.box) late.push_back(o);
            if (bin[o] >= first) want.push_back(o);
        }
        behind += late.size();
        if (at == kTicks) missed += late.size();
        for (size_t j : late)
            missed += std::any_of(want.begin(), want.end(), [&](size_t t) {
                double d2 = 0.;
                for (size_t c = 0; c < 3; ++c) d2 += std::pow(away(x[3 * t + c], x[3 * j + c]), 2);
                return d2 < reach * reach;
            });
        // (a new solver on the CPU, with the forces before these for its opening criterion)
        TreePm c(p);
        c.x = x, c.p = v, c.m = m, c.h = h, c.bin = bin, c.as.resize(3 * n), c.al.assign(3 * n, 0.f), c.orig.resize(n);
        for (size_t i = 0; i < n; ++i) {
            c.orig[i] = uint32_t(i);
            for (size_t d = 0; d < 3; ++d) c.as[3 * size_t(s.orig[i]) + d] = s.as[3 * i + d];
        }
        c.build();
        const std::vector<float> before(c.as);
        c.short_forces(first);
        s.begin_short_forces(first);
        if (at == kTicks) s.long_forces({0.4, 0.1, 0.8}), c.long_forces({0.4, 0.1, 0.8});   // (the mesh's in between)
        s.end_short_forces();
        std::vector<uint32_t> place(n);
        for (size_t i = 0; i < n; ++i) place[s.orig[i]] = uint32_t(i);
        for (size_t i = 0; i < 3 * n && at == kTicks; ++i)
            if (const float al = s.al[3 * size_t(place[c.orig[i / 3]]) + i % 3]; std::abs(al - c.al[i]) > 1e-4 * std::sqrt(a2 / double(n))) ++wrong;
        for (size_t i = 0; i < n; ++i) {
            if (c.bin[i] < first) continue;
            double d2 = 0., r2 = 0., b2 = 0.;
            for (size_t d = 0; d < 3; ++d) {
                const double r = c.as[3 * i + d], a = s.as[3 * size_t(place[c.orig[i]]) + d], b = before[3 * i + d];
                d2 += (a - r) * (a - r), r2 += r * r, b2 += b * b;
            }
            err.push_back(std::sqrt(d2 / (std::max(r2, b2) + 1e-30)));
        }
        // (at two of the ticks all of the clump's on the longer step)
        const auto next = [&](size_t o) { return at < kTicks && in_clump(o) ? uint8_t(at % 8 != 4 && (o + size_t(at)) % 3 ? 4 : std::max(first, 3)) : bin[o]; };
        const auto kicked = [&](const uint32_t* which, size_t lo, size_t hi) {
            int top = 0;
            for (size_t j = lo; j < hi; ++j) {
                const size_t i = which ? which[j] : j;
                if (s.bin[i] >= first) {
                    for (size_t d = 0; d < 3; ++d) s.p[3 * i + d] += s.as[3 * i + d] * k[s.bin[i]];
                    s.bin[i] = next(s.orig[i]);
                }
                top = std::max(top, int(s.bin[i]));
            }
            return top;
        };
        deepest = s.finish(first, kicked);
        for (size_t i = 0; i < n; ++i) {
            const size_t o = s.orig[i];
            if (bin[o] < first) continue;
            for (size_t d = 0; d < 3; ++d) v[3 * o + d] += s.as[3 * i + d] * k[bin[o]];
            bin[o] = next(o);
        }
        if (const int top = *std::max_element(bin.begin(), bin.end()); deepest != top) ++wrong, deepest = top;
    }
    for (size_t i = 0; i < n; ++i) {
        const size_t o = s.orig[i];
        bool same = s.bin[i] == bin[o];
        for (size_t d = 0; d < 3; ++d) same = same && std::abs(s.p[3 * i + d] - v[3 * o + d]) < 1e-6 * speed;
        wrong += same ? 0 : 1;
    }
    std::sort(err.begin(), err.end());
    const auto pc = [&](double f) { return 100. * err[size_t(f * double(err.size() - 1))]; };
    std::printf("a base step: %zu forces against a new tree's on the CPU: median %.3f%% 99%% %.3f%% max %.3f%%; %zu times a particle was left behind, %zu of them "
                "within reach; %.0f%% of the particles sorted again; %zu wrong at the end\n",
                err.size(), pc(0.5), pc(0.99), pc(1.), behind, missed, 100. * s.stats.mended, wrong);
    bool good = pc(0.5) < 0.03 && pc(0.99) < 1. && pc(1.) < 6. && !missed && !wrong;
    if (!s.gpu()) std::printf("the GPU gave up: %s\n", s.gpu_lost.c_str()), good = good && may_give_up();
    else if (!behind || s.stats.mended == 0. || s.stats.mended >= 1.) good = false, std::printf("(it is to leave some behind, and to sort some again)\n");
    return good;
}

}  // namespace

int main(int argc, char** argv) {
    std::string file;
    double alpha = 0.005, theta = 0.8, asmth = 1.25, rcut = 5.;
    int mesh = 0, sample = 400, leaf = 16, group = 96;
    double soft = 1. / 40, size = 1.;
    bool gpu = false, gpu_only = false;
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
        else if (a == "--softening") soft = next();
        else if (a == "--size") size = next();
        else if (a == "--gpu") gpu = true;
        else if (a == "--gpu-only") gpu = gpu_only = true;
        else file = a;
    }
    std::vector<double> x;
    std::vector<float> m;
    double box = 50.;
    if (!file.empty()) {
        h5::Id f = h5::open_file(file);
        box = h5::attr_doubles(h5::open_group(f, "Header"), "BoxSize").at(0);
        const std::vector<double> table = h5::attr_doubles(h5::open_group(f, "Header"), "MassTable");
        for (int t = 0; t < 6; ++t) {
            const std::string g = "PartType" + std::to_string(t);
            if (!h5::exists(f, g)) continue;
            h5::Id d = h5::open_dataset(f, g + "/Coordinates");
            const size_t had = m.size(), n = h5::shape_of(d).rows();
            x.resize(3 * (had + n)), m.resize(had + n, float(table.at(size_t(t))));
            h5::read_rows(d, 0, n, H5T_NATIVE_DOUBLE, &x[3 * had]);
            if (!(table.at(size_t(t)) > 0.)) h5::read_rows(h5::open_dataset(f, g + "/Masses"), 0, n, H5T_NATIVE_FLOAT, &m[had]);
        }
    } else {
        const Particles q = made(size);
        x = q.x, m = q.m, box = q.box;
    }
    const size_t n = m.size();
    TreePm::Params p;
    p.box = box, p.mesh = mesh ? mesh : 2 * int(std::lround(std::cbrt(double(n)))), p.alpha = alpha, p.theta = theta, p.asmth = asmth, p.rcut = rcut;
    p.leaf = leaf, p.group = group, p.rebuild = 0.5;
    fftw_threads(omp_get_max_threads());
    std::vector<size_t> at;                                // by their places in 'x'
    std::mt19937_64 rng(11);
    for (int i = 0; i < sample; ++i) at.push_back(rng() % n);
    std::vector<double> ref, ref2;
    // (the usual errors are about half of these)
    const double loose = file.empty() && alpha <= 0.005 && theta <= 0.8 && asmth == 1.25 && rcut == 5. ? 1. : 5.;
    bool good = true;
    std::vector<float> forces[2], rest;                    // the CPU's and the GPU's, in the order of 'x'; the mesh's
    for (int turn = gpu_only ? 1 : 0; turn < (gpu ? 2 : 1); ++turn) {
        std::unique_ptr<GravityGpu> device, another;
        std::string why;
        bool broken = false;
        if (turn && (!(device = open_gravity_gpu(why, broken)) || !(another = open_gravity_gpu(why, broken)))) {
            std::printf(broken ? "FAIL: the GPU cannot be used: %s\n" : "SKIP: no GPU: %s\n", why.c_str());
            good = !broken && good;
            break;
        }
        const std::unique_ptr<TreePm> own = solver(p, std::move(device), x, m, soft);
        TreePm& s = *own;
        s.build();
        s.long_forces({0.3, 0.6, 0.1});
        s.short_forces(0);
        s.stats = {};
        s.build();
        s.short_forces(0);
        const TreePm::Stats st = s.stats;
        s.long_forces({0.7, 0.2, 0.9});
        std::printf("%s: n %zu mesh %d alpha %g theta %g asmth %g rcut %g: ", turn ? "GPU" : "CPU", n, p.mesh, alpha, theta, asmth, rcut);
        const auto against_exact = [&](std::vector<double>& ref) {
            if (!sample) return;
            std::vector<uint32_t> place(n);
            for (size_t i = 0; i < n; ++i) place[s.orig[i]] = uint32_t(i);
            if (ref.empty()) {
                std::vector<size_t> there;
                for (size_t i : at) there.push_back(place[i]);
                ref = ewald(s.x, s.m, s.h, box, p.omega_m, there);
            }
            std::vector<double> e;
            double e2 = 0., a2 = 0.;
            for (size_t t = 0; t < at.size(); ++t) {
                double d2 = 0., r2 = 0.;
                for (int c = 0; c < 3; ++c) {
                    const size_t q = 3 * size_t(place[at[t]]) + size_t(c);
                    const double a = double(s.as[q]) + s.al[q], b = ref[3 * t + c];
                    d2 += (a - b) * (a - b), r2 += b * b;
                }
                e.push_back(std::sqrt(d2 / r2));
                e2 += d2, a2 += r2;
            }
            std::sort(e.begin(), e.end());
            auto pc = [&](double q) { return 100. * e[size_t(q * double(e.size() - 1))]; };
            std::printf("error median %.3f%% 90%% %.3f%% 99%% %.3f%% max %.3f%%, rms/rms %.3f%% | ", pc(0.5), pc(0.9), pc(0.99), pc(1.), 100. * std::sqrt(e2 / a2));
            good = good && pc(0.5) < 0.1 * loose && pc(0.99) < 1. * loose && std::sqrt(e2 / a2) < 0.0015 * loose;
        };
        against_exact(ref);
        std::printf("%.0f + %.0f interactions, %.0f nodes a group of %.1f | build %.3f s moments %.3f s walk %.3f s (%.3g forces/s) mesh %.3f s\n",
                    st.pp / st.targets, st.pc / st.targets, st.opened * (st.groups > 0. ? 1. / st.groups : group / st.targets), st.groups > 0. ? st.targets / st.groups : double(group),
                    st.t_sort, st.t_moments, st.t_walk, st.targets / st.t_walk, st.t_mesh);
        // the particles moved about, and the tree built again (a GPU's: in place, its subtrees, after the third time)
        std::mt19937_64 step(3);
        std::vector<double> way(3 * n);
        std::normal_distribution<double> gs;
        const auto move = [&](double by) {
            for (double& v : way) v = gs(step);
            for (size_t i = 0; i < n; ++i)
                for (size_t c = 0; c < 3; ++c) s.x[3 * i + c] += by * s.h[i] * way[3 * size_t(s.orig[i]) + c];
        };
        const bool with_gpu = s.gpu() != nullptr;
        double mended = 0.;
        TreePm::Stats sr;
        for (int k = 0; k < 3; ++k) {
            move(0.3);
            s.refit();
            s.stats = {};
            s.renew(0);
            s.short_forces(0);
            sr = s.stats, mended += sr.mended;
        }
        if (with_gpu && s.gpu() && mended == 0.) good = false, std::printf("the GPU's tree was not built again\n");
        if (with_gpu && s.gpu() && (sr.pp + sr.pc) / sr.targets > 1.15 * (st.pp + st.pc) / st.targets) good = false, std::printf("... and is a worse one\n");
        s.long_forces({0.2, 0.4, 0.6});
        std::printf("     moved and built again: ");
        against_exact(ref2);
        std::printf("%.0f + %.0f interactions", sr.pp / sr.targets, sr.pc / sr.targets);
        if (turn) std::printf(", %.0f%% of the particles sorted again", 100. * mended);
        std::puts("");
        // some particles moved a little, new moments on the old tree, forces for a tenth of them; the others' stay
        move(0.02);
        std::vector<float> before(s.as);
        for (size_t i = 0; i < n; ++i) s.bin[i] = s.orig[i] % 10 == 3 ? 2 : s.orig[i] % 2;
        s.refit();
        s.short_forces(2);
        forces[turn].resize(3 * n), rest.resize(3 * n);
        for (size_t i = 0; i < n; ++i)
            for (size_t c = 0; c < 3; ++c) {
                forces[turn][3 * size_t(s.orig[i]) + c] = s.as[3 * i + c], rest[3 * size_t(s.orig[i]) + c] = s.al[3 * i + c];
                if (s.bin[i] < 2 && s.as[3 * i + c] != before[3 * i + c]) good = false, std::printf("a force changed that should not\n"), i = n - 1;
            }
        if (!turn) continue;
        if (!s.gpu()) std::printf("the GPU gave up: %s\n", s.gpu_lost.c_str()), good = good && may_give_up();
        if (!file.empty()) continue;
        const Particles few = made(0.1);
        TreePm::Params ps = p;
        ps.box = few.box, ps.mesh = 44, ps.rebuild = 0.3;
        good = base_step(ps, std::move(another), few, soft) && good;
    }
    if (!forces[0].empty() && !forces[1].empty()) {
        std::vector<double> e;
        for (size_t i = 3; i < n; i += 10) {
            double d2 = 0., r2 = 0.;
            for (size_t c = 3 * i; c < 3 * i + 3; ++c) d2 += std::pow(double(forces[1][c]) - forces[0][c], 2), r2 += std::pow(double(forces[0][c]) + rest[c], 2);
            e.push_back(std::sqrt(d2 / (r2 + 1e-30)));
        }
        std::sort(e.begin(), e.end());
        const auto pc = [&](double q) { return 100. * e[size_t(q * double(e.size() - 1))]; };
        std::printf("GPU against CPU, a tenth of the particles after a small step: median %.4f%% 99%% %.3f%% max %.3f%%\n", pc(0.5), pc(0.99), pc(1.));
        good = good && pc(0.5) < 0.035 * loose && pc(0.99) < 0.6 * loose && pc(1.) < 3. * loose;
    }
    return good ? 0 : 1;
}
