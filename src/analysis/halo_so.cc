// Clusters and their spherical-overdensity masses (halo_so.h).
#include "halo_so.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <omp.h>

#include "fof.h"
#include "h5util.h"

namespace fs = std::filesystem;

namespace lamina {

namespace {
constexpr hsize_t kChunk = 1 << 21;
inline double near(double d, double box) { return d - box * std::nearbyint(d / box); }
}  // namespace

double SoSnapshot::rho_crit() const {
    const double e = expansion_e(a, omega_m, omega_l, de);
    return kRhoCrit10 * e * e * a * a * a;
}

SoSnapshot read_so_header(const fs::path& file, const fs::path& cosmology) {
    SoSnapshot s;
    s.file = file;
    h5::Id f = h5::open_file(file.string());
    h5::Id hdr = h5::open_group(f, "Header");
    s.box = h5::attr_doubles(hdr, "BoxSize").at(0);
    if (const auto a = h5::swift_header_value(f, "Time")) {     // SWIFT's: its Time is the cosmic time
        s.a = *a;
        s.omega_m = h5::swift_header_value(f, "Omega0").value_or(0.), s.omega_l = h5::swift_header_value(f, "OmegaLambda").value_or(0.);
        h5::Id g = h5::open_group(f, "Cosmology");
        if (h5::has_attr(g, "w_0")) s.de.w0 = h5::attr_doubles(g, "w_0").at(0);
        if (h5::has_attr(g, "w_a")) s.de.wa = h5::attr_doubles(g, "w_a").at(0);
        return s;
    }
    s.a = h5::attr_doubles(hdr, "Time").at(0);
    const auto omegas = [&](hid_t g) {
        s.omega_m = h5::attr_doubles(g, "Omega0").at(0);
        s.omega_l = h5::attr_doubles(g, "OmegaLambda").at(0);
    };
    if (h5::has_attr(hdr, "Omega0") && h5::has_attr(hdr, "OmegaLambda")) {
        omegas(hdr);
    } else {
        h5::Id g = h5::open_file(cosmology.string());
        omegas(h5::open_group(g, "Header"));
    }
    if (h5::has_attr(hdr, "DarkEnergyW0")) s.de.w0 = h5::attr_doubles(hdr, "DarkEnergyW0").at(0);
    if (h5::has_attr(hdr, "DarkEnergyWa")) s.de.wa = h5::attr_doubles(hdr, "DarkEnergyWa").at(0);
    return s;
}

SoSnapshot read_so_snapshot(const fs::path& file, const fs::path& cosmology) {
    SoSnapshot s = read_so_header(file, cosmology);
    h5::Id f = h5::open_file(file.string());
    h5::Id hdr = h5::open_group(f, "Header");
    const std::vector<double> table = h5::has_attr(hdr, "MassTable") ? h5::attr_doubles(hdr, "MassTable") : std::vector<double>(6, 0.);
    for (int t = 0; t < 6; ++t) {
        s.first[size_t(t) + 1] = s.first[size_t(t)];
        const std::string g = "PartType" + std::to_string(t);
        if (t == 0 || !h5::exists(f, g) || !h5::exists(f, g + "/Coordinates")) continue;
        h5::Id d = h5::open_dataset(f, g + "/Coordinates");
        const hsize_t n = h5::shape_of(d).rows();
        s.first[size_t(t) + 1] += int64_t(n);
        s.mass[size_t(t)] = size_t(t) < table.size() ? table[size_t(t)] : 0.;
        s.x.resize(size_t(3 * s.first[size_t(t) + 1]));
        if (n && !(s.mass[size_t(t)] > 0.)) {
            std::vector<float> m(n);
            h5::read_rows(h5::open_dataset(f, g + "/Masses"), 0, n, H5T_NATIVE_FLOAT, m.data());
            const auto [lo, hi] = std::minmax_element(m.begin(), m.end());
            if (*hi - *lo <= 1e-5f * *hi) s.mass[size_t(t)] = *lo;   // one mass, written out
            else if (t == 5) s.m = std::move(m);
            else throw std::runtime_error(file.string() + ": " + g + " holds several masses");
        }
        for (hsize_t lo = 0; lo < n; lo += kChunk) {
            const hsize_t c = std::min<hsize_t>(kChunk, n - lo);
            h5::read_rows(d, lo, c, H5T_NATIVE_FLOAT, &s.x[3 * (size_t(s.first[size_t(t)]) + lo)]);
        }
    }
    if (s.first[2] == 0) throw std::runtime_error(file.string() + " holds no PartType1 particles");
    const float box = float(s.box);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(s.x.size()); ++i) {
        float& v = s.x[size_t(i)];
        if (!(v >= 0.f && v < box)) v -= box * std::floor(v / box);
        if (!(v >= 0.f && v < box)) v = 0.f;
    }
    return s;
}

std::vector<SoShell> so_particles(const SoSnapshot& s, const std::array<double, 3>& c, double r) {
    std::vector<SoShell> all;
    const double r2 = r * r;
    for (int t = 1; t < 6; ++t) {
        const int64_t lo = s.first[size_t(t)], hi = s.first[size_t(t) + 1];
#pragma omp parallel
        {
            std::vector<SoShell> mine;
#pragma omp for schedule(static) nowait
            for (int64_t i = lo; i < hi; ++i) {
                double d2 = 0.;
                for (size_t d = 0; d < 3; ++d) {
                    const double e = near(s.x[3 * size_t(i) + d] - c[d], s.box);
                    d2 += e * e;
                }
                if (d2 < r2) mine.push_back({float(std::sqrt(d2)), float(s.mass_of(t, i)), t});
            }
#pragma omp critical
            all.insert(all.end(), mine.begin(), mine.end());
        }
    }
    std::sort(all.begin(), all.end(), [](const SoShell& a, const SoShell& b) {
        return a.r != b.r ? a.r < b.r : a.type != b.type ? a.type < b.type : a.m < b.m;
    });
    return all;
}

std::pair<double, double> so_mass(const std::vector<SoShell>& p, double delta, double rho_crit) {
    double inside = 0.;
    bool above = false;
    const double c = 4. / 3. * M_PI * delta * rho_crit;
    for (size_t i = 0; i < p.size(); ++i) {
        inside += p[i].m;
        const double next = i + 1 < p.size() ? p[i + 1].r : 0.;
        if (i < 9 || next == p[i].r) continue;
        if (inside >= c * std::pow(double(p[i].r), 3)) above = true;
        // the density has fallen to delta before the next particle
        if (above && next > 0. && inside < c * next * next * next) return {inside, std::cbrt(inside / c)};
    }
    return {0., 0.};
}

std::array<double, 3> shrinking_centre(const SoSnapshot& s, std::array<double, 3> c, double r, int64_t keep) {
    std::vector<std::array<double, 3>> p;   // offsets from the first centre
    const std::array<double, 3> c0 = c;
#pragma omp parallel
    {
        std::vector<std::array<double, 3>> mine;
#pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < s.first[2]; ++i) {
            std::array<double, 3> e;
            double d2 = 0.;
            for (size_t d = 0; d < 3; ++d) e[d] = near(s.x[3 * size_t(i) + d] - c0[d], s.box), d2 += e[d] * e[d];
            if (d2 < 4. * r * r) mine.push_back(e);   // (the centre may move by r)
        }
#pragma omp critical
        p.insert(p.end(), mine.begin(), mine.end());
    }
    std::sort(p.begin(), p.end());   // the same sums at any thread count
    std::array<double, 3> at{};
    int64_t stop = -1;
    for (double q = r;; q *= 0.975) {
        std::array<double, 3> sum{};
        int64_t n = 0;
        std::vector<std::array<double, 3>> left;
        for (const auto& e : p) {
            const double d2 = (e[0] - at[0]) * (e[0] - at[0]) + (e[1] - at[1]) * (e[1] - at[1]) + (e[2] - at[2]) * (e[2] - at[2]);
            if (d2 >= q * q) continue;
            for (size_t d = 0; d < 3; ++d) sum[d] += e[d];
            ++n;
        }
        if (stop < 0) stop = std::max<int64_t>(keep, n / 100);
        if (n < stop || n == 0) break;
        for (size_t d = 0; d < 3; ++d) at[d] = sum[d] / double(n);
    }
    for (size_t d = 0; d < 3; ++d) {
        c[d] = c0[d] + at[d];
        c[d] -= s.box * std::floor(c[d] / s.box);
    }
    return c;
}

SoHalo so_halo(const SoSnapshot& s, const std::array<double, 3>& start, double r_search, double r_max) {
    SoHalo h;
    h.centre = shrinking_centre(s, start, r_search);
    const std::vector<SoShell> p = so_particles(s, h.centre, r_max);
    const double rc = s.rho_crit();
    std::tie(h.m200, h.r200) = so_mass(p, 200., rc);
    std::tie(h.m500, h.r500) = so_mass(p, 500., rc);
    h.nearest_coarse = r_max;
    bool found = false;
    for (const SoShell& q : p) {
        if (q.type == 1) continue;
        if (!found) h.nearest_coarse = q.r, found = true;
        if (q.r < h.r200) h.m200_coarse += q.m;
    }
    return h;
}

namespace {
// the clusters around the 'ng' largest groups, by m200
std::vector<SoHalo> measure_groups(const SoSnapshot& s, const FofGroups& g, size_t ng);
constexpr double kOverFof = 1.3;     // a group's m200 stays below this many times its friends-of-friends mass
}  // namespace

std::vector<SoHalo> find_clusters(const SoSnapshot& s, size_t most, int64_t min_particles, double down_to) {
    const int64_t n = s.first[2];
    if (s.count() != n) throw std::runtime_error(s.file.string() + " holds several kinds of particles: clusters to refine come from a plain twin");
    const double spacing = s.box / std::cbrt(double(n));
    const FofGroups g = fof_groups(s.x, s.box, 0.2 * spacing, min_particles);
    // the order by m200 is not the groups' own: measure until no group left can be heavier than the last one listed
    const size_t all = g.size.size();
    for (size_t ng = std::min(all, std::max<size_t>(200, 2 * most));; ng = std::min(all, 2 * ng)) {
        std::vector<SoHalo> found = measure_groups(s, g, ng);
        const double left = ng < all ? kOverFof * double(g.size[ng]) * s.mass[1] : 0.;
        const size_t sure = size_t(std::partition_point(found.begin(), found.end(), [&](const SoHalo& h) { return h.m200 >= left; }) - found.begin());
        if (ng < all && (sure < most || (down_to > 0. && left > down_to))) continue;
        size_t n_out = std::min(sure, most);
        while (n_out < sure && found[n_out].m200 > down_to && down_to > 0.) ++n_out;
        found.resize(n_out);
        return found;
    }
}

namespace {
std::vector<SoHalo> measure_groups(const SoSnapshot& s, const FofGroups& g, size_t ng) {
    const int64_t n = s.first[2];
    std::vector<SoHalo> out(ng);
    if (!ng) return out;
    // each group's centre of mass, about its first particle
    std::vector<std::array<double, 3>> ref(ng), sum(ng);
    std::vector<uint8_t> seen(ng, 0);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t k = g.group[size_t(i)];
        if (k < 0 || size_t(k) >= ng) continue;
        const float* x = &s.x[3 * size_t(i)];
        if (!seen[size_t(k)]) seen[size_t(k)] = 1, ref[size_t(k)] = {x[0], x[1], x[2]};
        for (size_t d = 0; d < 3; ++d) sum[size_t(k)][d] += near(x[d] - ref[size_t(k)][d], s.box);
    }
    const double pm = s.mass[1], rc = s.rho_crit();
    std::vector<double> reach(ng);
    std::vector<std::array<double, 3>> c(ng);
    for (size_t k = 0; k < ng; ++k) {
        out[k].particles = g.size[k];
        for (size_t d = 0; d < 3; ++d) c[k][d] = ref[k][d] + sum[k][d] / double(g.size[k]);
        reach[k] = std::cbrt(double(g.size[k]) * pm / (4. / 3. * M_PI * 200. * rc));   // about R200
    }
    // the particles near each group in one pass over the box, with a coarse grid of which groups reach a cell
    const int64_t nc = std::clamp<int64_t>(int64_t(s.box / (*std::max_element(reach.begin(), reach.end()) * 2.)), 1, 128);
    std::vector<std::vector<uint32_t>> cell(size_t(nc * nc * nc));
    const double cs = s.box / double(nc);
    for (size_t k = 0; k < ng; ++k) {
        const double r = 3. * reach[k];
        const int64_t span = std::min<int64_t>(int64_t(std::ceil(r / cs)), (nc + 1) / 2);
        std::array<int64_t, 3> at;
        for (size_t d = 0; d < 3; ++d) at[d] = int64_t(std::floor(c[k][d] / cs));
        for (int64_t i = -span; i <= span; ++i)
            for (int64_t j = -span; j <= span; ++j)
                for (int64_t l = -span; l <= span; ++l) {
                    const auto w = [&](int64_t v) { return ((v % nc) + nc) % nc; };
                    auto& e = cell[size_t((w(at[0] + i) * nc + w(at[1] + j)) * nc + w(at[2] + l))];
                    if (e.empty() || e.back() != uint32_t(k)) e.push_back(uint32_t(k));
                }
    }
    std::vector<std::vector<std::array<float, 3>>> part(ng);
#pragma omp parallel
    {
        std::vector<std::vector<std::array<float, 3>>> mine(ng);
#pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < n; ++i) {
            const float* x = &s.x[3 * size_t(i)];
            int64_t q[3];
            for (size_t d = 0; d < 3; ++d) q[d] = std::min<int64_t>(nc - 1, int64_t(double(x[d]) / cs));
            for (uint32_t k : cell[size_t((q[0] * nc + q[1]) * nc + q[2])]) {
                std::array<float, 3> e;
                double d2 = 0.;
                for (size_t d = 0; d < 3; ++d) {
                    const double v = near(x[d] - c[k][d], s.box);
                    e[d] = float(v), d2 += v * v;
                }
                if (d2 < 9. * reach[k] * reach[k]) mine[k].push_back(e);
            }
        }
#pragma omp critical
        for (size_t k = 0; k < ng; ++k) part[k].insert(part[k].end(), mine[k].begin(), mine[k].end());
    }
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t kk = 0; kk < int64_t(ng); ++kk) {
        // the same steps as shrinking_centre and so_halo, on the particles at hand
        const size_t k = size_t(kk);
        auto& p = part[k];
        std::sort(p.begin(), p.end());
        std::array<double, 3> at{};
        const int64_t stop = std::max<int64_t>(30, g.size[k] / 100);
        for (double q = 1.5 * reach[k];; q *= 0.975) {
            std::array<double, 3> t{};
            int64_t m = 0;
            for (const auto& e : p) {
                const double a = e[0] - at[0], b = e[1] - at[1], d = e[2] - at[2];
                if (a * a + b * b + d * d < q * q) t[0] += e[0], t[1] += e[1], t[2] += e[2], ++m;
            }
            if (m < stop) break;
            for (size_t d = 0; d < 3; ++d) at[d] = t[d] / double(m);
        }
        std::vector<SoShell> sh;
        sh.reserve(p.size());
        for (const auto& e : p) sh.push_back({float(std::sqrt((e[0] - at[0]) * (e[0] - at[0]) + (e[1] - at[1]) * (e[1] - at[1]) + (e[2] - at[2]) * (e[2] - at[2]))), float(pm), 1});
        std::sort(sh.begin(), sh.end(), [](const SoShell& a, const SoShell& b) { return a.r < b.r; });
        for (size_t d = 0; d < 3; ++d) {
            out[k].centre[d] = c[k][d] + at[d];
            out[k].centre[d] -= s.box * std::floor(out[k].centre[d] / s.box);
        }
        std::tie(out[k].m200, out[k].r200) = so_mass(sh, 200., rc);
        std::tie(out[k].m500, out[k].r500) = so_mass(sh, 500., rc);
    }
    std::erase_if(out, [](const SoHalo& h) { return !(h.m200 > 0.); });
    std::stable_sort(out.begin(), out.end(), [](const SoHalo& a, const SoHalo& b) { return a.m200 > b.m200; });
    // two groups whose spheres share a centre: the more massive one's
    std::vector<SoHalo> kept;
    for (const SoHalo& h : out) {
        bool inside = false;
        double next = 0.;
        for (const SoHalo& o : kept) {
            double d2 = 0.;
            for (size_t d = 0; d < 3; ++d) d2 += std::pow(near(o.centre[d] - h.centre[d], s.box), 2);
            const double r = std::sqrt(d2);
            inside = inside || r < 0.5 * o.r200;
            next = next > 0. ? std::min(next, r) : r;
        }
        if (inside) continue;
        kept.push_back(h);
        kept.back().next = next;
    }
    return kept;
}
}  // namespace

}  // namespace lamina
