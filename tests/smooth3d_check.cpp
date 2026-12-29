/* The grid operations of the void and critical-point tools (src/analysis/{grids/smooth3d,grids/spectrum3d}.cc, grids/local_extrema.h)
 * against the plain ways they stand for; compiled and run by tests/smooth3d_check.sh.
 *   smoothing: gaussian_smooth gives gaussian_filter's own bits (periodic and with edges, narrow and wide kernels, a grid
 *              with peaks of 10^5, a NaN, both ways the direct sums are compiled)
 *   extrema:   find_box_extrema gives the cells that equal their box filter
 *   Hessian:   hessian_at_points and hessian_on_middle_layers give SpectrumD's hessian_at to rounding, on even and odd
 *              axes; slope_of gives its first_derivative's float32
 *   potential: potential_of_smoothed gives potential()'s float32 with every mode, and without the empty ones to rounding
 * and the same bits on one thread and on four. */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include <omp.h>

#include "../src/analysis/grids/local_extrema.h"
#include "../src/analysis/grids/smooth3d.h"
#include "../src/analysis/grids/spectral.h"
#include "../src/analysis/grids/spectrum3d.h"

using namespace lamina;

static int fails = 0;
static void check(bool ok, const char* what) {
    std::printf("   %s  %s\n", ok ? "PASS" : "FAIL", what);
    fails += !ok;
}
static bool same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * 4);
}
// a contrast with voids near -1 and peaks of 10^5
static Grid<float> contrast(int64_t n0, int64_t n1, int64_t n2, int seed) {
    std::mt19937_64 r(static_cast<uint64_t>(seed));
    std::normal_distribution<double> g;
    Grid<float> f(3, n0, n1, n2);
    for (float& v : f.v) v = float(std::exp(2.0 * g(r) - 2.0) - 1.0);
    for (int q = 0; q < 20; q++) f.v[r() % f.v.size()] = float(1e4 + 1e5 * q / 20);
    return f;
}

int main() {
    fftw_threads(4);
    {
        bool bits = true, threads = true;
        for (const bool fma : {false, true}) {
            scipy_fma() = fma;
            for (const Edge e : {Edge::wrap, Edge::reflect})
                for (const double sigma : {0.7, 3.0, 5.0, 9.0, 14.0}) {
                    const Grid<float> f = contrast(64, 45, 77, 5);
                    Grid<float> a = f, b = f, c = f;
                    gaussian_filter(a, sigma, e);
                    omp_set_num_threads(4);
                    gaussian_smooth(b, sigma, e);
                    omp_set_num_threads(1);
                    gaussian_smooth(c, sigma, e);
                    omp_set_num_threads(4);
                    bits = bits && same(a.v, b.v);
                    threads = threads && same(b.v, c.v);
                }
        }
        check(bits, "the smoothing: the bits of scipy's passes");
        check(threads, "the smoothing: the same on one thread and on four");
        Grid<float> a = contrast(40, 41, 42, 6);
        a(3, 4, 5) = std::numeric_limits<float>::quiet_NaN();
        Grid<float> b = a;
        gaussian_filter(a, 6.0, Edge::wrap);
        gaussian_smooth(b, 6.0, Edge::wrap);
        bool ok = true;
        for (size_t i = 0; i < a.v.size(); i++) ok = ok && (std::isnan(a.v[i]) ? std::isnan(b.v[i]) : a.v[i] == b.v[i]);
        check(ok, "the smoothing: a NaN reaches the cells it reaches there");
    }
    {
        bool ok = true;
        for (const Edge e : {Edge::wrap, Edge::reflect})
            for (const int fp : {3, 4, 7, 11})
                for (const bool most : {false, true}) {
                    Grid<float> f = contrast(40, 37, 50, fp);
                    gaussian_filter(f, 1.5, e);
                    for (float& v : f.v) v = std::round(v * 64) / 64;             // (ties)
                    Grid<float> box = f;
                    box_extremum_filter(box, fp, e, most);
                    std::vector<Cell> want, got;
                    for (int64_t i = 0; i < f.n0; i++)
                        for (int64_t j = 0; j < f.n1; j++)
                            for (int64_t k = 0; k < f.n2; k++)
                                if (f(i, j, k) == box(i, j, k)) want.push_back({i, j, k});
                    const float inf = std::numeric_limits<float>::infinity();
                    ok = ok && (most ? find_box_extrema<true>(f.v.data(), f.n0, f.n1, f.n2, fp, e, -inf, got)
                                     : find_box_extrema<false>(f.v.data(), f.n0, f.n1, f.n2, fp, e, inf, got)) && got == want && !want.empty();
                }
        check(ok, "the extrema of a box: the cells equal to its filter, ties among them");
    }
    for (const Cell n : {Cell{48, 64, 40}, Cell{45, 48, 51}, Cell{48, 35, 50}, Cell{33, 45, 27}}) {
        Grid<float> f = contrast(n[0], n[1], n[2], 9);
        const double sigma = 10.0;
        gaussian_filter(f, sigma, Edge::wrap);
        std::mt19937 r(3);
        std::vector<Cell> at;
        for (int q = 0; q < 50; q++) at.push_back({int64_t(r() % n[0]), int64_t(r() % n[1]), int64_t(r() % n[2])});
        SpectrumD spec(f);
        const std::vector<double> want = spec.hessian_at(at), got = hessian_at_points(f, at);
        omp_set_num_threads(1);
        const std::vector<double> one = hessian_at_points(f, at);
        omp_set_num_threads(4);
        double most = 0, off = 0;
        for (size_t q = 0; q < want.size(); q++) most = std::max(most, std::fabs(want[q])), off = std::max(off, std::fabs(want[q] - got[q]));
        char what[160];
        std::snprintf(what, sizeof what, "the Hessian at cells of a %d x %d x %d grid: off by %.1e of the largest, one thread the same", int(n[0]), int(n[1]), int(n[2]), off / most);
        check(off < 1e-10 * most && got == one, what);
        std::vector<Cell> layers;
        for (int d = 0; d < 3; d++)
            for (int64_t u = 0; u < n[d == 0 ? 1 : 0]; u++)
                for (int64_t v = 0; v < n[d == 2 ? 1 : 2]; v++)
                    layers.push_back(d == 0 ? Cell{n[0] / 2, u, v} : d == 1 ? Cell{u, n[1] / 2, v} : Cell{u, v, n[2] / 2});
        const std::vector<double> plain = spec.hessian_at(layers), middle = hessian_on_middle_layers(f);
        most = off = middle.size() == plain.size() ? 0.0 : 1e30;
        for (size_t q = 0; q < std::min(plain.size(), middle.size()); q++) most = std::max(most, std::fabs(plain[q])), off = std::max(off, std::fabs(plain[q] - middle[q]));
        std::snprintf(what, sizeof what, "the Hessian on its middle layers: off by %.1e of the largest", off / most);
        check(off < 1e-10 * most, what);
        double steepest = 0, slip = 0;
        for (int a = 0; a < 3; a++) {
            const Grid<float> d = spec.first_derivative(a);
            std::vector<float> s(f.v.size());
            slope_of(f, a, s.data());
            for (size_t i = 0; i < s.size(); i++) steepest = std::max(steepest, double(std::fabs(d.v[i]))), slip = std::max(slip, std::fabs(double(d.v[i]) - double(s[i])));
        }
        std::snprintf(what, sizeof what, "its slopes: off by %.1e of the steepest", slip / steepest);
        check(slip < 1.3e-7 * steepest, what);
        const Grid<float> phi = potential(spec, 0.5, 1.25, true);
        std::vector<float> all(f.v.size()), part(f.v.size());
        potential_of_smoothed(f, 0.0, 0.5, 1.25, all.data());
        const double left = potential_of_smoothed(f, sigma, 0.5, 1.25, part.data());
        double top = 0, da = 0, dp = 0;
        for (size_t i = 0; i < all.size(); i++) {
            top = std::max(top, double(std::fabs(phi.v[i])));
            da = std::max(da, std::fabs(double(phi.v[i]) - double(all[i])));
            dp = std::max(dp, std::fabs(double(phi.v[i]) - double(part[i])));
        }
        std::snprintf(what, sizeof what, "its potential: off by %.1e of the largest with every mode, %.1e without the empty ones (%.1f of its measure)", da / top, dp / top, dp / (left + 1.2e-7 * top));
        check(da < 1.3e-7 * top && dp < 8 * left + 1.2e-7 * top, what);
    }
    return fails ? 1 : 0;
}
