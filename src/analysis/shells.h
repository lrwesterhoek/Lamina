// Spherical (3D) or circular (2D) shell means of a periodic grid about cell centres, with the arithmetic in the order
// of the Python pipeline (dtfelib.environment.sample_grid, dtfelib.profiles.shell_means), so a 3D shell mean is the
// same double as Python's on the same platform.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "grid.h"
#include "numpy_ops.h"

namespace lamina {

// Unit directions, (m, 3) row-major: the Fibonacci lattice in 3D (profiles.fibonacci_sphere), m angles evenly
// spaced from half a step in 2D (z = 0).
inline std::vector<double> shell_directions(int m, int dim) {
    std::vector<double> d(size_t(3 * m));
    for (int t = 0; t < m; t++) {
        const double i = double(t) + 0.5;
        if (dim == 3) {
            const double y = 1.0 - 2.0 * i / double(m);
            const double r = std::sqrt(std::max(0.0, 1.0 - y * y));
            const double phi = i * M_PI * (3.0 - std::sqrt(5.0));
            d[size_t(3 * t)] = r * std::cos(phi);
            d[size_t(3 * t + 1)] = y;
            d[size_t(3 * t + 2)] = r * std::sin(phi);
        } else {
            const double phi = i * (2.0 * M_PI / double(m));
            d[size_t(3 * t)] = std::cos(phi);
            d[size_t(3 * t + 1)] = std::sin(phi);
            d[size_t(3 * t + 2)] = 0.0;
        }
    }
    return d;
}

// f in [0, 1): numpy's mod(f, 1), the same double, without the slow fmod next to the box
inline double box_fraction(double f) {
    if (f >= 0.0 && f < 1.0) return f;
    if (f >= 1.0 && f < 2.0) return f - 1.0;
    if (f < 0.0 && f > -1.0) return f + 1.0;
    return np_mod(f, 1.0);
}

// The grid sampled at the fractional position f (each in units of the box, any value: taken periodically), cell
// centre aligned: trilinear in 3D (bilinear in 2D) between the eight (four) nearest centres, summed in sample_grid's
// order in double. G: a Grid<T>, or any view with dim, extent(axis) and (i, j, k).
template <class G>
inline double sample_periodic(const G& g, const double* f) {
    const int dim = g.dim;
    int64_t i0[3], i1[3];
    double w[3];
    for (int a = 0; a < dim; a++) {
        const int64_t n = g.extent(a);
        const double fr = box_fraction(f[a]);
        const double x = fr * double(n) - 0.5;
        const int64_t lo = int64_t(std::floor(x));
        w[a] = x - double(lo);
        i0[a] = lo < 0 ? lo + n : lo;                   // (x is in [-1/2, n - 1/2])
        i1[a] = i0[a] + 1 < n ? i0[a] + 1 : 0;
    }
    if (dim == 3) {
        double out = 0.0;
        bool first = true;
        for (int bx = 0; bx < 2; bx++) {
            const int64_t ix = bx ? i1[0] : i0[0];
            const double wx = bx ? w[0] : 1 - w[0];
            for (int by = 0; by < 2; by++) {
                const int64_t iy = by ? i1[1] : i0[1];
                const double wy = by ? w[1] : 1 - w[1];
                for (int bz = 0; bz < 2; bz++) {
                    const int64_t iz = bz ? i1[2] : i0[2];
                    const double wz = bz ? w[2] : 1 - w[2];
                    const double wgt = wx * wy * wz;
                    const double v = double(g(ix, iy, iz)) * wgt;
                    out = first ? v : out + v;
                    first = false;
                }
            }
        }
        return out;
    }
    double out = 0.0;
    bool first = true;
    for (int bx = 0; bx < 2; bx++) {
        const int64_t ix = bx ? i1[0] : i0[0];
        const double wx = bx ? w[0] : 1 - w[0];
        for (int by = 0; by < 2; by++) {
            const int64_t iy = by ? i1[1] : i0[1];
            const double wy = by ? w[1] : 1 - w[1];
            const double v = double(g(ix, iy, 0)) * (wx * wy);
            out = first ? v : out + v;
            first = false;
        }
    }
    return out;
}

// The mean over the directions of the grid sampled at centre + r dir (centre in box fractions, r in cells of axis 0):
// pts = centre + (r dir) / n, numpy's pairwise mean over the m samples. 'buf' holds m doubles.
template <class T>
inline double shell_mean(const Grid<T>& g, const double* centre, double r, const std::vector<double>& dirs,
                         std::vector<double>& buf) {
    const int m = int(dirs.size() / 3);
    const double n = double(g.n0);
    buf.resize(static_cast<size_t>(m));
    if (g.dim == 3) {
        // sample_periodic's sums, a block of directions at a time: every cell a block needs is asked of the memory
        // before the first is used, because in a large grid nearly each of them lies outside the caches
        constexpr int kBlock = 64;
        int64_t cell[kBlock][3][2];
        double w[kBlock][3];
        for (int from = 0; from < m; from += kBlock) {
            const int count = std::min(kBlock, m - from);
            for (int q = 0; q < count; q++) {
                for (int a = 0; a < 3; a++) {
                    const int64_t na = g.extent(a);
                    const double x = box_fraction(centre[a] + (r * dirs[size_t(3 * (from + q) + a)]) / n) * double(na) - 0.5;
                    const int64_t lo = int64_t(std::floor(x));
                    w[q][a] = x - double(lo);
                    cell[q][a][0] = lo < 0 ? lo + na : lo;
                    cell[q][a][1] = cell[q][a][0] + 1 < na ? cell[q][a][0] + 1 : 0;
                }
                for (int b = 0; b < 4; b++) __builtin_prefetch(&g(cell[q][0][b >> 1], cell[q][1][b & 1], cell[q][2][0]));
            }
            for (int q = 0; q < count; q++) {
                const double f[3][2] = {{1 - w[q][0], w[q][0]}, {1 - w[q][1], w[q][1]}, {1 - w[q][2], w[q][2]}};
                double out = 0.0;
                for (int b = 0; b < 8; b++) {
                    const int x = b >> 2, y = (b >> 1) & 1, z = b & 1;
                    const double v = double(g(cell[q][0][x], cell[q][1][y], cell[q][2][z])) * (f[0][x] * f[1][y] * f[2][z]);
                    out = b == 0 ? v : out + v;
                }
                buf[size_t(from + q)] = out;
            }
        }
        return pairwise_sum<double>(buf.data(), m) / double(m);
    }
    for (int t = 0; t < m; t++) {
        double p[3];
        for (int a = 0; a < g.dim; a++) p[a] = centre[a] + (r * dirs[size_t(3 * t + a)]) / n;
        buf[size_t(t)] = sample_periodic(g, p);
    }
    return pairwise_sum<double>(buf.data(), m) / double(m);
}

}  // namespace lamina
