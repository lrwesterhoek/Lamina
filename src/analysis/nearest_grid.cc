#include "nearest_grid.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <memory>

#include "counting_order.h"

namespace lamina {

void sample_point(int64_t c, int64_t g, double step, double* p) {
    const int64_t at[3] = {c / (g * g), (c / g) % g, c % g};
    uint64_t s = uint64_t(c);
    for (int d = 0; d < 3; d++) {                         // splitmix64
        s += 0x9e3779b97f4a7c15ull;
        uint64_t z = (s ^ (s >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        p[d] = (double(at[d]) + double((z ^ (z >> 31)) >> 11) * 0x1p-53) * step;
    }
}

namespace {

inline int64_t wrap_index(int64_t i, int64_t n) { return i < 0 ? i + n : i >= n ? i - n : i; }

}  // namespace

std::vector<int32_t> nearest_label_grid(const std::vector<float>& x, double box, const std::vector<int32_t>& label, int64_t g) {
    const int64_t np = int64_t(x.size() / 3);
    const int64_t nc = std::max<int64_t>(4, int64_t(std::cbrt(double(np))));   // about one particle a cell
    const double cs = box / double(nc);
    auto c1 = [&](float v) { return std::min(nc - 1, int64_t(double(v) / cs)); };
    // the particles in cell order, their positions beside them: by x plane, then each plane by its (y, z) cells
    struct Particle {
        float x[3];
        uint32_t i;
    };
    const std::unique_ptr<Particle[]> ps(new Particle[size_t(np)]);
    const std::unique_ptr<uint32_t[]> start(new uint32_t[size_t(nc * nc * nc) + 1]);
    {
        const std::unique_ptr<uint32_t[]> by_x(new uint32_t[size_t(np)]);
        std::vector<int64_t> plane;
        counting_order(np, nc, plane, [&](int64_t i) { return c1(x[size_t(3 * i)]); }, [](int64_t) {},
                       [&](int64_t at, int64_t i) { by_x[size_t(at)] = uint32_t(i); });
#pragma omp parallel
        {
            std::vector<uint32_t> at(size_t(nc * nc)), cell;
#pragma omp for schedule(dynamic, 1)
            for (int64_t ix = 0; ix < nc; ix++) {
                const size_t lo = size_t(plane[size_t(ix)]), n = size_t(plane[size_t(ix) + 1]) - lo;
                cell.resize(n);
                std::fill(at.begin(), at.end(), 0u);
                for (size_t t = 0; t < n; t++) {
                    const float* p = &x[3 * size_t(by_x[lo + t])];
                    at[cell[t] = uint32_t(c1(p[1]) * nc + c1(p[2]))]++;
                }
                uint32_t* first = &start[size_t(ix * nc * nc)];
                uint32_t sum = uint32_t(lo);
                for (size_t c = 0; c < at.size(); c++) {
                    const uint32_t here = at[c];
                    first[c] = at[c] = sum;
                    sum += here;
                }
                for (size_t t = 0; t < n; t++) {
                    const uint32_t i = by_x[lo + t];
                    ps[at[cell[t]]++] = {{x[3 * size_t(i)], x[3 * size_t(i) + 1], x[3 * size_t(i) + 2]}, i};
                }
            }
        }
        start[size_t(nc * nc * nc)] = uint32_t(np);
    }
    std::vector<int32_t> out(size_t(g * g * g));
    const double inv = 1. / cs, eps = 1e-9 * cs, half_box = 0.5 * box;      // eps: a cell's faces are not exact
    const int64_t half = nc / 2;
    struct Found {
        double d2 = std::numeric_limits<double>::max();
        uint32_t at = 0;                      // its place in ps
    };
    // the particle nearest to p, cell by cell about it; best: one to start from
    auto nearest = [&](const double* p, Found best) {
        int64_t c[2];
        double fr[2];
        for (int d = 0; d < 2; d++) {
            c[d] = std::min(nc - 1, int64_t(p[d] / cs));
            fr[d] = p[d] - double(c[d]) * cs;
        }
        auto look = [&](uint32_t lo, uint32_t hi) {
            for (uint32_t t = lo; t < hi; t++) {
                double d2 = 0.;
                for (int d = 0; d < 3; d++) {
                    double e = double(ps[t].x[d]) - p[d];
                    e = e > half_box ? e - box : e < -half_box ? e + box : e;
                    d2 += e * e;
                }
                if (d2 < best.d2 || (d2 == best.d2 && ps[t].i < ps[best.at].i)) best = {d2, t};
            }
        };
        look(best.at, best.at + 1);
        // the distance from the point to a column of cells this many cells away along x or y
        auto gap = [&](int64_t s, double f) { return s == 0 ? 0. : std::max(0., (s > 0 ? double(s) * cs - f : f - double(s + 1) * cs) - eps); };
        const double side = std::min({fr[0], cs - fr[0], fr[1], cs - fr[1]}) - eps;
        for (int64_t s = 0; s <= half; s++) {  // rings of columns until no nearer particle can be left
            if (s > 0) {
                const double safe = double(s - 1) * cs + side;
                if (safe > 0 && best.d2 <= safe * safe) break;
            }
            for (int64_t dx = -s; dx <= s; dx++) {
                const double gx = gap(dx, fr[0]), gx2 = gx * gx;
                if (gx2 > best.d2) continue;
                for (int64_t dy = -s; dy <= s; dy += std::abs(dx) == s || s == 0 ? 1 : 2 * s) {
                    const double gy = gap(dy, fr[1]), left = best.d2 - gx2 - gy * gy;
                    if (left < 0) continue;
                    // the column's cells within reach
                    const double reach = std::sqrt(left) + eps;
                    const int64_t zlo = int64_t(std::floor((p[2] - reach) * inv)), zhi = int64_t(std::floor((p[2] + reach) * inv));
                    const uint32_t* col = &start[size_t((wrap_index(c[0] + dx, nc) * nc + wrap_index(c[1] + dy, nc)) * nc)];
                    if (zhi - zlo >= nc - 1) look(col[0], col[nc]);
                    else {
                        look(col[std::max<int64_t>(zlo, 0)], col[std::min(zhi + 1, nc)]);
                        if (zlo < 0) look(col[zlo + nc], col[nc]);
                        if (zhi >= nc) look(col[0], col[zhi + 1 - nc]);
                    }
                }
            }
        }
        return best;
    };
    // Points of a block of cells share their candidates, the particles within a few cells of the block: quick where these
    // are few. A dense block is halved once; what is still dense, blocks at the box's edge and points with nothing that near
    // go one by one.
    const int64_t side = std::max<int64_t>(2, 4 * g / nc), nb = (g + side - 1) / side;
    const double step = box / double(g);
    constexpr int64_t kFew = 320;
    struct Near {
        alignas(64) double x[3][kFew];
        alignas(64) double d2[kFew];
        uint32_t at[kFew];
        int64_t n;
        double face[3][2];                    // the box of cells they fill
    };
    auto gather = [&](Near& c, const int64_t* b0, const int64_t* b1, int64_t margin) {
        int64_t lo[3], hi[3];
        c.n = 0;
        for (int d = 0; d < 3; d++) {
            lo[d] = int64_t(std::floor(double(b0[d]) * step * inv)) - margin;
            hi[d] = int64_t(std::floor(double(b1[d]) * step * inv - 1e-6)) + margin;
            if (lo[d] < 0 || hi[d] >= nc || 2 * (hi[d] - lo[d] + 1) >= nc) return false;
            c.face[d][0] = double(lo[d]) * cs + eps;
            c.face[d][1] = double(hi[d] + 1) * cs - eps;
        }
        for (int64_t x0 = lo[0]; x0 <= hi[0]; x0++)
            for (int64_t y0 = lo[1]; y0 <= hi[1]; y0++) {
                const uint32_t* col = &start[size_t((x0 * nc + y0) * nc)];
                const uint32_t from = col[lo[2]], to = col[hi[2] + 1];
                if (c.n + int64_t(to - from) > kFew) return false;
                for (uint32_t t = from; t < to; t++, c.n++) {
                    for (int d = 0; d < 3; d++) c.x[d][c.n] = double(ps[t].x[d]);
                    c.at[c.n] = t;
                }
            }
        return c.n > 0;
    };
    // the nearest of the candidates; false when a particle beyond their cells could be nearer
    auto among = [&](Near& c, const double* p, Found& best) {
        const double px = p[0], py = p[1], pz = p[2];
        const int64_t n = c.n;
        // (the least of numbers >= 0 as the least of their bits: clang takes no minimum of doubles into a vector)
        int64_t bits = std::bit_cast<int64_t>(std::numeric_limits<double>::max());
#pragma omp simd reduction(min : bits)
        for (int64_t t = 0; t < n; t++) {
            const double ex = c.x[0][t] - px, ey = c.x[1][t] - py, ez = c.x[2][t] - pz;
            const double d2 = ex * ex + ey * ey + ez * ez;
            c.d2[t] = d2;
            bits = std::min(bits, std::bit_cast<int64_t>(d2));
        }
        const double least = std::bit_cast<double>(bits), nearest_d2 = least;
        double ties = 0.;
#pragma omp simd reduction(+ : ties)
        for (int64_t t = 0; t < n; t++) ties += c.d2[t] == nearest_d2 ? 1. : 0.;
        int64_t first = 0;
        while (first + 1 < n && c.d2[first] != nearest_d2) first++;
        best = {least, c.at[first]};
        for (int64_t t = first + 1; ties > 1. && t < n; t++)
            if (c.d2[t] == least && ps[c.at[t]].i < ps[best.at].i) best.at = c.at[t];
        double face = std::numeric_limits<double>::max();
        for (int d = 0; d < 3; d++) face = std::min({face, p[d] - c.face[d][0], c.face[d][1] - p[d]});
        return face > 0. && least < face * face;
    };
#pragma omp parallel
    {
        const std::unique_ptr<Near> near(new Near);
        uint32_t last = 0;                    // the last point's particle: a first guess for the next one
        auto fill = [&](const int64_t* b0, const int64_t* b1, bool few) {
            for (int64_t i = b0[0]; i < b1[0]; i++)
                for (int64_t j = b0[1]; j < b1[1]; j++)
                    for (int64_t k = b0[2]; k < b1[2]; k++) {
                        double p[3];
                        sample_point((i * g + j) * g + k, g, step, p);
                        Found best;
                        best.at = last;
                        if (!few || !among(*near, p, best)) best = nearest(p, best);
                        last = best.at;
                        out[size_t((i * g + j) * g + k)] = label[ps[last].i];
                    }
        };
#pragma omp for collapse(2) schedule(dynamic, 16)
        for (int64_t bi = 0; bi < nb; bi++)
            for (int64_t bj = 0; bj < nb; bj++)
                for (int64_t bk = 0; bk < nb; bk++) {
                    const int64_t b0[3] = {bi * side, bj * side, bk * side};
                    const int64_t b1[3] = {std::min(g, b0[0] + side), std::min(g, b0[1] + side), std::min(g, b0[2] + side)};
                    if (gather(*near, b0, b1, 2)) {
                        fill(b0, b1, true);
                        continue;
                    }
                    for (int h = 0; h < 8; h++) {
                        int64_t h0[3], h1[3];
                        for (int d = 0; d < 3; d++) {
                            const int64_t mid = std::min(b1[d], b0[d] + side / 2);
                            h0[d] = h >> (2 - d) & 1 ? mid : b0[d];
                            h1[d] = h >> (2 - d) & 1 ? b1[d] : mid;
                        }
                        if (h0[0] < h1[0] && h0[1] < h1[1] && h0[2] < h1[2]) fill(h0, h1, gather(*near, h0, h1, 1));
                    }
                }
    }

    return out;
}

}  // namespace lamina
