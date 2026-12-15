#include "critical.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <tuple>
#include <stdexcept>
#include <unordered_map>

#include <omp.h>

#include "ndfilter.h"
#include "numpy_ops.h"
#include "spectral.h"

namespace lamina::critical {

namespace {

// The Freudenthal (Kuhn) triangulation of the grid: each point is joined to the 14 points that differ by a non-zero
// 0/1 vector or its negative. Three points form a triangle when their pairwise differences are all such offsets, so
// the link of a point (a triangulated sphere: 14 points, 36 edges, 24 triangles) has an edge between offsets p and q
// when p - q is an offset too.
struct Freudenthal {
    int off[14][3];
    uint16_t adj[14];      // link edges, as bitmasks
    Freudenthal() {
        int m = 0;
        for (int s : {1, -1})
            for (int b = 1; b < 8; b++) {
                off[m][0] = s * ((b >> 2) & 1), off[m][1] = s * ((b >> 1) & 1), off[m][2] = s * (b & 1);
                m++;
            }
        auto is_off = [&](int x, int y, int z) {
            const bool pos = x >= 0 && y >= 0 && z >= 0 && x <= 1 && y <= 1 && z <= 1;
            const bool neg = x <= 0 && y <= 0 && z <= 0 && x >= -1 && y >= -1 && z >= -1;
            return (pos || neg) && (x || y || z);
        };
        for (int p = 0; p < 14; p++) {
            adj[p] = 0;
            for (int q = 0; q < 14; q++)
                if (p != q && is_off(off[p][0] - off[q][0], off[p][1] - off[q][1], off[p][2] - off[q][2]))
                    adj[p] = uint16_t(adj[p] | (1u << q));
        }
    }
};
const Freudenthal kF;

// connected components of the link points in 'set' (a bitmask), over the link's edges
int components(uint16_t set) {
    int n = 0;
    while (set) {
        uint16_t front = uint16_t(set & -set), seen = front;
        while (front) {
            uint16_t next = 0;
            for (int p = 0; p < 14; p++)
                if (front & (1u << p)) next = uint16_t(next | kF.adj[p]);
            next = uint16_t(next & set & ~seen);
            seen = uint16_t(seen | next);
            front = next;
        }
        set = uint16_t(set & ~seen);
        n++;
    }
    return n;
}

// order-preserving uint32 of a float; a point's rank is (value, index): ties broken by the index (simulation of
// simplicity), so no two points are equal
inline uint32_t sort_key(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
inline uint64_t rank_key(const Grid<float>& f, int64_t c) { return (uint64_t(sort_key(f.v[size_t(c)])) << 32) | uint64_t(c); }

// the 14 neighbours of point c (-1 outside a non-periodic grid)
void neighbours(const Grid<float>& f, int64_t c, bool periodic, int64_t out[14]) {
    const int64_t n0 = f.n0, n1 = f.n1, n2 = f.n2;
    const int64_t i = c / (n1 * n2), j = (c / n2) % n1, k = c % n2;
    for (int p = 0; p < 14; p++) {
        int64_t a = i + kF.off[p][0], b = j + kF.off[p][1], d = k + kF.off[p][2];
        if (periodic) a = (a + n0) % n0, b = (b + n1) % n1, d = (d + n2) % n2;
        else if (a < 0 || a >= n0 || b < 0 || b >= n1 || d < 0 || d >= n2) {
            out[p] = -1;
            continue;
        }
        out[p] = (a * n1 + b) * n2 + d;
    }
}

// value at an integer point, periodic or clamped
inline double at(const Grid<float>& f, int64_t i, int64_t j, int64_t k, bool periodic) {
    if (periodic) i = (i % f.n0 + f.n0) % f.n0, j = (j % f.n1 + f.n1) % f.n1, k = (k % f.n2 + f.n2) % f.n2;
    else i = std::clamp<int64_t>(i, 0, f.n0 - 1), j = std::clamp<int64_t>(j, 0, f.n1 - 1), k = std::clamp<int64_t>(k, 0, f.n2 - 1);
    return double(f(i, j, k));
}

// the gradient (4th-order central differences) and the Hessian (2nd-order) at a grid point, per cell
void derivatives(const Grid<float>& f, const Cell& c, bool periodic, double g[3], double H[3][3]) {
    const int64_t i = c[0], j = c[1], k = c[2];
    auto v = [&](int64_t a, int64_t b, int64_t d) { return at(f, i + a, j + b, k + d, periodic); };
    const double f0 = v(0, 0, 0);
    const int64_t e[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int a = 0; a < 3; a++) {
        const double p1 = v(e[a][0], e[a][1], e[a][2]), m1 = v(-e[a][0], -e[a][1], -e[a][2]);
        const double p2 = v(2 * e[a][0], 2 * e[a][1], 2 * e[a][2]), m2 = v(-2 * e[a][0], -2 * e[a][1], -2 * e[a][2]);
        g[a] = (8.0 * (p1 - m1) - (p2 - m2)) / 12.0;
        H[a][a] = (-(p2 + m2) + 16.0 * (p1 + m1) - 30.0 * f0) / 12.0;
        for (int b = a + 1; b < 3; b++) {
            const int64_t x = e[a][0] + e[b][0], y = e[a][1] + e[b][1], z = e[a][2] + e[b][2];
            const int64_t u = e[a][0] - e[b][0], w = e[a][1] - e[b][1], t = e[a][2] - e[b][2];
            H[a][b] = H[b][a] = (v(x, y, z) - v(u, w, t) - v(-u, -w, -t) + v(-x, -y, -z)) / 4.0;
        }
    }
}

bool solve3(const double A[3][3], const double b[3], double x[3]) {
    const double det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) -
                       A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
                       A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
    if (!(std::fabs(det) > 1e-300)) return false;
    for (int c = 0; c < 3; c++) {
        double M[3][3];
        for (int r = 0; r < 3; r++)
            for (int q = 0; q < 3; q++) M[r][q] = q == c ? b[r] : A[r][q];
        x[c] = (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) +
                M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])) / det;
    }
    return true;
}

int index_of(const std::array<double, 3>& e) { return int(e[0] < 0) + int(e[1] < 0) + int(e[2] < 0); }

std::vector<uint8_t> box_mask(const Grid<float>& f, int fp, bool periodic, bool maximum) {
    std::vector<uint8_t> m(size_t(f.size()), 0);
    for (const Cell& c : local_extrema(f, fp, periodic, maximum)) m[size_t(f.idx(c[0], c[1], c[2]))] = 1;
    return m;
}

// a point at grid point c, its position polished by one Newton step (kept when it stays within a cell of c) and its
// value carried there to second order; the Hessian's eigenvalues at c
Point polished(const Grid<float>& f, int64_t ci, bool periodic) {
    Point p;
    const Cell c{ci / (f.n1 * f.n2), (ci / f.n2) % f.n1, ci % f.n2};
    p.cell = c;
    double g[3], H[3][3], dx[3] = {0, 0, 0};
    derivatives(f, c, periodic, g, H);
    double step[3];
    if (solve3(H, g, step) && std::max({std::fabs(step[0]), std::fabs(step[1]), std::fabs(step[2])}) <= 1.0)
        for (int a = 0; a < 3; a++) dx[a] = -step[a];
    double v = double(f.v[size_t(ci)]);
    for (int a = 0; a < 3; a++) {
        v += g[a] * dx[a];
        for (int b = 0; b < 3; b++) v += 0.5 * H[a][b] * dx[a] * dx[b];
    }
    p.value = v;
    const int64_t n[3] = {f.n0, f.n1, f.n2};
    for (int a = 0; a < 3; a++) {
        double x = double(c[size_t(a)]) + dx[a];
        if (periodic) x = std::fmod(x + double(n[a]), double(n[a]));
        p.pos[size_t(a)] = x;
    }
    double h[9];
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) h[a * 3 + b] = H[a][b];
    thread_local SymmetricEigen eig(3);
    std::array<double, 9> vec{};
    eig.solve(h, p.eig, vec);
    return p;
}

struct Pairs {
    std::unordered_map<int64_t, std::pair<double, int64_t>> birth;   // extremum -> (persistence, the saddle closing it)
    std::unordered_map<int64_t, std::vector<double>> death;           // saddle -> the persistences of the pairs it closes
};

// 0-dimensional persistence over the triangulation's edges: the sublevel sets (up = false: minima with 1-saddles) or
// the superlevel sets (maxima with 2-saddles), the elder rule. The same pairs as a sweep over all points in order, found
// without one: every point descends (ascends) to its extremum along its steepest edge, the basins' boundary edges give
// each pair of touching basins its lowest pass (the edge's higher end), and the passes joined in order (union-find on
// the extrema, the elder rule) are the merges of the sweep.
Pairs basins(const Grid<float>& f, bool periodic, bool up) {
    const int64_t n = f.size(), n0 = f.n0, n1 = f.n1, n2 = f.n2, s12 = n1 * n2;
    auto before = [&](int64_t a, int64_t b) {         // a comes first in the sweep
        const uint64_t ka = rank_key(f, a), kb = rank_key(f, b);
        return up ? ka > kb : ka < kb;
    };
    auto nb = [&](int64_t i, int64_t j, int64_t k, int p) -> int64_t {
        int64_t a = i + kF.off[p][0], b = j + kF.off[p][1], d = k + kF.off[p][2];
        if (periodic) {
            a = a < 0 ? a + n0 : a >= n0 ? a - n0 : a;
            b = b < 0 ? b + n1 : b >= n1 ? b - n1 : b;
            d = d < 0 ? d + n2 : d >= n2 ? d - n2 : d;
        } else if (a < 0 || a >= n0 || b < 0 || b >= n1 || d < 0 || d >= n2) {
            return -1;
        }
        return a * s12 + b * n2 + d;
    };
    // the steepest step of every point (itself at an extremum), then pointer jumping to the extremum
    std::vector<int32_t> lab(static_cast<size_t>(n));
#pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < n; c++) {
        const int64_t i = c / s12, j = (c / n2) % n1, k = c % n2;
        int64_t best = c;
        for (int p = 0; p < 14; p++) {
            const int64_t m = nb(i, j, k, p);
            if (m >= 0 && before(m, best)) best = m;
        }
        lab[size_t(c)] = int32_t(best);
    }
    for (bool changed = true; changed;) {
        changed = false;
#pragma omp parallel for schedule(static) reduction(|| : changed)
        for (int64_t c = 0; c < n; c++) {
            const int32_t l = lab[size_t(c)], ll = lab[size_t(l)];
            if (ll != l) {
                lab[size_t(c)] = ll;
                changed = true;
            }
        }
    }
    // the lowest pass between each pair of touching basins: (basins) -> the pass point
    std::unordered_map<uint64_t, int64_t> pass;
#pragma omp parallel
    {
        std::unordered_map<uint64_t, int64_t> mine;
#pragma omp for schedule(static)
        for (int64_t c = 0; c < n; c++) {
            const int64_t i = c / s12, j = (c / n2) % n1, k = c % n2;
            const int32_t lc = lab[size_t(c)];
            for (int p = 0; p < 7; p++) {             // each edge once: the positive offsets
                const int64_t m = nb(i, j, k, p);
                if (m < 0 || lab[size_t(m)] == lc) continue;
                const int32_t lm = lab[size_t(m)];
                const uint64_t key = lc < lm ? (uint64_t(uint32_t(lc)) << 32) | uint32_t(lm)
                                             : (uint64_t(uint32_t(lm)) << 32) | uint32_t(lc);
                const int64_t w = before(c, m) ? m : c;     // the edge enters the sublevel set at its later end
                auto it = mine.find(key);
                if (it == mine.end()) mine.emplace(key, w);
                else if (before(w, it->second)) it->second = w;
            }
        }
#pragma omp critical
        for (const auto& [key, w] : mine) {
            auto it = pass.find(key);
            if (it == pass.end()) pass.emplace(key, w);
            else if (before(w, it->second)) it->second = w;
        }
    }
    std::vector<std::tuple<int64_t, int64_t, int64_t>> order;     // (pass point, basin a, basin b)
    order.reserve(pass.size());
    for (const auto& [key, w] : pass) order.emplace_back(w, int64_t(key >> 32), int64_t(key & 0xffffffffu));
    std::sort(order.begin(), order.end(), [&](const auto& x, const auto& y) {
        return std::get<0>(x) != std::get<0>(y) ? before(std::get<0>(x), std::get<0>(y))
                                                 : std::make_pair(std::get<1>(x), std::get<2>(x)) <
                                                       std::make_pair(std::get<1>(y), std::get<2>(y));
    });
    std::unordered_map<int64_t, int64_t> parent;                   // extremum -> extremum (union-find)
    auto root = [&](int64_t x) {
        auto it = parent.find(x);
        while (it != parent.end() && it->second != x) {
            x = it->second;
            it = parent.find(x);
        }
        return x;
    };
    Pairs out;
    for (const auto& [w, a, b] : order) {
        int64_t ra = root(a), rb = root(b);
        if (ra == rb) continue;
        if (before(rb, ra)) std::swap(ra, rb);                     // ra the elder: rb dies at w
        const double p = std::fabs(double(f.v[size_t(w)]) - double(f.v[size_t(rb)]));
        out.birth[rb] = {p, w};
        out.death[w].push_back(p);
        parent[rb] = ra;
        parent.emplace(ra, ra);
        // compress the path of a (cheap: few extrema)
        for (int64_t x = a; x != ra;) {
            const int64_t nx = parent.count(x) ? parent[x] : x;
            if (nx == x) break;
            parent[x] = ra;
            x = nx;
        }
    }
    for (int64_t c = 0; c < n; c++)
        if (lab[size_t(c)] == c && !out.birth.count(c)) out.birth[c] = {std::numeric_limits<double>::infinity(), -1};
    return out;
}

Result find_morse(const Grid<float>& f, const Options& o) {
    const bool per = o.periodic;
    const int64_t n = f.size();
    if (n >= (int64_t(1) << 31)) throw std::invalid_argument("critical points: grids of 2^31 points or more are not supported");
    // the critical points: a point's lower link (the neighbours ranked below it) empty = minimum, its upper link empty =
    // maximum; otherwise lower components - 1 1-saddles and upper components - 1 2-saddles (Alexander duality on the
    // link's sphere), so the alternating sum is exactly the Euler characteristic. Each saddle of multiplicity m is m
    // points at the same place.
    std::vector<std::array<std::vector<int64_t>, 4>> per_plane(size_t(f.n0));
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t i = 0; i < f.n0; i++) {
        int64_t nb[14];
        for (int64_t j = 0; j < f.n1; j++)
            for (int64_t k = 0; k < f.n2; k++) {
                const int64_t c = (i * f.n1 + j) * f.n2 + k;
                if (!per && (i == 0 || j == 0 || k == 0 || i == f.n0 - 1 || j == f.n1 - 1 || k == f.n2 - 1)) continue;
                neighbours(f, c, per, nb);
                const uint64_t me = rank_key(f, c);
                uint16_t lower = 0;
                for (int p = 0; p < 14; p++)
                    if (rank_key(f, nb[p]) < me) lower = uint16_t(lower | (1u << p));
                const uint16_t upper = uint16_t(~lower & 0x3fff);
                auto& pl = per_plane[size_t(i)];
                if (!lower) pl[0].push_back(c);
                else if (!upper) pl[3].push_back(c);
                else {
                    for (int m = components(lower) - 1; m > 0; m--) pl[1].push_back(c);
                    for (int m = components(upper) - 1; m > 0; m--) pl[2].push_back(c);
                }
            }
    }
    std::array<std::vector<int64_t>, 4> at_cells;
    for (auto& pl : per_plane)
        for (int t = 0; t < 4; t++) at_cells[size_t(t)].insert(at_cells[size_t(t)].end(), pl[size_t(t)].begin(), pl[size_t(t)].end());
    per_plane.clear();
    Result r;
    for (int t = 0; t < 4; t++) {
        auto& v = r.points[size_t(t)];
        v.resize(at_cells[size_t(t)].size());
#pragma omp parallel for schedule(static)
        for (size_t q = 0; q < v.size(); q++) v[q] = polished(f, at_cells[size_t(t)][q], per);
    }
    if (o.persistence) {
        for (const bool up : {false, true}) {
            const Pairs pp = basins(f, per, up);
            const int ext = up ? 3 : 0, sad = up ? 2 : 1;
            for (size_t q = 0; q < at_cells[size_t(ext)].size(); q++) {
                const auto it = pp.birth.find(at_cells[size_t(ext)][q]);
                if (it == pp.birth.end()) continue;
                Point& p = r.points[size_t(ext)][q];
                p.persistence = it->second.first;
                if (it->second.second >= 0) p.merge_value = double(f.v[size_t(it->second.second)]);
            }
            // the saddles of one point, in order: the pairs it closes first (largest persistence first), then NaN
            std::unordered_map<int64_t, size_t> used;
            for (size_t q = 0; q < at_cells[size_t(sad)].size(); q++) {
                const int64_t c = at_cells[size_t(sad)][q];
                const auto it = pp.death.find(c);
                if (it == pp.death.end()) continue;
                std::vector<double> ps = it->second;
                std::sort(ps.rbegin(), ps.rend());
                const size_t u = used[c]++;
                if (u < ps.size()) r.points[size_t(sad)][q].persistence = ps[u];
            }
        }
    }
    if (o.footprint > 0)
        for (int t : {0, 3}) {
            const std::vector<uint8_t> m = box_mask(f, o.footprint, per, t == 3);
            for (Point& p : r.points[size_t(t)]) p.box_extremum = m[size_t(f.idx(p.cell[0], p.cell[1], p.cell[2]))] != 0;
        }
    return r;
}

template <class R>
Result find_thesis(const Grid<float>& f, const Options& o) {
    Result r;
    const int fp = o.footprint;
    const std::vector<Cell> mins = local_extrema(f, fp, o.periodic, false);
    const std::vector<Cell> maxs = local_extrema(f, fp, o.periodic, true);
    std::vector<uint8_t> is_ext(size_t(f.size()), 0);
    for (const auto* v : {&mins, &maxs})
        for (const Cell& c : *v) is_ext[size_t(f.idx(c[0], c[1], c[2]))] = 1;
    SpectrumT<R> spec(f);
    // |grad f| in float32 (g2 = gx gx + gy gy + gz gz, then its root), as pipeline.gradient_magnitude_from_field
    Grid<float> g2;
    for (int a = 0; a < 3; a++) {
        Grid<float> g = spec.first_derivative(a);
        if (a == 0) {
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < g.size(); i++) g.v[size_t(i)] = g.v[size_t(i)] * g.v[size_t(i)];
            g2 = std::move(g);
        } else {
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < g.size(); i++) g2.v[size_t(i)] = g2.v[size_t(i)] + g.v[size_t(i)] * g.v[size_t(i)];
        }
    }
    float gmax = -std::numeric_limits<float>::infinity();
#pragma omp parallel for reduction(max : gmax) schedule(static)
    for (int64_t i = 0; i < g2.size(); i++) {
        g2.v[size_t(i)] = std::sqrt(g2.v[size_t(i)]);
        gmax = std::max(gmax, g2.v[size_t(i)]);
    }
    std::vector<uint8_t> cand(size_t(g2.size()), 0);
    const float thr = float(o.gradient_threshold);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < g2.size(); i++) {
        const float gn = gmax > 0 ? g2.v[size_t(i)] / gmax : g2.v[size_t(i)];
        cand[size_t(i)] = gn < thr;
        g2.v[size_t(i)] = gmax - g2.v[size_t(i)];
    }
    Grid<float> top = g2;
    box_extremum_filter(top, fp, o.periodic ? Edge::wrap : Edge::reflect, true);
    std::vector<Cell> sad;
    for (int64_t i = 0; i < f.n0; i++)
        for (int64_t j = 0; j < f.n1; j++)
            for (int64_t k = 0; k < f.n2; k++) {
                const size_t at = size_t(f.idx(i, j, k));
                if (cand[at] && g2.v[at] == top.v[at] && !is_ext[at]) sad.push_back({i, j, k});
            }
    top.release();
    g2.release();
    std::vector<Cell> cells = mins;
    cells.insert(cells.end(), maxs.begin(), maxs.end());
    cells.insert(cells.end(), sad.begin(), sad.end());
    std::vector<double> H(cells.size() * 9, 0.0);
    for (int a = 0; a < 3; a++)
        for (int b = a; b < 3; b++) {
            const std::vector<double> d2 = spec.second_derivative_at(a, b, cells);
            for (size_t i = 0; i < cells.size(); i++) H[i * 9 + size_t(a * 3 + b)] = H[i * 9 + size_t(b * 3 + a)] = d2[i];
        }
    std::vector<std::array<double, 3>> ev(cells.size());
#pragma omp parallel
    {
        SymmetricEigen eig(3);
        std::array<double, 9> v{};
#pragma omp for schedule(static)
        for (size_t i = 0; i < cells.size(); i++) eig.solve(&H[i * 9], ev[i], v);
    }
    for (size_t i = 0; i < cells.size(); i++) {
        Point p;
        p.cell = cells[i];
        p.pos = {double(p.cell[0]), double(p.cell[1]), double(p.cell[2])};
        p.value = double(f(p.cell[0], p.cell[1], p.cell[2]));
        p.eig = ev[i];
        int t;
        if (i < mins.size()) t = 0, p.box_extremum = true;
        else if (i < mins.size() + maxs.size()) t = 3, p.box_extremum = true;
        else {
            t = index_of(p.eig);
            if (t != 1 && t != 2) continue;
        }
        r.points[size_t(t)].push_back(p);
    }
    return r;
}

}  // namespace

void mean_std(const Grid<float>& g, double& mean, double& std_dev) {
    const int64_t n = g.size();
    const float m = float(double(pairwise_sum<float, float>(g.v.data(), n)) / double(n));
    std::vector<float> d(static_cast<size_t>(n));
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) {
        const float x = g.v[size_t(i)] - m;
        d[size_t(i)] = x * x;
    }
    const float var = float(double(pairwise_sum<float, float>(d.data(), n)) / double(n));
    mean = double(m);
    std_dev = double(std::sqrt(var));
}

Result find(const Grid<float>& f, const Options& o) {
    if (f.dim != 3 || f.n2 < 2) throw std::invalid_argument("critical points need a 3D grid");
    Result r = o.method == "thesis" ? (o.python_precision ? find_thesis<float>(f, o) : find_thesis<double>(f, o))
             : o.method == "morse" ? find_morse(f, o)
                                    : throw std::invalid_argument("unknown method '" + o.method + "' (morse, thesis)");
    mean_std(f, r.mean, r.std);
    return r;
}

}  // namespace lamina::critical
