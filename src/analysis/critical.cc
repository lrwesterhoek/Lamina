#include "critical.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <tuple>
#include <stdexcept>
#include <unordered_map>

#include <omp.h>

#include "local_extrema.h"
#include "ndfilter.h"
#include "numpy_ops.h"
#include "pairwise_omp.h"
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

// components() of every subset of the link (2^14), worked out once
const std::vector<uint8_t>& component_table() {
    static const std::vector<uint8_t> t = [] {
        std::vector<uint8_t> v(size_t(1) << 14);
        for (uint32_t s = 0; s < v.size(); s++) v[s] = uint8_t(components(uint16_t(s)));
        return v;
    }();
    return t;
}

// the 14 neighbours of the points of one grid row (i, j, *): each neighbour's row start (-1: outside a non-periodic
// grid) and its step along the row, so a point's neighbours cost no division
struct RowNeighbours {
    int64_t base[14];
    int dk[14];
    int64_t n2;
    bool per;
    RowNeighbours(const Grid<float>& f, int64_t i, int64_t j, bool periodic) : n2(f.n2), per(periodic) {
        for (int p = 0; p < 14; p++) {
            int64_t a = i + kF.off[p][0], b = j + kF.off[p][1];
            dk[p] = kF.off[p][2];
            if (periodic) a = a < 0 ? a + f.n0 : a >= f.n0 ? a - f.n0 : a, b = b < 0 ? b + f.n1 : b >= f.n1 ? b - f.n1 : b;
            else if (a < 0 || a >= f.n0 || b < 0 || b >= f.n1) {
                base[p] = -1;
                continue;
            }
            base[p] = (a * f.n1 + b) * f.n2;
        }
    }
    int64_t at(int p, int64_t k) const {
        if (base[p] < 0) return -1;
        int64_t d = k + dk[p];
        if (d < 0 || d >= n2) {
            if (!per) return -1;
            d = d < 0 ? d + n2 : d - n2;
        }
        return base[p] + d;
    }
};

// order-preserving uint32 of a float; a point's rank is (value, index): ties broken by the index (simulation of
// simplicity), so no two points are equal
inline uint32_t sort_key(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
inline uint64_t rank_key(const Grid<float>& f, int64_t c) { return (uint64_t(sort_key(f.v[size_t(c)])) << 32) | uint64_t(c); }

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

bool has_nan(const Grid<float>& f) {
    bool any = false;
#pragma omp parallel for schedule(static) reduction(|| : any)
    for (int64_t i = 0; i < f.size(); i++) any = any || std::isnan(f.v[size_t(i)]);
    return any;
}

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

// What one pass over the grid's points gives: each point's lower link (the neighbours ranked below it) and upper link.
struct Links {
    std::array<std::vector<int64_t>, 4> points;    // the critical points by kind, in grid order (a multiple saddle repeated)
    // (0: of the sublevel sets, 1: of the superlevel sets; the edge points of a grid with edges included)
    std::array<std::vector<int64_t>, 2> ends;      // the minima; the maxima
    std::array<std::vector<int64_t>, 2> joins;     // the points whose lower (upper) link has two components or more
};

// order-preserving int32 of a float: sort_key's order
inline int32_t signed_key(float v) {
    int32_t s;
    std::memcpy(&s, &v, 4);
    return s ^ ((s >> 31) & 0x7fffffff);
}

Links links(const Grid<float>& f, bool per) {
    const int64_t n0 = f.n0, n1 = f.n1, n2 = f.n2, plane = n1 * n2;
    const std::vector<uint8_t>& comp = component_table();
    // what a lower link makes of an inner point: 1: anything to note
    std::vector<uint8_t> note(comp.size(), 0);
    for (uint32_t low = 0; low < note.size(); low++) note[low] = comp[low] != 1 || comp[~low & 0x3fff] != 1;
    std::vector<Links> planes(static_cast<size_t>(n0));
#pragma omp parallel
    {
        // the keys of three planes at a time, the lower links of a row
        std::vector<int32_t> keys(size_t(3 * plane));
        int64_t held[3] = {-1, -1, -1};
        std::vector<uint32_t> low(static_cast<size_t>(n2));
        auto keys_of = [&](int64_t i) -> const int32_t* {
            int32_t* const to = keys.data() + (i % 3) * plane;
            if (held[i % 3] != i) {
                const float* const v = f.v.data() + i * plane;
                for (int64_t q = 0; q < plane; q++) to[q] = signed_key(v[q]);
                held[i % 3] = i;
            }
            return to;
        };
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n0; i++) {
            Links& pl = planes[size_t(i)];
            const bool inner_plane = i > 0 && i < n0 - 1;
            const int32_t* key[3] = {};
            if (inner_plane)
                for (int d = 0; d < 3; d++) key[d] = keys_of(i - 1 + d);
            for (int64_t j = 0; j < n1; j++) {
                const RowNeighbours rn(f, i, j, per);
                const int64_t row = (i * n1 + j) * n2;
                auto take = [&](int64_t c, uint32_t lower, uint32_t upper, bool inside) {
                    if (!lower) pl.ends[0].push_back(c);
                    if (!upper) pl.ends[1].push_back(c);
                    if (comp[lower] > 1) pl.joins[0].push_back(c);
                    if (comp[upper] > 1) pl.joins[1].push_back(c);
                    if (!inside) return;
                    if (!lower) pl.points[0].push_back(c);
                    else if (!upper) pl.points[3].push_back(c);
                    else {
                        for (int m = comp[lower] - 1; m > 0; m--) pl.points[1].push_back(c);
                        for (int m = comp[upper] - 1; m > 0; m--) pl.points[2].push_back(c);
                    }
                };
                const bool inner_row = per || (i > 0 && i < n0 - 1 && j > 0 && j < n1 - 1);
                auto one = [&](int64_t k) {
                    const int64_t c = row + k;
                    const uint64_t me = rank_key(f, c);
                    uint32_t lower = 0, there = 0;
                    for (int p = 0; p < 14; p++) {
                        const int64_t m = rn.at(p, k);
                        if (m < 0) continue;
                        there |= 1u << p;
                        if (rank_key(f, m) < me) lower |= 1u << p;
                    }
                    take(c, lower, ~lower & there, inner_row && (per || (k > 0 && k < n2 - 1)));
                };
                if (!inner_plane || j == 0 || j == n1 - 1 || n2 < 3) {
                    for (int64_t k = 0; k < n2; k++) one(k);
                    continue;
                }
                one(0);
                // the points between: a neighbour's index is above or below the point's all along the row, so a tie of
                // values is decided by the neighbour's direction
                const int32_t* const me = key[1] + j * n2;
                std::fill(low.begin(), low.end(), 0u);
                for (int p = 0; p < 14; p++) {
                    const int32_t* const nb = key[1 + kF.off[p][0]] + (j + kF.off[p][1]) * n2 + kF.off[p][2];
                    const int before = p >= 7;             // (the negative offsets)
                    const uint32_t bit = 1u << p;
                    uint32_t* const to = low.data();
                    if (before)
                        for (int64_t k = 1; k < n2 - 1; k++) to[k] |= nb[k] <= me[k] ? bit : 0u;
                    else
                        for (int64_t k = 1; k < n2 - 1; k++) to[k] |= nb[k] < me[k] ? bit : 0u;
                }
                for (int64_t k = 1; k < n2 - 1; k++)
                    if (note[low[size_t(k)]]) take(row + k, low[size_t(k)], ~low[size_t(k)] & 0x3fff, inner_row);
                one(n2 - 1);
            }
        }
    }
    Links out;
    auto join = [&](auto member) {
        for (const Links& pl : planes) {
            auto& to = member(out);
            const auto& from = member(pl);
            to.insert(to.end(), from.begin(), from.end());
        }
    };
    for (size_t t = 0; t < 4; t++) join([t](auto& l) -> auto& { return l.points[t]; });
    for (size_t t = 0; t < 2; t++) {
        join([t](auto& l) -> auto& { return l.ends[t]; });
        join([t](auto& l) -> auto& { return l.joins[t]; });
    }
    return out;
}

// the extremum that the steepest way down (up) from point c ends in
int64_t follow(const Grid<float>& f, bool periodic, bool up, int64_t c) {
    for (;;) {
        const RowNeighbours rn(f, c / (f.n1 * f.n2), (c / f.n2) % f.n1, periodic);
        int64_t best = c;
        uint64_t kb = rank_key(f, c);
        for (int p = 0; p < 14; p++) {
            const int64_t m = rn.at(p, c % f.n2);
            if (m < 0) continue;
            const uint64_t km = rank_key(f, m);
            if (up ? km > kb : km < kb) best = m, kb = km;
        }
        if (best == c) return c;
        c = best;
    }
}

// 0-dimensional persistence over the triangulation's edges: the sublevel sets (up = false: minima with 1-saddles) or
// the superlevel sets (maxima with 2-saddles), the elder rule. The same pairs as a sweep over all points in order, found
// without one: parts of a sublevel set meet only at a point whose lower link has several components, each of them in the
// part of the minimum it descends to. So those points alone, in order, join the minima their components lead to
// (union-find on the extrema, the elder rule).
Pairs pair_up(const Grid<float>& f, bool periodic, bool up, const std::vector<int64_t>& ends, std::vector<int64_t> joins) {
    auto before = [&](int64_t a, int64_t b) {         // a comes first in the sweep
        const uint64_t ka = rank_key(f, a), kb = rank_key(f, b);
        return up ? ka > kb : ka < kb;
    };
    std::sort(joins.begin(), joins.end(), before);
    std::vector<std::vector<int64_t>> reach(joins.size());   // the extrema each point's components lead to
#pragma omp parallel for schedule(dynamic, 64)
    for (size_t q = 0; q < joins.size(); q++) {
        const int64_t c = joins[q];
        const RowNeighbours rn(f, c / (f.n1 * f.n2), (c / f.n2) % f.n1, periodic);
        uint32_t set = 0;
        for (int p = 0; p < 14; p++) {
            const int64_t m = rn.at(p, c % f.n2);
            if (m >= 0 && before(m, c)) set |= 1u << p;
        }
        while (set) {
            uint32_t seen = set & (~set + 1u), front = seen;
            int first = 0;
            while (!(seen & (1u << first))) first++;
            while (front) {
                uint32_t next = 0;
                for (int p = 0; p < 14; p++)
                    if (front & (1u << p)) next |= kF.adj[p];
                front = next & set & ~seen;
                seen |= front;
            }
            set &= ~seen;
            reach[q].push_back(follow(f, periodic, up, rn.at(first, c % f.n2)));
        }
    }
    std::unordered_map<int64_t, int64_t> parent;                   // extremum -> extremum (union-find)
    for (int64_t e : ends) parent.emplace(e, e);
    auto root = [&](int64_t x) {
        while (parent.at(x) != x) x = parent[x] = parent.at(parent.at(x));
        return x;
    };
    Pairs out;
    for (size_t q = 0; q < joins.size(); q++) {
        const int64_t w = joins[q];
        for (size_t u = 1; u < reach[q].size(); u++) {
            int64_t ra = root(reach[q][0]), rb = root(reach[q][u]);
            if (ra == rb) continue;
            if (before(rb, ra)) std::swap(ra, rb);                 // ra the elder: rb dies at w
            const double p = std::fabs(double(f.v[size_t(w)]) - double(f.v[size_t(rb)]));
            out.birth[rb] = {p, w};
            out.death[w].push_back(p);
            parent[rb] = ra;
        }
    }
    for (int64_t c : ends)
        if (!out.birth.count(c)) out.birth[c] = {std::numeric_limits<double>::infinity(), -1};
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
    const Links found = links(f, per);
    const std::array<std::vector<int64_t>, 4>& at_cells = found.points;
    if (o.step) o.step("classify");
    Result r;
    for (int t = 0; t < 4; t++) {
        auto& v = r.points[size_t(t)];
        v.resize(at_cells[size_t(t)].size());
#pragma omp parallel for schedule(static)
        for (size_t q = 0; q < v.size(); q++) v[q] = polished(f, at_cells[size_t(t)][q], per);
    }
    if (o.step) o.step("polish");
    if (o.persistence) {
        for (const bool up : {false, true}) {
            const Pairs pp = pair_up(f, per, up, found.ends[up], found.joins[up]);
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
            // each extremum's partner: the saddle at the cell closing its pair (of several copies there, the one given this
            // pair's persistence, else the nearest)
            std::unordered_map<int64_t, std::vector<size_t>> sad_at;
            for (size_t q = 0; q < at_cells[size_t(sad)].size(); q++) sad_at[at_cells[size_t(sad)][q]].push_back(q);
            for (size_t q = 0; q < at_cells[size_t(ext)].size(); q++) {
                const auto it = pp.birth.find(at_cells[size_t(ext)][q]);
                if (it == pp.birth.end() || it->second.second < 0) continue;
                const auto sit = sad_at.find(it->second.second);
                if (sit == sad_at.end()) continue;
                Point& p = r.points[size_t(ext)][q];
                double best = std::numeric_limits<double>::infinity();
                bool matched = false;
                for (size_t u : sit->second) {
                    const bool same = r.points[size_t(sad)][u].persistence == p.persistence;
                    if (matched && !same) continue;
                    double d2 = 0;
                    for (int d = 0; d < 3; d++) {
                        const int64_t nd = d == 0 ? f.n0 : d == 1 ? f.n1 : f.n2;
                        double x = r.points[size_t(sad)][u].pos[size_t(d)] - p.pos[size_t(d)];
                        if (per) x -= double(nd) * std::nearbyint(x / double(nd));
                        d2 += x * x;
                    }
                    if (same && !matched) matched = true, best = std::numeric_limits<double>::infinity();
                    if (d2 < best) best = d2, p.partner = int64_t(u);
                }
            }
            if (o.step) o.step(up ? "maxima pairs" : "minima pairs");
        }
    }
    if (o.footprint > 0 && !has_nan(f)) {
        // each extremum's own box (a box filter of the whole grid, as the voids take, compares NaN its own way)
        for (int t : {0, 3}) {
            auto& pts = r.points[size_t(t)];
#pragma omp parallel for schedule(dynamic, 16)
            for (size_t q = 0; q < pts.size(); q++) {
                const Edge e = per ? Edge::wrap : Edge::reflect;
                pts[q].box_extremum = t == 3 ? box_extremum<true>(f.v.data(), f.n0, f.n1, f.n2, pts[q].cell, o.footprint, e)
                                             : box_extremum<false>(f.v.data(), f.n0, f.n1, f.n2, pts[q].cell, o.footprint, e);
            }
        }
    } else if (o.footprint > 0)
        for (int t : {0, 3}) {
            const std::vector<uint8_t> m = box_mask(f, o.footprint, per, t == 3);
            for (Point& p : r.points[size_t(t)]) p.box_extremum = m[size_t(f.idx(p.cell[0], p.cell[1], p.cell[2]))] != 0;
        }
    if (o.step) o.step("boxes");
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
    const float* v = g.v.data();
    const float m = float(double(pairwise_parallel<float>([v](int64_t i) { return v[i]; }, n)) / double(n));
    const float var = float(double(pairwise_parallel<float>([v, m](int64_t i) {
                                       const float x = v[i] - m;
                                       return x * x;
                                   }, n)) / double(n));
    mean = double(m);
    std_dev = double(std::sqrt(var));
}

// Point::split, in three steps. 1. Each minimum / maximum within max(kPairCells, kPartnerSigma sigma) of its own
// persistence partner (the
// saddle closing its pair: a basin or peak that small is the grid's, not the field's) is cancelled with it, closest
// first. 2. Each stack of the points left within kRepeatCells of one another (any kinds, linked in a chain) is resolved
// as a whole: its Euler sum E (minima and 2-saddles +1, 1-saddles and maxima -1) says what is really there, so E = 0
// keeps nothing and any other E one point of its sign (one place, one point drawn): a strong extremum first, then the
// one whose Hessian's signs agree with its kind, then an extremum, then the larger persistence, then the deeper minimum
// / higher maximum, then the first. 3. Index-adjacent points within kPairCells of each other are cancelled in pairs,
// closest first, the saddle pairs before the extremum-saddle ones. A strong extremum (persistence at least kStrong in
// the Explore cut's units: ln(1 + delta) for the density, else standard deviations; the field's own, whatever the
// grid does near it) is never split.
// Steps 1 and 3 keep the Euler sum; step 2 keeps it but for stacks of |E| > 1 or a strong extremum kept besides.
constexpr double kStrong = 0.1, kPartnerSigma = 0.1;
constexpr double kPairCells = 1.5, kRepeatCells = 0.25;
void mark_split(Result& r, const Grid<float>& f, bool periodic, bool log_persistence, double smooth_cells) {
    struct Ref {
        int kind;
        size_t i;
    };
    std::vector<Ref> all;
    for (int t = 0; t < 4; t++)
        for (size_t i = 0; i < r.points[size_t(t)].size(); i++) all.push_back({t, i});
    if (all.empty()) return;
    const int64_t n[3] = {f.n0, f.n1, f.n2};
    auto pos = [&](const Ref& a) -> const std::array<double, 3>& { return r.points[size_t(a.kind)][a.i].pos; };
    auto dist = [&](const Ref& a, const Ref& b) {
        double s = 0;
        for (int d = 0; d < 3; d++) {
            double x = pos(a)[size_t(d)] - pos(b)[size_t(d)];
            if (periodic) x -= double(n[d]) * std::nearbyint(x / double(n[d]));
            s += x * x;
        }
        return std::sqrt(s);
    };
    // buckets at least B cells wide (B >= the pair distance; the last one along an axis takes the cells left over, so an
    // odd n has no narrow bucket at the seam): the pairs closer than B are in neighbouring buckets
    constexpr int64_t B = 2;
    static_assert(double(B) >= kPairCells, "a bucket holds the pair distance");
    int64_t nb[3];
    for (int d = 0; d < 3; d++) nb[d] = std::max<int64_t>(1, n[d] / B);
    auto key = [&](const std::array<double, 3>& p, const int o[3]) {
        int64_t c[3];
        for (int d = 0; d < 3; d++) {
            c[d] = std::clamp<int64_t>(int64_t(std::floor(p[size_t(d)] / double(B))), 0, nb[d] - 1) + o[d];
            if (periodic) c[d] = ((c[d] % nb[d]) + nb[d]) % nb[d];
        }
        return ((c[0] + 1) * (nb[1] + 2) + c[1] + 1) * (nb[2] + 2) + c[2] + 1;     // (-1 .. nb each)
    };
    std::unordered_map<int64_t, std::vector<size_t>> bucket;
    const int zero[3] = {0, 0, 0};
    for (size_t q = 0; q < all.size(); q++) bucket[key(pos(all[q]), zero)].push_back(q);
    struct Near {
        double d;
        size_t a, b;
    };
    std::vector<Near> pairs, close;
    std::vector<int64_t> seen;                    // (fewer than 3 buckets along an axis: one bucket is two neighbours)
    for (size_t q = 0; q < all.size(); q++) {
        seen.clear();
        for (int o0 = -1; o0 <= 1; o0++)
            for (int o1 = -1; o1 <= 1; o1++)
                for (int o2 = -1; o2 <= 1; o2++) {
                    const int o[3] = {o0, o1, o2};
                    const int64_t kq = key(pos(all[q]), o);
                    if (std::find(seen.begin(), seen.end(), kq) != seen.end()) continue;
                    seen.push_back(kq);
                    const auto it = bucket.find(kq);
                    if (it == bucket.end()) continue;
                    for (size_t w : it->second) {
                        if (w <= q) continue;
                        const double d = dist(all[q], all[w]);
                        if (d < kRepeatCells) close.push_back({d, q, w});
                        else if (std::abs(all[q].kind - all[w].kind) == 1 && d < kPairCells) pairs.push_back({d, q, w});
                    }
                }
    }
    auto order = [](const Near& x, const Near& y) {
        return x.d != y.d ? x.d < y.d : (x.a != y.a ? x.a < y.a : x.b < y.b);
    };
    std::vector<uint8_t> gone(all.size(), 0);
    auto persistence = [&](const Ref& a) {      // (NaN, not paired: as 0)
        const double v = r.points[size_t(a.kind)][a.i].persistence;
        return std::isnan(v) ? 0.0 : v;
    };
    // an extremum of persistence at least kStrong in the Explore cut's units: ln(1 + v) for the density (a void's depth
    // below its rim as a ratio of densities: nu squeezes the voids, delta >= -1), else standard deviations; the pair's
    // ends from the grid value at the point's cell, as lamina critical writes them
    auto strong = [&](const Ref& a) {
        if (a.kind != 0 && a.kind != 3) return false;
        const Point& pt = r.points[size_t(a.kind)][a.i];
        const double p = pt.persistence;
        if (std::isnan(p)) return false;
        if (std::isinf(p)) return true;
        if (!log_persistence) return r.std > 0 && p >= kStrong * r.std;
        const double v = double(f.v[size_t(f.idx(pt.cell[0], pt.cell[1], pt.cell[2]))]);
        const double hi = a.kind == 0 ? v + p : v, lo = a.kind == 0 ? v : v - p;
        return hi > -1.0 && lo > -1.0 && std::log1p(hi) - std::log1p(lo) >= kStrong;
    };
    // 1. extrema and their persistence partners
    // (within a tenth of the smoothing, at least kPairCells: closer than that a basin or peak is below what the
    // smoothing resolves; TNG100-3 at the default 20 cells: 2 cells, where spurious minima sat 1.6-1.8 cells from
    // their saddles beside strong ones)
    const double partner_cells = std::max(kPairCells, kPartnerSigma * smooth_cells);
    {
        std::array<size_t, 4> first{};             // each kind's first place in 'all'
        for (size_t q = all.size(); q-- > 0;) first[size_t(all[q].kind)] = q;
        std::vector<Near> partners;
        for (size_t q = 0; q < all.size(); q++) {
            const Ref& a = all[q];
            if ((a.kind != 0 && a.kind != 3) || strong(a)) continue;
            const int64_t u = r.points[size_t(a.kind)][a.i].partner;
            if (u < 0) continue;
            const size_t w = first[size_t(a.kind == 0 ? 1 : 2)] + size_t(u);
            const double d = dist(a, all[w]);
            if (d < partner_cells) partners.push_back({d, q, w});
        }
        std::sort(partners.begin(), partners.end(), [](const Near& x, const Near& y) {
            return x.d != y.d ? x.d < y.d : (x.a != y.a ? x.a < y.a : x.b < y.b);
        });
        for (const Near& p : partners)
            if (!gone[p.a] && !gone[p.b]) gone[p.a] = gone[p.b] = 1;
    }
    // 2. the stacks: chains of points left closer than kRepeatCells (union-find)
    std::vector<size_t> up(all.size());
    for (size_t q = 0; q < up.size(); q++) up[q] = q;
    auto root = [&](size_t q) {
        while (up[q] != q) q = up[q] = up[up[q]];
        return q;
    };
    for (const Near& p : close) {
        if (gone[p.a] || gone[p.b]) continue;
        const size_t x = root(p.a), y = root(p.b);
        if (x != y) up[std::max(x, y)] = std::min(x, y);
    }
    std::unordered_map<size_t, std::vector<size_t>> stacks;
    for (const Near& p : close)
        if (!gone[p.a] && !gone[p.b]) stacks[root(p.a)];
    for (size_t q = 0; q < all.size(); q++)
        if (!gone[q])
            if (auto it = stacks.find(root(q)); it != stacks.end()) it->second.push_back(q);
    auto agrees = [&](const Ref& a) {          // as many negative eigenvalues as its index
        int neg = 0;
        for (double e : r.points[size_t(a.kind)][a.i].eig) neg += e < 0;
        return neg == a.kind;
    };
    auto value = [&](const Ref& a) { return r.points[size_t(a.kind)][a.i].value; };
    for (auto& [top, members] : stacks) {
        (void)top;
        int e = 0;
        for (size_t q : members) e += all[q].kind % 2 == 0 ? 1 : -1;
        size_t best = SIZE_MAX;
        if (e != 0) {
            const int want = e > 0 ? 0 : 1;         // the kinds' parity: 0 and 2, or 1 and 3
            auto better = [&](size_t x, size_t y) {   // x before y
                const Ref &a = all[x], &b = all[y];
                if (strong(a) != strong(b)) return strong(a);
                if (agrees(a) != agrees(b)) return agrees(a);
                const bool ea = a.kind == 0 || a.kind == 3, eb = b.kind == 0 || b.kind == 3;
                if (ea != eb) return ea;
                const double pa = persistence(a), pb = persistence(b);
                if (pa != pb) return pa > pb;
                if (a.kind == b.kind && a.kind == 0 && value(a) != value(b)) return value(a) < value(b);
                if (a.kind == b.kind && a.kind == 3 && value(a) != value(b)) return value(a) > value(b);
                return x < y;
            };
            for (size_t q : members)
                if (all[q].kind % 2 == want && (best == SIZE_MAX || better(q, best))) best = q;
        }
        for (size_t q : members)
            if (q != best && !strong(all[q])) gone[q] = 1;
    }
    // 3. index-adjacent pairs: the two saddles first, then an extremum and a saddle
    std::sort(pairs.begin(), pairs.end(), order);
    for (const bool saddles : {true, false})
        for (const Near& p : pairs) {
            const bool ss = all[p.a].kind + all[p.b].kind == 3 && all[p.a].kind != 0 && all[p.b].kind != 0;
            if (!saddles && (strong(all[p.a]) || strong(all[p.b]))) continue;
            if (ss == saddles && !gone[p.a] && !gone[p.b]) gone[p.a] = gone[p.b] = 1;
        }
    for (size_t q = 0; q < all.size(); q++)
        if (gone[q]) r.points[size_t(all[q].kind)][all[q].i].split = true;
}

Result find(const Grid<float>& f, const Options& o) {
    if (f.dim != 3 || f.n2 < 2) throw std::invalid_argument("critical points need a 3D grid");
    Result r = o.method == "thesis" ? (o.python_precision ? find_thesis<float>(f, o) : find_thesis<double>(f, o))
             : o.method == "morse" ? find_morse(f, o)
                                    : throw std::invalid_argument("unknown method '" + o.method + "' (morse, thesis)");
    mean_std(f, r.mean, r.std);
    if (o.method == "morse") {
        mark_split(r, f, o.periodic, o.log_persistence, o.smooth_cells);
        if (o.step) o.step("split");
    }
    return r;
}

}  // namespace lamina::critical
