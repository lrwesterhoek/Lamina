#include "void_bodies.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <unordered_map>

namespace lamina::explore::bodies {

using tables::Cells;
using vol::Progress;

namespace {
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kSoft = 1.0;                    // a basin's edge is smoothed over this many cells: its steps go
constexpr int kReach = 3;
constexpr int kEnough = 12;                      // voids inside one: a dozen fill the picture
constexpr int kMargin = 4;                       // cells around a body in its window
constexpr double kUp = 0.2;                      // a void's surface: this far up from its centre to its walls

void check(Progress* p) {
    if (p && p->cancel.load()) throw vol::Cancelled();
}
int64_t wrap(int64_t i, int64_t m) { return ((i % m) + m) % m; }
double nearest(double d, double box) { return d - box * std::nearbyint(d / box); }

using I3 = std::array<int64_t, 3>;
// a part of the grid in the cells' own numbers, past its faces where the part crosses them (C order)
struct Window {
    I3 lo{0, 0, 0}, n{0, 0, 0};
    int64_t size() const { return n[0] * n[1] * n[2]; }
};
struct Extent {
    std::array<int32_t, 3> lo{INT32_MAX, INT32_MAX, INT32_MAX}, hi{INT32_MIN, INT32_MIN, INT32_MIN};
    void add(size_t a, int32_t v) { lo[a] = std::min(lo[a], v), hi[a] = std::max(hi[a], v); }
    void add(const Extent& e) {
        for (size_t a = 0; a < 3; a++) lo[a] = std::min(lo[a], e.lo[a]), hi[a] = std::max(hi[a], e.hi[a]);
    }
    bool any() const { return lo[0] <= hi[0]; }
    Window window(int margin) const {
        Window w;
        for (size_t a = 0; a < 3; a++) w.lo[a] = lo[a] - margin, w.n[a] = int64_t(hi[a]) - lo[a] + 1 + 2 * margin;
        return w;
    }
};
// Of each body, where the cells of its basins ('body' of each: -1 none) that are 'in' it lie, in cells from the image of its centre
// given in 'at' (its cell)
template <class F>
std::vector<Extent> extents(const Cells& c, const std::vector<int32_t>& body, const std::vector<I3>& at, const F& in, Progress* progress) {
    const int64_t m = c.m, parts = std::min<int64_t>(m, 16);
    std::vector<Extent> out(at.size());
    std::mutex lock;
    vol::parallel_for(parts, [&](int64_t p) {
        std::vector<Extent> own(at.size());
        for (int64_t i = p * m / parts; i < (p + 1) * m / parts; i++)
            for (int64_t j = 0; j < m; j++)
                for (int64_t k = 0; k < m; k++) {
                    const size_t q = size_t((i * m + j) * m + k);
                    const int32_t b = body[size_t(c.label[q])];
                    if (b < 0 || !in(size_t(b), c.delta[q])) continue;
                    const size_t row = size_t(b);
                    const int64_t x[3] = {i, j, k};
                    for (size_t a = 0; a < 3; a++)       // (a basin is less than half a box wide)
                        own[row].add(a, int32_t(x[a] + m * std::llround(double(at[row][a] - x[a]) / double(m))));
                }
        std::lock_guard<std::mutex> l(lock);
        for (size_t v = 0; v < out.size(); v++) out[v].add(own[v]);
    }, progress);
    return out;
}

// a Gaussian along each axis; nothing lies past the edges
void soften(std::vector<float>& v, const I3& n, double soft = kSoft) {
    float w[kReach + 1], sum = 0;
    for (int d = 0; d <= kReach; d++) w[d] = float(std::exp(-0.5 * d * d / (soft * soft))), sum += d ? 2 * w[d] : w[d];
    for (float& x : w) x /= sum;
    std::vector<float> line;
    const int64_t step[3] = {n[1] * n[2], n[2], 1};
    for (size_t a = 0; a < 3; a++) {
        const size_t b = a == 0 ? 1 : 0, c = a == 2 ? 1 : 2;
        line.assign(size_t(n[a] + 2 * kReach), 0.f);
        for (int64_t i = 0; i < n[b]; i++)
            for (int64_t j = 0; j < n[c]; j++) {
                float* p = &v[size_t(i * step[b] + j * step[c])];
                bool any = false;
                for (int64_t k = 0; k < n[a]; k++) any = (line[size_t(k + kReach)] = p[k * step[a]]) != 0.f || any;
                if (!any) continue;
                for (int64_t k = 0; k < n[a]; k++) {
                    const float* q = &line[size_t(k + kReach)];
                    float s = w[0] * q[0];
                    for (int d = 1; d <= kReach; d++) s += w[d] * (q[-d] + q[d]);
                    p[k * step[a]] = s;
                }
            }
    }
}
// how far (cells) a place is from a basin's edge, where its smoothed share there exceeds the other side's by 'd'
double from_edge(double d, double soft = kSoft) { return 0.5 * std::sqrt(2 * M_PI) * soft * d; }
// the larger of the two, the corner between them rounded
float join(double a, double b) { return float(0.5 * (a + b + std::sqrt((a - b) * (a - b) + 0.09))); }

// values between the cells' centres, 's' places to a cell along each axis: cubic (Catmull & Rom), the edge cells' going on
std::vector<float> finer(const std::vector<float>& v, const I3& n, int s) {
    if (s == 1) return v;
    std::vector<std::array<float, 4>> w(static_cast<size_t>(s));
    std::vector<int> first(static_cast<size_t>(s));
    for (int i = 0; i < s; i++) {
        const double u = (i + 0.5) / s - 0.5, f = std::floor(u), t = u - f;
        first[size_t(i)] = int(f) - 1;
        w[size_t(i)] = {float(0.5 * (-t + 2 * t * t - t * t * t)), float(0.5 * (2 - 5 * t * t + 3 * t * t * t)),
                        float(0.5 * (t + 4 * t * t - 3 * t * t * t)), float(0.5 * (-t * t + t * t * t))};
    }
    std::vector<float> from = v, to;
    I3 m = n;
    for (size_t a = 3; a-- > 0;) {
        I3 k = m;
        k[a] *= s;
        to.assign(size_t(k[0] * k[1] * k[2]), 0.f);
        const int64_t outer = a == 0 ? 1 : a == 1 ? m[0] : m[0] * m[1], inner = a == 0 ? m[1] * m[2] : a == 1 ? m[2] : 1;
        for (int64_t o = 0; o < outer; o++)
            for (int64_t i = 0; i < k[a]; i++) {
                const auto& c = w[size_t(i % s)];
                float* p = &to[size_t((o * k[a] + i) * inner)];
                for (int e = 0; e < 4; e++) {
                    const int64_t j = std::clamp<int64_t>(i / s + first[size_t(i % s)] + e, 0, m[a] - 1);
                    const float* q = &from[size_t((o * m[a] + j) * inner)];
                    for (int64_t l = 0; l < inner; l++) p[l] += c[size_t(e)] * q[l];
                }
            }
        from.swap(to), m = k;
    }
    return from;
}

// the pieces of a surface smaller than a cell or two go, but for the largest
void without_specks(Body& b) {
    std::vector<uint32_t> to(b.x.size() / 3), count(to.size(), 0);
    std::iota(to.begin(), to.end(), 0u);
    auto root = [&](uint32_t c) {
        while (to[c] != c) c = to[c] = to[to[c]];
        return c;
    };
    for (size_t t = 0; t < b.tri.size(); t += 3)
        for (size_t j = 1; j < 3; j++) to[root(b.tri[t + j])] = root(b.tri[t]);
    for (size_t t = 0; t < b.tri.size(); t += 3) count[root(b.tri[t])]++;
    const uint32_t least = std::min(40u, count.empty() ? 0u : *std::max_element(count.begin(), count.end()));
    size_t n = 0;
    for (size_t t = 0; t < b.tri.size(); t += 3)
        if (count[root(b.tri[t])] >= least)
            for (size_t j = 0; j < 3; j++) b.tri[n++] = b.tri[t + j];
    b.tri.resize(n);
}

// the surface at 0 of values (positive outside) on a window's cells, 's' to a cell
void close(Body& b, std::vector<float>&& v, const Window& w, int s, double cell, const V3& corner) {
    scene::Values f;
    f.v = std::move(v), f.shape = {w.n[0] * s, w.n[1] * s, w.n[2] * s}, f.periodic = false;
    for (size_t a = 0; a < 3; a++) f.lo[a] = corner[a] + double(w.lo[a]) * cell, f.hi[a] = f.lo[a] + double(w.n[a]) * cell;
    scene::level_surface(f, 0, b.x, b.normal, b.tri, true);
    without_specks(b);
}

// the cells joined in blocks of 'step' a side: of each block the basin in its middle and the mean contrast
Cells coarser(const Cells& c, int64_t step, Progress* progress) {
    Cells out;
    const int64_t m = out.m = c.m / step;
    out.label.resize(size_t(m * m * m)), out.delta.resize(out.label.size());
    vol::parallel_for(m, [&](int64_t i) {
        for (int64_t j = 0; j < m; j++)
            for (int64_t k = 0; k < m; k++) {
                const size_t to = size_t((i * m + j) * m + k);
                out.label[to] = c.label[size_t(((i * step + step / 2) * c.m + j * step + step / 2) * c.m + k * step + step / 2)];
                double sum = 0;
                for (int64_t x = i * step; x < (i + 1) * step; x++)
                    for (int64_t y = j * step; y < (j + 1) * step; y++)
                        for (int64_t z = k * step; z < (k + 1) * step; z++) sum += double(c.delta[size_t((x * c.m + y) * c.m + z)]);
                out.delta[to] = float(sum / double(step * step * step));
            }
    }, progress);
    return out;
}

I3 cell_of(const V3& p, const V3& corner, double h) {
    I3 c;
    for (size_t a = 0; a < 3; a++) c[a] = int64_t(std::floor((p[a] - corner[a]) / h));
    return c;
}
}  // namespace

// ------------------------------------------------------------------------------------------------------ each void alone
std::vector<double> levels(const tables::Fates& f) {
    // of each basin the mean of log(1 + delta) along its border
    const Cells& c = f.cells;
    const int64_t m = c.m, parts = std::min<int64_t>(m, 16);
    std::vector<double> sum(f.size(), 0), faces(f.size(), 0);
    std::mutex lock;
    vol::parallel_for(parts, [&](int64_t p) {
        std::vector<double> own(f.size(), 0), count(f.size(), 0);
        for (int64_t i = p * m / parts; i < (p + 1) * m / parts; i++)
            for (int64_t j = 0; j < m; j++)
                for (int64_t k = 0; k < m; k++) {
                    const size_t q = size_t((i * m + j) * m + k);
                    const int64_t next[3] = {((i + 1) % m * m + j) * m + k, (i * m + (j + 1) % m) * m + k, (i * m + j) * m + (k + 1) % m};
                    for (const int64_t o : next) {
                        const size_t a = size_t(c.label[q]), b = size_t(c.label[size_t(o)]);
                        if (a == b) continue;
                        const double x = std::log(std::max(1e-3, 1 + double(std::max(c.delta[q], c.delta[size_t(o)]))));
                        own[a] += x, own[b] += x, count[a]++, count[b]++;
                    }
                }
        std::lock_guard<std::mutex> l(lock);
        for (size_t v = 0; v < sum.size(); v++) sum[v] += own[v], faces[v] += count[v];
    });
    std::vector<double> level(f.size(), kNaN);
    for (size_t v = 0; v < f.size(); v++)
        if (f.delta[v] < 0) level[v] = std::min(0., f.delta[v] + kUp * (faces[v] > 0 ? std::exp(sum[v] / faces[v]) - 1 - f.delta[v] : 0.));
    return level;
}

namespace {
// 'body' says which body a basin is part of (-1: none), 'at' where each body's middle is (Mpc from the corner)
std::vector<Body> below(const Cells& cells, double box, const std::vector<int32_t>& body, const std::vector<V3>& middle, const V3& corner,
                        const std::vector<double>& level, double cell, Progress* progress) {
    int64_t step = 1;
    while (cells.m % (2 * step) == 0 && box / double(cells.m) * double(2 * step) <= cell) step *= 2;
    Cells joined;
    if (step > 1) joined = coarser(cells, step, progress);
    const Cells& c = step > 1 ? joined : cells;
    const int64_t m = c.m;
    const double h = box / double(m);
    std::vector<I3> at;
    for (const auto& p : middle) at.push_back(cell_of(p, {0, 0, 0}, h));
    const auto where = extents(c, body, at, [&](size_t v, float d) { return double(d) < level[v]; }, progress);
    std::vector<Body> out(middle.size());
    if (progress) progress->done = 0, progress->total = int64_t(out.size());
    vol::parallel_for(int64_t(out.size()), [&](int64_t row) {
        const size_t v = size_t(row);
        Body& b = out[v];
        b.row = row;
        if (!where[v].any()) return;
        const Window w = where[v].window(kMargin);
        std::vector<float> own(size_t(w.size())), rho(own.size());
        double slope = 0;                        // of the contrast across the level, a cell
        int64_t crossed = 0, inside = 0;
        size_t q = 0;
        for (int64_t i = 0; i < w.n[0]; i++)
            for (int64_t j = 0; j < w.n[1]; j++) {
                const int64_t line = (wrap(w.lo[0] + i, m) * m + wrap(w.lo[1] + j, m)) * m;
                for (int64_t k = 0; k < w.n[2]; k++, q++) {
                    const size_t from = size_t(line + wrap(w.lo[2] + k, m));
                    own[q] = body[size_t(c.label[from])] == row ? 1.f : 0.f, rho[q] = float(double(c.delta[from]) - level[v]);
                    if (own[q] > 0 && rho[q] < 0) inside++;
                    if (k && (rho[q] < 0) != (rho[q - 1] < 0)) slope += std::abs(double(rho[q]) - double(rho[q - 1])), crossed++;
                }
            }
        if (inside < kLeastCells) return;
        slope = crossed ? std::max(1.5 * slope / double(crossed), 1e-6) : 1;
        for (double soft : {kSoft, 0.5 * kSoft}) {       // (a body a cell or two thin goes with its steps: those are smoothed less)
            std::vector<float> v = own;
            soften(v, w.n, soft);
            for (size_t i = 0; i < v.size(); i++) v[i] = join(double(rho[i]) / slope, from_edge(1 - 2 * double(v[i]), soft));
            close(b, std::move(v), w, 1, h, corner);
            if (!b.tri.empty()) break;
        }
    }, progress, true);
    return out;
}
}  // namespace

std::vector<Body> alone(const tables::Fates& f, const V3& corner, const std::vector<double>& level, double cell, Progress* progress) {
    std::vector<int32_t> own(f.size());
    std::iota(own.begin(), own.end(), 0);
    std::vector<Body> out = below(f.cells, f.box, own, f.pos, corner, level, cell, progress);
    std::erase_if(out, [](const Body& b) { return b.tri.empty(); });
    return out;
}

// ------------------------------------------------------------------------------------------------- a catalogue's voids
std::vector<Body> own_shapes(const shapes::Shapes& s, const std::vector<V3>& centre, const std::vector<int64_t>& rows, double cell, Progress* progress) {
    std::vector<int32_t> place(s.size(), -1), body(s.of.size(), -1);
    std::vector<V3> middle(rows.size());
    std::vector<double> level(rows.size());
    for (size_t i = 0; i < rows.size(); i++) {
        const size_t k = size_t(rows[i]);
        place[k] = int32_t(i), level[i] = s.level[k];
        for (size_t a = 0; a < 3; a++) middle[i][a] = centre[k][a] - s.lo[a];
    }
    for (size_t b = 0; b < body.size(); b++) body[b] = s.of[b] >= 0 ? place[size_t(s.of[b])] : -1;
    std::vector<Body> out = below(*s.cells, s.box, body, middle, s.lo, level, cell, progress);
    for (size_t i = 0; i < out.size(); i++) out[i].row = rows[i];
    return out;
}

std::vector<Border> borders(const shapes::Shapes& s) {
    const Cells& c = *s.cells;
    const int64_t m = c.m, parts = std::min<int64_t>(m, 16);
    using Found = std::map<std::pair<int32_t, int32_t>, Border>;
    Found all;
    std::mutex lock;
    const double h = s.box / double(m);
    vol::parallel_for(parts, [&](int64_t p) {
        Found own;
        for (int64_t i = p * m / parts; i < (p + 1) * m / parts; i++)
            for (int64_t j = 0; j < m; j++)
                for (int64_t k = 0; k < m; k++) {
                    const size_t q = size_t((i * m + j) * m + k);
                    const int32_t here = s.of[size_t(c.label[q])];
                    if (here < 0) continue;
                    const int64_t next[3] = {((i + 1) % m * m + j) * m + k, (i * m + (j + 1) % m) * m + k, (i * m + j) * m + (k + 1) % m};
                    for (size_t a = 0; a < 3; a++) {
                        const int32_t there = s.of[size_t(c.label[size_t(next[a])])];
                        if (there < 0 || there == here) continue;
                        const double d = double(std::max(c.delta[q], c.delta[size_t(next[a])]));
                        Border& b = own[{std::min(here, there), std::max(here, there)}];
                        if (!b.faces++ || d < b.delta) {
                            b.delta = d, b.at = {(double(i) + 0.5) * h, (double(j) + 0.5) * h, (double(k) + 0.5) * h};
                            b.at[a] += 0.5 * h;
                        }
                    }
                }
        std::lock_guard<std::mutex> l(lock);
        for (const auto& [of, b] : own) {
            Border& to = all[of];
            const int64_t faces = to.faces + b.faces;
            // (of equal ones the first in the grid's order, whichever thread is first)
            if (!to.faces || b.delta < to.delta || (b.delta == to.delta && b.at < to.at)) to = b;
            to.faces = faces;
        }
    });
    std::vector<Border> out;
    for (auto& [of, b] : all) {
        b.a = of.first, b.b = of.second;
        for (size_t a = 0; a < 3; a++) b.at[a] += s.lo[a];
        out.push_back(b);
    }
    return out;
}

namespace {
// the first first, each unlike its neighbours', the one used least so far; 'there': false gets none (0)
std::vector<int> unlike(const std::vector<std::set<int32_t>>& touch, const std::vector<bool>& there) {
    std::vector<int> used(kColours, 0), colour(touch.size(), 0);
    std::vector<bool> has(touch.size(), false);
    for (size_t v = 0; v < touch.size(); v++) {
        if (!there[v]) continue;
        std::vector<int> cost(used);
        for (int32_t o : touch[v])
            if (has[size_t(o)]) cost[size_t(colour[size_t(o)])] += 1000;
        colour[v] = int(std::min_element(cost.begin(), cost.end()) - cost.begin());
        used[size_t(colour[v])]++, has[v] = true;
    }
    return colour;
}
}  // namespace

std::vector<int> colours(const std::vector<int64_t>& rows, const std::vector<Border>& all) {
    std::unordered_map<int64_t, int32_t> place;
    for (size_t i = 0; i < rows.size(); i++) place[rows[i]] = int32_t(i);
    std::vector<std::set<int32_t>> touch(rows.size());
    for (const Border& b : all) {
        const auto x = place.find(b.a), y = place.find(b.b);
        if (x != place.end() && y != place.end()) touch[size_t(x->second)].insert(y->second), touch[size_t(y->second)].insert(x->second);
    }
    return unlike(touch, std::vector<bool>(rows.size(), true));
}

// ---------------------------------------------------------------------------------------------- a void with those inside it
namespace {
// the voids joined over their walls, the lowest first, until a group would hold more than 'most' that stand out, or be
// too wide for the box
struct Joined {
    std::vector<int32_t> group;                  // of each basin
    struct Of {
        std::vector<int64_t> rows;               // the first its deepest
        int inside = 0;                          // that stand out, but for the deepest
        double r3 = 0;                           // their radii cubed
        double rim = 0;                          // the lowest wall around it
    };
    std::vector<Of> groups;
};
Joined join_voids(const tables::Tree& t, int most) {
    const size_t n = t.size();
    std::vector<int64_t> order;
    for (size_t v = 0; v < n; v++)
        if (t.parent[v] >= 0) order.push_back(int64_t(v));     // (only over walls below the density where all join into one)
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return t.wall[size_t(a)] < t.wall[size_t(b)]; });
    std::vector<Joined::Of> of(n);
    std::vector<uint8_t> full(n, 0);
    std::vector<int32_t> to(n);
    std::iota(to.begin(), to.end(), 0);
    for (size_t v = 0; v < n; v++) of[v].rows = {int64_t(v)}, of[v].r3 = std::pow(t.radius[v], 3);
    const double widest = std::pow(0.24 * t.box, 3);
    auto deepest = [&](int64_t x) {
        while (to[size_t(x)] != x) x = to[size_t(x)] = to[size_t(to[size_t(x)])];
        return size_t(x);
    };
    std::vector<int32_t> end(n, -1);             // the group a basin is in at its end, by its deepest basin
    auto stop = [&](size_t g, double wall) {
        if (full[g]) return;
        full[g] = 1, of[g].rim = wall;
        for (int64_t r : of[g].rows) end[size_t(r)] = int32_t(g);
    };
    for (int64_t v : order) {
        const size_t a = deepest(t.parent[size_t(v)]), b = size_t(v);
        const double wall = t.wall[b];
        const int inside = of[a].inside + of[b].inside + (t.stands_out(b) ? 1 : 0);
        if (full[a] || full[b] || inside > most || of[a].r3 + of[b].r3 > widest) {
            stop(a, wall), stop(b, wall);
        } else {
            of[a].inside = inside, of[a].r3 += of[b].r3;
            of[a].rows.insert(of[a].rows.end(), of[b].rows.begin(), of[b].rows.end());
            of[b] = {};
        }
        to[b] = int32_t(a);
    }
    for (size_t v = 0; v < n; v++)
        if (to[v] == int32_t(v)) stop(v, std::isfinite(t.network) ? t.network - 1 : 0);
    Joined j;
    j.group.assign(n, -1);
    for (size_t g = 0; g < n; g++) {
        if (of[g].rows.empty() || end[g] != int32_t(g)) continue;
        for (int64_t r : of[g].rows) j.group[size_t(r)] = int32_t(j.groups.size());
        j.groups.push_back(std::move(of[g]));
    }
    return j;
}

// each void's centre at the image nearest that of the basin behind its wall, from the first, the deepest, on
std::vector<V3> places_of(const tables::Tree& t, const std::vector<int64_t>& rows) {
    const size_t n = rows.size();
    std::unordered_map<int64_t, size_t> place;
    for (size_t i = 0; i < n; i++) place[rows[i]] = i;
    std::vector<std::vector<size_t>> next(n);
    for (size_t i = 1; i < n; i++)
        if (const auto j = place.find(t.across[size_t(rows[i])]); j != place.end()) next[i].push_back(j->second), next[j->second].push_back(i);
    std::vector<V3> at(n);
    std::vector<uint8_t> done(n, 0);
    std::vector<size_t> todo;
    auto put = [&](size_t i, const V3& near) {
        for (size_t a = 0; a < 3; a++) at[i][a] = near[a] + nearest(t.pos[size_t(rows[i])][a] - near[a], t.box);
        done[i] = 1, todo.push_back(i);
    };
    for (size_t first = 0; first < n; first++) {               // (all from the first; another start only for a table at odds)
        if (!done[first]) put(first, first ? at[0] : t.pos[size_t(rows[0])]);
        while (!todo.empty()) {
            const size_t i = todo.back();
            todo.pop_back();
            for (size_t j : next[i])
                if (!done[j]) put(j, at[i]);
        }
    }
    return at;
}

Group group_of(const tables::Tree& t, const V3& corner, const Joined::Of& g) {
    Group out;
    out.rows = g.rows, out.at = places_of(t, g.rows);
    const size_t n = g.rows.size();
    std::vector<int32_t> place(t.size(), -1);
    for (size_t i = 0; i < n; i++) place[size_t(g.rows[i])] = int32_t(i);
    // those that stand out, by the size of their own basins with the ones that count as part of them
    std::vector<int32_t> to(n, -1);
    for (size_t i = 0; i < n; i++) {
        size_t x = i;
        for (size_t steps = 0; steps <= n && x != 0 && !t.stands_out(size_t(g.rows[x])); steps++) {
            const int32_t j = place[size_t(t.across[size_t(g.rows[x])])];
            x = j >= 0 ? size_t(j) : 0;
        }
        to[i] = int32_t(x);
    }
    std::vector<double> volume(n, 0);
    for (size_t i = 0; i < n; i++) volume[size_t(to[i])] += std::pow(t.radius[size_t(g.rows[i])], 3);
    std::vector<int32_t> shown;
    for (size_t i = 1; i < n; i++)
        if (to[i] == int32_t(i)) shown.push_back(int32_t(i));
    std::stable_sort(shown.begin(), shown.end(), [&](int32_t a, int32_t b) { return volume[size_t(a)] > volume[size_t(b)]; });
    shown.insert(shown.begin(), 0);
    std::vector<int32_t> number(n, 0);
    for (size_t k = 0; k < shown.size(); k++) number[size_t(shown[k])] = int32_t(k), out.voids.push_back(g.rows[size_t(shown[k])]);
    for (size_t i = 0; i < n; i++) out.part.push_back(number[size_t(to[i])]);
    const double rim = std::min(0., g.rim);
    out.level = 0.9 * rim, out.edge = 0.35 * rim;
    // where it lies
    const double h = t.box / double(t.cells.m);
    std::vector<I3> at(n);
    for (size_t i = 0; i < n; i++) at[i] = cell_of(out.at[i], corner, h);
    Extent all;
    for (const Extent& e : extents(t.cells, place, at, [&](size_t, float d) { return double(d) < out.edge; }, nullptr))
        if (e.any()) all.add(e);
    for (size_t a = 0; a < 3 && all.any(); a++) out.lo[a] = corner[a] + h * all.lo[a], out.hi[a] = corner[a] + h * (all.hi[a] + 1);
    return out;
}

// the basin a place is in
size_t basin_at(const tables::Tree& t, const V3& corner, const V3& place) {
    const int64_t m = t.cells.m;
    const I3 c = cell_of(place, corner, t.box / double(m));
    return size_t(t.cells.label[size_t((wrap(c[0], m) * m + wrap(c[1], m)) * m + wrap(c[2], m))]);
}
}  // namespace

Group group_at(const tables::Tree& t, const V3& corner, const V3& place, int most) {
    if (!t.size() || !t.cells.m) return {};
    const Joined j = join_voids(t, most);
    return group_of(t, corner, j.groups[size_t(j.group[basin_at(t, corner, place)])]);
}

std::pair<int64_t, Group> fullest_group(const tables::Tree& t, const V3& corner, const std::vector<V3>& places, int most) {
    if (!t.size() || !t.cells.m || places.empty()) return {-1, {}};
    const Joined j = join_voids(t, most);
    // the voids inside, past a dozen no better, times how round the void around them is: its volume over that of a ball as wide
    std::vector<double> score(j.groups.size(), 0);
    for (size_t g = 0; g < score.size(); g++) {
        const auto& rows = j.groups[g].rows;
        const auto at = places_of(t, rows);
        double volume = 0, wide = 0;
        V3 middle{0, 0, 0};
        for (size_t i = 0; i < rows.size(); i++) {
            const double w = std::pow(t.radius[size_t(rows[i])], 3);
            volume += w;
            for (size_t a = 0; a < 3; a++) middle[a] += w * at[i][a];
        }
        for (double& x : middle) x /= volume;
        for (size_t i = 0; i < rows.size(); i++) {
            double d2 = 0.6 * std::pow(t.radius[size_t(rows[i])], 2);
            for (size_t a = 0; a < 3; a++) d2 += std::pow(at[i][a] - middle[a], 2);
            wide += std::pow(t.radius[size_t(rows[i])], 3) * d2;
        }
        const double round = std::min(1., std::pow(0.6 * std::pow(volume, 2. / 3) / (wide / volume), 1.5));
        score[g] = std::min(j.groups[g].inside, kEnough) * round + 1e-9 * volume;
    }
    size_t row = 0, best = 0;
    double depth = 0;
    for (size_t i = 0; i < places.size(); i++) {
        const size_t v = basin_at(t, corner, places[i]), g = size_t(j.group[v]);
        if (i && (g == best ? t.delta[v] >= depth : score[g] <= score[best])) continue;        // (within the group the deepest basin's)
        row = i, best = g, depth = t.delta[v];
    }
    return {int64_t(row), group_of(t, corner, j.groups[best])};
}

Opened open(const tables::Tree& t, const V3& corner, const Group& g, Progress* progress) {
    Opened out;
    const Cells& c = t.cells;
    const int64_t m = c.m;
    const double h = t.box / double(m);
    if (g.voids.empty() || !(g.hi[0] > g.lo[0])) return out;
    // the window's cells: which void each is part of (-1: outside), at the image its basin is drawn at
    Window w;
    for (size_t a = 0; a < 3; a++) {
        w.lo[a] = std::llround((g.lo[a] - corner[a]) / h) - 2 * kMargin;
        w.n[a] = std::llround((g.hi[a] - g.lo[a]) / h) + 4 * kMargin;
    }
    std::vector<int32_t> member(t.size(), -1);
    for (size_t i = 0; i < g.rows.size(); i++) member[size_t(g.rows[i])] = int32_t(i);
    std::vector<I3> at;
    for (const auto& p : g.at) at.push_back(cell_of(p, corner, h));
    std::vector<int32_t> part(size_t(w.size()), -1);
    std::vector<float> rho(part.size());
    vol::parallel_for(w.n[0], [&](int64_t i) {
        size_t q = size_t(i * w.n[1] * w.n[2]);
        for (int64_t j = 0; j < w.n[1]; j++)
            for (int64_t k = 0; k < w.n[2]; k++, q++) {
                const int64_t x[3] = {w.lo[0] + i, w.lo[1] + j, w.lo[2] + k};
                const size_t from = size_t((wrap(x[0], m) * m + wrap(x[1], m)) * m + wrap(x[2], m));
                rho[q] = c.delta[from];
                const int32_t r = member[size_t(c.label[from])];
                bool here = r >= 0;
                for (size_t a = 0; a < 3 && here; a++) here = 2 * std::abs(x[a] - at[size_t(r)][a]) <= m;
                if (here) part[q] = g.part[size_t(r)];
            }
    }, progress);
    const size_t nv = g.voids.size();
    std::vector<Extent> where(nv);
    std::vector<std::set<int32_t>> touch(nv);
    std::vector<int64_t> cells(nv, 0);
    double slope = 0;
    int64_t crossed = 0;
    {
        size_t q = 0;
        const size_t back[3] = {size_t(w.n[1] * w.n[2]), size_t(w.n[2]), 1};
        for (int32_t i = 0; i < w.n[0]; i++)
            for (int32_t j = 0; j < w.n[1]; j++)
                for (int32_t k = 0; k < w.n[2]; k++, q++) {
                    const int32_t p = part[q], x[3] = {i, j, k};
                    if (p < 0) continue;
                    const bool in = double(rho[q]) < g.level;
                    if (in) {
                        cells[size_t(p)]++;
                        for (size_t a = 0; a < 3; a++) where[size_t(p)].add(a, x[a]);
                    }
                    for (size_t a = 0; a < 3; a++) {
                        if (!x[a]) continue;
                        const size_t o = q - back[a];
                        if (in && part[o] >= 0 && part[o] != p && double(rho[o]) < g.level) touch[size_t(p)].insert(part[o]), touch[size_t(part[o])].insert(p);
                        if (part[o] == p && in != (double(rho[o]) < g.level)) slope += std::abs(double(rho[q]) - double(rho[o])), crossed++;
                    }
                }
    }
    slope = crossed ? std::max(1.5 * slope / double(crossed), 1e-6) : 1;
    check(progress);
    // each void's share of a place: its cells smoothed. A place is the void's with the largest share, so that neighbours meet
    const int s = w.size() <= 2'500'000 ? 2 : 1;
    struct Share {
        Window w;                                // (in the window's cells)
        std::vector<float> v;
    };
    std::vector<Share> share(nv);
    if (progress) progress->done = 0, progress->total = int64_t(2 * nv);
    vol::parallel_for(int64_t(nv), [&](int64_t v) {
        if (cells[size_t(v)] < kLeastCells) return;
        Share& a = share[size_t(v)];
        a.w = where[size_t(v)].window(kMargin);
        a.v.assign(size_t(a.w.size()), 0.f);
        size_t q = 0;
        for (int64_t i = 0; i < a.w.n[0]; i++)
            for (int64_t j = 0; j < a.w.n[1]; j++)
                for (int64_t k = 0; k < a.w.n[2]; k++, q++)
                    a.v[q] = part[size_t(((a.w.lo[0] + i) * w.n[1] + a.w.lo[1] + j) * w.n[2] + a.w.lo[2] + k)] == v ? 1.f : 0.f;
        soften(a.v, a.w.n);
    }, progress, true);
    // the largest and the next of the shares at each place, and whose the largest is; the outside has what is left
    std::vector<float> first(part.size(), 0.f), second(part.size(), 0.f), rest(part.size(), 1.f);
    std::vector<int32_t> whose(part.size(), -1);
    auto put = [&](size_t to, float x, int32_t v) {
        if (x > first[to]) second[to] = first[to], first[to] = x, whose[to] = v;
        else second[to] = std::max(second[to], x);
    };
    auto each = [&](const Window& a, const auto& fn) {
        size_t q = 0;
        for (int64_t i = 0; i < a.n[0]; i++)
            for (int64_t j = 0; j < a.n[1]; j++)
                for (int64_t k = 0; k < a.n[2]; k++, q++) fn(q, size_t(((a.lo[0] + i) * w.n[1] + a.lo[1] + j) * w.n[2] + a.lo[2] + k));
    };
    for (size_t v = 0; v < nv; v++)
        if (!share[v].v.empty()) each(share[v].w, [&](size_t q, size_t to) { put(to, share[v].v[q], int32_t(v)), rest[to] -= share[v].v[q]; });
    for (size_t q = 0; q < rest.size(); q++) put(q, rest[q], -1);
    check(progress);
    std::vector<Body> body(nv);
    vol::parallel_for(int64_t(nv), [&](int64_t row) {
        const size_t v = size_t(row);
        Share& a = share[v];
        Body& b = body[v];
        b.row = g.voids[v];
        if (a.v.empty()) return;
        std::vector<float> deep(a.v.size());
        each(a.w, [&](size_t q, size_t to) {
            a.v[q] = (whose[to] == int32_t(v) ? second[to] : first[to]) - a.v[q];
            deep[q] = float((double(rho[to]) - g.level) / slope);
        });
        a.v = finer(a.v, a.w.n, s), deep = finer(deep, a.w.n, s);
        for (size_t q = 0; q < deep.size(); q++) deep[q] = join(double(deep[q]), from_edge(double(a.v[q])) + 0.12);     // (a hair apart: which lies in front is clear)
        std::vector<float>().swap(a.v);
        Window at_home = a.w;
        for (size_t d = 0; d < 3; d++) at_home.lo[d] += w.lo[d];
        close(b, std::move(deep), at_home, s, h, corner);
    }, progress, true);
    // around them all
    {
        std::vector<float> in(part.size());
        for (size_t q = 0; q < in.size(); q++) in[q] = part[q] >= 0 && double(rho[q]) < g.edge ? 1.f : 0.f;
        for (int k = 0; k < 3; k++) soften(in, w.n);
        for (float& x : in) x = 0.4f - x;
        close(out.outer, std::move(in), w, 1, h, corner);
    }
    std::vector<bool> there(nv);
    for (size_t v = 0; v < nv; v++) there[v] = !body[v].tri.empty();
    const std::vector<int> colour = unlike(touch, there);
    for (size_t v = 0; v < nv; v++) {
        if (!there[v]) continue;
        out.colour.push_back(colour[v]);
        out.voids.push_back(std::move(body[v]));
        if (v == 0) continue;                    // (the deepest: its wall leads out of the group)
        const size_t r = size_t(g.voids[v]), i = size_t(member[r]);
        Opened::Wall wall{{0, 0, 0}, t.ratio[r]};
        // at the image nearest the basin it is the wall of (a pass lies within a basin's width of both its sides)
        const int32_t behind = member[size_t(t.across[r])];
        for (size_t a = 0; a < 3; a++) {
            const double from = behind >= 0 ? g.at[size_t(behind)][a] : g.at[i][a];
            wall.at[a] = from + nearest(t.wall_pos[r][a] - from, t.box);
        }
        out.walls.push_back(wall);
    }
    return out;
}

}  // namespace lamina::explore::bodies
