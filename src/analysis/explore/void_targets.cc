#include "void_targets.h"

#include <algorithm>
#include <cmath>
#include <numbers>

#include "coarse_preview.h"
#include "explore_slice.h"
#include "explore_voids.h"
#include "volume3d.h"

namespace lamina::explore::targets {

namespace {

constexpr int64_t kWholePass = int64_t(5e9);
constexpr double kOffSlice = 0.7;         // a void's centre lies at most so many of its radii out of the slice

double median(std::vector<double> v) {
    if (v.empty()) return 0;
    const auto mid = v.begin() + std::ptrdiff_t(v.size() / 2);
    std::nth_element(v.begin(), mid, v.end());
    return *mid;
}

// the copy of 'p' nearest to 'to' in a periodic box
Vec nearest(const Vec& p, const Vec& to, double box) {
    Vec q;
    for (size_t a = 0; a < 3; a++) q[a] = to[a] + std::remainder(p[a] - to[a], box);
    return q;
}

// the distance of two places seen along an axis
double in_slice(const Vec& p, const Vec& q, size_t axis) {
    double d2 = 0;
    for (size_t a = 0; a < 3; a++)
        if (a != axis) d2 += (p[a] - q[a]) * (p[a] - q[a]);
    return std::sqrt(d2);
}

// the interval of this width around 'mid', moved into 0..1
std::array<double, 2> placed(double mid, double width) {
    const double at = std::clamp(mid - width / 2, 0.0, std::max(0.0, 1.0 - width));
    return {at, std::min(1.0, at + width)};
}

}  // namespace

std::vector<Wall> walls(const tables::Tree& t, const Vec& corner) {
    std::vector<double> deep;
    for (double d : t.delta)
        if (d < 0) deep.push_back(d);
    const double most = 0.5 * median(std::move(deep));      // (a shallow dip on the side of a filament is no void)
    const auto real = [&](size_t v) { return t.delta[v] < 0 && t.delta[v] <= most && t.stands_out(v); };
    const auto inside = [&](const Vec& p) { return Vec{p[0] - corner[0], p[1] - corner[1], p[2] - corner[2]}; };
    std::vector<Wall> out;
    for (size_t v = 0; v < t.size(); v++) {
        const int64_t u = t.across[v];
        if (t.beside[v] != int64_t(v)) continue;            // (its way out leads through another void)
        if (u < 0 || size_t(u) >= t.size() || size_t(u) == v || !real(v) || !real(size_t(u))) continue;
        if (!std::isfinite(t.ratio[v]) || !std::isfinite(t.wall_pos[v][0])) continue;
        Wall w;
        w.row = int64_t(v), w.other = u;
        w.at = inside(t.wall_pos[v]);
        w.from = nearest(inside(t.pos[v]), w.at, t.box), w.to = nearest(inside(t.pos[size_t(u)]), w.at, t.box);
        w.ratio = t.ratio[v];
        const auto in_box = [&](double x) { return x >= 0 && x <= t.box; };
        double best = -1;
        for (size_t a = 0; a < 3; a++) {
            // (a slice ends at the box's edge, one in which the wall lies on a centre shows no pair, and one far from a
            // centre may cut another void there)
            const double off_v = std::fabs(w.from[a] - w.at[a]), off_u = std::fabs(w.to[a] - w.at[a]), off = std::max(off_v, off_u);
            bool shows = in_slice(w.from, w.at, a) >= t.sigma && in_slice(w.to, w.at, a) >= t.sigma &&
                         off_v <= kOffSlice * t.radius[v] && off_u <= kOffSlice * t.radius[size_t(u)];
            for (size_t b = 0; b < 3; b++) shows = shows && (b == a || (in_box(w.from[b]) && in_box(w.to[b])));
            if (shows && (best < 0 || off < best)) best = off, w.axis = int(a);
        }
        if (best < 0) continue;
        w.apart = std::hypot(w.to[0] - w.from[0], w.to[1] - w.from[1], w.to[2] - w.from[2]);
        if (!(w.apart > 0)) continue;
        const double up = std::fabs(w.to[size_t(w.axis)] - w.from[size_t(w.axis)]) / w.apart;
        w.angle = std::asin(std::min(1.0, up)) * 180.0 / std::numbers::pi;
        if (w.angle > 45) continue;
        out.push_back(w);
    }
    std::stable_sort(out.begin(), out.end(), [](const Wall& a, const Wall& b) { return a.ratio < b.ratio; });
    return out;
}

std::optional<int64_t> row_at(const tables::Tree& t, const Vec& centre) {
    std::optional<int64_t> row;
    double least = 0.25 * t.sigma * t.sigma;
    for (size_t v = 0; v < t.size(); v++) {
        double d2 = 0;
        for (size_t a = 0; a < 3; a++) d2 += std::pow(std::remainder(t.pos[v][a] - centre[a], t.box), 2);
        if (d2 <= least) least = d2, row = int64_t(v);
    }
    return row;
}

Square window(const Wall& w, double box) {
    const auto rest = rest_axes(w.axis);
    const size_t a = size_t(rest[0]), b = size_t(rest[1]);
    const auto ends = [&](size_t k) { return std::minmax({w.from[k], w.at[k], w.to[k]}); };
    const auto [a0, a1] = ends(a);
    const auto [b0, b1] = ends(b);
    const double width = std::min(1.0, std::max({2.75 * w.apart, 1.4 * (a1 - a0), 1.4 * (b1 - b0)}) / box);
    const auto u = placed((a0 + a1) / 2 / box, width), v = placed((b0 + b1) / 2 / box, width);
    return {u[0], u[1], v[0], v[1]};
}

std::optional<Fold> find_fold(const std::shared_ptr<const OutputSet>& op, const Vec& centre, double radius, double spacing, const std::atomic<bool>& stop) {
    const OutputSet& o = *op;
    const int64_t n = o.n;
    const auto len = o.length();
    const double box = len[0], h = box / double(n);
    const auto cell_of = [&](double x) { return std::clamp<int64_t>(int64_t(std::floor(x / h)), 0, n - 1); };
    const auto mid = [&](int64_t i) { return (double(i) + 0.5) * h; };
    // the cells of a slice that are looked at: those around the void, one more on each side
    struct Part {
        std::array<int64_t, 2> first{}, n{};
        size_t at(int64_t i, int64_t j) const { return size_t(i * n[1] + j); }
        size_t size() const { return size_t(n[0] * n[1]); }
    };
    const auto part_of = [&](int axis) {
        Part p;
        const auto rest = rest_axes(axis);
        for (size_t k = 0; k < 2; k++) {
            const double c = centre[size_t(rest[k])];
            p.first[k] = std::max<int64_t>(0, cell_of(c - radius) - 1), p.n[k] = std::min(n, cell_of(c + radius) + 2) - p.first[k];
        }
        return p;
    };
    // their values: a z-plane that is not in memory takes a pass over the file, the lines through the void a small share of it
    const auto values = [&](const char* field, int axis, int64_t k, const Part& p) {
        std::vector<double> v(p.size());
        if (axis == 2 && !plane_ready(o, field, axis, k, "stored", 1)) {
            const auto low = o.lo();
            vol::V3 lo, hi;
            for (size_t a = 0; a < 3; a++) {
                const int64_t first = a < 2 ? p.first[a] : k, count = a < 2 ? p.n[a] : 1;
                lo[a] = low[a] + (double(first) + 0.25) * h, hi[a] = low[a] + (double(first + count) - 0.25) * h;
            }
            const vol::Average w = vol::average_window(op, field, "", lo, hi, int(n));
            if (size_t(w.size()) != v.size()) throw std::runtime_error("the slice through the void could not be read");
            std::copy_n(w.values, v.size(), v.begin());
        } else {
            const Plane whole = map_plane(o, field, axis, k, "value");
            for (int64_t i = 0; i < p.n[0]; i++) std::copy_n(whole.v.begin() + std::ptrdiff_t((p.first[0] + i) * n + p.first[1]), p.n[1], v.begin() + std::ptrdiff_t(i * p.n[1]));
        }
        return v;
    };
    struct Patch {
        int axis = 0;
        int64_t cells = 0;
        Part part;
        std::vector<uint8_t> in;
        std::vector<double> streams;
    } best;
    for (int axis = 0; axis < 3 && !stop; axis++) {
        const auto rest = rest_axes(axis);
        const double u = centre[size_t(rest[0])], v = centre[size_t(rest[1])];
        const int64_t k = cell_of(centre[size_t(axis)]);
        // (a z-plane takes a pass over the file: not of one past a 1024^3 grid's size without a copy that spares it)
        if (axis == 2 && !plane_ready(o, "streams", axis, k, "stored", kWholePass)) continue;
        const Part p = part_of(axis);
        std::vector<double> s = values("streams", axis, k, p);
        std::vector<int32_t> label(p.size(), 0);            // 0: no wall cell, or not looked at yet
        std::vector<uint8_t> wall(p.size(), 0);
        for (int64_t i = 0; i < p.n[0]; i++)
            for (int64_t j = 0; j < p.n[1]; j++) {
                const double x = s[p.at(i, j)], du = mid(p.first[0] + i) - u, dv = mid(p.first[1] + j) - v;
                wall[p.at(i, j)] = x >= kWallStreams[0] && x < kWallStreams[1] && du * du + dv * dv < radius * radius;
            }
        int32_t patches = 0, largest = 0;
        int64_t most = 0;
        std::vector<int64_t> todo;
        for (size_t c = 0; c < wall.size(); c++) {
            if (!wall[c] || label[c]) continue;
            label[c] = ++patches;
            int64_t count = 0;
            for (todo.assign(1, int64_t(c)); !todo.empty();) {
                const int64_t i = todo.back() / p.n[1], j = todo.back() % p.n[1];
                todo.pop_back();
                count++;
                for (const auto& [a, b] : {std::pair(i - 1, j), std::pair(i + 1, j), std::pair(i, j - 1), std::pair(i, j + 1)})
                    if (a >= 0 && a < p.n[0] && b >= 0 && b < p.n[1] && wall[p.at(a, b)] && !label[p.at(a, b)])
                        label[p.at(a, b)] = patches, todo.push_back(int64_t(p.at(a, b)));
            }
            if (count > most) most = count, largest = patches;
        }
        if (most <= best.cells) continue;
        best.axis = axis, best.cells = most, best.part = p, best.streams = std::move(s);
        for (size_t c = 0; c < wall.size(); c++) wall[c] = label[c] == largest;
        best.in = std::move(wall);
    }
    if (stop || best.cells == 0) return std::nullopt;

    Fold f;
    f.axis = best.axis, f.cells = best.cells;
    f.index = cell_of(centre[size_t(f.axis)]);
    const Part& p = best.part;
    const auto at = [&p](int64_t i, int64_t j) { return p.at(i, j); };
    // where the wall is widest: the cell the most steps from the patch's outside
    std::vector<int32_t> deep(p.size());
    const int32_t far = int32_t(std::min<int64_t>(4 * n, 1 << 30));
    for (size_t c = 0; c < deep.size(); c++) deep[c] = best.in[c] ? far : 0;
    for (int64_t i = 0; i < p.n[0]; i++)
        for (int64_t j = 0; j < p.n[1]; j++) {
            int32_t& d = deep[at(i, j)];
            if (i > 0) d = std::min(d, deep[at(i - 1, j)] + 1);
            if (j > 0) d = std::min(d, deep[at(i, j - 1)] + 1);
        }
    for (int64_t i = p.n[0] - 1; i >= 0; i--)
        for (int64_t j = p.n[1] - 1; j >= 0; j--) {
            int32_t& d = deep[at(i, j)];
            if (i + 1 < p.n[0]) d = std::min(d, deep[at(i + 1, j)] + 1);
            if (j + 1 < p.n[1]) d = std::min(d, deep[at(i, j + 1)] + 1);
        }
    const int64_t widest = std::max_element(deep.begin(), deep.end()) - deep.begin();
    f.wall = {mid(p.first[0] + widest / p.n[1]), mid(p.first[1] + widest % p.n[1])};

    // each square at least twice as wide as the next (a small void: with more of what lies around it)
    const double least = 10 * spacing;
    const double w1 = std::min(box, std::max(3 * radius, 4.4 * least));
    const double w3 = std::min(std::max(least, 0.1 * w1), w1 / 4), w2 = std::min(std::max(0.3 * w1, 2 * w3), w1 / 2);
    const auto rest = rest_axes(f.axis);
    const auto square = [box](const std::array<double, 2>& c, double w, const Square& in) {
        Square q;
        for (size_t k = 0; k < 2; k++) {
            const double lo = in[2 * k], hi = in[2 * k + 1], x = w / box;
            q[2 * k] = std::clamp(c[k] / box - x / 2, lo, std::max(lo, hi - x));
            q[2 * k + 1] = std::min(hi, q[2 * k] + x);
        }
        return q;
    };
    f.squares[0] = square({centre[size_t(rest[0])], centre[size_t(rest[1])]}, w1, kZoomFull);
    f.squares[1] = square(f.wall, w2, f.squares[0]);

    // the densest cell of the patch beside a cell of one stream, where the last square around it stays in the one before
    const std::vector<double> d = values("density", f.axis, f.index, p);
    const auto single = [&](int64_t i, int64_t j) { return i >= 0 && i < p.n[0] && j >= 0 && j < p.n[1] && best.streams[at(i, j)] < kWallStreams[0]; };
    f.edge = f.wall;
    double most = -1;
    const Square& q = f.squares[1];
    for (int64_t i = 0; i < p.n[0]; i++)
        for (int64_t j = 0; j < p.n[1]; j++) {
            if (!best.in[at(i, j)] || !(single(i - 1, j) || single(i + 1, j) || single(i, j - 1) || single(i, j + 1))) continue;
            const double x = mid(p.first[0] + i), y = mid(p.first[1] + j), m = w3 / 2;
            if (x - m < q[0] * box || x + m > q[1] * box || y - m < q[2] * box || y + m > q[3] * box) continue;
            if (const double v = d[at(i, j)]; v > most) most = v, f.edge = {x, y};
        }
    f.squares[2] = square(f.edge, w3, q);
    return f;
}

}  // namespace lamina::explore::targets
