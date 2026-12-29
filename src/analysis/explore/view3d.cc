// The 3D view's camera, planes and outlines (view3d.h).
#include "view3d.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <tuple>

namespace lamina::view3d {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kPi = 3.14159265358979323846;

double dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V3 cross(const V3& a, const V3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
V3 add(const V3& a, const V3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
V3 mul(const V3& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
double rad(double deg) { return deg * kPi / 180.0; }
using P34 = std::array<std::array<double, 4>, 3>;
M3 matmul(const M3& a, const M3& b) {
    M3 c{};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 3; k++) c[size_t(i)][size_t(j)] += a[size_t(i)][size_t(k)] * b[size_t(k)][size_t(j)];
    return c;
}
M3 transpose(const M3& a) {
    M3 t{};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) t[size_t(i)][size_t(j)] = a[size_t(j)][size_t(i)];
    return t;
}
// numpy's round: half to even
double py_round(double x) { return std::nearbyint(x); }

// the ellipse x + N w, |w| = 1, of a dual conic C (scaled to -1 in its corner)
Ellipse ellipse_from_dual(const M3& C, bool ok) {
    Ellipse e;
    if (!ok || !(C[2][2] < 0)) return e;
    const double s = -C[2][2];
    M3 Cn{};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) Cn[size_t(i)][size_t(j)] = C[size_t(i)][size_t(j)] / s;
    const V2 x0{-Cn[0][2], -Cn[1][2]};
    const auto [lam, U] = eigh2(Cn[0][0] + x0[0] * x0[0], Cn[0][1] + x0[0] * x0[1], Cn[1][1] + x0[1] * x0[1]);
    if (!(lam[0] > 0 && lam[1] > 0)) return e;
    const double l0 = std::sqrt(std::max(lam[0], 0.0)), l1 = std::sqrt(std::max(lam[1], 0.0));
    e.x = x0;
    e.u = {U[0][1] * l1, U[1][1] * l1};          // the longer axis
    e.v = {U[0][0] * l0, U[1][0] * l0};
    return e;
}

}  // namespace

std::pair<V2, std::array<V2, 2>> eigh2(double a, double b, double d) {
    // [[a, b], [b, d]]: eigenvalues ascending, unit eigenvectors as columns (U[row][col])
    const double m = 0.5 * (a + d), r = std::hypot(0.5 * (a - d), b);
    const double l0 = m - r, l1 = m + r;
    std::array<V2, 2> U{};
    if (b == 0.0) {
        if (a <= d) U = {{{1, 0}, {0, 1}}};
        else U = {{{0, 1}, {1, 0}}};
        return {{std::min(a, d), std::max(a, d)}, U};
    }
    // eigenvector of l1: (b, l1 - a) or (l1 - d, b), whichever is better conditioned
    V2 e1 = std::abs(l1 - a) > std::abs(l1 - d) ? V2{b, l1 - a} : V2{l1 - d, b};
    const double n1 = std::hypot(e1[0], e1[1]);
    e1 = {e1[0] / n1, e1[1] / n1};
    const V2 e0{-e1[1], e1[0]};
    U[0] = {e0[0], e1[0]};
    U[1] = {e0[1], e1[1]};
    return {{l0, l1}, U};
}

std::vector<std::pair<int, int>> box_edges() {
    std::vector<std::pair<int, int>> e;
    for (int a = 0; a < 8; a++)
        for (int k = 0; k < 3; k++)
            if (!(a & (1 << k))) e.emplace_back(a, a | (1 << k));
    return e;
}

std::array<int, 2> rest_axes(int axis) {
    std::array<int, 2> r{};
    int n = 0;
    for (int b = 0; b < 3; b++)
        if (b != axis) r[size_t(n++)] = b;
    return r;
}

M3 rotation(double yaw, double pitch) {
    const double p = rad(yaw), t = rad(pitch);
    const V3 right{std::cos(p), std::sin(p), 0.0};
    const V3 toward{std::sin(p) * std::cos(t), -std::cos(p) * std::cos(t), std::sin(t)};
    return {right, cross(toward, right), toward};
}

namespace {

// the part of q + t u inside lo..hi: (enter, leave), with enter above leave where it misses it; 'eps': how far past a side is on it
std::pair<double, double> chord(const V3& q, const V3& u, const V3& lo, const V3& hi, double eps) {
    double near = -kInf, far = kInf;
    for (size_t k = 0; k < 3; k++) {
        const bool within = q[k] >= lo[k] - eps && q[k] <= hi[k] + eps;
        double n, f;
        if (u[k] != 0.0) {
            const double t1 = (lo[k] - q[k]) / u[k], t2 = (hi[k] - q[k]) / u[k];
            n = std::min(t1, t2), f = std::max(t1, t2);
        } else {
            n = within ? -kInf : kInf, f = within ? kInf : -kInf;
        }
        near = std::max(near, n), far = std::min(far, f);
    }
    return {near, far};
}

}  // namespace

// ---- Camera
double Camera::distance() const { return perspective ? focal() / scale : kInf; }

V3 Camera::eye() const { return add(target, mul(toward(), distance())); }

std::array<std::array<double, 4>, 3> Camera::matrix() const {
    const M3 r = R();
    const double W = 0.5 * width, H = 0.5 * height;
    P34 P{};
    if (!perspective) {
        for (int k = 0; k < 3; k++) P[0][size_t(k)] = scale * r[0][size_t(k)];
        P[0][3] = W - scale * dot(r[0], target);
        for (int k = 0; k < 3; k++) P[1][size_t(k)] = -scale * r[1][size_t(k)];
        P[1][3] = H + scale * dot(r[1], target);
        P[2][3] = 1.0;
        return P;
    }
    const double d = distance(), f = scale * d;
    for (int k = 0; k < 3; k++) P[2][size_t(k)] = -r[2][size_t(k)];
    P[2][3] = d + dot(r[2], target);
    for (int k = 0; k < 3; k++) P[0][size_t(k)] = f * r[0][size_t(k)];
    P[0][3] = -f * dot(r[0], target);
    for (int k = 0; k < 3; k++) P[1][size_t(k)] = -f * r[1][size_t(k)];
    P[1][3] = f * dot(r[1], target);
    for (int k = 0; k < 4; k++) {
        P[0][size_t(k)] += W * P[2][size_t(k)];
        P[1][size_t(k)] += H * P[2][size_t(k)];
    }
    return P;
}

std::pair<V2, double> Camera::project(const V3& p) const {
    const M3 r = R();
    const V3 q = sub(p, target);
    const V3 v{dot(q, r[0]), dot(q, r[1]), dot(q, r[2])};
    if (perspective) {
        const double d = distance(), z = d - v[2];
        const double k = z > 1e-9 * d ? scale * d / z : NAN;
        return {{0.5 * width + k * v[0], 0.5 * height - k * v[1]}, -v[2]};
    }
    return {{0.5 * width + scale * v[0], 0.5 * height - scale * v[1]}, -v[2]};
}

int Camera::facing(int axis, double pos) const {
    if (perspective) return eye()[size_t(axis)] > pos ? 1 : -1;
    return toward()[size_t(axis)] > 0 ? 1 : -1;
}

V3 Camera::unproject(double x, double y) const {
    const M3 r = R();
    return add(target, mul(sub(mul(r[0], x - 0.5 * width), mul(r[1], y - 0.5 * height)), 1.0 / scale));
}

bool Camera::on_bounds(double x, double y) const {
    if (!bounds) return true;
    const V3 p = unproject(x, y);
    if (!perspective) {
        const auto [enter, leave] = chord(p, toward(), bounds->first, bounds->second, 0.0);
        return enter <= leave;
    }
    const V3 from = eye();
    const auto [enter, leave] = chord(from, sub(p, from), bounds->first, bounds->second, 0.0);
    return std::max(enter, 0.0) <= leave;
}

void Camera::turn(double dx, double dy) {
    yaw -= kTurnPerPixel * dx;
    pitch = std::clamp(pitch + kTurnPerPixel * dy, -kPitchLimit, kPitchLimit);
}

void Camera::pan(double dx, double dy) {
    const M3 r = R();
    target = sub(target, mul(sub(mul(r[0], dx), mul(r[1], dy)), 1.0 / scale));
}

void Camera::zoom(double factor, std::optional<double> x, std::optional<double> y) {
    if (!x || !y) x = 0.5 * width, y = 0.5 * height;
    const V3 keep = unproject(*x, *y);
    if (!perspective || !bounds) {
        scale *= factor;
        target = add(target, sub(keep, unproject(*x, *y)));
        return;
    }
    if (factor == 1.0) return;
    const V3 lo = bounds->first, hi = bounds->second;
    double span = 0;
    for (int k = 0; k < 3; k++) span = std::max(span, hi[size_t(k)] - lo[size_t(k)]);
    const double eps = 1e-9 * span;
    auto inside = [&](const V3& q) {
        for (int k = 0; k < 3; k++)
            if (!(q[size_t(k)] >= lo[size_t(k)] - eps && q[size_t(k)] <= hi[size_t(k)] + eps)) return false;
        return true;
    };
    const double d = distance();
    const V3 eye0 = eye(), fwd = mul(toward(), -1.0);
    const V3 u = sub(keep, eye0);
    const double nearest = kDollyMin * span;
    V3 e;
    double d2;
    if (factor > 1.0) {
        double t = 1.0;
        const auto [before, leave] = chord(eye0, u, lo, hi, eps);
        const double enter = std::max(before, 0.0);
        if (leave > enter) t = std::min(std::max(t, enter + std::min(nearest / d, leave - enter)), leave);
        e = add(eye0, mul(u, (1.0 - 1.0 / factor) * t));
        d2 = t * d / factor;
        if (inside(e)) d2 = std::min(std::max(d2, nearest), std::max(chord(e, fwd, lo, hi, eps).second, 1e-6 * span));
    } else {
        const double t = std::max(1.0, nearest / d);
        e = sub(eye0, mul(u, (1.0 / factor - 1.0) * t));
        d2 = d + (1.0 / factor - 1.0) * t * d;
    }
    scale = focal() / d2;
    target = add(e, mul(fwd, d2));
}

void Camera::fit(const V3& lo, const V3& hi, double margin) {
    target = mul(add(lo, hi), 0.5);
    const auto corners = box_corners(lo, hi);
    if (perspective) {
        const M3 r = R();
        const double f = focal();
        double need = -kInf;
        for (const V3& c : corners) {
            const V3 q = sub(c, target);
            const V3 v{dot(q, r[0]), dot(q, r[1]), dot(q, r[2])};
            need = std::max(need, std::max(std::abs(v[0]) / (0.5 * margin * width), std::abs(v[1]) / (0.5 * margin * height)) +
                                      v[2] / f);
        }
        if (need > 0) scale = 1.0 / need;
        return;
    }
    double x0 = kInf, x1 = -kInf, y0 = kInf, y1 = -kInf;
    for (const V3& c : corners) {
        const V2 xy = project(c).first;
        x0 = std::min(x0, xy[0]), x1 = std::max(x1, xy[0]), y0 = std::min(y0, xy[1]), y1 = std::max(y1, xy[1]);
    }
    if (x1 - x0 > 0 && y1 - y0 > 0) scale *= margin * std::min(width / (x1 - x0), height / (y1 - y0));
}

std::array<V3, 8> box_corners(const V3& lo, const V3& hi) {
    std::array<V3, 8> c{};
    for (int i = 0; i < 8; i++)
        for (int k = 0; k < 3; k++) c[size_t(i)][size_t(k)] = (i & (1 << k)) ? hi[size_t(k)] : lo[size_t(k)];
    return c;
}

std::set<int> hidden_edges(const Camera& cam, const V3& lo, const V3& hi) {
    const auto edges = box_edges();
    std::set<int> out;
    if (!cam.perspective) {
        const auto corners = box_corners(lo, hi);
        int far = 0;
        double best = -kInf;
        for (int i = 0; i < 8; i++) {
            const double dep = cam.project(corners[size_t(i)]).second;
            if (dep > best) best = dep, far = i;          // np.argmax: the first largest
        }
        for (size_t i = 0; i < edges.size(); i++)
            if (edges[i].first == far || edges[i].second == far) out.insert(int(i));
        return out;
    }
    const V3 e = cam.eye();
    for (size_t i = 0; i < edges.size(); i++) {
        const auto [a, b] = edges[i];
        int k = 0;
        while (((a ^ b) >> (k + 1)) != 0) k++;
        bool front = false;
        for (int j = 0; j < 3; j++)
            if (j != k && ((a & (1 << j)) ? e[size_t(j)] > hi[size_t(j)] : e[size_t(j)] < lo[size_t(j)])) front = true;
        if (!front) out.insert(int(i));
    }
    return out;
}

std::optional<std::pair<V2, V2>> segment_on_screen(const Camera& cam, V3 a, V3 b) {
    std::array<V3, 2> pts{a, b};
    if (cam.perspective) {
        const double d = cam.distance();
        const V3 t = cam.toward();
        const double w[2] = {d - dot(sub(pts[0], cam.target), t), d - dot(sub(pts[1], cam.target), t)};
        const double near = kNearEdge * d;
        if (w[0] < near && w[1] < near) return std::nullopt;
        const std::array<V3, 2> orig = pts;
        for (int i = 0; i < 2; i++)
            if (w[i] < near)
                pts[size_t(i)] = add(orig[size_t(1 - i)],
                                     mul(sub(orig[size_t(i)], orig[size_t(1 - i)]), (w[1 - i] - near) / (w[1 - i] - w[i])));
    }
    const V2 p0 = cam.project(pts[0]).first, p1 = cam.project(pts[1]).first;
    if (!(std::isfinite(p0[0]) && std::isfinite(p0[1]) && std::isfinite(p1[0]) && std::isfinite(p1[1]))) return std::nullopt;
    double t0 = 0, t1 = 1;
    const V2 delta{p1[0] - p0[0], p1[1] - p0[1]};
    const double lows[2] = {-double(cam.width), -double(cam.height)}, highs[2] = {2.0 * cam.width, 2.0 * cam.height};
    for (int k = 0; k < 2; k++) {
        const double qs[2] = {-delta[size_t(k)], delta[size_t(k)]};
        const double rs[2] = {p0[size_t(k)] - lows[k], highs[k] - p0[size_t(k)]};
        for (int j = 0; j < 2; j++) {
            const double q = qs[j], r = rs[j];
            if (q == 0.0) {
                if (r < 0.0) return std::nullopt;
            } else if (q < 0.0) {
                t0 = std::max(t0, r / q);
            } else {
                t1 = std::min(t1, r / q);
            }
        }
    }
    if (t0 > t1) return std::nullopt;
    return std::pair<V2, V2>{{p0[0] + t0 * delta[0], p0[1] + t0 * delta[1]}, {p0[0] + t1 * delta[0], p0[1] + t1 * delta[1]}};
}

// ---- the planes
std::vector<Quad> plane_quads(const V3& lo, const V3& hi, const V3& pos, std::array<bool, 3> shown) {
    bool inside[3];
    for (int a = 0; a < 3; a++)
        inside[a] = shown[size_t(a)] && lo[size_t(a)] <= pos[size_t(a)] && pos[size_t(a)] <= hi[size_t(a)];
    std::vector<Quad> out;
    for (int a = 0; a < 3; a++) {
        if (!inside[a]) continue;
        const auto r = rest_axes(a);
        std::array<std::vector<double>, 2> cuts;
        for (int j = 0; j < 2; j++) {
            const size_t R = size_t(r[size_t(j)]);
            cuts[size_t(j)].push_back(lo[R]);
            if (inside[R] && lo[R] < pos[R] && pos[R] < hi[R]) cuts[size_t(j)].push_back(pos[R]);
            cuts[size_t(j)].push_back(hi[R]);
        }
        for (size_t i = 0; i + 1 < cuts[0].size(); i++)
            for (size_t j = 0; j + 1 < cuts[1].size(); j++) {
                const double u0 = cuts[0][i], u1 = cuts[0][i + 1], v0 = cuts[1][j], v1 = cuts[1][j + 1];
                Quad q;
                q.axis = a;
                const double us[4] = {u0, u1, u1, u0}, vs[4] = {v0, v0, v1, v1};
                for (int c = 0; c < 4; c++) {
                    q.corners[size_t(c)][size_t(a)] = pos[size_t(a)];
                    q.corners[size_t(c)][size_t(r[0])] = us[c];
                    q.corners[size_t(c)][size_t(r[1])] = vs[c];
                }
                q.u = {u0, u1}, q.v = {v0, v1};
                out.push_back(q);
            }
    }
    return out;
}

std::vector<Painted> paint_order(const std::vector<Quad>& quads, const std::vector<V3>& centres, const Camera& cam,
                                 const V3& pos, const V3& lo, const V3& hi) {
    std::set<int> drawn;
    for (const Quad& q : quads) drawn.insert(q.axis);
    std::vector<int> splits;
    for (int a = 0; a < 3; a++)
        if (drawn.count(a) && lo[size_t(a)] < pos[size_t(a)] && pos[size_t(a)] < hi[size_t(a)]) splits.push_back(a);
    std::array<int, 3> viewer{};
    for (int a : splits) viewer[size_t(a)] = cam.facing(a, pos[size_t(a)]);
    auto side = [&](const V3& x, int a) { return (x[size_t(a)] - pos[size_t(a)]) * viewer[size_t(a)] > 0 ? 2 : 0; };
    struct Key {
        std::vector<int> sides;
        double depth;
        Painted what;                        // Python's sort compares ('quad', i) < ('sphere', k) last
    };
    std::vector<Key> keys;
    for (size_t i = 0; i < quads.size(); i++) {
        V3 mid{0, 0, 0};
        for (const V3& c : quads[i].corners) mid = add(mid, c);
        mid = mul(mid, 0.25);
        const double d = cam.project(mid).second;
        Key k;
        for (int a : splits) k.sides.push_back(a == quads[i].axis ? 1 : side(mid, a));
        k.depth = -d;
        k.what = {false, int(i)};
        keys.push_back(k);
    }
    for (size_t j = 0; j < centres.size(); j++) {
        const double d = cam.project(centres[j]).second;
        Key k;
        for (int a : splits) k.sides.push_back(side(centres[j], a));
        k.depth = -d;
        k.what = {true, int(j)};
        keys.push_back(k);
    }
    std::stable_sort(keys.begin(), keys.end(), [](const Key& x, const Key& y) {
        if (x.sides != y.sides) return x.sides < y.sides;
        if (x.depth != y.depth) return x.depth < y.depth;
        if (x.what.sphere != y.what.sphere) return !x.what.sphere;     // 'quad' < 'sphere'
        return x.what.index < y.what.index;
    });
    std::vector<Painted> out;
    for (const Key& k : keys) out.push_back(k.what);
    return out;
}

std::array<double, 6> texture_map(int axis, double pos, V2 lo2, V2 hi2, int width, int height, const Camera& cam) {
    const auto r = rest_axes(axis);
    std::array<V3, 3> p{};
    const double us[3] = {lo2[0], hi2[0], lo2[0]}, vs[3] = {hi2[1], hi2[1], lo2[1]};
    std::array<V2, 3> xy{};
    for (int i = 0; i < 3; i++) {
        p[size_t(i)][size_t(axis)] = pos;
        p[size_t(i)][size_t(r[0])] = us[i];
        p[size_t(i)][size_t(r[1])] = vs[i];
        xy[size_t(i)] = cam.project(p[size_t(i)]).first;
    }
    const V2 ex{(xy[1][0] - xy[0][0]) / width, (xy[1][1] - xy[0][1]) / width};
    const V2 ey{(xy[2][0] - xy[0][0]) / height, (xy[2][1] - xy[0][1]) / height};
    return {ex[0], ex[1], ey[0], ey[1], xy[0][0], xy[0][1]};
}

T9 plane_transform(const Camera& cam, const V3& origin, const V3& ex, const V3& ey) {
    const P34 P = cam.matrix();
    std::array<double, 9> h{};
    for (int i = 0; i < 3; i++) {
        const size_t I = size_t(i);
        h[I] = P[I][0] * ex[0] + P[I][1] * ex[1] + P[I][2] * ex[2];
        h[3 + I] = P[I][0] * ey[0] + P[I][1] * ey[1] + P[I][2] * ey[2];
        h[6 + I] = P[I][0] * origin[0] + P[I][1] * origin[1] + P[I][2] * origin[2] + P[I][3];
    }
    double mx = 0;
    for (double v : h) mx = std::max(mx, std::abs(v));
    const double w = std::abs(h[8]) > 1e-12 * mx ? std::abs(h[8]) : mx;
    for (double& v : h) v /= w;
    return h;
}

T9 texture_transform(int axis, double pos, V2 lo2, V2 hi2, int width, int height, const Camera& cam) {
    const auto r = rest_axes(axis);
    V3 origin{0, 0, 0}, ex{0, 0, 0}, ey{0, 0, 0};
    origin[size_t(axis)] = pos, origin[size_t(r[0])] = lo2[0], origin[size_t(r[1])] = hi2[1];
    ex[size_t(r[0])] = (hi2[0] - lo2[0]) / width;
    ey[size_t(r[1])] = -(hi2[1] - lo2[1]) / height;
    return plane_transform(cam, origin, ex, ey);
}

std::array<double, 4> texture_rect(const Quad& q, V2 lo2, V2 hi2, int width, int height) {
    const double sx = width / (hi2[0] - lo2[0]), sy = height / (hi2[1] - lo2[1]);
    return {(q.u[0] - lo2[0]) * sx, (hi2[1] - q.v[1]) * sy, (q.u[1] - q.u[0]) * sx, (q.v[1] - q.v[0]) * sy};
}

std::vector<std::array<V2, 2>> segments_on_screen(const std::vector<std::array<V2, 2>>& segs, const T9& t,
                                                  double width, double height) {
    std::vector<std::array<V2, 2>> out;
    if (segs.empty()) return out;
    const auto [m11, m12, m13, m21, m22, m23, m31, m32, m33] = t;
    double wmax = 0;
    for (const auto& s : segs)
        for (const V2& p : s) wmax = std::max(wmax, std::abs(m13 * p[0] + m23 * p[1] + m33));
    const double near = 1e-6 * wmax;
    for (const auto& s : segs) {
        std::array<V2, 2> o{};
        bool ok = true;
        for (int e = 0; e < 2; e++) {
            const V2& p = s[size_t(e)];
            const double w = m13 * p[0] + m23 * p[1] + m33;
            const double X = (m11 * p[0] + m21 * p[1] + m31) / w, Y = (m12 * p[0] + m22 * p[1] + m32) / w;
            if (!(w > near && X >= -width && X <= 2.0 * width && Y >= -height && Y <= 2.0 * height)) ok = false;
            o[size_t(e)] = {X, Y};
        }
        if (ok) out.push_back(o);
    }
    return out;
}

std::vector<V2> screen_polygon(const T9& t, const std::array<double, 4>& rect, double width, double height) {
    const auto [m11, m12, m13, m21, m22, m23, m31, m32, m33] = t;
    const auto [x, y, w, h] = rect;
    const double cs[4][2] = {{x, y}, {x + w, y}, {x + w, y + h}, {x, y + h}};
    std::vector<V3> P;
    double wmax = 0;
    for (const auto& c : cs) {
        P.push_back({m11 * c[0] + m21 * c[1] + m31, m12 * c[0] + m22 * c[1] + m32, m13 * c[0] + m23 * c[1] + m33});
        wmax = std::max(wmax, std::abs(P.back()[2]));
    }
    const double near = 1e-9 * wmax;
    if (!(near > 0.0)) return {};
    const double sides[5][4] = {{0, 0, 1, -near},
                                {1, 0, width, 0}, {-1, 0, 2.0 * width, 0},
                                {0, 1, height, 0}, {0, -1, 2.0 * height, 0}};
    for (const auto& sd : sides) {
        std::vector<double> f;
        for (const V3& p : P) f.push_back(sd[0] * p[0] + sd[1] * p[1] + sd[2] * p[2] + sd[3]);
        std::vector<V3> kept;
        for (size_t i = 0; i < P.size(); i++) {
            const size_t j = (i + 1) % P.size();
            if (f[i] >= 0.0) kept.push_back(P[i]);
            if ((f[i] >= 0.0) != (f[j] >= 0.0)) kept.push_back(add(P[i], mul(sub(P[j], P[i]), f[i] / (f[i] - f[j]))));
        }
        P = kept;
        if (P.size() < 3) return {};
    }
    std::vector<V2> out;
    for (const V3& p : P) out.push_back({p[0] / p[2], p[1] / p[2]});
    return out;
}

// ---- the voids
M3 sphere_matrix(double r) { return {{{r, 0, 0}, {0, r, 0}, {0, 0, r}}}; }

M3 ellipsoid_matrix(const V3& semi_axes, const M3& d) {
    M3 m{};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) m[size_t(i)][size_t(j)] = d[size_t(j)][size_t(i)] * semi_axes[size_t(j)];
    return m;
}

std::pair<V2, V2> outline_axes(const Camera& cam, const M3& M) {
    // P M (2 x 3): its left singular vectors times the singular values = the eigen-decomposition of (P M)(P M)^T
    const M3 r = cam.R();
    std::array<V3, 2> pm{};
    for (int j = 0; j < 3; j++) {
        double a = 0, b = 0;
        for (int k = 0; k < 3; k++) a += r[0][size_t(k)] * M[size_t(k)][size_t(j)], b += -r[1][size_t(k)] * M[size_t(k)][size_t(j)];
        pm[0][size_t(j)] = cam.scale * a, pm[1][size_t(j)] = cam.scale * b;
    }
    const auto [lam, U] = eigh2(dot(pm[0], pm[0]), dot(pm[0], pm[1]), dot(pm[1], pm[1]));
    const double s1 = std::sqrt(std::max(lam[1], 0.0)), s0 = std::sqrt(std::max(lam[0], 0.0));
    return {{U[0][1] * s1, U[1][1] * s1}, {U[0][0] * s0, U[1][0] * s0}};
}

std::pair<V2, V2> section_axes(const Camera& cam, const V3& A, const V3& B) {
    const V3 t = cam.toward();
    const double ang = std::atan2(-dot(A, t), dot(B, t));
    const double c = std::cos(ang), s = std::sin(ang);
    const M3 r = cam.R();
    auto P = [&](const V3& v) { return V2{cam.scale * dot(r[0], v), -cam.scale * dot(r[1], v)}; };
    return {P(add(mul(A, c), mul(B, s))), P(sub(mul(B, c), mul(A, s)))};
}

Ellipse outline_ellipse(const Camera& cam, const V3& c, const M3& M) {
    if (!cam.perspective) {
        Ellipse e;
        e.x = cam.project(c).first;
        std::tie(e.u, e.v) = outline_axes(cam, M);
        return e;
    }
    // the dual quadric of the ellipsoid, carried to the screen: C = P Qd P^T
    double Qd[4][4] = {};
    const M3 MMt = matmul(M, transpose(M));
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) Qd[i][j] = MMt[size_t(i)][size_t(j)] - c[size_t(i)] * c[size_t(j)];
    for (int i = 0; i < 3; i++) Qd[i][3] = Qd[3][i] = -c[size_t(i)];
    Qd[3][3] = -1.0;
    const P34 P = cam.matrix();
    M3 C{};
    for (int i = 0; i < 3; i++)
        for (int m = 0; m < 3; m++) {
            double s = 0;
            for (int j = 0; j < 4; j++)
                for (int l = 0; l < 4; l++) s += P[size_t(i)][size_t(j)] * Qd[j][l] * P[size_t(m)][size_t(l)];
            C[size_t(i)][size_t(m)] = s;
        }
    const V3 p2{P[2][0], P[2][1], P[2][2]};
    const double w_c = dot(c, p2) + P[2][3];
    V3 mt{0, 0, 0};
    for (int j = 0; j < 3; j++)
        for (int k = 0; k < 3; k++) mt[size_t(j)] += M[size_t(k)][size_t(j)] * p2[size_t(k)];
    const double reach = std::sqrt(dot(mt, mt));
    return ellipse_from_dual(C, w_c - reach > 1e-6 * std::abs(w_c));
}

Ellipse circle_image(const M3& M) {
    const M3 D{{{1, 0, 0}, {0, 1, 0}, {0, 0, -1}}};
    const M3 C = matmul(matmul(M, D), transpose(M));
    const bool ok = M[2][2] - std::hypot(M[2][0], M[2][1]) > 1e-9 * std::abs(M[2][2]);
    return ellipse_from_dual(C, ok);
}

V2 circle_point(const M3& M, double t) {
    const V3 q{std::cos(t), std::sin(t), 1.0};
    const double h0 = dot(M[0], q), h1 = dot(M[1], q), h2 = dot(M[2], q);
    return {h0 / h2, h1 / h2};
}

M3 texture_matrix(const T9& t) { return {{{t[0], t[3], t[6]}, {t[1], t[4], t[7]}, {t[2], t[5], t[8]}}}; }

std::vector<std::optional<Ellipse>> cut_images(const T9& t, const std::vector<Cut>& cuts) {
    std::vector<std::optional<Ellipse>> out;
    const M3 H = texture_matrix(t);
    for (const Cut& c : cuts) {
        const M3 A{{{c.L[0][0], c.L[0][1], c.x}, {c.L[1][0], c.L[1][1], c.y}, {0, 0, 1}}};
        const Ellipse e = circle_image(matmul(H, A));
        if (e.ok() && std::isfinite(e.x[1]) && std::isfinite(e.u[1]) && std::isfinite(e.v[1])) out.push_back(e);
        else out.push_back(std::nullopt);
    }
    return out;
}

Arc section_arc(const Camera& cam, const V3& c, const V3& A, const V3& B) {
    const P34 P = cam.matrix();
    M3 G{};                                  // P (4 x 3: columns A, B, c with 1 below)
    for (int i = 0; i < 3; i++) {
        const auto& p = P[size_t(i)];
        G[size_t(i)][0] = p[0] * A[0] + p[1] * A[1] + p[2] * A[2];
        G[size_t(i)][1] = p[0] * B[0] + p[1] * B[1] + p[2] * B[2];
        G[size_t(i)][2] = p[0] * c[0] + p[1] * c[1] + p[2] * c[2] + p[3];
    }
    Arc a;
    a.e = circle_image(G);
    const V3 w = cam.perspective ? sub(cam.eye(), c) : cam.toward();
    const double mid = std::atan2(dot(B, w), dot(A, w));
    const V2 &x = a.e.x, &u = a.e.u, &v = a.e.v;
    const double det = u[0] * v[1] - u[1] * v[0];
    if (!(std::isfinite(det) && std::abs(det) > 1e-12)) return a;
    auto angle = [&](const V2& p) {
        const double dx = p[0] - x[0], dy = p[1] - x[1];
        const double a_ = (dx * v[1] - dy * v[0]) / det, b_ = (u[0] * dy - u[1] * dx) / det;
        return std::atan2(b_, a_);
    };
    auto pmod = [](double z) { const double m = std::fmod(z, 2 * kPi); return m < 0 ? m + 2 * kPi : m; };
    const double s0 = angle(circle_point(G, mid - 0.5 * kPi));
    const double s1 = angle(circle_point(G, mid + 0.5 * kPi));
    const double sm = angle(circle_point(G, mid));
    double sp = pmod(s1 - s0);
    if (!(pmod(sm - s0) <= sp)) sp -= 2 * kPi;
    a.start = s0, a.span = sp;
    return a;
}

std::pair<std::vector<V2>, std::vector<V2>> section_points(const Camera& cam, const V3& c, const V3& A, const V3& B, int n) {
    const V3 w = cam.perspective ? sub(cam.eye(), c) : cam.toward();
    const double mid = std::atan2(dot(B, w), dot(A, w));
    std::vector<V2> near, far;
    for (int i = 0; i < n; i++) {
        const double t = n > 1 ? -0.5 * kPi + kPi * double(i) / double(n - 1) : -0.5 * kPi;
        near.push_back(cam.project(add(c, add(mul(A, std::cos(mid + t)), mul(B, std::sin(mid + t))))).first);
        far.push_back(cam.project(add(c, add(mul(A, std::cos(mid + kPi + t)), mul(B, std::sin(mid + kPi + t))))).first);
    }
    return {near, far};
}

std::optional<int> outline_at(const std::vector<Outline>& outlines, double x, double y) {
    std::optional<std::pair<double, int>> best;
    for (const Outline& o : outlines) {
        const double det = o.u[0] * o.v[1] - o.u[1] * o.v[0];
        if (!(std::abs(det) > 1e-12)) continue;
        const double dx = x - o.cx, dy = y - o.cy;
        const double a = (dx * o.v[1] - dy * o.v[0]) / det, b = (o.u[0] * dy - o.u[1] * dx) / det;
        if (a * a + b * b <= 1.0 && (!best || std::abs(det) < best->first)) best = std::pair<double, int>{std::abs(det), o.row};
    }
    if (!best) return std::nullopt;
    return best->second;
}

std::vector<Cut> plane_cuts(const std::vector<V3>& centres, const std::vector<M3>& Ms, double box, int axis, double pos,
                            V2 lo2, V2 hi2, int width, int height, bool periodic) {
    const auto r = rest_axes(axis);
    const size_t A = size_t(axis), R0 = size_t(r[0]), R1 = size_t(r[1]);
    const double u0 = lo2[0], v0 = lo2[1], u1 = hi2[0], v1 = hi2[1];
    const double sx = width / (u1 - u0), sy = height / (v1 - v0);
    std::vector<double> shifts = periodic && box > 0 ? std::vector<double>{-box, 0.0, box} : std::vector<double>{0.0};
    std::vector<Cut> out;
    for (size_t k = 0; k < centres.size() && k < Ms.size(); k++) {
        const V3& c = centres[k];
        const M3 S = matmul(Ms[k], transpose(Ms[k]));
        double d = pos - c[A];
        if (periodic && box > 0) d -= box * py_round(d / box);
        const double saa = S[A][A];
        if (!(std::isfinite(saa) && saa > 0 && d * d < saa && std::isfinite(c[0]) && std::isfinite(c[1]) && std::isfinite(c[2])))
            continue;
        const double sra[2] = {S[R0][A], S[R1][A]};
        const double mid[2] = {c[R0] + sra[0] * (d / saa), c[R1] + sra[1] * (d / saa)};
        const double f = 1.0 - d * d / saa;
        const double C00 = (S[R0][R0] - sra[0] * sra[0] / saa) * f, C01 = (S[R0][R1] - sra[0] * sra[1] / saa) * f,
                     C11 = (S[R1][R1] - sra[1] * sra[1] / saa) * f;
        const auto [w, V] = eigh2(C00, C01, C11);
        std::array<V2, 2> L{};
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                L[size_t(i)][size_t(j)] = V[size_t(i)][size_t(j)] * std::sqrt(std::max(w[size_t(j)], 0.0)) * (i == 0 ? sx : -sy);
        const double hu = std::sqrt(C00), hv = std::sqrt(C11);
        for (double du : shifts) {
            const double u = mid[0] + du;
            if (u + hu < u0 || u - hu > u1) continue;
            for (double dv : shifts) {
                const double v = mid[1] + dv;
                if (v + hv < v0 || v - hv > v1) continue;
                out.push_back({(u - u0) * sx, (v1 - v) * sy, L, int(k)});
            }
        }
    }
    return out;
}

std::vector<V3> nearest_images(const std::vector<V3>& centres, const V3& ref, double box) {
    std::vector<V3> out = centres;
    if (!(box > 0)) return out;
    for (V3& c : out)
        for (int k = 0; k < 3; k++) c[size_t(k)] -= box * py_round((c[size_t(k)] - ref[size_t(k)]) / box);
    return out;
}

std::vector<bool> in_window(const std::vector<V3>& centres, const std::vector<double>& radii, const V3& lo, const V3& hi) {
    std::vector<bool> out;
    for (size_t i = 0; i < centres.size(); i++) {
        const double r = i < radii.size() && std::isfinite(radii[i]) ? radii[i] : 0.0;
        bool ok = true;
        for (int k = 0; k < 3; k++)
            ok = ok && centres[i][size_t(k)] + r >= lo[size_t(k)] && centres[i][size_t(k)] - r <= hi[size_t(k)];
        out.push_back(ok);
    }
    return out;
}

std::pair<V3, V3> close_up_window(const V3& c, double radius, double cell, double box, double reach) {
    double half = std::max({kCloseUpRadii * radius, kCloseUpMinCells * cell, kCloseUpFit * reach});
    if (box > 0) half = std::min(half, 0.5 * box);
    return {sub(c, {half, half, half}), add(c, {half, half, half})};
}

// ---- the planes' pixels
CellWindow cell_window(const V3& lo, const V3& hi, const V3& origin, const V3& cell, int64_t n) {
    CellWindow w;
    for (int a = 0; a < 3; a++) {
        const size_t A = size_t(a);
        const int64_t i0 = int64_t(std::floor((lo[A] - origin[A]) / cell[A] + 1e-9));
        int64_t i1 = std::max(int64_t(std::ceil((hi[A] - origin[A]) / cell[A] - 1e-9)), i0 + 1);
        i1 = std::min(i1, i0 + n);
        for (int64_t i = i0; i < i1; i++) w.idx[A].push_back(((i % n) + n) % n);
        w.lo[A] = origin[A] + double(i0) * cell[A];
        w.hi[A] = origin[A] + double(i1) * cell[A];
    }
    return w;
}

double plane_position(int64_t index, double origin, double cell, double lo, double hi, double box) {
    (void)lo;
    double p = origin + (double(index) + 0.5) * cell;
    if (box > 0) p += box * std::floor((hi - p) / box);
    return p;
}

int stride_for(int64_t n0, int64_t n1, int64_t limit) {
    const int64_t m = std::max(n0, n1);
    return int(std::max<int64_t>(1, (m + limit - 1) / limit));
}

}  // namespace lamina::view3d
