#include "scene3d.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <unordered_map>

#include "../base/grid.h"
#include "../base/ndfilter.h"
#include "../grids/smooth3d.h"

namespace lamina::explore::scene {

namespace {
constexpr float kFar = 3.0e38f;
uint8_t byte_of(double v) { return uint8_t(std::lround(std::clamp(v, 0.0, 1.0) * 255)); }
void pack_normal(const double n[3], bool glass, uint8_t out[4]) {
    const double l = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    for (int k = 0; k < 3; k++) out[k] = byte_of(0.5 + 0.5 * (l > 0 ? n[k] / l : k == 2 ? 1.0 : 0.0));
    out[3] = glass ? 255 : 0;
}
}  // namespace

int64_t Scene::bytes() const {
    auto of = [](const Mesh& m) { return m.corners.size() * sizeof(Corner) + m.tri.size() * 4; };
    return int64_t(of(mesh) + of(quick) + lines.size() * sizeof(Line) + balls.size() * sizeof(Ball));
}

Rgba rgba(int r, int g, int b, double opacity) { return {uint8_t(r), uint8_t(g), uint8_t(b), byte_of(opacity)}; }

// ------------------------------------------------------------------------------------------------------- building
Builder::Builder(const V3& lo, const V3& hi, const Periodic& box) : lo_(lo), hi_(hi), box_(box) {
    scene.lo = lo, scene.hi = hi;
    for (size_t k = 0; k < 3; k++) size_[k] = hi[k] - lo[k];
}

template <class F>
void Builder::images(const double lo[3], const double hi[3], const F& fn) const {
    int a[3], b[3];
    for (size_t k = 0; k < 3; k++) {
        const double L = box_.side[k];
        a[k] = b[k] = 0;
        if (L > 0) a[k] = int(std::ceil((lo_[k] - hi[k]) / L)), b[k] = int(std::floor((hi_[k] - lo[k]) / L));
        else if (hi[k] < lo_[k] || lo[k] > hi_[k]) return;
    }
    for (int i = a[0]; i <= b[0]; i++)
        for (int j = a[1]; j <= b[1]; j++)
            for (int k = a[2]; k <= b[2]; k++) fn(V3{i * box_.side[0], j * box_.side[1], k * box_.side[2]});
}

void Builder::surface(const std::vector<double>& x, const std::vector<float>& normal, const std::vector<uint32_t>& tri, Rgba colour,
                      bool glass) {
    add(x, normal, tri, [&](uint32_t) -> const Rgba& { return colour; }, glass);
}

void Builder::surface(const std::vector<double>& x, const std::vector<float>& normal, const std::vector<uint32_t>& tri,
                      const std::vector<Rgba>& colours, bool glass) {
    blended_ = true;
    add(x, normal, tri, [&](uint32_t i) -> const Rgba& { return colours[i]; }, glass);
}

template <class C>
void Builder::add(const std::vector<double>& x, const std::vector<float>& normal, const std::vector<uint32_t>& tri, const C& colour_of,
                  bool glass) {
    struct P {
        double x[3], n[3], c[4];
    };
    Mesh& M = scene.mesh;
    constexpr uint32_t kNone = UINT32_MAX;
    std::vector<uint32_t> own(x.size() / 3, kNone);                 // a corner where it is given; its images in 'others'
    std::unordered_map<uint64_t, uint32_t> others;
    auto put = [&](const P& p) {
        Corner c;
        for (size_t k = 0; k < 3; k++) c.x[k] = float(std::clamp(p.x[k], 0.0, size_[k]));
        pack_normal(p.n, glass, c.n);
        for (size_t k = 0; k < 4; k++) c.c[k] = uint8_t(std::lround(p.c[k]));
        M.corners.push_back(c);
        return uint32_t(M.corners.size() - 1);
    };
    std::vector<P> poly, next;
    for (size_t t = 0; t + 2 < tri.size(); t += 3) {
        double p[3][3], lo[3], hi[3];
        int turn[3][3];                                             // each corner's own image, in boxes
        for (size_t j = 0; j < 3; j++)
            for (size_t k = 0; k < 3; k++) {
                p[j][k] = x[3 * size_t(tri[t + j]) + k];
                turn[j][k] = 0;
                if (j && box_.side[k] > 0) {
                    turn[j][k] = int(std::lround((p[0][k] - p[j][k]) / box_.side[k]));
                    p[j][k] += turn[j][k] * box_.side[k];
                }
            }
        for (size_t k = 0; k < 3; k++)
            lo[k] = std::min({p[0][k], p[1][k], p[2][k]}), hi[k] = std::max({p[0][k], p[1][k], p[2][k]});
        images(lo, hi, [&](const V3& s) {
            bool inside = true;
            for (size_t k = 0; k < 3; k++) inside = inside && lo[k] + s[k] >= lo_[k] && hi[k] + s[k] <= hi_[k];
            poly.clear();
            for (size_t j = 0; j < 3; j++) {
                P q;
                for (size_t k = 0; k < 3; k++) {
                    q.x[k] = p[j][k] + s[k] - lo_[k];
                    q.n[k] = normal[3 * size_t(tri[t + j]) + k];
                }
                std::copy_n(colour_of(tri[t + j]).begin(), 4, q.c);
                poly.push_back(q);
            }
            if (inside) {
                for (size_t j = 0; j < 3; j++) {
                    const uint32_t c = tri[t + j];
                    uint64_t key = c;
                    bool moved = false;
                    for (size_t k = 0; k < 3; k++) {
                        const int m = turn[j][k] + (box_.side[k] > 0 ? int(std::lround(s[k] / box_.side[k])) : 0);
                        moved = moved || m != 0;
                        key = key << 8 | uint64_t(m + 128);
                    }
                    uint32_t& at = moved ? others.try_emplace(key, kNone).first->second : own[c];
                    if (at == kNone) at = put(poly[j]);
                    M.tri.push_back(at);
                }
                return;
            }
            for (int side = 0; side < 6 && poly.size() >= 3; side++) {   // cut at the window's faces
                const size_t k = size_t(side / 2);
                const double face = side % 2 ? size_[k] : 0.0, sign = side % 2 ? -1.0 : 1.0;
                next.clear();
                for (size_t i = 0; i < poly.size(); i++) {
                    const P &a = poly[i], &b = poly[(i + 1) % poly.size()];
                    const double da = sign * (a.x[k] - face), db = sign * (b.x[k] - face);
                    if (da >= 0) next.push_back(a);
                    if ((da >= 0) != (db >= 0)) {
                        const double w = da / (da - db);
                        P c;
                        for (size_t z = 0; z < 3; z++) c.x[z] = a.x[z] + w * (b.x[z] - a.x[z]), c.n[z] = a.n[z] + w * (b.n[z] - a.n[z]);
                        for (size_t z = 0; z < 4; z++) c.c[z] = a.c[z] + w * (b.c[z] - a.c[z]);
                        next.push_back(c);
                    }
                }
                poly.swap(next);
            }
            if (poly.size() < 3) return;
            const uint32_t first = uint32_t(M.corners.size());
            for (const P& q : poly) put(q);
            for (uint32_t i = 1; i + 1 < poly.size(); i++) M.tri.insert(M.tri.end(), {first, first + i, first + i + 1});
        });
    }
}

namespace {
struct Ball0 {                                                      // the unit ball: an icosahedron, each face cut in 4^3
    std::vector<double> x;
    std::vector<uint32_t> tri;
    Ball0() {
        const double g = (1 + std::sqrt(5.0)) / 2;
        for (const auto& p : {V3{-1, g, 0}, {1, g, 0}, {-1, -g, 0}, {1, -g, 0}, {0, -1, g}, {0, 1, g}, {0, -1, -g}, {0, 1, -g},
                              {g, 0, -1}, {g, 0, 1}, {-g, 0, -1}, {-g, 0, 1}})
            add(p);
        tri = {0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8,
               3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1};
        for (int cut = 0; cut < 3; cut++) {
            std::vector<uint32_t> finer;
            std::unordered_map<uint64_t, uint32_t> mid;
            auto middle = [&](uint32_t a, uint32_t b) {
                const auto [it, fresh] = mid.try_emplace(uint64_t(std::min(a, b)) << 32 | std::max(a, b), uint32_t(x.size() / 3));
                if (fresh) add({x[3 * a] + x[3 * b], x[3 * a + 1] + x[3 * b + 1], x[3 * a + 2] + x[3 * b + 2]});
                return it->second;
            };
            for (size_t t = 0; t < tri.size(); t += 3) {
                const uint32_t a = tri[t], b = tri[t + 1], c = tri[t + 2], ab = middle(a, b), bc = middle(b, c), ca = middle(c, a);
                finer.insert(finer.end(), {a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca});
            }
            tri.swap(finer);
        }
    }
    void add(const V3& p) {
        const double l = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
        for (double v : p) x.push_back(v / l);
    }
};
}  // namespace

void Builder::sphere(const V3& centre, double r, Rgba colour, bool glass) {
    static const Ball0 unit;
    std::vector<double> x(unit.x.size());
    for (size_t i = 0; i < x.size(); i++) x[i] = centre[i % 3] + r * unit.x[i];
    surface(x, std::vector<float>(unit.x.begin(), unit.x.end()), unit.tri, colour, glass);
}

void Builder::line(const V3& a, const V3& b0, Rgba ca, Rgba cb, double pixels) {
    V3 b = b0;
    double lo[3], hi[3];
    for (size_t k = 0; k < 3; k++) {
        if (box_.side[k] > 0) b[k] += box_.side[k] * std::round((a[k] - b[k]) / box_.side[k]);
        lo[k] = std::min(a[k], b[k]), hi[k] = std::max(a[k], b[k]);
    }
    images(lo, hi, [&](const V3& s) {
        double t0 = 0, t1 = 1;                                      // the part in the window
        for (size_t k = 0; k < 3; k++) {
            const double p = a[k] + s[k] - lo_[k], d = b[k] - a[k];
            if (d == 0) {
                if (p < 0 || p > size_[k]) t1 = -1;
                continue;
            }
            const double u = -p / d, v = (size_[k] - p) / d;
            t0 = std::max(t0, std::min(u, v)), t1 = std::min(t1, std::max(u, v));
        }
        if (!(t0 <= t1)) return;
        Line l;
        for (size_t k = 0; k < 3; k++) {
            const double p = a[k] + s[k] - lo_[k], d = b[k] - a[k];
            l.a[k] = float(p + t0 * d), l.b[k] = float(p + t1 * d);
            l.ca[k] = uint8_t(std::lround(ca[k] + t0 * (double(cb[k]) - ca[k])));
            l.cb[k] = uint8_t(std::lround(ca[k] + t1 * (double(cb[k]) - ca[k])));
        }
        l.ca[3] = l.cb[3] = uint8_t(std::clamp(std::lround(4 * pixels), 1L, 255L));
        scene.lines.push_back(l);
    });
}

void Builder::ball(const V3& centre, double r, Rgba colour) {
    const double p[3] = {centre[0], centre[1], centre[2]};
    images(p, p, [&](const V3& s) {
        Ball b;
        for (size_t k = 0; k < 3; k++) b.x[k] = float(centre[k] + s[k] - lo_[k]);
        b.r = float(r);
        std::copy(colour.begin(), colour.end(), b.c);
        scene.balls.push_back(b);
    });
}

Scene Builder::done(int quick_triangles) {
    if (scene.mesh.triangles() > quick_triangles * 5 / 4) scene.quick = fewer(scene.mesh, quick_triangles, blended_);
    return std::move(scene);
}

Mesh fewer(const Mesh& m, int64_t most, bool blended) {
    float far = 0;
    for (const Corner& c : m.corners) far = std::max({far, c.x[0], c.x[1], c.x[2]});
    Mesh out;
    if (!(far > 0)) return m;
    // the cells' side: the triangles of a surface go with its square
    for (double side = far / 220; side < far; side *= 1.3) {
        out = Mesh();
        std::unordered_map<uint64_t, uint32_t> at;
        struct Sum {
            double x[3] = {0, 0, 0}, n[3] = {0, 0, 0}, c[4] = {0, 0, 0, 0};
            int64_t k = 0;
        };
        std::vector<Sum> sums;
        std::vector<uint32_t> to(m.corners.size());
        for (size_t i = 0; i < m.corners.size(); i++) {
            const Corner& c = m.corners[i];
            uint64_t key = c.n[3] ? 1 : 0;                          // (glass and sheets kept apart, and their colours)
            for (size_t k = 0; k < 3; k++) key = key << 11 | uint64_t(c.x[k] / side);
            if (!blended) key = key << 12 | uint64_t(c.c[0] >> 4) << 8 | uint64_t(c.c[1] >> 4) << 4 | uint64_t(c.c[2] >> 4);
            const auto [it, fresh] = at.try_emplace(key, uint32_t(sums.size()));
            if (fresh) sums.emplace_back();
            Sum& s = sums[to[i] = it->second];
            double n[3], same = 0;
            for (size_t k = 0; k < 3; k++) n[k] = c.n[k] / 127.5 - 1, same += n[k] * s.n[k];
            for (size_t k = 0; k < 3; k++) s.x[k] += c.x[k], s.n[k] += same < 0 ? -n[k] : n[k];
            for (size_t k = 0; k < 4; k++) s.c[k] += c.c[k];
            s.k++;
        }
        for (size_t t = 0; t < m.tri.size(); t += 3) {
            const uint32_t a = to[m.tri[t]], b = to[m.tri[t + 1]], c = to[m.tri[t + 2]];
            if (a != b && b != c && c != a) out.tri.insert(out.tri.end(), {a, b, c});
        }
        if (out.triangles() > most) continue;
        out.corners.resize(sums.size());
        std::vector<uint8_t> glass(sums.size(), 0);
        for (size_t i = 0; i < m.corners.size(); i++) glass[to[i]] = m.corners[i].n[3];
        for (size_t i = 0; i < sums.size(); i++) {
            Corner& c = out.corners[i];
            for (size_t k = 0; k < 3; k++) c.x[k] = float(sums[i].x[k] / double(sums[i].k));
            pack_normal(sums[i].n, glass[i] != 0, c.n);
            for (size_t k = 0; k < 4; k++) c.c[k] = uint8_t(std::lround(sums[i].c[k] / double(sums[i].k)));
        }
        return out;
    }
    return out;
}

// ------------------------------------------------------------------------------------------------- values and surfaces
V3 Values::cell() const {
    V3 c;
    for (size_t k = 0; k < 3; k++) c[k] = (hi[k] - lo[k]) / double(std::max<int64_t>(1, shape[k]));
    return c;
}

double Values::at(const V3& x) const {
    const V3 h = cell();
    int64_t i[3][2];
    double w[3];
    for (size_t k = 0; k < 3; k++) {
        const double u = (x[k] - lo[k]) / h[k] - 0.5, f = std::floor(u);
        w[k] = u - f;
        for (int e = 0; e < 2; e++) {
            int64_t j = int64_t(f) + e;
            if (periodic) j = ((j % shape[k]) + shape[k]) % shape[k];
            else j = std::clamp<int64_t>(j, 0, shape[k] - 1);
            i[k][e] = j;
        }
    }
    double s = 0;
    for (int z = 0; z < 8; z++)
        s += (z & 4 ? w[0] : 1 - w[0]) * (z & 2 ? w[1] : 1 - w[1]) * (z & 1 ? w[2] : 1 - w[2]) *
             v[size_t((i[0][z >> 2] * shape[1] + i[1][z >> 1 & 1]) * shape[2] + i[2][z & 1])];
    return s;
}

void smooth(Values& f, double sigma) {
    const V3 h = f.cell();
    if (!(sigma > 0)) return;
    Grid<float> g;
    g.dim = 3, g.n0 = f.shape[0], g.n1 = f.shape[1], g.n2 = f.shape[2];
    g.v = std::move(f.v);
    gaussian_smooth(g, sigma / h[0], f.periodic ? Edge::wrap : Edge::reflect);   // (the windows' cells are cubes)
    f.v = std::move(g.v);
}

void level_surface(const Values& f, double level, std::vector<double>& x, std::vector<float>& normal, std::vector<uint32_t>& tri, bool alone) {
    auto each = [alone](int64_t n, const std::function<void(int64_t)>& fn) {
        if (!alone) return vol::parallel_for(n, fn);
        for (int64_t i = 0; i < n; i++) fn(i);
    };
    const int64_t n0 = f.shape[0], n1 = f.shape[1], n2 = f.shape[2];
    const V3 h = f.cell();
    x.clear(), normal.clear(), tri.clear();
    if (std::min({n0, n1, n2}) < 2) return;
    auto at = [&](int64_t a, int64_t b, int64_t c) { return size_t((a * n1 + b) * n2 + c); };
    auto next = [](int64_t i, int64_t n) { return i + 1 == n ? 0 : i + 1; };
    auto last = [](int64_t i, int64_t n) { return i == 0 ? n - 1 : i - 1; };
    const int64_t m0 = f.periodic ? n0 : n0 - 1, m1 = f.periodic ? n1 : n1 - 1, m2 = f.periodic ? n2 : n2 - 1;
    // the cells between eight centres, numbered by their lowest: a corner in each that the surface passes
    std::vector<int32_t> id(size_t(n0 * n1 * n2), -1);
    std::vector<std::vector<double>> px(static_cast<size_t>(n0));
    each(m0, [&](int64_t a) {
        auto& out = px[size_t(a)];
        for (int64_t b = 0; b < m1; b++)
            for (int64_t c = 0; c < m2; c++) {
                double v[8];
                int above = 0;
                for (int z = 0; z < 8; z++) {
                    v[z] = double(f.v[at(z & 4 ? next(a, n0) : a, z & 2 ? next(b, n1) : b, z & 1 ? next(c, n2) : c)]) - level;
                    above += v[z] > 0;
                }
                if (above == 0 || above == 8) continue;
                double s[3] = {0, 0, 0};
                int k = 0;
                for (int e = 0; e < 3; e++)
                    for (int z = 0; z < 8; z++) {
                        const int bit = 4 >> e;
                        if (z & bit || (v[z] > 0) == (v[z | bit] > 0)) continue;
                        const double w = v[z] / (v[z] - v[z | bit]);
                        const double p[3] = {double(z >> 2 & 1), double(z >> 1 & 1), double(z & 1)};
                        for (int d = 0; d < 3; d++) s[d] += p[d] + (d == e ? w : 0);
                        k++;
                    }
                id[at(a, b, c)] = int32_t(out.size() / 3);
                const double q[3] = {double(a), double(b), double(c)};
                for (size_t d = 0; d < 3; d++) out.push_back(f.lo[d] + (q[d] + 0.5 + s[d] / k) * h[d]);
            }
    });
    std::vector<int64_t> first(size_t(n0) + 1, 0);
    for (int64_t a = 0; a < n0; a++) first[size_t(a) + 1] = first[size_t(a)] + int64_t(px[size_t(a)].size() / 3);
    x.resize(size_t(3 * first.back())), normal.resize(size_t(3 * first.back()));
    std::vector<std::vector<uint32_t>> pt(static_cast<size_t>(n0));
    each(n0, [&](int64_t a) {
        std::copy(px[size_t(a)].begin(), px[size_t(a)].end(), x.begin() + 3 * first[size_t(a)]);
        for (int64_t i = first[size_t(a)]; i < first[size_t(a) + 1]; i++) {
            const V3 p{x[size_t(3 * i)], x[size_t(3 * i + 1)], x[size_t(3 * i + 2)]};
            double g[3], l = 0;
            for (size_t d = 0; d < 3; d++) {
                V3 u = p, w = p;
                u[d] += h[d], w[d] -= h[d];
                g[d] = (f.at(u) - f.at(w)) / h[d], l += g[d] * g[d];
            }
            l = std::sqrt(l);
            for (size_t d = 0; d < 3; d++) normal[size_t(3 * i) + d] = float(l > 0 ? g[d] / l : 0);
        }
        // each edge between two centres on either side of the level: the four cells around it
        auto cell = [&](int64_t i, int64_t j, int64_t k) { return int64_t(id[at(i, j, k)]) + first[size_t(i)]; };
        auto& out = pt[size_t(a)];
        for (int64_t b = 0; b < n1; b++)
            for (int64_t c = 0; c < n2; c++) {
                const bool here = f.v[at(a, b, c)] > level;
                for (int e = 0; e < 3; e++) {
                    if (!f.periodic) {
                        if ((e == 0 ? a + 1 == n0 : e == 1 ? b + 1 == n1 : c + 1 == n2)) continue;
                        if ((e != 0 && a == 0) || (e != 1 && b == 0) || (e != 2 && c == 0)) continue;
                        if ((e != 0 && a + 1 == n0) || (e != 1 && b + 1 == n1) || (e != 2 && c + 1 == n2)) continue;
                    }
                    if ((f.v[at(e == 0 ? next(a, n0) : a, e == 1 ? next(b, n1) : b, e == 2 ? next(c, n2) : c)] > level) == here) continue;
                    const int64_t a1 = last(a, n0), b1 = last(b, n1), c1 = last(c, n2);
                    int64_t q[4];
                    if (e == 0) q[0] = cell(a, b, c), q[1] = cell(a, b1, c), q[2] = cell(a, b1, c1), q[3] = cell(a, b, c1);
                    else if (e == 1) q[0] = cell(a, b, c), q[1] = cell(a, b, c1), q[2] = cell(a1, b, c1), q[3] = cell(a1, b, c);
                    else q[0] = cell(a, b, c), q[1] = cell(a1, b, c), q[2] = cell(a1, b1, c), q[3] = cell(a, b1, c);
                    if (!here) std::swap(q[1], q[3]);
                    const uint32_t u[4] = {uint32_t(q[0]), uint32_t(q[1]), uint32_t(q[2]), uint32_t(q[3])};
                    out.insert(out.end(), {u[0], u[1], u[2], u[0], u[2], u[3]});
                }
            }
    });
    size_t total = 0;
    for (const auto& t : pt) total += t.size();
    tri.reserve(total);
    for (const auto& t : pt) tri.insert(tri.end(), t.begin(), t.end());
}

// -------------------------------------------------------------------------------------------------------- drawing
View view_of(const view3d::Camera& cam, const Scene& s, int width, int height, const std::array<float, 3>& background) {
    View v{};
    const auto P = cam.matrix();
    const auto R = cam.R();
    const double sx = double(std::max(width, 1)) / cam.width, sy = double(std::max(height, 1)) / cam.height;
    float* rows[3] = {v.X, v.Y, v.W};
    const double by[3] = {sx, sy, 1};
    for (size_t r = 0; r < 3; r++) {
        for (size_t k = 0; k < 3; k++) rows[r][k] = float(by[r] * P[r][k]);
        rows[r][3] = float(by[r] * (P[r][0] * s.lo[0] + P[r][1] * s.lo[1] + P[r][2] * s.lo[2] + P[r][3]));
    }
    // t along the rays: the depth over the target's distance; orthographic: Mpc from the target's plane
    const double d = cam.distance();
    double T[4];
    for (size_t k = 0; k < 3; k++) T[k] = cam.perspective ? P[2][k] / d : -R[2][k];
    T[3] = cam.perspective ? P[2][3] / d : R[2][0] * cam.target[0] + R[2][1] * cam.target[1] + R[2][2] * cam.target[2];
    T[3] += T[0] * s.lo[0] + T[1] * s.lo[1] + T[2] * s.lo[2];
    for (size_t k = 0; k < 4; k++) v.T[k] = float(T[k]);
    const V3 e = cam.perspective ? cam.eye() : V3{0, 0, 0};
    for (size_t k = 0; k < 3; k++) {
        v.q0[k] = float(cam.target[k] - 0.5 * cam.width * R[0][k] / cam.scale + 0.5 * cam.height * R[1][k] / cam.scale - s.lo[k]);
        v.qx[k] = float(R[0][k] / (cam.scale * sx)), v.qy[k] = float(-R[1][k] / (cam.scale * sy));
        v.eye[k] = float(cam.perspective ? e[k] - s.lo[k] : -R[2][k]);
    }
    v.eye[3] = cam.perspective ? 1.f : 0.f;
    // the light: over the viewer's left shoulder
    const double l = std::sqrt(0.35 * 0.35 + 0.55 * 0.55 + 0.75 * 0.75);
    for (size_t k = 0; k < 3; k++) v.light[k] = float((-0.35 * R[0][k] + 0.55 * R[1][k] + 0.75 * R[2][k]) / l);
    v.light[3] = float(1 / cam.scale);
    double t0 = kFar, t1 = -kFar;
    for (const V3& c : view3d::box_corners(s.lo, s.hi)) {
        const double t = T[0] * (c[0] - s.lo[0]) + T[1] * (c[1] - s.lo[1]) + T[2] * (c[2] - s.lo[2]) + T[3];
        t0 = std::min(t0, t), t1 = std::max(t1, t);
    }
    if (cam.perspective) t0 = std::max(t0, 0.0);
    v.fog[0] = float(t0), v.fog[1] = float(std::max(t1, t0 + 1e-6)), v.fog[2] = float(s.fog);
    v.fog[3] = float(1 / (cam.scale * std::min(sx, sy)));
    for (size_t k = 0; k < 3; k++) v.back[k] = background[k];
    v.back[3] = float(s.least_ball / cam.scale);
    return v;
}

namespace {
struct F3 {
    float x, y, z;
};
F3 of(const float* p) { return {p[0], p[1], p[2]}; }
F3 operator-(F3 a, F3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
F3 operator+(F3 a, F3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
F3 operator*(float s, F3 a) { return {s * a.x, s * a.y, s * a.z}; }
float dot(F3 a, F3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
F3 cross(F3 a, F3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
F3 unit(F3 a) {
    const float l = std::sqrt(dot(a, a));
    return l > 1e-20f ? (1 / l) * a : F3{0, 0, 1};
}
float row(const float r[4], F3 p) { return r[0] * p.x + r[1] * p.y + r[2] * p.z + r[3]; }
struct Piece {                                   // one surface on a ray
    float t, r, g, b, a;
};
// the pictures' tiles and the shapes that reach each
struct Tiles {
    static constexpr int kSide = 32;
    int nx, ny;
    std::vector<std::vector<uint32_t>> of;
    Tiles(int w, int h) : nx((w + kSide - 1) / kSide), ny((h + kSide - 1) / kSide), of(size_t(nx) * size_t(ny)) {}
    void put(uint32_t i, float x0, float y0, float x1, float y1) {
        const int a = std::max(0, int(std::floor(x0 / kSide))), b = std::min(nx - 1, int(std::floor(x1 / kSide)));
        const int c = std::max(0, int(std::floor(y0 / kSide))), d = std::min(ny - 1, int(std::floor(y1 / kSide)));
        for (int j = c; j <= d; j++)
            for (int k = a; k <= b; k++) of[size_t(j) * size_t(nx) + size_t(k)].push_back(i);
    }
};
// the volume's level at a place in cells, as raymarch_cpu's
struct Cube {
    const uint8_t* q;
    int64_t m[3];
    bool masked;
    float level(const float P[3], float& g) const {
        int64_t i[3][2];
        float w[3];
        for (int a = 0; a < 3; a++) {
            const float f = P[a] - 0.5f, fl = std::floor(f);
            w[a] = f - fl;
            i[a][0] = std::clamp<int64_t>(int64_t(fl), 0, m[a] - 1), i[a][1] = std::clamp<int64_t>(int64_t(fl) + 1, 0, m[a] - 1);
        }
        float r = 0, gs = 0;
        for (int c = 0; c < 8; c++) {
            const int b0 = c >> 2 & 1, b1 = c >> 1 & 1, b2 = c & 1;
            const float wt = (b0 ? w[0] : 1 - w[0]) * (b1 ? w[1] : 1 - w[1]) * (b2 ? w[2] : 1 - w[2]);
            const uint8_t l = q[(i[0][b0] * m[1] + i[1][b1]) * m[2] + i[2][b2]];
            r += wt * float(l);
            if (l) gs += wt;
        }
        g = masked ? gs : 1.0f;
        return g > 0.002f ? std::clamp(r / g, 0.0f, 255.0f) : 0.0f;
    }
};
}  // namespace

std::vector<float> draw_cpu(const Scene& s, const Volume& v, const vol::MarchParams& p, const View& view, int width, int height,
                            bool quick, int layers, vol::Progress* progress) {
    std::vector<float> out(size_t(width) * size_t(height) * 4, 0.0f);
    const Mesh& M = quick && !s.quick.tri.empty() ? s.quick : s.mesh;
    const bool persp = view.eye[3] > 0.5f;
    const F3 light = of(view.light);
    auto place = [&](F3 a, float& x, float& y, float& w) {
        w = row(view.W, a);
        x = row(view.X, a) / w, y = row(view.Y, a) / w;
        return w > (persp ? 1e-6f : 0.0f);
    };
    Tiles tris(width, height), lines(width, height), balls(width, height);
    for (size_t t = 0; t < M.tri.size(); t += 3) {
        float x0 = kFar, y0 = kFar, x1 = -kFar, y1 = -kFar;
        int behind = 0;
        for (size_t j = 0; j < 3; j++) {
            float x, y, w;
            if (!place(of(M.corners[M.tri[t + j]].x), x, y, w)) {
                behind++;
                continue;
            }
            x0 = std::min(x0, x), x1 = std::max(x1, x), y0 = std::min(y0, y), y1 = std::max(y1, y);
        }
        if (behind == 3) continue;
        if (behind) x0 = y0 = 0, x1 = float(width), y1 = float(height);
        tris.put(uint32_t(t / 3), x0, y0, x1, y1);
    }
    // a shape's reach on the picture: 'r' Mpc at depth w
    const float px = 1 / view.fog[3];            // pixels per Mpc at the target
    auto reach = [&](F3 a, float r, float& x, float& y, float& e) {
        float w;
        if (!place(a, x, y, w)) return false;
        const float t = persp ? row(view.T, a) : 1.f;    // (t is 1 at the target)
        const float near = persp ? t - r * std::sqrt(dot(of(view.T), of(view.T))) : 1.f;   // its side toward the eye
        e = near > 1e-3f ? 1.3f * r * px / near + 2 : 1e6f;
        return true;
    };
    for (size_t i = 0; i < s.lines.size(); i++) {
        const Line& l = s.lines[i];
        const float r = std::max(l.ca[3] * 0.25f * view.light[3], view.fog[3]);
        float x, y, e, x2, y2, e2;
        if (!reach(of(l.a), r, x, y, e) || !reach(of(l.b), r, x2, y2, e2)) continue;
        lines.put(uint32_t(i), std::min(x - e, x2 - e2), std::min(y - e, y2 - e2), std::max(x + e, x2 + e2), std::max(y + e, y2 + e2));
    }
    for (size_t i = 0; i < s.balls.size(); i++) {
        const Ball& b = s.balls[i];
        float x, y, e;
        if (!reach(of(b.x), std::max(b.r, view.back[3]) * (b.c[3] ? kGlow : 1.f), x, y, e)) continue;
        balls.put(uint32_t(i), x - e, y - e, x + e, y + e);
    }
    const Cube cube{v.q, {p.shape[0], p.shape[1], p.shape[2]}, p.masked};
    const float m[3] = {float(p.shape[0]), float(p.shape[1]), float(p.shape[2])};
    const float cell[3] = {float(p.cell[0]), float(p.cell[1]), float(p.cell[2])};
    vol::parallel_for(int64_t(tris.of.size()), [&](int64_t tile) {
        std::vector<Piece> found;
        const int cx = int(tile % tris.nx) * Tiles::kSide, cy = int(tile / tris.nx) * Tiles::kSide;
        for (int py = cy; py < std::min(height, cy + Tiles::kSide); py++)
            for (int pxl = cx; pxl < std::min(width, cx + Tiles::kSide); pxl++) {
                const float X = float(pxl) + 0.5f, Y = float(py) + 0.5f;
                const F3 Q = of(view.q0) + X * of(view.qx) + Y * of(view.qy);
                const F3 O = persp ? of(view.eye) : Q, D = persp ? Q - of(view.eye) : of(view.eye);
                const float len = std::sqrt(dot(D, D));
                const F3 d = (1 / len) * D;
                auto fogged = [&](float t, float c[3]) {
                    const float k = view.fog[2] * std::clamp((t - view.fog[0]) / (view.fog[1] - view.fog[0]), 0.f, 1.f);
                    for (int i = 0; i < 3; i++) c[i] += k * (view.back[i] - c[i]);
                };
                // 1. what is solid: the nearest line or ball, then the balls' glow before it
                float to = kFar, solid[4] = {0, 0, 0, 0};
                for (uint32_t i : lines.of[size_t(tile)]) {
                    const Line& l = s.lines[i];
                    const F3 a = of(l.a), ba = of(l.b) - a, oa = O - a;
                    const float bb = dot(ba, ba), bd = dot(ba, d), bo = dot(ba, oa), od = dot(d, oa), den = bb - bd * bd;
                    const float w = den > 1e-12f * std::max(bb, 1e-30f) ? std::clamp((bo - bd * od) / den, 0.f, 1.f) : 0.f;
                    const float along = w * bd - od;     // the ray's nearest point to the line's axis
                    if (persp && along <= 0) continue;
                    const F3 off = O + along * d - (a + w * ba);
                    const float size = persp ? view.fog[3] * along / len : view.fog[3];
                    const float r = std::max(l.ca[3] * 0.25f * view.light[3], 0.5f * size), off2 = dot(off, off);
                    if (off2 >= r * r) continue;
                    const float z = std::sqrt(1 - off2 / (r * r)), t = (along - r * z) / len;
                    if (t >= to) continue;
                    to = t;
                    float c[3];
                    for (int k = 0; k < 3; k++) c[k] = (float(l.ca[k]) + w * (float(l.cb[k]) - float(l.ca[k]))) / 255.f * (0.45f + 0.55f * z);
                    fogged(t, c);
                    solid[0] = c[0], solid[1] = c[1], solid[2] = c[2], solid[3] = 1;
                }
                for (uint32_t i : balls.of[size_t(tile)]) {
                    const Ball& b = s.balls[i];
                    const F3 oc = O - of(b.x);
                    const float r = std::max(b.r, view.back[3]), h = dot(oc, d);
                    const F3 off = oc - h * d;           // (from the centre to the ray: exact far from the eye too)
                    const float deep = r * r - dot(off, off);
                    if (deep <= 0) continue;
                    const float along = -h - std::sqrt(deep), t = along / len;
                    if ((persp && along <= 0) || t >= to) continue;
                    to = t;
                    const F3 n = (1 / r) * (off - std::sqrt(deep) * d);
                    const float nl = std::max(0.f, dot(n, light)), lit = 0.35f + 0.65f * nl, shine = 0.35f * std::pow(nl, 50.f);
                    float c[3];
                    for (int k = 0; k < 3; k++) c[k] = std::min(1.f, float(b.c[k]) / 255.f * lit + shine);
                    fogged(t, c);
                    solid[0] = c[0], solid[1] = c[1], solid[2] = c[2], solid[3] = 1;
                }
                for (uint32_t i : balls.of[size_t(tile)]) {
                    const Ball& b = s.balls[i];
                    if (!b.c[3]) continue;
                    const F3 oc = O - of(b.x);
                    const float r = std::max(b.r, view.back[3]) * kGlow, h = dot(oc, d);
                    const F3 off = oc - h * d;
                    const float r2 = dot(off, off) / (r * r), t = -h / len;
                    if ((persp && h >= 0) || t >= to || r2 >= 1) continue;
                    const float a = float(b.c[3]) / 255.f * (std::exp(-4.5f * r2) - 0.011109f);
                    float c[3] = {float(b.c[0]) / 255.f, float(b.c[1]) / 255.f, float(b.c[2]) / 255.f};
                    fogged(t, c);
                    for (int k = 0; k < 3; k++) solid[k] = c[k] * a + solid[k] * (1 - a);
                    solid[3] = a + solid[3] * (1 - a);
                }
                // 2. the surfaces before it, nearest first
                found.clear();
                for (uint32_t i : tris.of[size_t(tile)]) {
                    const Corner *a = &M.corners[M.tri[3 * size_t(i)]], *b = &M.corners[M.tri[3 * size_t(i) + 1]],
                                 *c = &M.corners[M.tri[3 * size_t(i) + 2]];
                    const F3 e1 = of(b->x) - of(a->x), e2 = of(c->x) - of(a->x), h = cross(D, e2);
                    const float det = dot(e1, h);
                    if (det == 0) continue;
                    const float inv = 1 / det;
                    const F3 o = O - of(a->x);
                    const float u = inv * dot(o, h);
                    if (u < 0 || u > 1) continue;
                    const F3 q = cross(o, e1);
                    const float w = inv * dot(D, q);
                    if (w < 0 || u + w > 1) continue;
                    const float t = inv * dot(e2, q);
                    if (t >= to || (persp && t <= 0)) continue;
                    auto mix = [&](float x, float y, float z) { return (1 - u - w) * x + u * y + w * z; };
                    const F3 n = unit({mix(a->n[0], b->n[0], c->n[0]) / 127.5f - 1, mix(a->n[1], b->n[1], c->n[1]) / 127.5f - 1,
                                       mix(a->n[2], b->n[2], c->n[2]) / 127.5f - 1});
                    Piece f{t, 0, 0, 0, mix(a->c[3], b->c[3], c->c[3]) / 255.f};
                    float col[3];
                    for (int k = 0; k < 3; k++) col[k] = mix(a->c[k], b->c[k], c->c[k]) / 255.f;
                    const float nv = std::min(1.f, std::fabs(dot(n, d))), nl = std::fabs(dot(n, light)), edge = 1 - nv;
                    if (a->n[3] > 127) {
                        f.a *= 0.10f + 0.90f * std::pow(edge, 2.2f);
                    } else {
                        const float lit = 0.30f + 0.70f * nl, shine = 0.18f * std::pow(nl, 40.f);
                        for (float& k : col) k = std::min(1.f, k * lit + shine);
                        f.a = std::min(0.98f, f.a * (1 + 1.6f * edge * edge * edge));
                    }
                    fogged(t, col);
                    f.r = col[0], f.g = col[1], f.b = col[2];
                    found.push_back(f);
                }
                std::sort(found.begin(), found.end(), [](const Piece& a, const Piece& b) { return a.t < b.t; });
                if (layers > 0 && int(found.size()) > layers) found.resize(size_t(layers));
                float acc[4] = {0, 0, 0, 0};
                size_t at = 0;
                auto surfaces_to = [&](float t) {
                    for (; at < found.size() && found[at].t < t; at++) {
                        const Piece& f = found[at];
                        const float keep = (1 - acc[3]) * f.a;
                        acc[0] += keep * f.r, acc[1] += keep * f.g, acc[2] += keep * f.b, acc[3] += keep;
                    }
                };
                // 3. the volume, marched as raymarch_cpu, its samples between the surfaces
                if (v.q) {
                    float o[3] = {O.x / cell[0], O.y / cell[1], O.z / cell[2]}, r[3] = {D.x / cell[0], D.y / cell[1], D.z / cell[2]};
                    float t0 = persp ? 0.f : -kFar, t1 = to;
                    bool miss = false;
                    for (int b = 0; b < 3; b++) {
                        if (std::abs(r[b]) < 1e-30f) {
                            miss = miss || o[b] < 0 || o[b] > m[b];
                            continue;
                        }
                        const float u = -o[b] / r[b], w = (m[b] - o[b]) / r[b];
                        t0 = std::max(t0, std::min(u, w)), t1 = std::min(t1, std::max(u, w));
                    }
                    const float dt = float(p.step) / len, B = float(p.B), k = float(p.k);
                    const float jit = p.jitter ? float(vol::march_hash(uint32_t(pxl), uint32_t(py)) >> 8) * (1.0f / 16777216.0f) : 0.f;
                    const auto& T = v.table->rgba;
                    const auto& occ = *v.occ;
                    int64_t cur[3] = {-1, -1, -1};
                    const int n0 = miss || !(t0 < t1) ? 1 : int(std::ceil(t0 / dt - jit)), n1 = miss || !(t0 < t1) ? 0 : int(std::floor(t1 / dt - jit));
                    for (int n = n0; n <= n1; ++n) {
                        const float t = (float(n) + jit) * dt;
                        const float P[3] = {o[0] + t * r[0], o[1] + t * r[1], o[2] + t * r[2]};
                        int64_t b[3];
                        for (int a = 0; a < 3; a++) b[a] = std::clamp<int64_t>(int64_t(std::floor(P[a] / B)), 0, p.nb[size_t(a)] - 1);
                        if (b[0] != cur[0] || b[1] != cur[1] || b[2] != cur[2]) {
                            std::copy(b, b + 3, cur);
                            const size_t e = size_t((b[0] * p.nb[1] + b[1]) * p.nb[2] + b[2]) * 2;
                            const float mx = float(occ[e]), mn = float(occ[e + 1]);
                            if (mx < 0.5f || (mn >= float(p.c0) - 0.5f && mx <= float(p.c1) + 0.5f)) {
                                float tx = kFar;
                                for (int a = 0; a < 3; a++) {
                                    if (std::abs(r[a]) <= 1e-30f) continue;
                                    const float face = r[a] > 0 ? std::min(float(b[a] + 1) * B, m[a]) : float(b[a]) * B;
                                    tx = std::min(tx, (face - o[a]) / r[a]);
                                }
                                n = std::max(n + 1, int(std::ceil(std::min(tx, t1 + dt) / dt - jit))) - 1;
                                continue;
                            }
                        }
                        float g;
                        const float lv = cube.level(P, g);
                        if (g <= 0.002f) continue;
                        const int i0 = int(lv), i1 = std::min(i0 + 1, 255);
                        const float f = lv - float(i0);
                        float e[4];
                        for (size_t c = 0; c < 4; c++) e[c] = T[size_t(i0)][c] + f * (T[size_t(i1)][c] - T[size_t(i0)][c]);
                        if (e[3] <= 0) continue;
                        const float a = e[3] >= 1 ? 1.f : 1 - std::pow(1 - e[3], k);
                        float sh = 1;
                        if (p.shade) {
                            float gr[3], gg;
                            for (int ax = 0; ax < 3; ax++) {
                                float hi[3] = {P[0], P[1], P[2]}, lo[3] = {P[0], P[1], P[2]};
                                hi[ax] += 1, lo[ax] -= 1;
                                gr[ax] = (cube.level(hi, gg) - cube.level(lo, gg)) / cell[ax];
                            }
                            const float gl = std::sqrt(gr[0] * gr[0] + gr[1] * gr[1] + gr[2] * gr[2]);
                            if (gl > 1e-6f) sh = 0.35f + 0.65f * std::abs((gr[0] * d.x + gr[1] * d.y + gr[2] * d.z) / gl);
                        }
                        surfaces_to(t);
                        float c[3] = {e[0] * sh, e[1] * sh, e[2] * sh};
                        fogged(t, c);
                        const float keep = (1 - acc[3]) * a * g;
                        for (int i = 0; i < 3; i++) acc[i] += keep * c[i];
                        acc[3] += keep;
                    }
                }
                surfaces_to(kFar);
                float* o = &out[(size_t(py) * size_t(width) + size_t(pxl)) * 4];
                for (int k = 0; k < 4; k++) o[k] = acc[k] + (1 - acc[3]) * solid[k];
            }
    }, progress, true);
    return out;
}

}  // namespace lamina::explore::scene
