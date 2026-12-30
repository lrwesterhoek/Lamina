#include "void_scene.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

#include "../base/util.h"
#include "explore_flow.h"
#include "explore_view.h"

namespace lamina::explore::presets {

namespace {
using shapes::By;
using vol::Progress;

constexpr size_t kMostVoids = 50, kMostExpanding = 20;    // in the whole box
constexpr size_t kLeastFaces = 24;                        // of the table's cells between two voids that are neighbours
constexpr double kArrow = 0.7;                            // an arrow of the usual speed: of its void's radius
constexpr double kLeastArrow = 0.12;                      // ... a shorter one is left out
constexpr size_t kDarkest = 70;                           // of a colour map: its darker part would not stand out from the view
using Rgb = std::array<uint8_t, 3>;
constexpr Rgb kChosen{255, 140, 26}, kBehind{255, 222, 92}, kWall{255, 255, 255}, kGlass{150, 205, 255}, kOut{255, 243, 205}, kIn{255, 92, 120};
constexpr std::array<Rgb, bodies::kColours> kColour{{{70, 150, 235}, {60, 200, 190}, {150, 120, 235}, {80, 200, 110}, {225, 95, 170}, {190, 210, 60}}};

void stage(Progress* p, const char* what) {
    if (!p) return;
    p->set_stage(what);
    p->done = 0, p->total = 0;
}
void check(Progress* p) {
    if (p && p->cancel.load()) throw vol::Cancelled();
}
scene::Rgba rgba(const Rgb& c, double opacity) { return scene::rgba(c[0], c[1], c[2], opacity); }

// those that reach into the window at any image, but for the one chosen (first)
std::vector<int64_t> about(const Request& q, const shapes::Shapes& s) {
    std::vector<int64_t> rows = largest_shapes(q, s, s.size());
    const auto far = [&](int64_t k) {
        if (k == q.row) return false;
        for (size_t a = 0; a < 3; a++) {
            const double half = 0.5 * (q.hi[a] - q.lo[a]), d = q.voids->centres[size_t(k)][a] - 0.5 * (q.lo[a] + q.hi[a]);
            if (std::fabs(d - s.box * std::nearbyint(d / s.box)) > half + 2 * s.radius[size_t(k)]) return true;
        }
        return false;
    };
    std::erase_if(rows, far);
    return rows;
}

// a straight arrow, its head a cone
void arrow(scene::Builder& b, const V3& from, const V3& to, double head, const Rgb& c) {
    V3 d;
    double length = 0;
    for (size_t a = 0; a < 3; a++) d[a] = to[a] - from[a], length += d[a] * d[a];
    length = std::sqrt(length);
    if (!(length > 0)) return;
    for (double& x : d) x /= length;
    head = std::min(head, 0.7 * length);
    const size_t least = size_t(std::min_element(d.begin(), d.end(), [](double x, double y) { return std::fabs(x) < std::fabs(y); }) - d.begin());
    V3 u{0, 0, 0}, v, foot;
    u[least] = 1;
    const double along = d[least];
    double n = 0;
    for (size_t a = 0; a < 3; a++) u[a] -= along * d[a], n += u[a] * u[a];
    for (double& x : u) x /= std::sqrt(n);
    for (size_t a = 0; a < 3; a++) v[a] = d[(a + 1) % 3] * u[(a + 2) % 3] - d[(a + 2) % 3] * u[(a + 1) % 3], foot[a] = to[a] - head * d[a];
    b.line(from, foot, rgba(c, 1), rgba(c, 1), 2);
    constexpr uint32_t kSides = 16;
    const double wide = 0.38 * head;
    std::vector<double> x;
    std::vector<float> normal;
    std::vector<uint32_t> tri;
    const auto put = [&](const V3& at, const V3& out) {
        for (size_t a = 0; a < 3; a++) x.push_back(at[a]), normal.push_back(float(out[a]));
    };
    for (uint32_t i = 0; i < kSides; i++) {              // its side: a corner at the foot and one at the tip each
        const double t = 2 * M_PI * i / kSides, cos = std::cos(t), sin = std::sin(t), slope = 1 / std::hypot(1.0, wide / head);
        V3 at, out;
        for (size_t a = 0; a < 3; a++) {
            const double r = cos * u[a] + sin * v[a];
            at[a] = foot[a] + wide * r, out[a] = slope * (r + wide / head * d[a]);
        }
        put(at, out), put(to, out);
    }
    for (uint32_t i = 0; i < kSides; i++) {
        const uint32_t j = (i + 1) % kSides;
        tri.insert(tri.end(), {2 * i, 2 * j, 2 * i + 1});
    }
    const uint32_t first = uint32_t(x.size() / 3);       // its foot
    for (uint32_t i = 0; i < kSides; i++) {
        const V3 at{x[6 * i], x[6 * i + 1], x[6 * i + 2]};
        put(at, {-d[0], -d[1], -d[2]});
        if (i > 1) tri.insert(tri.end(), {first, first + i, first + i - 1});
    }
    b.surface(x, normal, tri, rgba(c, 1));
}

// along the directions each void's matter stretches and shrinks in, as long as it is fast at the void's edge
void add_arrows(scene::Builder& b, const Request& q, const shapes::Shapes& s, const std::vector<int64_t>& rows, Built& r, Progress* progress) {
    stage(progress, "reading the velocity");
    flow::Progress stop;
    if (progress) stop.cancel_too = &progress->cancel;
    const auto g = flow::flow_grid(q.out, &stop);
    check(progress);
    if (!g) throw std::runtime_error("needs the velocity");
    const auto how = shapes::stretching(s, *g);
    struct Axis {
        size_t k;
        V3 along;
        double speed;
    };
    std::vector<Axis> all;
    std::vector<double> fastest;
    for (const int64_t row : rows) {
        const size_t k = size_t(row);
        if (!std::isfinite(how[k][0])) continue;
        const auto [rate, axes] = shapes::principal(how[k]);
        double top = 0;
        for (size_t a = 0; a < 3; a++) {
            all.push_back({k, {axes[3 * a], axes[3 * a + 1], axes[3 * a + 2]}, rate[a] * s.radius[k]});
            top = std::max(top, std::fabs(all.back().speed));
        }
        fastest.push_back(top);
    }
    if (fastest.empty()) throw std::runtime_error("no voids here");
    std::nth_element(fastest.begin(), fastest.begin() + std::ptrdiff_t(fastest.size() / 2), fastest.end());
    const double usual = std::max(fastest[fastest.size() / 2], 1e-9);
    const double head = rows.size() > 1 ? 0.28 : 0.16;   // (of its void's radius)
    bool in = false;
    for (const Axis& e : all) {
        const double radius = s.radius[e.k], length = std::min(std::fabs(e.speed) / usual * kArrow, 1.6) * radius;
        if (length < kLeastArrow * radius) continue;
        in = in || e.speed < 0;
        const V3& c = q.voids->centres[e.k];
        for (const double side : {-1.0, 1.0}) {
            V3 end;
            for (size_t a = 0; a < 3; a++) end[a] = c[a] + side * length * e.along[a];
            if (e.speed > 0) arrow(b, c, end, head * radius, kOut);
            else arrow(b, end, c, head * radius, kIn);
        }
    }
    r.key.push_back({kOut, "Expands"});
    if (in) r.key.push_back({kIn, "Contracts"});
    r.note += (r.note.empty() ? "" : " · ") + std::string("an arrow as long as R: ") + std::to_string(std::lround(usual / kArrow)) + " km/s";
}

// one void and those its basin meets, the one behind its lowest wall apart
void add_neighbours(scene::Builder& b, const Request& q, const shapes::Shapes& s, double cell, Built& r, Progress* progress) {
    const auto meet = bodies::borders(s);
    check(progress);
    const bodies::Border* lowest = nullptr;
    std::vector<int64_t> rows{q.row};
    for (const auto& e : meet) {
        if ((e.a != q.row && e.b != q.row) || size_t(e.faces) < kLeastFaces) continue;
        rows.push_back(e.a == q.row ? e.b : e.a);
        if (!lowest || e.delta < lowest->delta) lowest = &e;
    }
    const int64_t behind = lowest ? lowest->a + lowest->b - q.row : -1;
    stage(progress, "finding the surfaces");
    const auto all = bodies::own_shapes(s, q.voids->centres, rows, cell, progress);
    const Rgb other = kColour[0];
    for (const auto& v : all) {
        const bool own = v.row == q.row;
        b.surface(v.x, v.normal, v.tri, own ? rgba(kChosen, 0.72) : v.row == behind ? rgba(kBehind, 0.42) : rgba(other, 0.22));
    }
    r.key.push_back({kChosen, "Void " + std::to_string(q.row)});
    if (lowest) {
        b.ball(lowest->at, 0.012 * (q.hi[0] - q.lo[0]), rgba(kWall, 0.4));
        r.key.push_back({kBehind, "Behind its lowest wall"}), r.key.push_back({kWall, "Lowest point of the wall"});
    }
    if (rows.size() > 2) r.key.push_back({other, "Other neighbours"});
    r.note = std::to_string(rows.size() - 1) + (rows.size() == 2 ? " neighbour" : " neighbours");
}
}  // namespace

std::shared_ptr<const shapes::Shapes> own_shapes(const Request& q) {
    if (!q.voids || !q.voids->size()) throw std::runtime_error("no voids here");
    if (const std::string why = frame_mismatch(*q.voids, *q.out); !why.empty()) throw std::runtime_error(why);
    const auto s = shapes::shapes(*q.voids, tables::read_tree(q.table));
    if (!s) throw std::runtime_error("no voids here");
    if (q.row >= 0 && !s->has(q.row)) throw std::runtime_error("this void is smaller than the table's cells");
    return s;
}

std::vector<int64_t> largest_shapes(const Request& q, const shapes::Shapes& s, size_t most) {
    std::vector<int64_t> rows;
    for (size_t k = 0; k < s.size(); k++)
        if (s.has(int64_t(k))) rows.push_back(int64_t(k));
    std::stable_sort(rows.begin(), rows.end(), [&](int64_t a, int64_t b) {
        if ((a == q.row) != (b == q.row)) return a == q.row;
        return s.radius[size_t(a)] > s.radius[size_t(b)];
    });
    if (rows.size() > most) rows.resize(most);
    if (rows.empty()) throw std::runtime_error("no voids here");
    return rows;
}

void name_voids(const Request& q, const shapes::Shapes& s, const std::vector<int64_t>& rows, Built& r) {
    for (const int64_t k : rows) r.places.push_back({k, q.voids->centres[size_t(k)], s.radius[size_t(k)]});
    const bool own = q.row >= 0 && rows[0] == q.row;
    const size_t n = rows.size() - (own ? 1 : 0);
    const std::string rest = "the " + (n > 1 ? std::to_string(n) + " " : "") + "largest " + (n > 1 ? own ? "others" : "voids" : own ? "other" : "void");
    r.note = own ? "void " + std::to_string(q.row) + (n ? " and " + rest : "") : rest;
}

void add_glass(scene::Builder& b, const Request& q, const shapes::Shapes& s, const std::vector<int64_t>& rows, const Rgb& colour, double opacity, Progress* progress) {
    stage(progress, "finding the surfaces");
    for (const auto& v : bodies::own_shapes(s, q.voids->centres, rows, s.sigma / 3, progress)) b.surface(v.x, v.normal, v.tri, rgba(colour, opacity), true);
}

void add_voids(scene::Builder& b, const Request& q, Built& r, Progress* progress) {
    stage(progress, "reading the voids");
    const auto s = own_shapes(q);
    r.smoothing = s->sigma;
    check(progress);
    const bool one = q.row >= 0;
    if (q.id == "stretch") {
        const auto rows = one ? about(q, *s) : largest_shapes(q, *s, kMostExpanding);
        if (!one) name_voids(q, *s, rows, r);
        const std::vector<int64_t> own{q.row}, others(rows.begin() + (one ? 1 : 0), rows.end());
        if (one) add_glass(b, q, *s, own, kChosen, 0.8, progress);
        add_glass(b, q, *s, others, kGlass, one ? 0.2 : 0.4, progress);
        add_arrows(b, q, *s, one ? own : rows, r, progress);
        return;
    }
    if (q.id == "bodies" && one) return add_neighbours(b, q, *s, s->sigma / 4, r, progress);
    const auto rows = one ? about(q, *s) : largest_shapes(q, *s, kMostVoids);
    if (!one) name_voids(q, *s, rows, r);
    stage(progress, "finding the surfaces");
    const auto all = bodies::own_shapes(*s, q.voids->centres, rows, s->sigma / (one ? 4 : 3), progress);
    std::vector<Rgb> colour;
    if (q.id == "bodies") {
        for (const int c : bodies::colours(rows, bodies::borders(*s))) colour.push_back(kColour[size_t(c)]);
    } else {
        const By by = q.id == "depths" ? By::depth : By::around;
        const auto values = shapes::values(*q.voids, s.get(), nullptr, by, false, shapes::Edge::half);
        // (one scale for the whole box and each void of it: that of its largest)
        Request box = q;
        box.row = -1;
        const shapes::Scale scale = shapes::scale(by, values, largest_shapes(box, *s, kMostVoids));
        Bar bar{scale.label, scale.lo, scale.hi, false, {}, {}};
        const auto& l = lut(scale.cmap);
        const size_t from = by == By::depth ? kDarkest : 0;
        for (size_t i = 0; i < 256; i++) {
            const size_t at = from + i * (255 - from) / 255;
            bar.colours.push_back({l[3 * at], l[3 * at + 1], l[3 * at + 2]});
        }
        for (const int64_t k : rows)
            colour.push_back(bar.colours[size_t(std::lround(255 * std::clamp((values[size_t(k)] - scale.lo) / (scale.hi - scale.lo), 0.0, 1.0)))]);
        r.bar = std::move(bar);
    }
    for (size_t i = 0; i < all.size(); i++)
        b.surface(all[i].x, all[i].normal, all[i].tri, rgba(colour[i], !one ? 0.55 : all[i].row == q.row ? 0.8 : 0.14));
}

}  // namespace lamina::explore::presets
