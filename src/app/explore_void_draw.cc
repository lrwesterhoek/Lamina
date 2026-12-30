#include "explore_void_draw.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <utility>

#include <QColor>
#include <QFontMetricsF>
#include <QImage>
#include <QPainterPath>
#include <QPen>
#include <QPolygonF>

#include "../analysis/base/json_get.h"
#include "../analysis/explore/explore_contours.h"
#include "../analysis/explore/explore_view.h"
#include "text.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace sh = lamina::explore::shapes;
namespace json = boost::json;

namespace {

constexpr double kArrow = 0.5;                         // the arrows of how the matter moves: of a void's radius, about
constexpr double kLongestKey = 0.12;                   // of the picture's width
constexpr double kSmallest = 0.02;                     // ... a void less wide than this has no arrows
const QColor kOnLight(0x1f, 0x77, 0xd0), kOnDark(0x9a, 0xe2, 0xff), kChosen(0xe8, 0x59, 0x0c);

// a loop's stretches that have 'with' over the edge (or, 'other', that have any other void there)
void add_stretches(QPainterPath& to, const sh::Loop& l, bool shared) {
    const size_t n = l.at.size();
    const auto mine = [&](size_t i) { return shared ? l.with[i] >= 0 : l.with[i] == sh::Loop::kFree; };
    size_t first = 0;
    while (first < n && mine((first + n - 1) % n)) first++;         // (a stretch's start, or a loop that is one whole)
    if (first == n) {
        to.moveTo(l.at[0][0], l.at[0][1]);
        for (size_t i = 1; i < n; i++) to.lineTo(l.at[i][0], l.at[i][1]);
        to.closeSubpath();
        return;
    }
    bool on = false;
    for (size_t k = 0; k < n; k++) {
        const size_t i = (first + k) % n, j = (i + 1) % n;
        if (!mine(i)) {
            on = false;
            continue;
        }
        if (!std::exchange(on, true)) to.moveTo(l.at[i][0], l.at[i][1]);
        to.lineTo(l.at[j][0], l.at[j][1]);
    }
}

VoidShape shape_of(const sh::Piece& p) {
    VoidShape s;
    s.k = p.k, s.middle = QPointF(p.low[0], p.low[1]);
    s.area.setFillRule(Qt::OddEvenFill);
    for (const sh::Loop& l : p.loops) {
        if (l.at.size() < 3) continue;
        s.area.moveTo(l.at[0][0], l.at[0][1]);
        for (size_t i = 1; i < l.at.size(); i++) s.area.lineTo(l.at[i][0], l.at[i][1]);
        s.area.closeSubpath();
        add_stretches(s.line, l, false);
        add_stretches(s.shared, l, true);
    }
    return s;
}

VoidShape shape_of(const ex::Ellipse& e) {
    QPainterPath at;
    at.addEllipse(QPointF(0, 0), e.rx, e.ry);
    QTransform to;
    to.translate(e.x, e.y);
    to.rotate(e.angle);
    VoidShape s;
    s.k = e.k, s.middle = QPointF(e.x, e.y), s.area = to.map(at), s.line = s.area;
    return s;
}

// the largest round number (1, 2 or 5 times a power of ten) up to x
double round_below(double x) {
    if (!(x > 0)) return 0;
    const double p = std::pow(10, std::floor(std::log10(x)));
    return (x >= 5 * p ? 5 : x >= 2 * p ? 2 : 1) * p;
}

}  // namespace

std::vector<double> void_sizes(const ex::VoidCatalogue& c, const sh::Shapes* s, VoidLook::As as) {
    if (!s) return as == VoidLook::As::ellipsoid ? c.drawn.r : c.r_v;                              // (until they are there)
    return as == VoidLook::As::basin ? s->whole : s->radius;
}

std::string size_name(const VoidLook& v) { return v.shapes ? "R" : v.as == VoidLook::As::ellipsoid ? "R_ell" : "R_v"; }

std::vector<double> fitted_scale(const ex::VoidCatalogue& c, const sh::Shapes* s) {
    std::vector<double> f(c.size(), 1.0);
    for (size_t k = 0; s && k < f.size(); k++) f[k] = c.drawn.ok[k] && s->has(int64_t(k)) ? s->radius[k] / c.drawn.r[k] : std::numeric_limits<double>::quiet_NaN();
    return f;
}

ex::Mat3 VoidLook::fit(int64_t k) const {
    ex::Mat3 m = cat->drawn.M[size_t(k)];
    for (double& x : m) x *= fitted[size_t(k)];
    return m;
}

ex::Vec3 VoidLook::semi(int64_t k) const {
    ex::Vec3 a = cat->drawn.semi[size_t(k)];
    for (double& x : a) x *= fitted[size_t(k)];
    return a;
}

std::vector<bool> drawable(const VoidLook& v) {
    const bool fits = v.as == VoidLook::As::ellipsoid;
    if (fits && !v.shapes) return v.cat->shown_ell;
    std::vector<bool> on = v.cat->shown;
    for (size_t k = 0; v.shapes && k < on.size(); k++) on[k] = on[k] && v.shapes->has(int64_t(k)) && (!fits || ex::fits_well(v.cat->drawn, k));
    return on;
}

double least_size(const VoidLook& v, double cut) {
    std::vector<double> r;
    for (const int64_t k : ex::void_rows(drawable(v), v.radius, 0, 0)) r.push_back(v.radius[size_t(k)]);
    std::sort(r.begin(), r.end(), std::greater<>());
    double slices = 0, least = std::numeric_limits<double>::infinity();
    for (const double x : r) {
        if (slices >= cut) break;
        slices += 2 * x / v.cat->box, least = std::floor(2 * x) / 2;
    }
    return least;
}

void VoidLook::prepare() {
    radius = void_sizes(*cat, shapes.get(), as);
    fitted = fitted_scale(*cat, shapes.get());
    value = by == By::none ? std::vector<double>()
                           : sh::values(*cat, shapes.get(), flow.get(), by, as == As::ellipsoid, as == As::basin ? sh::Edge::wall : sh::Edge::half);
    if (by != By::none) scale = sh::scale(by, value, rows);
    per_speed = 0;
    if (arrows != Arrows::flow || !flow) return;
    std::vector<double> fastest;                       // (of the voids drawn, whatever map: the same for every slice)
    for (const int64_t k : rows)
        if (size_t(k) < flow->size() && std::isfinite((*flow)[size_t(k)][0])) {
            const auto [w, _] = sh::principal((*flow)[size_t(k)]);
            fastest.push_back(std::max(std::fabs(w[0]), std::fabs(w[2])));
        }
    if (fastest.empty()) return;
    std::nth_element(fastest.begin(), fastest.begin() + std::ptrdiff_t(fastest.size() / 2), fastest.end());
    if (const double typical = fastest[fastest.size() / 2]; typical > 0) per_speed = kArrow / typical;
}

namespace {
VoidLook look_at(const ex::OutputSet& o, const std::vector<LoneVoid>& voids, std::shared_ptr<const sh::Shapes> only) {
    const double none = std::numeric_limits<double>::quiet_NaN();
    auto c = std::make_shared<ex::VoidCatalogue>();
    VoidLook v;
    for (const LoneVoid& a : voids) {
        const double r = a.radius;
        v.rows.push_back(int64_t(c->centres.size()));
        c->centres.push_back(a.centre), c->delta.push_back(a.delta), c->r_v.push_back(r), c->r_eff.push_back(none);
        c->shown.push_back(true), c->shown_ell.push_back(true);
        c->drawn.ok.push_back(!only), c->drawn.r.push_back(only ? none : r), c->drawn.semi.push_back({r, r, r});
        c->drawn.M.push_back({r, 0, 0, 0, r, 0, 0, 0, r});
    }
    c->box = o.length()[0], c->cell = o.cell(0), c->n_grid = o.n, c->periodic = o.wraps();
    const auto lo = o.lo();
    c->lo.assign(lo.begin(), lo.end());
    v.cat = c, v.as = only ? VoidLook::As::shape : VoidLook::As::ellipsoid, v.shapes = std::move(only);
    return v;
}
}  // namespace

std::shared_ptr<const VoidLook> lone_voids(const ex::OutputSet& o, const std::vector<LoneVoid>& voids, std::shared_ptr<const sh::Shapes> only) {
    if (voids.empty() || (!only && !(voids[0].radius > 0))) return nullptr;
    VoidLook v = look_at(o, voids, std::move(only));
    v.chosen = 0;
    v.prepare();
    return std::make_shared<const VoidLook>(std::move(v));
}

std::shared_ptr<const VoidLook> lone_void(const ex::OutputSet& o, const ex::Vec3& centre, double radius, double delta, std::shared_ptr<const sh::Shapes> only) {
    return lone_voids(o, std::vector<LoneVoid>{LoneVoid{centre, radius, delta}}, std::move(only));
}

std::shared_ptr<const VoidLook> table_voids(const ex::OutputSet& o, std::shared_ptr<const sh::Shapes> all) {
    std::vector<LoneVoid> voids(all->centre.size());
    for (size_t k = 0; k < voids.size(); k++) voids[k] = {all->centre[k], all->radius[k], 2 * all->level[k]};
    VoidLook v = look_at(o, voids, all);
    std::erase_if(v.rows, [&](int64_t k) { return !all->has(k); });
    v.prepare();
    return std::make_shared<const VoidLook>(std::move(v));
}

std::optional<int64_t> VoidsOnMap::at(double x, double y, double reach) const {
    for (const sh::Piece& p : pieces)
        if (sh::inside(p, x, y)) return p.k;
    return ex::outline_pick(x, y, ellipses, marks, reach);
}

std::vector<int64_t> VoidsOnMap::rows() const {
    std::set<int64_t> all;
    for (const VoidShape& s : layer.shapes) all.insert(s.k);
    for (const ex::Mark& m : marks) all.insert(m.k);
    return {all.begin(), all.end()};
}

VoidLayer::Key shade_key(const VoidLook& v) {
    VoidLayer::Key key;
    const auto words = [](double x) { return QString::number(x, 'g', 3).replace('-', QChar(0x2212)); };
    key.label = qs(v.scale.label), key.lo = words(v.scale.lo), key.hi = words(v.scale.hi);
    std::copy_n(ex::lut(v.scale.cmap).begin(), key.lut.size(), key.lut.begin());
    return key;
}

VoidsOnMap voids_on(const VoidLook& v, const SliceGeom& g, bool light) {
    VoidsOnMap out;
    const ex::VoidCatalogue& c = *v.cat;
    ex::VoidSet set = ex::void_set(c, v.rows);
    for (size_t i = 0; i < v.rows.size(); i++) set.M[i] = v.fit(v.rows[i]);
    const ex::Overlay drawn = ex::void_overlay(set, g.axis, g.position, g.rest, g.lo, g.hi, g.n0, g.n1, g.half, c.periodic);
    out.marks = drawn.marks;
    const bool own = v.as != VoidLook::As::ellipsoid;
    if (own && v.shapes) {
        std::vector<bool> on(c.size(), false);
        for (const int64_t k : v.rows) on[size_t(k)] = true;
        out.pieces = sh::cut(*v.shapes, v.as == VoidLook::As::basin ? sh::Edge::wall : sh::Edge::half, on, g.axis, g.position, g.rest, g.lo, g.hi,
                             g.n0, g.n1, v.chosen.value_or(-1));
        for (const sh::Piece& p : out.pieces) out.layer.shapes.push_back(shape_of(p));
    } else if (!own && !v.coming) {
        out.ellipses = drawn.ellipses;
        for (const ex::Ellipse& e : out.ellipses) out.layer.shapes.push_back(shape_of(e));
    }
    VoidLayer& L = out.layer;
    for (VoidShape& s : L.shapes) {
        s.light = light, s.chosen = v.chosen == s.k;
        if (v.by == VoidLook::By::none) continue;
        const auto rgb = sh::colour(v.scale, v.value[size_t(s.k)]);
        s.colour = QColor(rgb[0], rgb[1], rgb[2]);
    }
    for (const ex::Mark& m : out.marks) L.marks.push_back({m.x, m.y, m.own});

    VoidLayer::Key key;
    // the arrows: of the voids drawn that are not too small for them
    const double sx = g.n0 / (g.hi[0] - g.lo[0]), sy = g.n1 / (g.hi[1] - g.lo[1]);
    const auto wide = [&](const VoidShape& s) { return std::max(s.area.boundingRect().width(), s.area.boundingRect().height()) >= kSmallest * g.n0; };
    if (v.arrows == VoidLook::Arrows::axes) {
        std::set<int64_t> with;
        for (const VoidShape& s : L.shapes)
            if (wide(s)) with.insert(s.k);
        for (const ex::Ellipse& e : drawn.ellipses) {
            if (!with.count(e.k) || 2 * e.rx < kSmallest * g.n0) continue;
            const double t = e.angle * M_PI / 180;
            const QPointF m(e.x, e.y), a(e.rx * std::cos(t), e.rx * std::sin(t)), b(-e.ry * std::sin(t), e.ry * std::cos(t));
            L.arrows.push_back({e.k, m - a, m + a, true, light}), L.arrows.push_back({e.k, m - b, m + b, true, light});
        }
    } else if (v.arrows == VoidLook::Arrows::flow && v.flow && v.per_speed > 0) {
        for (const VoidShape& s : L.shapes) {
            const size_t k = size_t(s.k);
            if (!wide(s) || k >= v.flow->size() || !std::isfinite((*v.flow)[k][0]) || !std::isfinite(v.radius[k])) continue;
            const ex::Mat3& T = (*v.flow)[k];
            const size_t r0 = size_t(g.rest[0]), r1 = size_t(g.rest[1]);
            const double a = T[4 * r0], b = 0.5 * (T[3 * r0 + r1] + T[3 * r1 + r0]), d = T[4 * r1];
            const double mean = 0.5 * (a + d), half = std::hypot(0.5 * (a - d), b), turn = 0.5 * std::atan2(2 * b, a - d);
            // from the centre where the map shows it inside this part of the void, else from the emptiest place there
            QPointF from = s.middle;
            for (int i = -1; i <= 1; i++)
                for (int j = -1; j <= 1; j++) {
                    const double box = c.periodic ? c.box : 0;
                    const QPointF at((c.centres[k][r0] + i * box - g.lo[0]) * sx, (g.hi[1] - c.centres[k][r1] - j * box) * sy);
                    if (s.area.contains(at)) from = at;
                }
            for (const auto& [rate, angle] : {std::pair{mean + half, turn}, std::pair{mean - half, turn + M_PI / 2}}) {
                const double len = std::fabs(rate) * v.radius[k] * v.per_speed;                  // Mpc
                const QPointF e(len * std::cos(angle) * sx, -len * std::sin(angle) * sy);
                if (std::hypot(e.x(), e.y()) < 0.004 * g.n0) continue;
                if (rate > 0) L.arrows.push_back({s.k, from - e, from + e, true, light});
                else L.arrows.push_back({s.k, from - e, from, false, light}), L.arrows.push_back({s.k, from + e, from, false, light});
            }
        }
        if (!L.arrows.empty()) {
            const double speed = round_below(kLongestKey * (g.hi[0] - g.lo[0]) / v.per_speed);
            key.speed = speed, key.length = speed * v.per_speed * sx;
        }
    }
    if (v.by != VoidLook::By::none && v.scale.any && !L.shapes.empty()) {
        const VoidLayer::Key shade = shade_key(v);
        key.label = shade.label, key.lo = shade.lo, key.hi = shade.hi, key.lut = shade.lut;
    }
    if (!key.label.isEmpty() || key.speed > 0) L.keys.push_back(std::move(key));
    return out;
}

void one_scale(std::vector<std::shared_ptr<const VoidLook>*> looks) {
    const auto shaded = [](const VoidLook& v) { return v.by != VoidLook::By::none; };
    sh::Scale all;
    double per = std::numeric_limits<double>::infinity();
    bool both = false;                          // (colours about zero for one: for all)
    for (const auto* v : looks) {
        if (const sh::Scale& s = (*v)->scale; shaded(**v) && s.any) {
            const bool zero = s.cmap == "RdBu_r";
            both = both || zero;
            const double lo = all.any ? std::min(all.lo, s.lo) : s.lo, hi = all.any ? std::max(all.hi, s.hi) : s.hi;
            if (!all.any || zero) all = s;
            all.lo = lo, all.hi = hi;
        }
        if ((*v)->per_speed > 0) per = std::min(per, (*v)->per_speed);
    }
    if (both) all.hi = std::max(std::fabs(all.lo), std::fabs(all.hi)), all.lo = -all.hi;
    for (auto* v : looks) {
        const sh::Scale& s = (*v)->scale;
        const bool shade = shaded(**v) && all.any && (s.lo != all.lo || s.hi != all.hi || s.cmap != all.cmap), arrows = (*v)->per_speed > 0 && (*v)->per_speed != per;
        if (!shade && !arrows) continue;
        auto own = std::make_shared<VoidLook>(**v);
        if (shade) own->scale = all;
        if (arrows) own->per_speed = per;
        *v = std::move(own);
    }
}

VoidLayer chosen_void(const VoidLayer& of, int64_t k) {
    VoidLayer out;
    for (const VoidShape& s : of.shapes)
        if (s.k == k) out.shapes.push_back(s), out.shapes.back().chosen = true;
    for (const VoidArrow& a : of.arrows)
        if (a.k == k) out.arrows.push_back(a);
    out.fade = !out.shapes.empty();
    return out;
}

void add_tile(VoidLayer& to, VoidLayer tile, const QRectF& at) {
    const QPointF by = at.topLeft();
    for (VoidShape& s : tile.shapes) {
        s.area.translate(by), s.line.translate(by), s.shared.translate(by);
        s.middle += by, s.clip = at;
        to.shapes.push_back(std::move(s));
    }
    for (VoidArrow& a : tile.arrows) a.from += by, a.to += by, a.clip = at, to.arrows.push_back(a);
    for (VoidLayer::Dot& d : tile.marks) d.x += by.x(), d.y += by.y(), d.clip = at, to.marks.push_back(d);
    // (what the shading is once, on the first; how long an arrow is on each)
    for (VoidLayer::Key& k : tile.keys) {
        if (std::any_of(to.keys.begin(), to.keys.end(), [](const auto& x) { return !x.label.isEmpty(); })) k.label.clear();
        k.clip = at;
        if (!k.label.isEmpty() || k.speed > 0) to.keys.push_back(std::move(k));
    }
}

// ------------------------------------------------------------------------------------------------ painting
namespace {

struct Ink {
    QColor line, edge, tint;
    double fill, band;                       // how opaque inside, and how much more towards the edge
};
Ink ink_of(const VoidShape& s) {
    Ink k;
    const bool shaded = s.colour.isValid();
    k.edge = s.light ? QColor(255, 255, 255, 150) : QColor(0, 0, 0, 150);
    k.line = shaded ? (s.light ? QColor(50, 50, 50) : QColor(235, 235, 235)) : s.light ? kOnLight : kOnDark;
    k.tint = shaded ? s.colour : s.light ? kOnLight : kOnDark;
    k.fill = shaded ? 0.42 : s.light ? 0.10 : 0.07, k.band = shaded ? 0.35 : s.light ? 0.35 : 0.28;
    if (s.chosen) k.line = kChosen, k.edge = QColor(255, 255, 255, 235);
    if (s.chosen && !shaded) k.tint = kChosen, k.fill = 0.20, k.band = 0.35;
    return k;
}

QColor alpha(QColor c, double a) {
    c.setAlphaF(float(std::clamp(a, 0.0, 1.0)));
    return c;
}

// the inside: a tint that is denser within about 'wide' of the edge
void fill_shape(QPainter& p, const QPainterPath& area, const Ink& k, double wide, bool bands) {
    p.setPen(Qt::NoPen);
    p.fillPath(area, alpha(k.tint, k.fill + (bands ? 0 : 0.3 * k.band)));
    if (!bands) return;
    p.save();
    p.setClipPath(area, Qt::IntersectClip);
    p.setBrush(Qt::NoBrush);
    constexpr std::array<double, 5> reach{3.0, 1.9, 1.15, 0.65, 0.3};
    double had = 0;
    for (size_t i = 0; i < reach.size(); i++) {      // (strokes over each other: exp(-distance / wide) in steps)
        const double upto = k.band * std::exp(-0.5 * (reach[i] + (i + 1 < reach.size() ? reach[i + 1] : 0)));
        p.setPen(QPen(alpha(k.tint, (upto - had) / (1 - had)), 2 * reach[i] * wide, Qt::SolidLine, Qt::FlatCap, Qt::RoundJoin));
        p.drawPath(area);
        had = upto;
    }
    p.restore();
}

void stroke(QPainter& p, const QPainterPath& path, const QColor& c, double width) {
    if (path.isEmpty()) return;
    p.setBrush(Qt::NoBrush);
    p.setPen(QPen(c, width, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    p.drawPath(path);
}

}  // namespace

void paint_void_arrow(QPainter& p, const QPointF& from, const QPointF& to, bool both, bool light, double unit) {
    const QPointF d = to - from;
    const double n = std::hypot(d.x(), d.y());
    if (!(n > 0)) return;
    const QPointF u = d / n, across(-u.y(), u.x());
    const double head = std::min(7 * unit, (both ? 0.4 : 0.7) * n), half = 0.42 * head;
    QPainterPath line, heads;
    line.moveTo(both ? from + 0.8 * head * u : from), line.lineTo(to - 0.8 * head * u);
    const auto tip = [&](const QPointF& at, const QPointF& way) { heads.addPolygon(QPolygonF{at, at - head * way + half * across, at - head * way - half * across, at}); };
    tip(to, u);
    if (both) tip(from, -u);
    const QColor ink = light ? QColor(25, 25, 25) : QColor(Qt::white), edge = light ? QColor(255, 255, 255, 190) : QColor(0, 0, 0, 170);
    stroke(p, line, edge, 3.4 * unit);
    p.setBrush(edge);
    p.setPen(QPen(edge, 1.8 * unit, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    p.drawPath(heads);
    stroke(p, line, ink, 1.6 * unit);
    p.fillPath(heads, ink);
}

namespace {
// a layer on the painter: which of its shapes show, and each inside its own tile
struct Laid {
    QPainter& p;
    const VoidPaint& at;
    Laid(QPainter& painter, const VoidPaint& how) : p(painter), at(how) {
        p.save();
        p.setRenderHint(QPainter::Antialiasing, true);
    }
    ~Laid() { p.restore(); }
    Laid(const Laid&) = delete;
    Laid& operator=(const Laid&) = delete;
    QRectF tile(const QRectF& clip) const { return clip.isNull() ? at.seen : at.to.mapRect(clip); }
    void within(const QRectF& clip, const auto& draw) const {
        p.save();
        if (!clip.isNull()) p.setClipRect(tile(clip), Qt::IntersectClip);
        draw();
        p.restore();
    }
    bool shown(const VoidShape& s) const {
        const QRectF r = at.to.mapRect(s.area.controlPointRect()).adjusted(-4 * at.unit, -4 * at.unit, 4 * at.unit, 4 * at.unit);
        return r.intersects(at.seen) && r.intersects(tile(s.clip));
    }
};
}  // namespace

void paint_void_tints(QPainter& p, const VoidLayer& v, const VoidPaint& at) {
    const Laid on(p, at);
    for (const VoidShape& s : v.shapes)
        if (on.shown(s))
            on.within(s.clip, [&] { fill_shape(p, at.to.map(s.area), ink_of(s), 0.010 * std::min(on.tile(s.clip).width(), at.seen.width()), at.bands); });
}

void paint_void_edges(QPainter& p, const VoidLayer& v, const VoidPaint& at) {
    const Laid on(p, at);
    for (const VoidShape& s : v.shapes) {
        if (s.chosen || !on.shown(s)) continue;
        const Ink k = ink_of(s);
        on.within(s.clip, [&] {
            const QPainterPath line = at.to.map(s.line), shared = at.to.map(s.shared);
            stroke(p, line, k.edge, 2.4 * at.unit), stroke(p, shared, k.edge, 1.7 * at.unit);
            stroke(p, line, k.line, 1.35 * at.unit), stroke(p, shared, k.line, 0.8 * at.unit);
        });
    }
    // the void chosen: the rest faded, its edge over all
    std::vector<QRectF> tiles;
    for (const VoidShape& s : v.shapes)
        if (s.chosen && std::find(tiles.begin(), tiles.end(), s.clip) == tiles.end()) tiles.push_back(s.clip);
    for (const QRectF& t : tiles)
        on.within(t, [&] {
            if (v.fade) {
                QPainterPath rest;
                bool light = false;
                rest.setFillRule(Qt::OddEvenFill);
                rest.addRect(on.tile(t));
                for (const VoidShape& s : v.shapes)
                    if (s.chosen && s.clip == t) rest.addPath(at.to.map(s.area)), light = s.light;      // (its parts lie apart from each other)
                p.fillPath(rest, light ? QColor(255, 255, 255, 105) : QColor(0, 0, 0, 105));
            }
            for (const bool edge : {true, false})
                for (const VoidShape& s : v.shapes)
                    if (s.chosen && s.clip == t && on.shown(s))
                        for (const QPainterPath* path : {&s.line, &s.shared}) stroke(p, at.to.map(*path), edge ? ink_of(s).edge : ink_of(s).line, (edge ? 5.2 : 2.8) * at.unit);
        });
    for (const VoidArrow& a : v.arrows) {
        const QPointF from = at.to.map(a.from), to = at.to.map(a.to);
        if (!QRectF(from, to).normalized().adjusted(-8 * at.unit, -8 * at.unit, 8 * at.unit, 8 * at.unit).intersects(at.seen)) continue;
        on.within(a.clip, [&] { paint_void_arrow(p, from, to, a.both, a.light, at.unit); });
    }
}

void paint_void_lines(QPainter& p, const VoidLayer& v, const VoidPaint& at) {
    const Laid on(p, at);
    for (const VoidShape& s : v.shapes)
        if (on.shown(s))
            on.within(s.clip, [&] {
                for (const QPainterPath* path : {&s.line, &s.shared}) stroke(p, at.to.map(*path), ink_of(s).line, (s.chosen ? 2.8 : 1.35) * at.unit);
            });
}

void paint_void_shapes(QPainter& p, const VoidLayer& v, const VoidPaint& at) {
    paint_void_tints(p, v, at);
    paint_void_edges(p, v, at);
}

std::pair<double, QString> key_arrow(const VoidLayer::Key& k, double scale, double width) {
    double speed = k.speed, len = k.length * scale;
    if (len > 0.2 * width) speed = round_below(k.speed * kLongestKey * width / len), len *= speed / k.speed;
    return {len, QString::number(speed, 'g', 6) + " km/s"};
}

void paint_void_keys(QPainter& p, const VoidLayer& v, const QRectF& t, const QTransform& to, double top) {
    p.save();
    p.setRenderHints(QPainter::Antialiasing | QPainter::SmoothPixmapTransform, true);
    const QFontMetricsF fm(p.font());
    for (const VoidLayer::Key& k : v.keys) {
        const QRectF on = k.clip.isNull() ? t.adjusted(0, top, 0, 0) : to.mapRect(k.clip).intersected(t);
        if (on.width() < 60 || on.height() < 60) continue;
        const bool shade = !k.label.isEmpty(), arrow = k.speed > 0;
        const double ramp = 90;
        const auto [len, words] = key_arrow(k, to.m11(), on.width());
        const double w = std::max(shade ? std::max(ramp + fm.horizontalAdvance(k.lo) + fm.horizontalAdvance(k.hi) + 28, fm.horizontalAdvance(k.label) + 16) : 0.0,
                                  arrow ? std::max(len, fm.horizontalAdvance(words)) + 16 : 0.0);
        const QRectF box(on.right() - w - 6, on.top() + 6, w, (shade ? 2 * fm.height() + 12 : 0) + (arrow ? fm.height() + 20 : 0));
        if (box.left() < on.left()) continue;
        p.setPen(Qt::NoPen);
        p.setBrush(QColor(0, 0, 0, 130));
        p.drawRoundedRect(box, 4, 4);
        p.setPen(Qt::white);
        double y = box.top();
        if (shade) {
            QImage colours(256, 1, QImage::Format_RGB888);
            for (int i = 0; i < 256; i++) colours.setPixelColor(i, 0, QColor(k.lut[size_t(3 * i)], k.lut[size_t(3 * i + 1)], k.lut[size_t(3 * i + 2)]));
            const double wide = ramp + fm.horizontalAdvance(k.lo) + fm.horizontalAdvance(k.hi) + 12, x = box.center().x() - wide / 2 + fm.horizontalAdvance(k.lo) + 6;
            p.drawImage(QRectF(x, y + 8, ramp, fm.height() - 4), colours);
            p.drawText(QRectF(box.left(), y + 6, x - box.left() - 6, fm.height()), Qt::AlignRight | Qt::AlignVCenter, k.lo);
            p.drawText(QRectF(x + ramp + 6, y + 6, box.right() - x - ramp - 6, fm.height()), Qt::AlignLeft | Qt::AlignVCenter, k.hi);
            p.drawText(QRectF(box.left(), y + fm.height() + 8, box.width(), fm.height()), Qt::AlignCenter, k.label);
            y += 2 * fm.height() + 12;
        }
        if (arrow) {
            const QPointF c(box.center().x(), y + 9);
            paint_void_arrow(p, c - QPointF(len / 2, 0), c + QPointF(len / 2, 0), false, false, 1);
            p.setPen(Qt::white);
            p.drawText(QRectF(box.left(), y + 15, box.width(), fm.height()), Qt::AlignCenter, words);
        }
    }
    p.restore();
}

// ------------------------------------------------------------------------------------------------ in a file
namespace {

json::array path_json(const QPainterPath& path, const QTransform& to) {
    json::array a;
    for (int i = 0; i < path.elementCount(); i++) {
        const QPainterPath::Element e = path.elementAt(i);
        const QPointF at = to.map(QPointF(e.x, e.y));
        a.push_back(int(e.type)), a.push_back(at.x()), a.push_back(at.y());
    }
    return a;
}

double num(const json::value& v) { return v.is_number() ? v.to_number<double>() : v.is_bool() ? double(v.as_bool()) : 0; }

QPainterPath path_of(const json::value* v) {
    QPainterPath path;
    if (!v || !v->is_array()) return path;
    const json::array& a = v->as_array();
    const auto at = [&](size_t i) { return QPointF(num(a[3 * i + 1]), num(a[3 * i + 2])); };
    for (size_t i = 0; 3 * i + 2 < a.size(); i++) {
        const int type = int(num(a[3 * i]));
        if (type == QPainterPath::MoveToElement) path.moveTo(at(i));
        else if (type == QPainterPath::LineToElement) path.lineTo(at(i));
        else if (type == QPainterPath::CurveToElement && 3 * i + 8 < a.size()) path.cubicTo(at(i), at(i + 1), at(i + 2)), i += 2;
    }
    return path;
}

json::value rect_json(const QRectF& r, const QTransform& to) {
    if (r.isNull()) return nullptr;
    const QRectF m = to.mapRect(r);
    return json::array{m.x(), m.y(), m.width(), m.height()};
}
QRectF rect_of(const json::value* v) {
    if (!v || !v->is_array() || v->as_array().size() < 4) return {};
    const auto& a = v->as_array();
    return QRectF(num(a[0]), num(a[1]), num(a[2]), num(a[3]));
}
json::array point_json(const QPointF& q, const QTransform& to) {
    const QPointF m = to.map(q);
    return {m.x(), m.y()};
}
QPointF point_of(const json::value& v) { return QPointF(num(v.at(0)), num(v.at(1))); }

}  // namespace

json::object void_layer_json(const VoidLayer& v, const QTransform& to) {
    json::object j;
    json::array shapes, arrows, marks, regions, points;
    for (const VoidShape& s : v.shapes)
        shapes.push_back(json::object{{"void", s.k},
                                      {"area", path_json(s.area, to)},
                                      {"line", path_json(s.line, to)},
                                      {"shared", path_json(s.shared, to)},
                                      {"colour", s.colour.isValid() ? json::value(ss(s.colour.name())) : json::value(nullptr)},
                                      {"middle", point_json(s.middle, to)},
                                      {"chosen", s.chosen},
                                      {"light", s.light},
                                      {"clip", rect_json(s.clip, to)}});
    for (const VoidArrow& a : v.arrows)
        arrows.push_back(json::object{{"from", point_json(a.from, to)}, {"to", point_json(a.to, to)}, {"both", a.both}, {"light", a.light}, {"clip", rect_json(a.clip, to)}});
    const auto dot = [&](const VoidLayer::Dot& d) {
        const QPointF m = to.map(QPointF(d.x, d.y));
        return json::array{m.x(), m.y(), d.own, rect_json(d.clip, to)};
    };
    for (const auto& d : v.marks) marks.push_back(dot(d));
    for (const auto& d : v.points) points.push_back(dot(d));
    for (const auto& r : v.regions) {
        const QPointF m = to.map(QPointF(r.x, r.y));
        regions.push_back(json::array{m.x(), m.y(), r.rx * std::fabs(to.m11()), r.ry * std::fabs(to.m22())});
    }
    json::array keys;
    for (const VoidLayer::Key& k : v.keys) {
        json::array lut;
        for (const uint8_t b : k.lut) lut.push_back(int(b));
        keys.push_back(json::object{{"label", ss(k.label)}, {"lo", ss(k.lo)}, {"hi", ss(k.hi)}, {"lut", lut}, {"speed", k.speed},
                                    {"length", k.length * std::fabs(to.m11())}, {"clip", rect_json(k.clip, to)}});
    }
    j = {{"shapes", shapes}, {"arrows", arrows}, {"marks", marks}, {"regions", regions}, {"points", points}, {"fade", v.fade}, {"keys", keys}};
    return j;
}

VoidLayer void_layer_of(const json::object& j) {
    VoidLayer v;
    const auto each = [&](const char* name, const auto& take) {
        if (const json::array* a = jget::arr(j, name))
            for (const json::value& x : *a) take(x);
    };
    each("shapes", [&](const json::value& x) {
        const json::object& o = x.as_object();
        VoidShape s;
        s.k = int64_t(jget::num(o, "void", -1));
        s.area = path_of(o.if_contains("area")), s.line = path_of(o.if_contains("line")), s.shared = path_of(o.if_contains("shared"));
        s.area.setFillRule(Qt::OddEvenFill);
        if (const std::string c = jget::str(o, "colour"); !c.empty()) s.colour = QColor(qs(c));
        s.middle = point_of(o.at("middle")), s.chosen = jget::flag(o, "chosen"), s.light = jget::flag(o, "light"), s.clip = rect_of(o.if_contains("clip"));
        v.shapes.push_back(std::move(s));
    });
    each("arrows", [&](const json::value& x) {
        const json::object& o = x.as_object();
        v.arrows.push_back({-1, point_of(o.at("from")), point_of(o.at("to")), jget::flag(o, "both"), jget::flag(o, "light"), rect_of(o.if_contains("clip"))});
    });
    const auto dot = [](const json::value& x) {
        const json::array& a = x.as_array();
        return VoidLayer::Dot{num(a.at(0)), num(a.at(1)), num(a.at(2)) != 0, a.size() > 3 ? rect_of(&a[3]) : QRectF()};
    };
    each("marks", [&](const json::value& x) { v.marks.push_back(dot(x)); });
    each("points", [&](const json::value& x) { v.points.push_back(dot(x)); });
    each("regions", [&](const json::value& x) { v.regions.push_back({num(x.at(0)), num(x.at(1)), num(x.at(2)), num(x.at(3))}); });
    v.fade = jget::flag(j, "fade");
    each("keys", [&](const json::value& x) {
        const json::object& o = x.as_object();
        VoidLayer::Key k;
        k.label = qs(jget::str(o, "label")), k.lo = qs(jget::str(o, "lo")), k.hi = qs(jget::str(o, "hi"));
        k.speed = jget::num(o, "speed", 0), k.length = jget::num(o, "length", 0), k.clip = rect_of(o.if_contains("clip"));
        if (const json::array* l = jget::arr(o, "lut"))
            for (size_t i = 0; i < std::min(l->size(), k.lut.size()); i++) k.lut[i] = uint8_t(num((*l)[i]));
        v.keys.push_back(std::move(k));
    });
    return v;
}

}  // namespace lamina::app
