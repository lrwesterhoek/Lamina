// What the 3D view draws over or instead of its volume (view3d_draw.h).
#include "view3d_draw.h"

#include <QPainterPath>
#include <QPen>
#include <QPolygonF>

#include <algorithm>
#include <cmath>
#include <set>
#include <tuple>

#include "explore_void_draw.h"

namespace lamina::app {

const QColor kBack3D(26, 27, 31);            // white outlines read on it
const QColor kSelected3D(255, 150, 60);

namespace {
const QColor kHovered(120, 220, 255);
const QColor kEdge(12, 12, 14);              // the dark edge under an outline: it reads over a bright plane
const QColor kDim(120, 122, 128);            // a close-up's neighbours
const QColor kQuiet(165, 190, 205);          // the others: a thin, cool line apart from the volume's colours
constexpr size_t kCrowdVoids = 40;           // more voids (not a close-up): faint fills and dots
constexpr double kCrowdDotPx = 1.8;
constexpr double kCrowdTuned = 250;
constexpr int kCrowdFill = 8, kCrowdLine = 90;

QColor with_alpha(const QColor& c, int a) { return QColor(c.red(), c.green(), c.blue(), std::clamp(a, 0, 255)); }
QTransform ellipse_t(const v3::Ellipse& e) { return QTransform(e.u[0], e.u[1], e.v[0], e.v[1], e.x[0], e.x[1]); }
const QRectF kUnit(-1.0, -1.0, 2.0, 2.0);
v3::V3 column(const v3::M3& M, int i) { return {M[0][size_t(i)], M[1][size_t(i)], M[2][size_t(i)]}; }

// a segment's part inside the rectangle (Liang-Barsky), none when it misses
std::optional<std::array<v3::V2, 2>> clip(const std::array<v3::V2, 2>& s, double x0, double y0, double x1, double y1) {
    double t0 = 0, t1 = 1;
    const double dx = s[1][0] - s[0][0], dy = s[1][1] - s[0][1];
    const double p[4] = {-dx, dx, -dy, dy}, q[4] = {s[0][0] - x0, x1 - s[0][0], s[0][1] - y0, y1 - s[0][1]};
    for (int i = 0; i < 4; i++) {
        if (p[i] == 0) {
            if (q[i] < 0) return std::nullopt;
            continue;
        }
        const double r = q[i] / p[i];
        if (p[i] < 0) t0 = std::max(t0, r);
        else t1 = std::min(t1, r);
        if (t0 > t1) return std::nullopt;
    }
    return std::array<v3::V2, 2>{v3::V2{s[0][0] + t0 * dx, s[0][1] + t0 * dy}, v3::V2{s[0][0] + t1 * dx, s[0][1] + t1 * dy}};
}

void draw_lines(QPainter& p, const Look3D& s, const Plane3D& pl, const QRectF& rect, const QTransform& T) {
    // texture pixels -> the screen (T: a homography in perspective); a piece behind the eye or far off screen dropped
    const double m13 = T.m13(), m23 = T.m23(), m33 = T.m33();
    double wmax = 0;
    for (double x : {rect.left(), rect.right()})
        for (double y : {rect.top(), rect.bottom()}) wmax = std::max(wmax, std::abs(m13 * x + m23 * y + m33));
    const double near = 1e-6 * wmax;
    auto screen = [&](const v3::V2& a, QPointF& out) {
        const double w = m13 * a[0] + m23 * a[1] + m33;
        if (!(w > near)) return false;
        const double X = (T.m11() * a[0] + T.m21() * a[1] + T.m31()) / w, Y = (T.m12() * a[0] + T.m22() * a[1] + T.m32()) / w;
        out = {X, Y};
        return X >= -s.cam.width && X <= 2.0 * s.cam.width && Y >= -s.cam.height && Y <= 2.0 * s.cam.height;
    };
    const double dpr = s.ratio;
    std::vector<std::pair<double, double>> shifts{{0.0, 0.0}};
    if (dpr >= 1.5) shifts = {{0.0, 0.0}, {1.0 / dpr, 0.0}, {0.0, 1.0 / dpr}};
    p.save();
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setBrush(Qt::NoBrush);
    for (const auto& L : pl.lines) {
        QPainterPath path;
        for (const auto& line : L.polylines) {
            bool open = false;                       // the path's pen is at the last piece's end
            v3::V2 last{0, 0};
            for (size_t k = 0; k + 1 < line.size(); k++) {
                const auto c = clip({line[k], line[k + 1]}, rect.left(), rect.top(), rect.right(), rect.bottom());
                QPointF a, b;
                if (!c || !screen((*c)[0], a) || !screen((*c)[1], b)) {
                    open = false;
                    continue;
                }
                if (!open || (*c)[0] != last) path.moveTo(a);
                path.lineTo(b);
                open = true;
                last = (*c)[1];
            }
        }
        if (path.isEmpty()) continue;
        p.setPen(pen3d(L.colour, L.width * s.line, L.dashed ? Qt::DashLine : Qt::SolidLine));
        for (const auto& [dx, dy] : shifts) {
            p.setTransform(QTransform::fromTranslate(dx, dy));
            p.drawPath(path);
        }
    }
    p.restore();
}

// the voids that a plane cuts, on the part 'rect' of it: the one selected stands out, the rest faded
void draw_cuts(QPainter& p, const Look3D& s, const VoidLayer& cuts, const QRectF& rect, const QTransform& T) {
    QPainterPath part;
    part.addRect(rect);
    p.save();
    p.setTransform(QTransform());
    p.setClipPath(T.map(part));                  // (cut in front of the eye)
    const VoidPaint how{T, T.mapRect(rect).intersected(QRectF(0, 0, s.cam.width, s.cam.height)), s.line, !s.fast};
    const auto paint = s.fast ? paint_void_lines : paint_void_shapes;       // (turned: tints and arrows once it rests)
    paint(p, cuts, how);
    if (s.selected) paint(p, chosen_void(cuts, *s.selected), how);
    p.restore();
}

void draw_quad(QPainter& p, const Look3D& s, const v3::Quad& q, const std::array<QTransform, 3>& Ts, Placed3D& placed) {
    const int a = q.axis;
    const Plane3D& pl = *s.planes[size_t(a)];
    const auto tr = v3::texture_rect(q, pl.lo2, pl.hi2, pl.img.width(), pl.img.height());
    const QRectF rect(tr[0], tr[1], tr[2], tr[3]);
    const QTransform& T = Ts[size_t(a)];
    p.save();
    p.setTransform(T);
    p.setRenderHint(QPainter::Antialiasing, false);   // no seam where the quads of one plane meet
    // smooth when shrinking a big plane; crisp cells when a small grid is blown up (the map's rule)
    const double grow = std::max(std::hypot(T.m11(), T.m12()), std::hypot(T.m21(), T.m22()));
    p.setRenderHint(QPainter::SmoothPixmapTransform, !s.fast && grow < 1.0);
    p.setOpacity(s.plane_opacity);
    p.drawImage(rect, pl.img, rect);
    if (!pl.lines.empty() && !s.fast) draw_lines(p, s, pl, rect, T);
    p.setOpacity(1.0);
    if (s.voids && s.voids->cuts[size_t(a)]) draw_cuts(p, s, *s.voids->cuts[size_t(a)], rect, T);
    p.restore();
    placed.planes.push_back({a, T, rect});
}

// void k's sections: the half toward the eye clear, the other faint
void draw_sections(QPainter& p, const Look3D& s, size_t k, const v3::Ellipse& outline, const QColor& colour,
                   std::initializer_list<int> which, int near_alpha = 210, int far_alpha = 70) {
    const auto& v = *s.voids;
    p.save();
    for (int w : which) {
        const auto [i, j] = v3::kSections[size_t(w)];
        if (s.cam.perspective) {
            const v3::Arc a = v3::section_arc(s.cam, v.centres[k], column(v.M[k], i), column(v.M[k], j));
            if (!a.e.ok() || !std::isfinite(a.start) || !std::isfinite(a.span)) continue;
            p.setTransform(ellipse_t(a.e));
            const double sg = a.span > 0 ? 1.0 : a.span < 0 ? -1.0 : 0.0;
            const double far = sg * (2 * M_PI - std::abs(a.span));
            // Qt's angles turn the other way in its y-down frame: the angle s is -s degrees in drawArc
            const std::array<std::tuple<double, double, int>, 2> parts{{{a.start + a.span, far, far_alpha}, {a.start, a.span, near_alpha}}};
            for (const auto& [a0, sp, alpha] : parts) {
                p.setPen(pen3d(with_alpha(colour, alpha), s.line));
                p.drawArc(kUnit, int(std::lround(-a0 * 180.0 / M_PI * 16)), int(std::lround(-sp * 180.0 / M_PI * 16)));
            }
        } else {
            const auto [u, ww] = v3::section_axes(s.cam, column(v.M[k], i), column(v.M[k], j));
            p.setTransform(QTransform(u[0], u[1], ww[0], ww[1], outline.x[0], outline.x[1]));
            p.setPen(pen3d(with_alpha(colour, far_alpha), s.line));
            p.drawArc(kUnit, 0, 180 * 16);
            p.setPen(pen3d(with_alpha(colour, near_alpha), s.line));
            p.drawArc(kUnit, 0, -180 * 16);
        }
    }
    p.restore();
}

// over the volume
void draw_void(QPainter& p, const Look3D& s, size_t k, const v3::Ellipse& e) {
    const auto& v = *s.voids;
    const double x = e.x[0], y = e.x[1];
    const auto &u = e.u, &w = e.v;
    const int row = v.rows[k];
    const double hx = std::hypot(u[0], w[0]), hy = std::hypot(u[1], w[1]);
    if (!(std::isfinite(hx) && std::isfinite(hy) && hx > 0) || x + hx < 0 || y + hy < 0 || x - hx > s.cam.width || y - hy > s.cam.height)
        return;
    const bool sel = s.selected && row == *s.selected, hov = s.hovered && row == *s.hovered;
    if (v.quiet && !(sel || hov)) return;
    const QColor colour = sel ? kSelected3D : hov ? kHovered : s.focus ? kDim : v.colours.empty() ? kQuiet : v.colours[k];
    p.setRenderHint(QPainter::Antialiasing, true);
    p.save();
    p.setTransform(ellipse_t(e));
    if (s.crowded() && !(sel || hov)) {          // many voids: a faint fill and its centre's dot
        p.setPen(Qt::NoPen);
        const double fade = std::min(1.0, kCrowdTuned / std::max<double>(double(v.rows.size()), 1));
        p.setBrush(with_alpha(colour, std::max(2, int(std::lround(kCrowdFill * fade)))));
        p.drawEllipse(kUnit);
        p.setBrush(Qt::NoBrush);
        p.setPen(pen3d(with_alpha(colour, std::max(30, int(std::lround(kCrowdLine * fade)))), s.line));
        p.drawEllipse(kUnit);
        p.setPen(Qt::NoPen);
        p.setTransform(QTransform());
        p.setBrush(with_alpha(colour, 200));
        p.drawEllipse(QPointF(x, y), kCrowdDotPx, kCrowdDotPx);
        p.restore();
        return;
    }
    p.setBrush(Qt::NoBrush);
    if (!(sel || hov)) {
        p.setPen(pen3d(colour, s.line));
        p.drawEllipse(kUnit);
        p.restore();
        return;
    }
    p.setPen(Qt::NoPen);
    p.setBrush(with_alpha(colour, sel ? 24 : 18));
    p.drawEllipse(kUnit);
    p.setBrush(Qt::NoBrush);
    if (!s.fast) {
        p.setPen(pen3d(kEdge, 3.0 * s.line));
        p.drawEllipse(kUnit);
    }
    p.setPen(pen3d(colour, (sel ? 2.0 : 1.3) * s.line));
    p.drawEllipse(kUnit);
    p.restore();
    if (std::min(std::hypot(u[0], u[1]), std::hypot(w[0], w[1])) >= 6 && !s.fast) {
        if (sel) draw_sections(p, s, k, e, colour, {0, 1, 2});
        else draw_sections(p, s, k, e, colour, {0});
    }
}

// the void selected, seen through the planes
void draw_xray(QPainter& p, const Look3D& s, const std::vector<v3::Ellipse>& outline) {
    if (!s.voids || !s.selected) return;
    const auto& rows = s.voids->rows;
    const auto it = std::find(rows.begin(), rows.end(), *s.selected);
    if (it == rows.end()) return;
    const size_t k = size_t(it - rows.begin());
    const v3::Ellipse& e = outline[k];
    if (!e.ok()) return;
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setBrush(Qt::NoBrush);
    if (std::min(std::hypot(e.u[0], e.u[1]), std::hypot(e.v[0], e.v[1])) >= 6 && !s.fast)
        draw_sections(p, s, k, e, kSelected3D, {0, 1, 2}, 150, 50);
    p.save();
    p.setTransform(ellipse_t(e));
    p.setPen(pen3d(kSelected3D, 1.2 * s.line, Qt::DashLine));
    p.drawEllipse(kUnit);
    p.restore();
}

void draw_edges(QPainter& p, const Look3D& s, const std::array<v3::V3, 8>& corners, const std::set<int>& hidden, bool behind) {
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setPen(behind ? pen3d(QColor(200, 200, 200, 110), s.line, Qt::DashLine) : pen3d(QColor(220, 220, 220), 1.2 * s.line));
    const auto edges = v3::box_edges();
    for (size_t i = 0; i < edges.size(); i++) {
        if (bool(hidden.count(int(i))) != behind) continue;
        if (auto ends = v3::segment_on_screen(s.cam, corners[size_t(edges[i].first)], corners[size_t(edges[i].second)]))
            p.drawLine(QPointF(ends->first[0], ends->first[1]), QPointF(ends->second[0], ends->second[1]));
    }
}

// the planes, cut where they cross
void draw_planes(QPainter& p, const Look3D& s, Placed3D& placed) {
    v3::V3 pos;
    std::array<bool, 3> shown{};
    for (int a = 0; a < 3; a++) {
        shown[size_t(a)] = bool(s.planes[size_t(a)]);
        pos[size_t(a)] = shown[size_t(a)] ? s.planes[size_t(a)]->pos : -1e300;
    }
    const auto quads = v3::plane_quads(s.lo, s.hi, pos, shown);
    std::array<QTransform, 3> T;
    for (int a = 0; a < 3; a++) {
        const auto& pl = s.planes[size_t(a)];
        if (!pl) continue;
        const v3::T9 t9 = v3::texture_transform(a, pl->pos, pl->lo2, pl->hi2, pl->img.width(), pl->img.height(), s.cam);
        T[size_t(a)] = QTransform(t9[0], t9[1], t9[2], t9[3], t9[4], t9[5], t9[6], t9[7], t9[8]);
    }
    for (const auto& o : v3::paint_order(quads, {}, s.cam, pos, s.lo, s.hi)) draw_quad(p, s, quads[size_t(o.index)], T, placed);
    std::reverse(placed.planes.begin(), placed.planes.end());
}
}  // namespace

QPen pen3d(const QColor& c, double w, Qt::PenStyle s) {
    QPen p(c, w, s);
    p.setCosmetic(true);
    return p;
}

bool Look3D::crowded() const { return voids && !focus && voids->rows.size() > kCrowdVoids; }

Placed3D draw3d(QPainter& p, const Look3D& s, const QImage& volume) {
    Placed3D placed;
    const auto corners = v3::box_corners(s.lo, s.hi);
    const auto hidden = v3::hidden_edges(s.cam, s.lo, s.hi);
    draw_edges(p, s, corners, hidden, true);
    std::vector<v3::Ellipse> outline;
    if (s.voids) {
        const auto& v = *s.voids;
        outline.resize(v.centres.size());
        for (size_t k = 0; k < outline.size(); k++) {
            outline[k] = v3::outline_ellipse(s.cam, v.centres[k], v.M[k]);
            const auto& e = outline[k];
            if (e.ok()) placed.outlines.push_back({e.x[0], e.x[1], e.u, e.v, v.rows[k]});
        }
    }
    if (s.volume) {
        if (!volume.isNull()) {
            p.save();
            p.setRenderHint(QPainter::SmoothPixmapTransform, true);
            p.drawImage(QRectF(0.0, 0.0, double(s.cam.width), double(s.cam.height)), volume);
            p.restore();
        }
        if (!outline.empty()) {                      // over the volume, the farthest first
            std::vector<std::pair<double, size_t>> order;
            for (size_t k = 0; k < outline.size(); k++) {
                const double d = s.cam.project(s.voids->centres[k]).second;
                order.push_back({std::isnan(d) ? -1e300 : -d, k});
            }
            std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (const auto& o : order) draw_void(p, s, o.second, outline[o.second]);
        }
    } else {
        draw_planes(p, s, placed);
    }
    draw_edges(p, s, corners, hidden, false);
    if (!s.volume) draw_xray(p, s, outline);
    return placed;
}

void draw3d_voids(QPainter& p, const Look3D& s, const std::vector<int>& rows) {
    if (!s.voids) return;
    for (size_t k = 0; k < s.voids->rows.size(); k++)
        if (std::find(rows.begin(), rows.end(), s.voids->rows[k]) != rows.end())
            draw_void(p, s, k, v3::outline_ellipse(s.cam, s.voids->centres[k], s.voids->M[k]));
}

}  // namespace lamina::app
