// What the 3D view draws over or instead of its volume (view3d_draw.h).
#include "view3d_draw.h"

#include <QPainterPath>
#include <QPen>
#include <QPolygonF>

#include <algorithm>
#include <cmath>
#include <set>
#include <tuple>

namespace lamina::app {

const QColor kBack3D(26, 27, 31);            // white outlines read on it
const QColor kSelected3D(255, 196, 64);

namespace {
const QColor kHovered(120, 220, 255);
const QColor kEdge(12, 12, 14);              // the dark edge under an outline: it reads over a bright plane
const QColor kDim(120, 122, 128);            // a close-up's neighbours
const QColor kQuiet(165, 190, 205);          // the voids over the volume: a thin, cool line apart from its colours
constexpr size_t kCrowdVoids = 40;           // more voids (not a close-up): faint fills and dots
constexpr double kCrowdDotPx = 1.8;
constexpr double kCrowdTuned = 250;
int crowd_fill(bool volume) { return volume ? 8 : 20; }
int crowd_line(bool volume) { return volume ? 90 : 0; }

QColor with_alpha(const QColor& c, int a) { return QColor(c.red(), c.green(), c.blue(), std::clamp(a, 0, 255)); }
QTransform ellipse_t(const v3::Ellipse& e) { return QTransform(e.u[0], e.u[1], e.v[0], e.v[1], e.x[0], e.x[1]); }
const QRectF kUnit(-1.0, -1.0, 2.0, 2.0);
v3::V3 column(const v3::M3& M, int i) { return {M[0][size_t(i)], M[1][size_t(i)], M[2][size_t(i)]}; }

struct Cut3D {                               // where a void cuts a plane (texture pixels), its screen ellipse in perspective
    v3::Cut c;
    bool dashed = false;
    std::optional<v3::Ellipse> screen;
};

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

void draw_quad(QPainter& p, const Look3D& s, const v3::Quad& q, const std::array<QTransform, 3>& Ts,
               const std::array<std::vector<Cut3D>, 3>& cuts, Placed3D& placed) {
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
    std::vector<const Cut3D*> inside, crossing;
    for (const auto& c : cuts[size_t(a)]) {
        const double hx = std::hypot(c.c.L[0][0], c.c.L[0][1]), hy = std::hypot(c.c.L[1][0], c.c.L[1][1]);
        const QRectF box(c.c.x - hx, c.c.y - hy, 2 * hx, 2 * hy);
        if (rect.contains(box)) inside.push_back(&c);
        else if (rect.intersects(box)) crossing.push_back(&c);
    }
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setBrush(Qt::NoBrush);
    std::optional<QPainterPath> quad;
    for (int g = 0; g < 2; g++) {
        const auto& group = g == 0 ? inside : crossing;
        const bool clip = g == 1;
        if (group.empty()) continue;
        if (s.cam.perspective) {
            if (clip && !quad) {                 // the quad's outline on the screen (cut in front of the eye first)
                quad = QPainterPath();
                const v3::T9 t9{T.m11(), T.m12(), T.m13(), T.m21(), T.m22(), T.m23(), T.m31(), T.m32(), T.m33()};
                const auto outline = v3::screen_polygon(t9, {rect.x(), rect.y(), rect.width(), rect.height()}, s.cam.width, s.cam.height);
                if (!outline.empty()) {
                    QPolygonF poly;
                    for (const auto& pt : outline) poly << QPointF(pt[0], pt[1]);
                    quad->addPolygon(poly);
                    quad->closeSubpath();
                }
            }
            if (clip && quad->isEmpty()) continue;
            p.setTransform(QTransform());
            if (clip) p.setClipPath(*quad);
            else p.setClipping(false);
        } else {
            p.setTransform(T);
            if (clip) p.setClipRect(rect);
            else p.setClipping(false);
        }
        for (const Cut3D* c : group) {
            if (c->screen) {
                if (!c->screen->ok()) continue;
                p.setTransform(ellipse_t(*c->screen));
            } else {
                p.setTransform(QTransform(c->c.L[0][0], c->c.L[1][0], c->c.L[0][1], c->c.L[1][1], c->c.x, c->c.y) * T);
            }
            const auto st = c->dashed ? Qt::DashLine : Qt::SolidLine;
            const int row = c->c.row;
            const bool dim = s.focus && row != s.selected.value_or(-1) && row != s.hovered.value_or(-1);
            if (dim) {
                p.setPen(pen3d(kDim, s.line, st));
                p.drawEllipse(kUnit);
            } else {
                p.setPen(pen3d(kEdge, 2.2 * s.line, st));
                p.drawEllipse(kUnit);
                p.setPen(pen3d(s.selected && row == *s.selected ? kSelected3D : QColor("white"), 1.1 * s.line, st));
                p.drawEllipse(kUnit);
            }
        }
    }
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

// its sphere of the effective radius, dashed
void draw_reff(QPainter& p, const Look3D& s, size_t k, const QColor& colour) {
    if (!s.voids->r_eff) return;
    const double r = (*s.voids->r_eff)[k];
    if (!(std::isfinite(r) && r > 0)) return;
    const v3::Ellipse e = v3::outline_ellipse(s.cam, s.voids->centres[k], v3::sphere_matrix(r));
    if (!e.ok()) return;
    p.save();
    p.setTransform(ellipse_t(e));
    p.setBrush(Qt::NoBrush);
    p.setPen(pen3d(colour, s.line, Qt::DashLine));
    p.drawEllipse(kUnit);
    p.restore();
}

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
    const bool dim = s.focus && !(sel || hov);
    const bool quiet = s.volume && !(sel || hov || dim);
    const QColor colour = sel ? kSelected3D : hov ? kHovered : dim ? kDim : quiet ? kQuiet : QColor("white");
    p.setRenderHint(QPainter::Antialiasing, true);
    if (s.crowded() && !(sel || hov)) {          // many voids: a faint fill and its centre's dot
        p.save();
        p.setPen(Qt::NoPen);
        p.setTransform(ellipse_t(e));
        const double fade = std::min(1.0, kCrowdTuned / std::max<double>(double(v.rows.size()), 1));
        p.setBrush(with_alpha(colour, std::max(2, int(std::lround(crowd_fill(s.volume) * fade)))));
        p.drawEllipse(kUnit);
        int line = int(std::lround(crowd_line(s.volume) * fade));
        line = crowd_line(s.volume) ? std::max(line, 30) : 0;
        if (line) {
            p.setBrush(Qt::NoBrush);
            p.setPen(pen3d(with_alpha(colour, line), s.line));
            p.drawEllipse(kUnit);
            p.setPen(Qt::NoPen);
        }
        p.setTransform(QTransform());
        p.setBrush(with_alpha(colour, 200));
        p.drawEllipse(QPointF(x, y), kCrowdDotPx, kCrowdDotPx);
        p.restore();
        return;
    }
    p.save();
    p.setTransform(ellipse_t(e));
    if (dim || quiet) {
        p.setBrush(Qt::NoBrush);
        p.setPen(pen3d(colour, s.line));
        p.drawEllipse(kUnit);
        p.restore();
        if (quiet) draw_reff(p, s, k, colour);
        return;
    }
    if (sel || hov) {
        p.setPen(Qt::NoPen);
        const int alpha = !s.volume ? (sel ? 60 : 45) : (sel ? 24 : 18);
        p.setBrush(with_alpha(colour, alpha));
        p.drawEllipse(kUnit);
    }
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
    draw_reff(p, s, k, colour);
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

// the planes, cut where they cross, and the voids among them by their distance
void draw_planes(QPainter& p, const Look3D& s, const std::vector<v3::Ellipse>& outline, Placed3D& placed) {
    v3::V3 pos;
    std::array<bool, 3> shown{};
    for (int a = 0; a < 3; a++) {
        shown[size_t(a)] = bool(s.planes[size_t(a)]);
        pos[size_t(a)] = shown[size_t(a)] ? s.planes[size_t(a)]->pos : -1e300;
    }
    const auto quads = v3::plane_quads(s.lo, s.hi, pos, shown);
    const std::vector<v3::V3> centres = s.voids ? s.voids->centres : std::vector<v3::V3>{};
    const auto order = v3::paint_order(quads, centres, s.cam, pos, s.lo, s.hi);
    std::array<QTransform, 3> T;
    std::array<std::vector<Cut3D>, 3> cuts;
    for (int a = 0; a < 3; a++) {
        const auto& pl = s.planes[size_t(a)];
        if (!pl) continue;
        const v3::T9 t9 = v3::texture_transform(a, pl->pos, pl->lo2, pl->hi2, pl->img.width(), pl->img.height(), s.cam);
        T[size_t(a)] = QTransform(t9[0], t9[1], t9[2], t9[3], t9[4], t9[5], t9[6], t9[7], t9[8]);
        if (!s.voids || s.fast) continue;
        const auto& v = *s.voids;                    // where the voids cut this plane
        std::vector<v3::M3> spheres;
        if (v.r_eff)
            for (double r : *v.r_eff) spheres.push_back(v3::sphere_matrix(std::isfinite(r) ? r : 0.0));
        for (int dashed = 0; dashed < 2; dashed++) {
            if (dashed && !v.r_eff) continue;
            const auto cs = v3::plane_cuts(v.centres, dashed ? spheres : v.M, v.box, a, pl->pos, pl->lo2, pl->hi2,
                                           pl->img.width(), pl->img.height(), v.periodic);
            std::vector<std::optional<v3::Ellipse>> scr(cs.size());
            if (s.cam.perspective) scr = v3::cut_images(t9, cs);
            for (size_t i = 0; i < cs.size(); i++) {
                Cut3D c{cs[i], dashed == 1, scr[i]};
                c.c.row = v.rows[size_t(cs[i].row)];     // the arrays' index -> the catalogue's row
                cuts[size_t(a)].push_back(c);
            }
        }
    }
    for (const auto& o : order) {
        if (!o.sphere) draw_quad(p, s, quads[size_t(o.index)], T, cuts, placed);
        else draw_void(p, s, size_t(o.index), outline[size_t(o.index)]);
    }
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
        draw_planes(p, s, outline, placed);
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
