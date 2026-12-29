#include "figure_strokes.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include <QPaintEngine>
#include <QPainterPathStroker>
#include <QTransform>

#include "figure_io.h"

namespace lamina::app::save::drawing {

Poly poly_of(QPolygonF pts) {
    Poly p;
    p.bb = pts.boundingRect();
    p.pts = std::move(pts);
    return p;
}

bool near(const QRectF& bb, const QRectF& clip, double m) {
    return bb.right() >= clip.left() - m && bb.left() <= clip.right() + m && bb.bottom() >= clip.top() - m &&
           bb.top() <= clip.bottom() + m;
}

bool raster_dev(const QPainter& g) { return g.paintEngine() && g.paintEngine()->type() == QPaintEngine::Raster; }

double dev_scale(const QPainter& g) {
    const QTransform t = g.combinedTransform();
    return std::sqrt(std::abs(t.m11() * t.m22() - t.m12() * t.m21()));
}

namespace {

bool thin_pen(const QPainter& g) {
    const QPen& pen = g.pen();
    return pen.style() != Qt::NoPen && !pen.isCosmetic() && raster_dev(g) && pen.widthF() * dev_scale(g) <= 1.0;
}

void fill_stroke(QPainter& g, const QPainterPath& p) { g.fillPath(QPainterPathStroker(g.pen()).createStroke(p), g.pen().brush()); }

}  // namespace

QPainterPath own(const QPainterPath& p) {
    QPainterPath q;
    q.addPath(p);
    q.setFillRule(p.fillRule());
    return q;
}

void s_path(QPainter& g, const QPainterPath& p) {
    if (!thin_pen(g)) return g.drawPath(p);
    if (g.brush().style() != Qt::NoBrush) g.fillPath(p, g.brush());
    fill_stroke(g, p);
}

void s_line(QPainter& g, const QPointF& a, const QPointF& b) {
    if (!thin_pen(g)) return g.drawLine(a, b);
    QPainterPath p(a);
    p.lineTo(b);
    fill_stroke(g, p);
}

namespace {

// matplotlib's simplification of a line of 128 vertices or more (Path.should_simplify; Agg, PDF and SVG alike): a run
// of pieces that stray less than 'tol' (path.simplify_threshold, 1/9 of a device pixel or point) from the first one's
// direction becomes one piece to the run's farthest reach forward, and back if it turned back (PathSimplifier's rules)
QPolygonF simplified(const QPolygonF& in, double tol) {
    if (in.size() < 128 || !(tol > 0)) return in;
    const double t2 = tol * tol;
    auto n2 = [](const QPointF& v) { return v.x() * v.x() + v.y() * v.y(); };
    QPolygonF out;
    out.reserve(in.size() / 2 + 4);
    out << in[0];
    QPointF last = in[0], o, start, next, back;
    double on2 = 0, fmax = 0, bmax = 0;
    bool last_f = false, last_b = false;
    for (qsizetype i = 1; i < in.size(); i++) {
        const QPointF p = in[i];
        if (on2 == 0) {                                  // no run yet: this piece starts one
            o = p - last;
            on2 = fmax = n2(o);
            bmax = 0;
            last_f = true, last_b = false;
            start = last;
            next = last = p;
            continue;
        }
        const QPointF v = p - start;
        const double dot = o.x() * v.x() + o.y() * v.y();
        const QPointF para = o * (dot / on2);
        if (n2(v - para) < t2) {                         // within the run: its farthest reach either way kept
            const double pn2 = n2(para);
            last_f = last_b = false;
            if (dot > 0) {
                if (pn2 > fmax) last_f = true, fmax = pn2, next = p;
            } else if (pn2 > bmax) {
                last_b = true, bmax = pn2, back = p;
            }
            last = p;
            continue;
        }
        if (bmax > 0) {                                  // the run drawn; a new one from its last point
            if (last_f) out << back << next;
            else out << next << back;
        } else {
            out << next;
        }
        if (!last_f && !last_b) out << last;
        start = out.back();
        o = p - last;
        on2 = fmax = n2(o);
        bmax = 0;
        last_f = true, last_b = false;
        last = next = p;
    }
    if (on2 != 0) {
        out << next;
        if (bmax > 0) out << back;
    }
    out << last;
    return out;
}

double line_tol(double scale) { return 1.0 / 9 / std::max(scale, 1e-12); }

}  // namespace

StrokeSet strokes_of(const QPen& pen, const std::vector<Poly>& lines, double ppt) {
    std::vector<QPolygonF> l(lines.size());
    parallel(int(lines.size()), [&](int a, int b) {
        for (int i = a; i < b; i++) l[size_t(i)] = simplified(lines[size_t(i)].pts, line_tol(ppt));
    });
    StrokeSet s;
    s.pen = pen, s.each = true, s.open = pen.widthF() * ppt > 1.0 && pen.style() == Qt::SolidLine;
    // (a thin pen's outline: see fill_stroke; a dash that goes all round a small closed line is joined where it closes)
    size_t n = 0;
    for (const auto& x : l) n += size_t(x.size());
    s.pts.reserve(n), s.ends.reserve(l.size());
    for (const auto& x : l) s.pts.insert(s.pts.end(), x.begin(), x.end()), s.end_line();
    return s;
}

void s_polyline(QPainter& g, const QPolygonF& line) {
    const QPolygonF l = simplified(line, line_tol(dev_scale(g)));
    if (!thin_pen(g)) return g.drawPolyline(l);
    QPainterPath p;
    p.addPolygon(l);
    fill_stroke(g, p);
}

void s_polygon(QPainter& g, const QPolygonF& l) {
    if (!thin_pen(g)) return g.drawPolygon(l);
    QPainterPath p;
    p.addPolygon(l);
    p.closeSubpath();
    s_path(g, p);
}

void s_rect(QPainter& g, const QRectF& r) {
    if (!thin_pen(g)) return g.drawRect(r);
    QPainterPath p;
    p.addRect(r);
    s_path(g, p);
}

void s_ellipse(QPainter& g, const QPointF& c, double rx, double ry) {
    if (!thin_pen(g)) return g.drawEllipse(c, rx, ry);
    QPainterPath p;
    p.addEllipse(c, rx, ry);
    s_path(g, p);
}

double snap_of(double width_px) { return (int(std::floor(width_px + 0.5)) % 2) ? 0.5 : 0.0; }

namespace {

QPointF snapped(const QPainter& g, const QPointF& p) {
    const QTransform t = g.combinedTransform();
    const double s = snap_of(g.pen().widthF() * dev_scale(g));
    const QPointF d = t.map(p);
    return t.inverted().map(QPointF(std::floor(d.x() + 0.5) + s, std::floor(d.y() + 0.5) + s));
}

}  // namespace

void snap_line(QPainter& g, QPointF a, QPointF b) {
    if (raster_dev(g)) {
        const QTransform t = g.combinedTransform();
        const QPointF da = t.map(a), db = t.map(b);
        if (std::abs(da.x() - db.x()) < 1e-4 || std::abs(da.y() - db.y()) < 1e-4) a = snapped(g, a), b = snapped(g, b);
    }
    s_line(g, a, b);
}

void snap_rect(QPainter& g, const QRectF& r) {
    if (!raster_dev(g)) return g.drawRect(r);
    s_rect(g, QRectF(snapped(g, r.topLeft()), snapped(g, r.bottomRight())));
}

void draw_marker(QPainter& g, const QPointF& at, const QPainterPath& m, bool hv) {
    if (!raster_dev(g)) {
        g.save();
        g.translate(at);
        g.drawPath(m);
        g.restore();
        return;
    }
    const QTransform t = g.combinedTransform();
    const double k = dev_scale(g);
    const QPointF d = t.map(at);
    const double X = std::floor(d.x() + 0.5), Y = std::floor(d.y() + 0.5);
    g.save();
    g.resetTransform();
    QPen pen = g.pen();
    pen.setWidthF(pen.widthF() * k);
    g.setPen(pen);
    QPainterPath p;
    if (hv) {
        const double s = snap_of(pen.widthF());
        for (int i = 0; i < m.elementCount(); i++) {
            const QPainterPath::Element e = m.elementAt(i);
            const QPointF v(X + std::floor(e.x * k + 0.5) + s, Y + std::floor(e.y * k + 0.5) + s);
            if (e.isMoveTo()) p.moveTo(v);
            else p.lineTo(v);
        }
    } else {
        QTransform mt;
        mt.translate(X + 0.5, Y + 0.5);
        mt.scale(k, k);
        p = mt.map(m);
    }
    s_path(g, p);
    g.restore();
}

void tick_mark(QPainter& g, const QPointF& base, const QPointF& delta) {
    QPainterPath m;
    m.lineTo(delta);
    if (!raster_dev(g)) return g.drawLine(base, base + delta);
    draw_marker(g, base, m, true);
}

bool light(const QColor& c) { return 0.2126 * c.redF() + 0.7152 * c.greenF() + 0.0722 * c.blueF() >= 0.5; }

QPainterPath marker_path(char m, double ms) {
    QPainterPath p;
    const double r = ms / 2;
    switch (m) {
        case 'o': p.addEllipse(QPointF(0, 0), r, r); break;
        case 'x':
            p.moveTo(-r, -r), p.lineTo(r, r);
            p.moveTo(-r, r), p.lineTo(r, -r);
            break;
        case '+':
            p.moveTo(-r, 0), p.lineTo(r, 0);
            p.moveTo(0, -r), p.lineTo(0, r);
            break;
        case '^':
            p.moveTo(0, -r), p.lineTo(-r, r), p.lineTo(r, r), p.closeSubpath();
            break;
        default: p.addEllipse(QPointF(0, 0), r, r);
    }
    return p;
}

}  // namespace lamina::app::save::drawing
