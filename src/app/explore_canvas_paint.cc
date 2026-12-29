#include "explore_canvas_paint.h"

#include <algorithm>
#include <cmath>

#include <QBrush>
#include <QColor>
#include <QFont>
#include <QFontMetricsF>
#include <QImage>
#include <QLineF>
#include <QPainterPath>
#include <QPen>
#include <QPointF>
#include <QPolygonF>
#include <QSizeF>

#include "overlay_style.h"

namespace lamina::app {

void paint_voids(QPainter& p, const VoidLayer& voids, const QRectF& t, const QRectF& f, double s) {
    auto at = [&](double x, double y) { return QPointF(f.left() + x * s, f.top() + y * s); };
    auto off = [&](const QPointF& c, double r) {
        return c.x() + r < t.left() || c.x() - r > t.right() || c.y() + r < t.top() || c.y() - r > t.bottom();
    };
    p.save();
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setBrush(Qt::NoBrush);
    const QColor edge(0, 0, 0, 170), amber = look::amber();
    auto ring = [&](const VoidLayer::Ring& o, const std::array<QPen, 2>& pens) {
        p.save();
        p.translate(at(o.x, o.y));
        if (o.angle != 0) p.rotate(o.angle);
        for (const QPen& pen : pens) {
            p.setPen(pen);
            p.drawEllipse(QPointF(0, 0), o.rx * s, o.ry * s);
        }
        p.restore();
    };
    // a grid panel's outline stays inside its tile
    auto clip = [&](const QRectF& c) {
        if (!c.isNull()) p.setClipRect(QRectF(at(c.left(), c.top()), QSizeF(c.width() * s, c.height() * s)),
                                       Qt::IntersectClip);
    };
    for (const auto& o : voids.outlines) {
        if (off(at(o.x, o.y), std::max(o.rx, o.ry) * s + 4)) continue;
        const Qt::PenStyle st = o.dashed ? look::kScreenDash : Qt::SolidLine;
        p.save();
        clip(o.clip);
        ring(o, {QPen(o.dark ? QColor(255, 255, 255, 170) : edge, 1.4 + 1.2 * o.width, st), QPen(QColor(o.dark ? Qt::black : Qt::white), 1.2 * o.width, st)});
        p.restore();
    }
    for (const auto& m : voids.marks) {
        const QPointF c = at(m.x, m.y);
        if (off(c, 8)) continue;
        p.save();
        clip(m.clip);
        p.setPen(QPen(edge, 1.0));
        p.setBrush(m.own ? QBrush(Qt::white) : QBrush(Qt::NoBrush));
        p.drawEllipse(c, look::kCentrePx, look::kCentrePx);
        if (!m.own) {
            p.setPen(QPen(QColor(Qt::white), 1.4));
            p.drawEllipse(c, 2.4, 2.4);
        }
        p.restore();
    }
    p.setBrush(Qt::NoBrush);
    for (const auto& o : voids.regions)
        if (!off(at(o.x, o.y), std::max(o.rx, o.ry) * s + 4)) ring(o, {QPen(edge, 2.4, look::kScreenDots), QPen(amber, 1.2, look::kScreenDots)});
    for (const auto& m : voids.points) {
        const QPointF c = at(m.x, m.y);
        if (off(c, 8)) continue;
        const double r = look::kExtremumPx.of(m.own);
        for (const QPen& pen : {QPen(edge, m.own ? 3.0 : 2.4), QPen(amber, m.own ? 1.6 : 1.0)}) {
            p.setPen(pen);
            p.drawLine(QPointF(c.x() - r, c.y()), QPointF(c.x() + r, c.y()));
            p.drawLine(QPointF(c.x(), c.y() - r), QPointF(c.x(), c.y() + r));
        }
    }
    p.restore();
}

void paint_critical(QPainter& p, const CritLayer& crit, const QRectF& t, const QRectF& f, double s) {
    p.save();
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setBrush(Qt::NoBrush);
    const QColor dark(0, 0, 0, 170);
    for (const auto& c : crit.points) {
        const double cx = f.left() + c.x * s, cy = f.top() + c.y * s, r = look::kCriticalPx.of(c.own);
        if (cx + 8 < t.left() || cx - 8 > t.right() || cy + 8 < t.top() || cy - 8 > t.bottom()) continue;
        const char marker = look::kCritical[size_t(c.kind)].marker;
        for (const QPen& pen : {QPen(dark, c.own ? 3.2 : 2.4), QPen(look::critical(c.kind), c.own ? 1.8 : 1.0)}) {
            p.setPen(pen);
            if (marker == 'o') {
                p.drawEllipse(QPointF(cx, cy), r, r);
            } else if (marker == '+') {
                p.drawLine(QPointF(cx - r, cy), QPointF(cx + r, cy));
                p.drawLine(QPointF(cx, cy - r), QPointF(cx, cy + r));
            } else if (marker == 'x') {
                const double q = 0.8 * r;
                p.drawLine(QPointF(cx - q, cy - q), QPointF(cx + q, cy + q));
                p.drawLine(QPointF(cx - q, cy + q), QPointF(cx + q, cy - q));
            } else {
                const QPointF tri[3] = {QPointF(cx, cy - r), QPointF(cx + 0.87 * r, cy + 0.5 * r),
                                        QPointF(cx - 0.87 * r, cy + 0.5 * r)};
                p.drawPolygon(tri, 3);
            }
        }
    }
    p.restore();
}

bool paint_flow(QPainter& p, const FlowLayer& fl, const QRectF& t, const QRectF& f, const QRectF& band, const std::function<bool()>& late) {
    auto at = [&](double fx, double fy) { return QPointF(f.left() + fx * f.width(), f.top() + fy * f.height()); };
    p.save();
    p.setClipRect(t, Qt::IntersectClip);
    p.setRenderHint(QPainter::Antialiasing, true);
    // a group's pieces that follow on from each other (one line's, in order) stroked as one polyline: a cap at its
    // two ends only, not at every piece (the stroker's round caps were most of the time); pieces wholly off the
    // map (a zoomed view) left out
    const QRectF keep = t.intersected(band).adjusted(-4, -4, 4, 4);
    std::vector<QPolygonF> runs;
    for (const auto& g : fl.groups) {
        if (late()) {
            p.restore();
            return false;
        }
        runs.clear();
        bool joined = false;
        for (const QLineF& q : g.segs) {
            const QPointF a = at(q.x1(), q.y1()), b = at(q.x2(), q.y2());
            if (std::max(a.x(), b.x()) < keep.left() || std::min(a.x(), b.x()) > keep.right() ||
                std::max(a.y(), b.y()) < keep.top() || std::min(a.y(), b.y()) > keep.bottom()) {
                joined = false;
                continue;
            }
            if (joined && !runs.empty() && runs.back().back() == a) {
                // a point closer than half a pixel to the last kept one replaces it (the line's own end stays)
                QPolygonF& r = runs.back();
                if (r.size() >= 2 && std::abs(a.x() - r[r.size() - 2].x()) + std::abs(a.y() - r[r.size() - 2].y()) < 0.5)
                    r.back() = b;
                else
                    r.append(b);
            } else {
                runs.emplace_back(QPolygonF{a, b});
            }
            joined = true;
        }
        const bool white = g.colour == QColor(Qt::white);     // a coloured line a little wider: its hue must read
        p.setPen(QPen(QColor(0, 0, 0, int(std::lround(150 * g.alpha))), white ? 1.1 * fl.width + 1.3 : 1.8 * fl.width + 1.4, Qt::SolidLine,
                      Qt::RoundCap, Qt::BevelJoin));
        auto stroke = [&] {
            for (size_t i = 0; i < runs.size(); i++) {
                if (i % 256 == 255 && late()) return;
                p.drawPolyline(runs[i]);
            }
        };
        stroke();
        QColor c = g.colour;
        c.setAlpha(int(std::lround(255 * g.alpha)));
        p.setPen(QPen(c, (white ? 1.1 : 1.8) * fl.width, Qt::SolidLine, Qt::RoundCap, Qt::BevelJoin));
        stroke();
    }
    std::vector<QLineF> heads;
    for (const auto& [fx, fy, dx, dy, flen] : fl.heads) {
        const double ex = dx * f.width(), ey = dy * f.height(), n = std::hypot(ex, ey);
        if (n <= 0) continue;
        const double ux = ex / n, uy = ey / n;
        const QPointF p1 = at(fx, fy);
        const double h = std::min(6.0, 0.4 * flen * f.width());      // a short line's head no bigger than the line
        heads.emplace_back(p1, p1 - QPointF(h * (0.87 * ux - 0.5 * uy), h * (0.87 * uy + 0.5 * ux)));
        heads.emplace_back(p1, p1 - QPointF(h * (0.87 * ux + 0.5 * uy), h * (0.87 * uy - 0.5 * ux)));
    }
    if (!heads.empty()) {
        p.setPen(QPen(QColor(0, 0, 0, 170), 2.6, Qt::SolidLine, Qt::RoundCap));
        p.drawLines(heads.data(), int(heads.size()));
        p.setPen(QPen(QColor("white"), 1.2, Qt::SolidLine, Qt::RoundCap));
        p.drawLines(heads.data(), int(heads.size()));
    }
    if (!fl.dots.empty()) {
        p.setPen(QPen(QColor(0, 0, 0, 170), 0.8));
        p.setBrush(QColor("white"));
        for (const QPointF& d : fl.dots) p.drawEllipse(at(d.x(), d.y()), 2.2, 2.2);
    }
    p.restore();
    return true;
}

void paint_flow_key(QPainter& p, const FlowLayer& fl, const QRectF& t) {
    if (fl.key_label.isEmpty()) return;
    p.save();
    p.setClipRect(t, Qt::IntersectClip);
    p.setRenderHints(QPainter::Antialiasing | QPainter::SmoothPixmapTransform, true);
    const QFontMetricsF fm(p.font());
    const double rw = 90, bw = std::max(rw + fm.horizontalAdvance(fl.key_lo) + fm.horizontalAdvance(fl.key_hi) + 28,
                                        fm.horizontalAdvance(fl.key_label) + 16);
    const double bh = 2 * fm.height() + 16;
    const QRectF box(t.right() - bw - 6, t.top() + 6, bw, bh);
    p.setPen(Qt::NoPen);
    p.setBrush(QColor(0, 0, 0, 120));
    p.drawRoundedRect(box, 4, 4);
    QImage ramp(256, 1, QImage::Format_RGB888);
    for (int i = 0; i < 256; i++)
        ramp.setPixelColor(i, 0, QColor(fl.key_lut[size_t(3 * i)], fl.key_lut[size_t(3 * i + 1)],
                                        fl.key_lut[size_t(3 * i + 2)]));
    const double y0 = box.top() + 6;
    const double xl = box.left() + 8 + fm.horizontalAdvance(fl.key_lo) + 6;
    p.drawImage(QRectF(xl, y0 + 2, rw, fm.height() - 4), ramp);
    p.setPen(Qt::white);
    p.drawText(QRectF(box.left() + 8, y0, xl - box.left() - 14, fm.height()), Qt::AlignRight | Qt::AlignVCenter,
               fl.key_lo);
    p.drawText(QRectF(xl + rw + 6, y0, fm.horizontalAdvance(fl.key_hi) + 2, fm.height()),
               Qt::AlignLeft | Qt::AlignVCenter, fl.key_hi);
    p.drawText(QRectF(box.left(), y0 + fm.height() + 2, box.width(), fm.height()), Qt::AlignCenter, fl.key_label);
    p.restore();
}

bool paint_over(QPainter& p, const MarkLayer& m, const QRectF& t, const QRectF& f, double pt, const std::function<bool()>& late) {
    p.save();
    p.setRenderHint(QPainter::Antialiasing, true);
    const QRectF keep = t.adjusted(-8, -8, 8, 8);
    auto at = [&](const QPointF& q) { return QPointF(f.left() + q.x() * f.width(), f.top() + q.y() * f.height()); };
    for (const bool edge : {true, false})
        for (const auto& l : m.lines) {
            if (edge && !l.edge) continue;
            QPen pen(edge ? QColor(0, 0, 0, 150) : l.colour, (l.width_pt + (edge ? 1.0 : 0.0)) * pt, Qt::SolidLine,
                     l.dashed ? Qt::FlatCap : Qt::RoundCap, Qt::RoundJoin);
            if (l.dashed) pen.setDashPattern(look::dashes(look::kDash, l.width_pt, l.width_pt + (edge ? 1.0 : 0.0)));
            p.setPen(pen);
            p.setBrush(Qt::NoBrush);
            QPolygonF run;
            const auto stroke = [&] {
                if (run.size() > 1 && run.boundingRect().adjusted(-1, -1, 1, 1).intersects(keep)) p.drawPolyline(run);
                run.clear();
            };
            for (size_t k = 0; k < l.segs.size(); k++) {
                if (k % 1024 == 1023 && late()) {
                    p.restore();
                    return false;
                }
                const QLineF& s = l.segs[k];
                const QPointF a = at(s.p1()), b = at(s.p2());
                if (run.isEmpty() || run.back() != a) stroke(), run << a;
                run << b;
            }
            stroke();
        }
    for (const auto& d : m.dots)
        for (const QPointF& q : d.at) {
            const QPointF c = at(q);
            if (!keep.contains(c)) continue;
            const double r = 0.5 * d.size_pt * pt;
            if (d.shape == 'o') {
                p.setPen(QPen(Qt::white, 0.9 * pt));
                p.setBrush(d.colour);
                p.drawEllipse(c, r, r);
                continue;
            }
            p.setBrush(Qt::NoBrush);
            for (const QPen& pen : {QPen(QColor(0, 0, 0, 170), 2.4 * pt, Qt::SolidLine, Qt::RoundCap), QPen(d.colour, 1.3 * pt, Qt::SolidLine, Qt::RoundCap)}) {
                p.setPen(pen);
                p.drawLine(c - QPointF(r, r), c + QPointF(r, r));
                p.drawLine(c - QPointF(r, -r), c + QPointF(r, -r));
            }
        }
    p.restore();
    return true;
}

void paint_labels(QPainter& p, const std::vector<ContourLabel>& labels, const QRectF& t, const QTransform& tr) {
    QFont font = p.font();
    font.setPointSizeF(std::max(7.0, font.pointSizeF() - 2));
    p.setFont(font);
    const QFontMetricsF fm(font);
    p.setRenderHint(QPainter::Antialiasing, true);
    std::vector<QPolygonF> taken;       // (a label that would overlap one drawn already is left out)
    for (const auto& l : labels) {
        const QPointF at = tr.map(QPointF(l.x, l.y));
        if (!t.contains(at)) continue;
        const QRectF box(-fm.horizontalAdvance(l.text) / 2 - 2, -fm.height() / 2, fm.horizontalAdvance(l.text) + 4,
                         fm.height());
        QTransform place;
        place.translate(at.x(), at.y());
        place.rotate(l.angle);
        const QPolygonF area = place.map(QPolygonF(box));
        if (std::any_of(taken.begin(), taken.end(), [&](const QPolygonF& q) { return q.intersects(area); })) continue;
        taken.push_back(area);
        p.save();
        p.translate(at);
        p.rotate(l.angle);
        QPainterPath path;
        path.addText(box.left() + 2, box.top() + fm.ascent(), font, l.text);
        const bool dark = qGray(l.colour.rgb()) < 128;
        p.setPen(QPen(dark ? QColor(255, 255, 255, 200) : QColor(0, 0, 0, 200), 2.5));
        p.setBrush(Qt::NoBrush);
        p.drawPath(path);
        p.fillPath(path, l.colour);
        p.restore();
    }
}

QRectF flow_place(const std::array<double, 4>& of, const std::array<double, 4>& in, const QRectF& to) {
    if (of == in || !(in[2] > in[0] && in[3] > in[1])) return to;
    const double kx = to.width() / (in[2] - in[0]), ky = to.height() / (in[3] - in[1]);
    return QRectF(to.left() + (of[0] - in[0]) * kx, to.top() + (of[1] - in[1]) * ky, (of[2] - of[0]) * kx, (of[3] - of[1]) * ky);
}

}  // namespace lamina::app
