// lamina-app --stroke-check: fill_strokes against QPainter (stroke_fill.h)
#include <QImage>
#include <QPainter>
#include <QPainterPath>
#include <QPainterPathStroker>
#include <QPolygonF>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>

#include <boost/json.hpp>

#include "stroke_fill.h"

namespace lamina::app {

namespace {
struct Apart {
    int64_t pictures = 0, differ = 0, pixels = 0, worst = 0;
    void add(const QImage& a, const QImage& b) {
        int64_t d = 0;
        for (int y = 0; y < a.height(); y++) {
            const QRgb* p = reinterpret_cast<const QRgb*>(a.constScanLine(y));
            const QRgb* q = reinterpret_cast<const QRgb*>(b.constScanLine(y));
            for (int x = 0; x < a.width(); x++) {
                if (p[x] == q[x]) continue;
                d++;
                for (int s = 0; s < 32; s += 8)
                    worst = std::max<int64_t>(worst, std::abs(int(p[x] >> s & 255) - int(q[x] >> s & 255)));
            }
        }
        pictures++, pixels += d, differ += d > 0;
    }
    boost::json::object json() const {
        return {{"pictures", pictures}, {"differ", differ}, {"pixels", pixels}, {"worst", worst}};
    }
};
}  // namespace

int stroke_check(int pictures) {
    std::mt19937 rng(7);
    const auto u = [&rng] { return double(rng()) / 4294967296.0; };
    // lines drawn one by one, as one outline, dashed (inside the picture: Qt's dashes shift where a line leaves it);
    // on one thread and on several; a picture and the same part of a larger one
    Apart apart[3], threads, part;
    for (int t = 0; t < pictures; t++) {
        const bool each = t % 2 == 0, opaque = u() < 0.5;
        const double scale = 1 + 3 * u(), width = 0.3 + 1.5 * u();
        const bool dashed = u() < 0.25;
        const bool open = each && !dashed && width * scale > 1;    // (as drawPolyline has it: a closed line's ends get caps)
        const double most = dashed ? (90 / scale - 4) / 28 : 1;    // (into the picture)
        QTransform to_device;
        to_device.translate(3 * u(), 2 * u());
        to_device.scale(scale, scale);
        StrokeSet s;
        s.pen = QPen(QColor(int(256 * u()), int(256 * u()), int(256 * u()), u() < 0.3 ? 140 : 255), width, Qt::SolidLine,
                     Qt::RoundCap, Qt::RoundJoin);
        if (dashed) s.pen.setDashPattern({1 + 4 * u(), 0.5 + 3 * u()});
        s.each = each;
        s.open = open;
        std::vector<QPolygonF> lines;
        const int count = 1 + int(12 * u() * u());
        for (int l = 0; l < count; l++) {
            // steps from far below a pixel to a good part of the picture; repeated points; closed lines, some closed twice
            const double step = std::pow(10.0, -2 + 2.3 * u());
            QPointF p(2 + 26 * u(), 2 + 26 * u());
            QPolygonF line;
            const int points = 2 + int(8 * u());
            for (int i = 0; i < points; i++) {
                line << p;
                if (u() < 0.9) p += QPointF(step * (u() - 0.5), step * (u() - 0.5));
                if (dashed) p = QPointF(std::clamp(p.x(), 2.0, 30.0), std::clamp(p.y(), 2.0, 30.0));
            }
            for (QPointF& q : line) q = QPointF(2 + (q.x() - 2) * most, 2 + (q.y() - 2) * most);
            if (u() < 0.5) {
                line << line[0];
                if (u() < 0.3) line << line[0];
            }
            lines.push_back(line);
            for (const QPointF& q : line) s.pts.push_back(q);
            s.end_line();
        }
        QImage qt(100, 100, opaque ? QImage::Format_RGB32 : QImage::Format_ARGB32_Premultiplied);
        qt.fill(opaque ? QColor(int(256 * u()), 90, 200) : QColor(Qt::transparent));
        QImage own = qt.copy(), many = qt.copy();
        {
            QPainter g(&qt);
            g.setRenderHint(QPainter::Antialiasing);
            g.setTransform(to_device);
            QPainterPath all;
            for (const QPolygonF& line : lines) {
                if (open || (dashed && each && width * scale > 1)) {
                    g.setPen(s.pen);
                    g.drawPolyline(line);
                } else {
                    QPainterPath one;
                    one.addPolygon(line);
                    if (each) g.fillPath(QPainterPathStroker(s.pen).createStroke(one), s.pen.brush());
                    else all.addPath(one);
                }
            }
            if (!each) g.fillPath(QPainterPathStroker(s.pen).createStroke(all), s.pen.brush());
        }
        fill_strokes(own, to_device, own.rect(), {s}, 1);
        fill_strokes(many, to_device, many.rect(), {s}, 5);
        apart[dashed ? 2 : each ? 0 : 1].add(qt, own);
        threads.add(own, many);
        // a window of 40 by 40 pixels at (30, 30), the lines cut off well outside it
        QTransform shifted = to_device * QTransform::fromTranslate(-30, -30);
        QImage window = QImage(40, 40, own.format());
        window.fill(opaque ? QColor(own.pixel(99, 99)) : QColor(Qt::transparent));
        QImage whole(100, 100, own.format());
        whole.fill(opaque ? QColor(own.pixel(99, 99)) : QColor(Qt::transparent));
        fill_strokes(window, shifted, window.rect(), {s}, 1);
        fill_strokes(whole, to_device, whole.rect(), {s}, 1);
        part.add(whole.copy(30, 30, 40, 40), window);
    }
    // clip rectangles, many with an edge on half a pixel of a fractional screen scale
    Apart clips;
    for (int t = 0; t < pictures; t++) {
        const double scale = std::vector<double>{1, 1.25, 1.5, 1.75, 2, 1 + 2 * u()}[size_t(6 * u())];
        QTransform to_device;
        if (u() < 0.5) to_device.translate(3 * u(), 2 * u());
        to_device.scale(scale, scale);
        const auto at = [&](double most) { return u() < 0.5 ? most * u() : std::floor(most * u()) + 0.5 * int(3 * u()); };
        const QRectF r(at(20), at(20), 1 + at(20), 1 + at(20));
        QImage qt(100, 100, QImage::Format_ARGB32_Premultiplied);
        qt.fill(Qt::transparent);
        QImage own = qt.copy();
        {
            QPainter g(&qt);
            g.setTransform(to_device);
            g.setClipRect(r);
            g.resetTransform();
            g.fillRect(qt.rect(), Qt::white);
        }
        {
            QPainter g(&own);
            g.fillRect(painter_clip(to_device, r), Qt::white);
        }
        clips.add(qt, own);
    }
    std::cout << boost::json::serialize(boost::json::object{
                     {"clips", clips.json()}, {"each", apart[0].json()}, {"together", apart[1].json()}, {"dashed", apart[2].json()},
                     {"threads", threads.json()}, {"part", part.json()}}) << std::endl;
    return 0;
}

}  // namespace lamina::app
