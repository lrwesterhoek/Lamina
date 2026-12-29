#include "explore_canvas_strokes.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <utility>

#include <QColor>
#include <QImage>
#include <QPainter>
#include <QPainterPath>
#include <QPoint>
#include <QPointF>
#include <QPolygonF>
#include <QRect>
#include <QSize>
#include <QTransform>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "../analysis/explore/explore_view.h"
#include "overlay_style.h"
#include "quiver.h"
#include "stroke_fill.h"
#include "vector_arrows.h"

namespace lamina::app {

namespace ex = lamina::explore;

constexpr double kRounding = 1e-6;         // of a pixel: what a view of whole ones may be off by

QSize device_size(const QRectF& place, double dpr) {
    return QSize(std::max(1, int(place.width() * dpr + kRounding)), std::max(1, int(place.height() * dpr + kRounding)));
}

CanvasLayout canvas_layout(const CanvasGeom& g, int w, int h, double aspect) {
    CanvasLayout L;
    const QRectF area(kMarginLeft, kMarginTop, std::max(10.0, g.size.width() - kMarginLeft - kMarginRight),
                      std::max(10.0, g.size.height() - kMarginTop - g.bottom));
    if (w <= 0 || h <= 0) {
        L.t = L.on = area;
        L.px = device_size(area, g.dpr);
        return L;
    }
    const auto& v = g.view;
    const double vw = (v[2] - v[0]) * w, vh = (v[3] - v[1]) * h;
    const double high = vh * (aspect > 0 ? aspect : 1.0);            // rectangular cells drawn as such
    const double scale = std::min(area.width() / vw, area.height() / high);
    const double tw = vw * scale, th = high * scale;
    const QRectF t(area.left() + (area.width() - tw) / 2, area.top() + (area.height() - th) / 2, tw, th);
    const double sx = t.width() / vw, sy = t.height() / vh;
    const int x0 = int(std::floor(v[0] * w + kRounding)), y0 = int(std::floor(v[1] * h + kRounding));
    const int x1 = std::max(x0 + 1, int(std::ceil(v[2] * w - kRounding))), y1 = std::max(y0 + 1, int(std::ceil(v[3] * h - kRounding)));
    // (by whole pixels of the screen: a picture shrunk to them is drawn as it is)
    const auto past = [&](double by) { return std::round(by * g.dpr) / g.dpr; };
    L.t = t;
    L.src = QRect(x0, y0, x1 - x0, y1 - y0);
    L.on = t.adjusted(-past((v[0] * w - x0) * sx), -past((v[1] * h - y0) * sy), past((x1 - v[2] * w) * sx), past((y1 - v[3] * h) * sy));
    L.f = QRectF(t.left() - v[0] * w * sx, t.top() - v[1] * h * sy, w * sx, h * sy);
    L.px = device_size(L.on, g.dpr);
    return L;
}

QImage shrink_shown(const uint8_t* rgb, int w, int h, const QRect& src, QSize size) {
    if (!(src.width() > size.width() || src.height() > size.height())) return QImage();
    if (src.left() < 0 || src.top() < 0 || src.right() >= w || src.bottom() >= h) return QImage();
    const int tw = std::min(src.width(), size.width()), th = std::min(src.height(), size.height());
    const auto small = ex::area_downscale(rgb, int64_t(3) * w, src.left(), src.top(), src.width(), src.height(), tw, th);
    QImage out(tw, th, QImage::Format_RGB888);
    for (int y = 0; y < th; y++) std::copy_n(small.begin() + std::ptrdiff_t(size_t(y) * 3 * size_t(tw)), size_t(3 * tw), out.scanLine(y));
    return out;
}

void add_arrow(std::vector<QLineF>& lines, double x0, double y0, double ex, double ey) {
    const double n = std::hypot(ex, ey);
    if (n < 0.5) return;
    const double x1 = x0 + ex, y1 = y0 + ey, head = std::min(0.35 * n, 6.0), ux = ex / n, uy = ey / n;
    lines.emplace_back(x0, y0, x1, y1);
    lines.emplace_back(x1, y1, x1 - head * (0.87 * ux - 0.5 * uy), y1 - head * (0.87 * uy + 0.5 * ux));
    lines.emplace_back(x1, y1, x1 - head * (0.87 * ux + 0.5 * uy), y1 - head * (0.87 * uy - 0.5 * ux));
}

std::array<QPen, 2> arrow_pens() {               // the dark edges first
    return {QPen(QColor(0, 0, 0, 170), 2.6, Qt::SolidLine, Qt::RoundCap), QPen(QColor("white"), 1.2, Qt::SolidLine, Qt::RoundCap)};
}

double arrow_unit(const ArrowLayer& a, const QRectF& f, int w, int h) {      // one unit of dx, dy on screen
    return a.length * a.spacing * std::min(f.width() / w, f.height() / h);
}

QPolygonF painted_arrow(const ArrowLayer& a, size_t k, const QPointF& at, double sx) {
    const double unit = a.length * a.spacing * sx, shaft = std::max(1e-9, kVectorShaft * a.spacing * sx);
    const double ex = a.dx[k] * unit, ey = a.dy[k] * unit;
    return placed(arrow_poly(std::hypot(ex, ey) / shaft, 3, 5, 4.5, "middle"), at, ex, ey, shaft);
}

namespace {

// maps' vectors: filled, in bands side by side
QImage fill_arrows(const ArrowLayer* of, size_t count, const ContourKey& key) {
    const double sx = key.f.width() / key.w, sy = key.f.height() / key.h;
    QImage pic = clear_layer(key.dev);
    std::vector<std::vector<QPolygonF>> shapes(count);
    std::vector<QRectF> clips(count, key.t);
    for (size_t i = 0; i < count; i++) {
        const ArrowLayer& a = of[i];
        const size_t n = a.x.size();
        shapes[i].resize(n);
        if (!a.clip.isNull())
            clips[i] = key.t.intersected(QRectF(key.f.left() + a.clip.x() * sx, key.f.top() + a.clip.y() * sy, a.clip.width() * sx,
                                                a.clip.height() * sy));
#pragma omp parallel for schedule(static)
        for (size_t k = 0; k < n; k++)
            shapes[i][k] = painted_arrow(a, k, {key.f.left() + a.x[k] * sx, key.f.top() + a.y[k] * sy}, sx);
    }
    const int bands = std::max(1, std::min(omp_get_max_threads(), pic.height() / 64));
    uchar* const bits = pic.bits();
    const qsizetype line = pic.bytesPerLine();
#pragma omp parallel for schedule(static)
    for (int b = 0; b < bands; b++) {
        const int y0 = int(int64_t(pic.height()) * b / bands), y1 = int(int64_t(pic.height()) * (b + 1) / bands);
        QImage part(bits + y0 * line, pic.width(), y1 - y0, line, pic.format());
        const QRectF shown(0, y0 / key.dpr, pic.width() / key.dpr, (y1 - y0) / key.dpr);
        QPainter p(&part);
        p.setTransform(QTransform(key.dpr, 0, 0, key.dpr, 0, -y0));
        p.setRenderHint(QPainter::Antialiasing, true);
        p.setPen(Qt::NoPen);
        for (size_t i = 0; i < count; i++) {
            if (!clips[i].intersects(shown)) continue;
            p.setClipRect(clips[i]);
            for (size_t k = 0; k < shapes[i].size(); k++) {
                const QRectF box = shapes[i][k].boundingRect();
                if (box.bottom() < shown.top() - 1 || box.top() > shown.bottom() + 1) continue;
                p.setBrush(QColor(of[i].colours[k]));
                p.drawPolygon(shapes[i][k]);
            }
        }
    }
    pic.setDevicePixelRatio(key.dpr);
    return pic;
}

}  // namespace

QImage stroke_arrows(const std::vector<ArrowLayer>& painted, const ContourKey& key) {
    return fill_arrows(painted.data(), painted.size(), key);
}

QImage stroke_arrows(const ArrowLayer& a, const ContourKey& key) {
    if (a.painted) return fill_arrows(&a, 1, key);
    const double sx = key.f.width() / key.w, sy = key.f.height() / key.h, unit = arrow_unit(a, key.f, key.w, key.h);
    std::vector<QLineF> lines;
    for (size_t k = 0; k < a.x.size(); k++) {
        const double ex = a.dx[k] * unit, ey = a.dy[k] * unit;
        add_arrow(lines, key.f.left() + a.x[k] * sx - ex / 2, key.f.top() + a.y[k] * sy - ey / 2, ex, ey);     // centred on the block
    }
    QImage pic = clear_layer(key.dev);
    QTransform to_device;
    to_device.scale(key.dpr, key.dpr);
    // (as QPainter::drawLines strokes them: 16 lines to an outline)
    std::vector<StrokeSet> sets;
    for (const QPen& pen : arrow_pens())
        for (size_t k = 0; k < lines.size(); k++) {
            if (k % 16 == 0) sets.emplace_back().pen = pen;
            sets.back().pts.push_back(lines[k].p1());
            sets.back().pts.push_back(lines[k].p2());
            sets.back().end_line();
        }
    fill_strokes(pic, to_device, painter_clip(to_device, key.t), sets);
    pic.setDevicePixelRatio(key.dpr);
    return pic;
}

ContourKey contour_key(const CanvasGeom& g, int w, int h, double aspect) {
    const CanvasLayout L = canvas_layout(g, w, h, aspect);
    ContourKey k;
    k.dev = QSize(int(g.size.width() * g.dpr), int(g.size.height() * g.dpr));
    k.dpr = g.dpr, k.pt = g.pt;
    k.t = L.t, k.f = L.f, k.w = w, k.h = h;
    return k;
}

QImage clear_layer(QSize size) {
    // (filled by one thread: calloc's untouched pages, first written by the threads that stroke, cost more than this)
    QImage layer(size, QImage::Format_ARGB32_Premultiplied);
    layer.fill(Qt::transparent);
    return layer;
}

QImage stroke_contours(const std::vector<ContourLayer>& layers, const ContourKey& key, const QRect& part) {
    const QRect of = part.isNull() ? QRect(QPoint(0, 0), key.dev) : part & QRect(QPoint(0, 0), key.dev);
    QImage layer = clear_layer(of.size());
    QTransform to_canvas, to_device;
    to_canvas.translate(key.f.left(), key.f.top());
    to_canvas.scale(key.f.width() / std::max(1, key.w), key.f.height() / std::max(1, key.h));
    to_device.scale(key.dpr, key.dpr);
    std::vector<StrokeSet> sets(layers.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t k = 0; k < layers.size(); k++) {
        const ContourLayer& c = layers[k];
        StrokeSet& s = sets[k];
        s.pen = QPen(c.colour, std::max(0.6, c.width_pt * key.pt), c.dashed ? look::kScreenDash : Qt::SolidLine, Qt::RoundCap,
                     Qt::RoundJoin);
        s.pts.reserve(size_t(c.path.elementCount()));
        for (int i = 0; i < c.path.elementCount(); i++) {
            const QPainterPath::Element e = c.path.elementAt(i);
            if (e.isMoveTo()) s.end_line();
            s.pts.push_back(to_canvas.map(QPointF(e.x, e.y)));
        }
        s.end_line();
    }
    fill_strokes(layer, to_device, painter_clip(to_device, key.t), sets, 0, of.topLeft());
    layer.setDevicePixelRatio(key.dpr);
    return layer;
}

}  // namespace lamina::app
