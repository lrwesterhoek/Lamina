#include "explore_canvas_strokes.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <thread>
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
#include "../env_knobs.h"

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
    if (std::all_of(sets.begin(), sets.end(), [&](const StrokeSet& q) { return fills_strokes(pic, to_device, q.pen); })) {
        fill_strokes(pic, to_device, painter_clip(to_device, key.t), sets);
        pic.setDevicePixelRatio(key.dpr);
    } else {
        pic.setDevicePixelRatio(key.dpr);
        QPainter q(&pic);
        q.setClipRect(key.t);
        q.setRenderHint(QPainter::Antialiasing, true);
        for (const QPen& pen : arrow_pens()) q.setPen(pen), q.drawLines(lines.data(), int(lines.size()));
    }
    return pic;
}

namespace {

struct StrokeLine {
    std::vector<QPointF> pts;           // logical canvas pixels (tr.map of the level's path: the same numbers)
    bool closed = false;                 // its last point is its first (the stroker joins them)
    double x0 = 0, x1 = 0, y0 = 0, y1 = 0;   // its bounding box in device pixels
};

struct StrokeLevel {
    QPen pen;
    bool dashed = false;
    double reach = 0;                    // device pixels a stroke reaches past its line: half its width and a margin
    std::vector<StrokeLine> lines;
};

}  // namespace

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

// The contour layer: per level one QPainter::drawPath of its lines, stroked opaque and
// antialiased. Qt fills a stroke as one outline, and an outline of many thousand lines crossing the whole picture costs
// it seconds (its rasterizer sorts the cells of every pixel row, and a row of a crowded map holds thousands), so the
// layer is drawn in tiles of the picture instead, on several threads, with the same pixels:
//  - a tile is clipped to itself; a line that never comes near it adds nothing to its pixels, so only the lines whose
//    stroke can reach the tile are drawn there (all of them in one path per level, as before);
//  - a solid line is cut to the runs of its segments that come within reach of the tile (each run ends at a point well
//    outside it, so the outline inside the tile is the same); a dashed line is drawn whole (its dashes start at its
//    beginning);
//  - the levels are drawn in their order in every tile, so where lines of two levels meet they lie as before.
QImage stroke_contours(const std::vector<ContourLayer>& layers, const ContourKey& key, int threads, const QRect& part) {
    // the same pixels from the outlines' cells (stroke_fill.h): no walk of a tile's lines per pool of cells
    static const bool qt_only = Env::flag("LAMINA_QT_STROKES");      // (checks: the tiles below)
    if (!qt_only && !layers.empty() && !key.dev.isEmpty()) {
        const QRect of = part.isNull() ? QRect(QPoint(0, 0), key.dev) : part & QRect(QPoint(0, 0), key.dev);
        QImage layer = clear_layer(of.size());
        QTransform to_canvas, to_device;
        to_canvas.translate(key.f.left(), key.f.top());
        to_canvas.scale(key.f.width() / std::max(1, key.w), key.f.height() / std::max(1, key.h));
        to_device.scale(key.dpr, key.dpr);
        std::vector<StrokeSet> sets(layers.size());
        bool all = true;
#pragma omp parallel for schedule(dynamic, 1) reduction(&& : all)
        for (size_t k = 0; k < layers.size(); k++) {
            const ContourLayer& c = layers[k];
            StrokeSet& s = sets[k];
            s.pen = QPen(c.colour, std::max(0.6, c.width_pt * key.pt), c.dashed ? look::kScreenDash : Qt::SolidLine,
                         Qt::RoundCap, Qt::RoundJoin);
            all = all && fills_strokes(layer, to_device, s.pen);
            s.pts.reserve(size_t(c.path.elementCount()));
            for (int i = 0; i < c.path.elementCount(); i++) {
                const QPainterPath::Element e = c.path.elementAt(i);
                if (e.isMoveTo()) s.end_line();
                s.pts.push_back(to_canvas.map(QPointF(e.x, e.y)));
            }
            s.end_line();
        }
        if (all) {
            fill_strokes(layer, to_device, painter_clip(to_device, key.t), sets, threads, of.topLeft());
            layer.setDevicePixelRatio(key.dpr);
            return layer;
        }
    }
    if (!part.isNull()) return stroke_contours(layers, key, threads).copy(part & QRect(QPoint(0, 0), key.dev));
    const QSize size = key.dev;
    const double dpr = key.dpr, pt = key.pt;
    const QRectF clip = key.t;
    QTransform tr;
    tr.translate(key.f.left(), key.f.top());
    tr.scale(key.f.width() / std::max(1, key.w), key.f.height() / std::max(1, key.h));
    int tile = 128;
    QImage layer(size, QImage::Format_ARGB32_Premultiplied);
    layer.setDevicePixelRatio(dpr);
    layer.fill(Qt::transparent);
    if (layers.empty() || size.isEmpty()) return layer;
    std::vector<StrokeLevel> levels;
    for (const auto& c : layers) {
        StrokeLevel L;
        L.pen = QPen(c.colour, std::max(0.6, c.width_pt * pt), c.dashed ? look::kScreenDash : Qt::SolidLine, Qt::RoundCap,
                     Qt::RoundJoin);
        L.dashed = c.dashed;
        L.reach = 0.5 * L.pen.widthF() * dpr + 3.0;
        const QPainterPath p = tr.map(c.path);
        StrokeLine cur;
        auto flush = [&] {
            if (cur.pts.empty()) return;
            cur.closed = cur.pts.size() > 2 && cur.pts.front() == cur.pts.back();
            double x0 = cur.pts[0].x(), x1 = x0, y0 = cur.pts[0].y(), y1 = y0;
            for (const QPointF& q : cur.pts) {
                x0 = std::min(x0, q.x()), x1 = std::max(x1, q.x());
                y0 = std::min(y0, q.y()), y1 = std::max(y1, q.y());
            }
            cur.x0 = x0 * dpr, cur.x1 = x1 * dpr, cur.y0 = y0 * dpr, cur.y1 = y1 * dpr;
            L.lines.push_back(std::move(cur));
            cur = StrokeLine{};
        };
        for (int i = 0; i < p.elementCount(); i++) {
            const QPainterPath::Element e = p.elementAt(i);
            if (e.isMoveTo()) flush();
            cur.pts.emplace_back(e.x, e.y);
        }
        flush();
        levels.push_back(std::move(L));
    }
    tile = std::max(16, tile);
    const int tw = (size.width() + tile - 1) / tile, th = (size.height() + tile - 1) / tile;
    std::atomic<int> next{0};
    uchar* bits = layer.bits();                  // (detached once here: the threads' pictures share these bytes)
    const qsizetype bpl = layer.bytesPerLine();
    auto work = [&] {
        // a thread takes one tile at a time (a row at a time left the crowded rows to a few threads: the Mac's
        // scroll bench, 187 -> 152 ms), each tile a painter on its own picture over the shared bytes
        for (int idx; (idx = next++) < tw * th;) {
            const int row = idx / tw, col = idx % tw;
            const QRect dev(col * tile, row * tile, tile, tile);
            const QRect part = dev.intersected(QRect(QPoint(0, 0), size));
            QImage view(bits, size.width(), size.height(), bpl, QImage::Format_ARGB32_Premultiplied);
            view.setDevicePixelRatio(dpr);
            QPainter q(&view);
            q.setRenderHint(QPainter::Antialiasing, true);
            q.setClipRect(clip);
            q.setClipRect(QRectF(part.x() / dpr, part.y() / dpr, part.width() / dpr, part.height() / dpr),
                          Qt::IntersectClip);
            for (const StrokeLevel& L : levels) {
                // the device pixels a stroke may touch to change one of the tile's
                const double nx0 = part.left() - L.reach, nx1 = part.left() + part.width() + L.reach;
                const double ny0 = part.top() - L.reach, ny1 = part.top() + part.height() + L.reach;
                auto near = [&](double x0, double x1, double y0, double y1) {
                    return x1 >= nx0 && x0 <= nx1 && y1 >= ny0 && y0 <= ny1;
                };
                QPainterPath path;
                for (const StrokeLine& ln : L.lines) {
                    if (!near(ln.x0, ln.x1, ln.y0, ln.y1)) continue;
                    const size_t n = ln.pts.size();
                    auto seg_near = [&](size_t i) {        // segment i: points i, i + 1
                        const QPointF& a = ln.pts[i];
                        const QPointF& b = ln.pts[i + 1];
                        return near(std::min(a.x(), b.x()) * dpr, std::max(a.x(), b.x()) * dpr,
                                    std::min(a.y(), b.y()) * dpr, std::max(a.y(), b.y()) * dpr);
                    };
                    bool whole = L.dashed || n < 3;
                    if (!whole) {
                        whole = true;
                        for (size_t i = 0; i + 1 < n && whole; i++) whole = seg_near(i);
                    }
                    if (whole) {
                        path.moveTo(ln.pts[0]);
                        for (size_t i = 1; i < n; i++) path.lineTo(ln.pts[i]);
                        continue;
                    }
                    // the runs of segments within reach; a closed line starts after a segment out of reach, so that no
                    // run is cut at its first point
                    size_t start = 0;
                    if (ln.closed)
                        while (seg_near(start)) start++;
                    const size_t segs = n - 1;
                    bool open = false;
                    for (size_t s = 0; s < segs; s++) {
                        const size_t i = ln.closed ? (start + s) % segs : s;
                        if (!seg_near(i)) {
                            open = false;
                            continue;
                        }
                        if (!open) path.moveTo(ln.pts[i]);
                        path.lineTo(ln.pts[i + 1]);
                        open = true;
                    }
                }
                if (path.isEmpty()) continue;
                // a pen of its own: a QPen's private part is shared by its copies and fills its dash pattern on
                // first use, unguarded, so threads drawing with copies of one dashed pen raced on it
                q.setPen(QPen(L.pen.color(), L.pen.widthF(), L.pen.style(), Qt::RoundCap, Qt::RoundJoin));
                q.setBrush(Qt::NoBrush);
                q.drawPath(path);
            }
        }
    };
    if (threads <= 0) threads = int(std::max(1u, std::min(16u, std::thread::hardware_concurrency())));
    threads = std::min(threads, tw * th);   // (a tile each: capped at the rows, a crowded row kept a few threads busy)
    if (threads <= 1) {
        work();
    } else {
        std::vector<std::thread> pool;
        for (int i = 0; i < threads; i++) pool.emplace_back(work);
        for (auto& t : pool) t.join();
    }
    return layer;
}

}  // namespace lamina::app
