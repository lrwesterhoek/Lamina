// The place of a picture on the canvas, and the pictures made for that place on any thread: the map shrunk to the screen, the
// contour lines and arrows stroked.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <QImage>
#include <QLineF>
#include <QPen>
#include <QPointF>
#include <QPolygonF>
#include <QRect>
#include <QRectF>
#include <QSize>

#include "explore_layers.h"

namespace lamina::app {

// the margins around the picture, for the axes
constexpr double kMarginLeft = 54, kMarginBottom = 34, kMarginTop = 6, kMarginRight = 10, kMarginNoAxis = 6;

// the canvas's size and view, as a map worker sees it when the map is asked for: the worker shrinks the picture and
// strokes the contour layer for it, and the canvas uses them when it still has that size and view (else makes its own)
struct CanvasGeom {
    QSize size;                            // the widget (logical pixels; empty: none)
    double dpr = 1;                        // device pixels per logical pixel
    double pt = 1;                         // logical pixels per point (logicalDpiY / 72)
    std::array<double, 4> view{0, 0, 1, 1};
    double bottom = 34;                    // the margin under the picture: its axis' numbers and name
    bool operator==(const CanvasGeom&) const = default;
};
struct CanvasLayout {                      // where a w x h picture goes on a canvas of that geometry
    QRectF t;                              // the shown part's place (logical pixels)
    QRect src;                             // the picture pixels that it shows, those at its edges in part
    QRectF on;                             // where these lie: t, and what of them reaches past it
    QRectF f;                              // where the whole picture would lie
    QSize px;                              // the size of 'on' in device pixels
};
CanvasLayout canvas_layout(const CanvasGeom& g, int w, int h, double aspect);
QSize device_size(const QRectF& place, double dpr);
// the contour layer of these levels for a canvas of that geometry (its own picture of size * dpr device pixels), as
// MapCanvas strokes it: drawn in tiles on several threads, the same pixels as one drawPath per level
struct ContourKey {
    QSize dev;                             // the layer's device pixels
    double dpr = 0, pt = 0;
    QRectF t, f;
    int w = 0, h = 0;
    bool operator==(const ContourKey&) const = default;
};
ContourKey contour_key(const CanvasGeom& g, int w, int h, double aspect);
// 'part': only these device pixels of the layer (null: all of it), the same as the whole layer has there
QImage stroke_contours(const std::vector<ContourLayer>& layers, const ContourKey& key, int threads = 0,
                       const QRect& part = {});
QImage stroke_arrows(const ArrowLayer& arrows, const ContourKey& key);      // the layer of the arrows, their key aside
QImage stroke_arrows(const std::vector<ArrowLayer>& painted, const ContourKey& key);
QImage clear_layer(QSize size);            // a layer without a stroke
// the shown part of an RGB picture shrunk by area to the screen's pixels (null: no shrinking needed)
QImage shrink_shown(const uint8_t* rgb, int w, int h, const QRect& src, QSize size);
struct CanvasPrep {                        // made by the map worker for the canvas
    QImage scaled;                         // the shown part shrunk (null: none)
    QRect src;
    QSize size;
    QImage contours;                       // the contour layer (null: none)
    ContourKey key;
    QImage arrows;                         // the arrows' layer (null: none)
    ContourKey arrows_key;
};
// the filled arrows' outlines for a picture's pixel of sx x sy: the k-th's, its middle at 'at'
QPolygonF painted_arrow(const ArrowLayer& a, size_t k, const QPointF& at, double sx);
// the arrows of a map: a line with a head from (x0, y0) along (ex, ey), its pens (the dark edge first), and one unit of dx, dy on
// screen
void add_arrow(std::vector<QLineF>& lines, double x0, double y0, double ex, double ey);
std::array<QPen, 2> arrow_pens();
double arrow_unit(const ArrowLayer& a, const QRectF& f, int w, int h);

}  // namespace lamina::app
