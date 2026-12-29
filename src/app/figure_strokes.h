// Lines and markers of a saved figure stroked as matplotlib's Agg strokes them.
#pragma once

#include <vector>

#include <QColor>
#include <QPainter>
#include <QPainterPath>
#include <QPen>
#include <QPointF>
#include <QPolygonF>
#include <QRectF>

#include "stroke_fill.h"

namespace lamina::app::save::drawing {

struct Poly {
    QPolygonF pts;
    QRectF bb;
};

Poly poly_of(QPolygonF pts);
bool near(const QRectF& bb, const QRectF& clip, double m);

// On a picture Qt's raster engine draws a pen no wider than a device pixel as a cosmetic hairline: lighter than Agg's
// coverage of a thin line, and small closed loops almost vanish. Such a pen is filled as its outline, as Agg fills it
// (a wider pen: Qt's stroke and Agg's agree). A PDF or an SVG gets the plain call.
bool raster_dev(const QPainter& g);

double dev_scale(const QPainter& g);

// a path of a painter's own: Qt makes a path's drawing data on its first use and keeps it in the path with no lock, so
// two bands that draw one path at the same moment can read it half made (a save that never ended)
QPainterPath own(const QPainterPath& p);

void s_path(QPainter& g, const QPainterPath& p);
void s_line(QPainter& g, const QPointF& a, const QPointF& b);

// the lines of one pen as s_polyline draws them one after the other (a pair of points: as s_line does)
StrokeSet strokes_of(const QPen& pen, const std::vector<Poly>& lines, double ppt);

void s_polyline(QPainter& g, const QPolygonF& line);
void s_polygon(QPainter& g, const QPolygonF& l);
void s_rect(QPainter& g, const QRectF& r);
void s_ellipse(QPainter& g, const QPointF& c, double rx, double ry);

// Agg's pixel snapping (PathSnapper) of a path of horizontal and vertical pieces only: each vertex to floor(v + 0.5)
// device pixels, plus half a pixel when the line is an odd number of pixels wide (rounded)
double snap_of(double width_px);

void snap_line(QPainter& g, QPointF a, QPointF b);
void snap_rect(QPainter& g, const QRectF& r);

// a marker as Agg's draw_markers puts it on a picture: at the device pixel nearest 'at' (its centre; a marker of
// horizontal and vertical pieces only, '+' or a tick: at its corner, each vertex snapped), with the painter's pen and
// brush; 'm' in points about (0, 0)
void draw_marker(QPainter& g, const QPointF& at, const QPainterPath& m, bool hv);

// a tick: a marker of one piece from 'base', 'delta' long (points)
void tick_mark(QPainter& g, const QPointF& base, const QPointF& delta);

bool light(const QColor& c);

// mpl markers, 'ms' points across: o x ^ + (markers.py paths), 'own' fill for o
QPainterPath marker_path(char m, double ms);

}  // namespace lamina::app::save::drawing
