// The layers over a map drawn one by one on a painter: voids, critical points, flow lines, marks, the numbers on contour lines.
#pragma once

#include <array>
#include <functional>
#include <vector>

#include <QPainter>
#include <QRectF>
#include <QTransform>

#include "explore_layers.h"

namespace lamina::app {

// the voids (explore_void_draw.h), the centres a dot on their own layer and a ring elsewhere, the field's extrema amber.
// 'f': where the overlays' whole picture lies, 's' its pixels' size; what lies outside t wholly is left out
void paint_under_lines(QPainter& p, const VoidLayer& voids, const QRectF& t, const QRectF& f, double s);      // the voids' tints
void paint_voids(QPainter& p, const VoidLayer& voids, const QRectF& t, const QRectF& f, double s);

// a marker per kind in its colour over a dark edge, large and thick on the slice's own layer
void paint_critical(QPainter& p, const CritLayer& crit, const QRectF& t, const QRectF& f, double s);

// the flow lines: each piece white (or its colour) over a dark edge at its own opacity (a path line fades
// in towards its later end, a streakline out towards its oldest matter), clipped to the map; arrowheads a fixed size
// on screen; a streakline's seed a dot. The lines that cross 'band' only; false: given up ('late')
bool paint_flow(QPainter& p, const FlowLayer& fl, const QRectF& t, const QRectF& f, const QRectF& band, const std::function<bool()>& late);

// the colour's key in the map's top-right corner: a ramp, its ends, what it is
void paint_flow_key(QPainter& p, const FlowLayer& fl, const QRectF& t);

// the lines and dots of set_marks ('f': where the picture that their fractions are of lies); false: given up ('late')
bool paint_over(QPainter& p, const MarkLayer& m, const QRectF& t, const QRectF& f, double pt, const std::function<bool()>& late);

// the numbers on the contour lines
void paint_labels(QPainter& p, const std::vector<ContourLabel>& labels, const QRectF& t, const QTransform& tr);

// where lines of the part 'of' of the plane lie on a frame 'to' that spans the part 'in'
QRectF flow_place(const std::array<double, 4>& of, const std::array<double, 4>& in, const QRectF& to);

}  // namespace lamina::app
