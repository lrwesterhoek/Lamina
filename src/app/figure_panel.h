// A panel of a saved figure: its axes' unit, the data's place on the page, its colours and its colour bar's ticks.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <QImage>
#include <QPainter>
#include <QPointF>
#include <QRectF>
#include <QTransform>

#include <boost/json.hpp>

#include "figure_io.h"
#include "figure_text.h"

namespace lamina::app::save::drawing {

struct UnitMap {
    std::string name = "Mpc";
    double k0 = 1, k1 = 1, o0 = 0, o1 = 0;
    double x(double v) const { return (v - o0) * k0; }
    double y(double v) const { return (v - o1) * k1; }
    std::array<double, 4> ext(const std::array<double, 4>& e) const { return {x(e[0]), x(e[1]), y(e[2]), y(e[3])}; }
};

struct BoxOf {
    bool box = false;
    double n = 1;
    std::array<double, 2> lo{0, 0}, length{1, 1};
};

BoxOf box_of(const boost::json::object& p);
std::pair<UnitMap, std::string> unit_map(const BoxOf& o, const std::string& unit, std::optional<double> hubble);
std::optional<double> hubble_of(const boost::json::object& o, const std::string& unit);

// the name of a panel's axis i with its unit, as the options have them
std::string axis_label(const boost::json::object& opts, const boost::json::object& p, const UnitMap& um, int i);

// a title with its slice's place in the axes' unit
std::string in_unit(std::string title, const boost::json::object& slice, const std::string& unit, std::optional<double> hubble);

// Python's '%.2f' (round half to even on the binary value, as printf)
std::string f2(double v);

struct DMap {                     // data x0..x1 (right), y0..y1 (up) onto rectangle r (points, y down)
    double x0 = 0, x1 = 1, y0 = 0, y1 = 1;
    QRectF r;
    double sx() const { return r.width() / (x1 - x0); }
    double sy() const { return r.height() / (y1 - y0); }
    QPointF p(double x, double y) const { return {r.left() + (x - x0) * sx(), r.bottom() - (y - y0) * sy()}; }
    QTransform t() const { return QTransform(sx(), 0, 0, -sy(), r.left() - x0 * sx(), r.bottom() + y0 * sy()); }
};

// a colour bar's ticks and their texts: those the panel names, a class map's values and names, else a scale's
std::vector<double> bar_ticks(const boost::json::object& p, double lo, double hi, int nbins);

TickFmt bar_format(const boost::json::object& p, const std::vector<double>& ticks, double lo, double hi);

// the brightness's small bar below the colours', in shares of their height
constexpr double kLightBar = 0.16, kLightGap = 0.06;

// a panel's colours: its colour map's, each at its fullest where a brightness goes with them
std::array<uint8_t, 768> lut_of(const boost::json::object& p);

QImage colour_map(const std::string& folder, const boost::json::object& p, double lo, double hi);

// matplotlib's AxesImage on a picture (_make_image with round_to_pixel_border, Agg's resample, draw_image): 'img'
// (row 0 at the top) spans 'ext' and shows within 'clip' (both in the painter's units). The clipped box is rounded to
// whole device pixels as matplotlib rounds it; 'nearest': each device pixel takes the image pixel under its centre
// (accurate_interpolator_affine_nn: the centre in 1/256 pixels, an exact edge giving the left or lower pixel), else
// (matplotlib's hanning filter, scaling by less than 3) Qt's smooth scaling of the part shown to that box. In a PDF or
// an SVG the part shown is resampled to 'ppt' pixels a point (the save's dpi / 72), as matplotlib magnifies it.
void draw_axes_image(QPainter& g, const QImage& img, const QRectF& ext, const QRectF& clip, bool nearest, double ppt);

// imshow's interpolation 'auto' (matplotlib _resample): nearest when the image is shown more than 3 times larger, or
// exactly 1 or 2 times, both ways (pixels per image pixel, at 'ppt' pixels a point in a PDF or an SVG); else hanning
bool auto_nearest(const QPainter& g, const QImage& img, const QRectF& ext, double ppt);

}  // namespace lamina::app::save::drawing
