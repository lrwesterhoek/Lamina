// The look of what lies over a map, in one place for the window's canvas (explore_canvas.cc), the app's own figures
// (figure_draw.cc) and, as figure.json's "style", python/plot/plot_explore_figure.py: colours, dashes, markers and their
// sizes. (Lines have widths of their own on the screen, in pixels, and in a figure, in points.)
#pragma once
#include <QColor>
#include <QList>

#include <array>
#include <cstddef>

namespace lamina::app::look {

// the field's own extrema and the regions around them, beside the voids' white
inline constexpr std::array<double, 3> kAmber{1.0, 0.75, 0.2};
inline QColor amber() { return QColor::fromRgbF(float(kAmber[0]), float(kAmber[1]), float(kAmber[2])); }

// the critical points by kind: minima, 1-saddles, 2-saddles, maxima (the markers are matplotlib's)
struct Critical {
    char marker;
    std::array<int, 3> rgb;
};
inline constexpr std::array<Critical, 4> kCritical{
    {{'o', {80, 150, 255}}, {'x', {60, 200, 110}}, {'^', {200, 110, 255}}, {'+', {255, 90, 80}}}};
inline QColor critical(int kind) {
    const auto& c = kCritical[size_t(kind)].rgb;
    return QColor(c[0], c[1], c[2]);
}

// a dash and the gap after it, in widths of the line
using Dash = std::array<double, 2>;
inline constexpr Dash kDash{4, 3}, kDots{1, 2};
inline constexpr Qt::PenStyle kScreenDash = Qt::DashLine, kScreenDots = Qt::DotLine;      // the canvas's: {4, 2} and kDots
// ... for a pen of width 'stroke' under or over a line of width 'line' that has these dashes
inline QList<qreal> dashes(const Dash& d, double line = 1, double stroke = 1) { return {d[0] * line / stroke, d[1] * line / stroke}; }

// a marker on the slice's own layer and on another one: in a figure points across, on the screen pixels from the centre
struct Size {
    double own, other;
    constexpr double of(bool is_own) const { return is_own ? own : other; }
};
inline constexpr Size kCriticalPt{5.0, 3.2}, kCriticalPx{5.0, 3.2}, kExtremumPt{6.0, 4.0}, kExtremumPx{4.5, 3.0};
inline constexpr double kCentrePt = 3.2, kCentrePx = 3.2;                                 // a void's centre

}  // namespace lamina::app::look
