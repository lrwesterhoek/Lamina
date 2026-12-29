// What lies over a map: the contour lines, arrows, voids, critical points, flow lines, marks, labels and axes, as a map worker
// makes them and the canvas and a saved figure draw them.
#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <QColor>
#include <QLineF>
#include <QPainterPath>
#include <QPointF>
#include <QRectF>
#include <QRgb>
#include <QString>

namespace lamina::app {

struct ContourLayer {                      // one level's lines in IMAGE pixels
    QColor colour;
    double width_pt = 0.6;
    bool dashed = false;
    QPainterPath path;
};
struct ContourLabel {
    double x, y, angle;                    // image pixels, degrees
    QString text;
    QColor colour;
    double level = std::numeric_limits<double>::quiet_NaN();   // the level in the bar's units (log10 on a log map)
};
struct ArrowLayer {                        // explore::Arrows in image cells, the key
    std::vector<double> x, y, dx, dy;
    double spacing = 0;
    double key_speed = 0, key_length = 0;  // a round speed and its length in spacings (0: no key)
    QString unit;                          // the field's
    double length = 0.9;                   // a unit vector: this many spacings
    // a map of vectors (vector_arrows.h): filled arrows, each in its own colour; else white ones with dark edges
    bool painted = false;
    std::vector<QRgb> colours;
    QRectF clip = {};                      // drawn inside this part of the picture only (a grid panel's tile; null: all)
};
constexpr double kVoidLine = 2;            // the voids a preset is about: rings of twice the usual width
struct VoidLayer {                         // explore::void_overlay + the field's extrema, in IMAGE pixels
    struct Ring {
        double x, y, rx, ry, angle;        // angle (degrees) turns an ellipsoid's section
        bool dashed;
        QRectF clip = {};                  // drawn inside this part of the picture only (a grid panel's tile; null: all)
        double width = 1;                  // of the usual line, and dark over a light edge (on white) instead of the reverse
        bool dark = false;
        bool operator==(const Ring&) const = default;
    };
    struct Dot {
        double x, y;
        bool own;                          // on its own layer: filled
        QRectF clip = {};
        bool operator==(const Dot&) const = default;
    };
    std::vector<Ring> outlines;            // white over a dark edge
    std::vector<Dot> marks;                // the voids' centres
    std::vector<Ring> regions;             // the field's single-stream regions: dotted amber
    std::vector<Dot> points;               // the field's maxima: amber crosses
    bool operator==(const VoidLayer&) const = default;
};
struct VoidMark {                          // the void chosen: its outlines thicker and its number, on the screen only
    std::vector<VoidLayer::Ring> outlines;
    std::vector<VoidLayer::Dot> marks;     // its centres
    QString text;
    bool operator==(const VoidMark&) const = default;
};
struct CritLayer {                         // the shown field's critical points, in IMAGE pixels
    struct Point {
        double x, y;
        int kind;                          // 0 minimum (circle), 1 1-saddle (cross), 2 2-saddle (triangle), 3 maximum (+)
        bool own;                          // on this slice's own layer: large and thick
        int64_t row;
        bool operator==(const Point&) const = default;
    };
    std::vector<Point> points;
    bool operator==(const CritLayer&) const = default;
};
struct FlowLayer {                         // explore_flow's lines, in FRACTIONS of the picture (y down)
    struct Group {                         // the pieces of one opacity and colour
        double alpha;
        QColor colour;                     // white, or the line's colour there
        std::vector<QLineF> segs;
    };
    std::vector<Group> groups;
    std::vector<std::array<double, 5>> heads;   // fx, fy, dfx, dfy, the line's length (fraction of the width)
    std::vector<QPointF> dots;             // a streakline's release point
    double width = 1;                      // the lines' width, times the usual one (their dark edge as it is)
    // the colour's key (top-right; empty label: none): the colour map's 256 RGB entries and the ends' texts
    QString key_label, key_lo, key_hi;
    std::array<uint8_t, 768> key_lut{};
    // the part of the plane that the fractions span (left, top, right, bottom, growing to the right and downwards):
    // lines of another part than the map's (the last ones, until its own are made) lie where they belong in it
    std::array<double, 4> part{0, 0, 1, 1};
};
struct MarkLayer {                         // lines and dots that lie over the map (the caustic skeleton, tides, a wall
                                           // between voids), in FRACTIONS of the picture (y down)
    struct Lines {
        QColor colour;
        double width_pt = 1.2;
        bool dashed = false, edge = true;  // edge: over a dark one
        std::vector<QLineF> segs;          // (pieces that follow on from each other are one line)
        bool operator==(const Lines&) const = default;
    };
    struct Dots {
        QColor colour;
        double size_pt = 5;                // across
        char shape = 'o';                  // o: filled, a white rim; x: a cross
        std::vector<QPointF> at;
        bool operator==(const Dots&) const = default;
    };
    struct Key {                           // what a colour is: a line's ('-') or a filled dot's ('o'), top right
        QColor colour;
        char shape = '-';
        QString text;
        double length = 0;                 // a line whose length means something: it, as a fraction of the picture's width
        bool operator==(const Key&) const = default;
    };
    std::vector<Lines> lines;
    std::vector<Dots> dots;
    std::vector<Key> key;
    bool own = false;                      // fractions of the picture itself (a zoom's own), else of the overlays' (set_overlay_frame)
    std::string words;                     // for a saved figure's title that names what is over the map
    bool operator==(const MarkLayer&) const = default;
};
struct Axes {                              // what the picture's two directions are
    QString x_name, y_name, unit;          // e.g. 'x', 'y', 'Mpc'
    double x0 = 0, x1 = 1, y0 = 0, y1 = 1; // the picture's edges in those units (y0 at the bottom)
    bool none = false;                     // tiles of several frames (the figure grid): no axes, no scale bar
    double aspect = 1;                     // a pixel's height over its width on screen (a stack's cut)
    bool light = false;                    // the picture is light where it is empty: a dark scale bar
};
struct PanelLabel {                        // a figure grid panel's text, inside its tile's top-left corner (IMAGE px)
    double x, y;
    QString text;
    double w = 0, h = 0;                   // the tile's size
    // the panel's own colour bar, small, in the tile's bottom-left corner (no colour map: none)
    std::string cmap;
    double lo = 0, hi = 1;
    bool log = false;
    QString unit;
    std::vector<std::pair<double, std::string>> ticks() const;       // its marks: the names or numbers of flat colours, or some numbers
};

}  // namespace lamina::app
