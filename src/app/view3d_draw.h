// What the 3D view draws over (or, on three planes, instead of) its volume: the box's edges, the voids at their true
// size, the planes with the map's contour lines. Everything a picture is made from is in Look3D, shared or copied, so a
// picture may be drawn on any thread (view3d_painter.h draws the window's, view3d_ui.cc a saved one).
#pragma once

#include <QColor>
#include <QImage>
#include <QPainter>
#include <QRectF>
#include <QTransform>

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "../analysis/explore/view3d.h"
#include "explore_layers.h"

namespace lamina::app {

namespace v3 = view3d;

// a plane of the scene: its colours as a texture (columns along its first remaining axis, rows
// along the second downward), the values under each texel, where it lies
struct Plane3D {
    QImage img;
    std::vector<double> values;              // (w, h): values[col * h + (h - 1 - row)] under texel (col, row)
    int vw = 0, vh = 0;
    v3::V2 lo2{0, 0}, hi2{0, 0};
    double pos = 0;
    int stride = 1;
    // the map's contour lines on it, in texture pixels: per level its polylines, opaque colour, width and dash (the
    // map's styles)
    struct Level {
        QColor colour;
        double width = 1.0;
        bool dashed = false;
        std::vector<std::vector<v3::V2>> polylines;
    };
    std::vector<Level> lines;
};

struct Voids3D {
    std::vector<v3::V3> centres;             // Mpc
    std::vector<v3::M3> M;                   // their ellipsoids: centre + M u, |u| <= 1
    std::vector<int> rows;                   // catalogue rows
    std::vector<std::string> labels;
    std::vector<QColor> colours;             // what they are shaded by (none: one colour)
    std::array<std::shared_ptr<const VoidLayer>, 3> cuts;        // what each plane cuts, in its texture's pixels
    std::vector<VoidLayer::Key> keys;        // what the shading is
    bool quiet = false;                      // drawn only under the mouse
};

extern const QColor kBack3D, kSelected3D;    // the view's background, the void selected

struct Look3D {
    v3::Camera cam;                          // with the view's size in widget pixels
    bool volume = true;                      // else the planes
    bool fast = false;                       // while turning: plainer
    v3::V3 lo{0, 0, 0}, hi{1, 1, 1};
    std::array<std::shared_ptr<const Plane3D>, 3> planes;
    double plane_opacity = 0.9;
    double ratio = 1;                        // picture pixels per widget pixel
    double line = 1;                         // its lines' width times: a saved picture's are as wide as the screen's
    std::shared_ptr<const Voids3D> voids;
    std::optional<int> selected, hovered;    // catalogue rows (hovered: over a volume)
    bool focus = false;                      // a close-up: the other voids dim
    bool crowded() const;                    // more voids than can be read one by one: faint fills and dots
};

// where things lie on the picture drawn, for the mouse
struct Placed3D {
    std::vector<v3::Outline> outlines;
    struct Plane {
        int axis;
        QTransform T;                        // texture pixels -> widget pixels
        QRectF rect;
    };
    std::vector<Plane> planes;               // front first
};

QPen pen3d(const QColor& c, double w, Qt::PenStyle s = Qt::SolidLine);

// on a background of kBack3D: the box's far edges, 'volume' (the ray-march's picture of this camera, any size) or the planes, the
// voids by their distance, the box's near edges
Placed3D draw3d(QPainter& p, const Look3D& s, const QImage& volume);
// the voids of these rows once more, over all of it (one the mouse is over)
void draw3d_voids(QPainter& p, const Look3D& s, const std::vector<int>& rows);

}  // namespace lamina::app
