// matplotlib's quiver arrow, for the canvas and the saved figures.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <string>

#include <QPolygonF>
#include <QTransform>

namespace lamina::app {

// the arrow (matplotlib Quiver._h_arrows) for 'len' shaft widths: polygon in shaft widths, x along the arrow
inline QPolygonF arrow_poly(double len, double hw, double hl, double hal, const std::string& pivot, double minshaft = 1.0,
                            double minlength = 1.0) {
    QPolygonF p;
    if (len < minlength) {                                           // a dot (heptagon) for an arrow too short
        for (int i = 0; i < 8; i++) {
            const double th = i * M_PI / 3.0;
            p << QPointF(std::cos(th) * minlength * 0.5, std::sin(th) * minlength * 0.5);
        }
        return p;
    }
    len = std::min(len, 65536.0);
    const double minsh = minshaft * hl;
    const std::array<double, 4> x{0, -hal + len, -hl + len, len}, y{0.5, 0.5, 0.5 * hw, 0};
    const std::array<double, 4> x0{0, minsh - hal, minsh - hl, minsh};
    const int ii[] = {0, 1, 2, 3, 2, 1, 0, 0};
    const bool shrt = len < minsh;
    const double shrink = minsh != 0 ? len / minsh : 0;
    for (int k = 0; k < 8; k++) {
        double X = shrt ? shrink * x0[size_t(ii[k])] : x[size_t(ii[k])];
        double Y = (shrt ? shrink : 1.0) * y[size_t(ii[k])];
        if (k >= 3 && k < 7) Y = -Y;
        p << QPointF(X, Y);
    }
    const double tip = p[3].x();
    if (pivot == "middle")
        for (auto& q : p) q.rx() -= 0.5 * tip;
    else if (pivot == "tip")
        for (auto& q : p) q.rx() -= tip;
    return p;
}

// an arrow polygon placed: at 'at', direction (dx, dy) (y down), its shaft 'shaft' wide
inline QPolygonF placed(const QPolygonF& poly, const QPointF& at, double dx, double dy, double shaft) {
    QTransform tr;
    tr.translate(at.x(), at.y());
    tr.rotateRadians(std::atan2(dy, dx));
    tr.scale(shaft, shaft);
    return tr.map(poly);
}

}  // namespace lamina::app
