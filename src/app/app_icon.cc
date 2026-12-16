// The app's icon (see app_icon.h).
#include "app_icon.h"

#include <QBrush>
#include <QColor>
#include <QDir>
#include <QFileInfo>
#include <QPainter>
#include <QPainterPath>
#include <QPen>
#include <QRadialGradient>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <set>
#include <utility>
#include <vector>

namespace lamina::app {

namespace {

// splitmix64: a few lines, and the same numbers on every compiler (std's distributions are not)
struct Rng {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform(double a = 0.0, double b = 1.0) { return a + (b - a) * double(next() >> 11) * 0x1.0p-53; }
    double normal(double sd) {                     // Box-Muller
        const double u = std::max(uniform(), 1e-300), v = uniform();
        return sd * std::sqrt(-2.0 * std::log(u)) * std::cos(2.0 * M_PI * v);
    }
};

using P2 = std::array<double, 2>;

double dist(const P2& a, const P2& b) { return std::hypot(a[0] - b[0], a[1] - b[1]); }

// each point's k nearest others (not itself), as sorted index pairs
std::set<std::pair<int, int>> nearest_pairs(const std::vector<P2>& p, int k) {
    std::set<std::pair<int, int>> out;
    const int n = int(p.size());
    std::vector<std::pair<double, int>> d(n);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) d[j] = {j == i ? -1.0 : dist(p[i], p[j]), j};
        const int m = std::min(k + 1, n);
        std::partial_sort(d.begin(), d.begin() + m, d.end());
        for (int r = 1; r < m; r++) out.insert({std::min(i, d[r].second), std::max(i, d[r].second)});
    }
    return out;
}

// haloes, and particles along the filaments between neighbouring haloes and around them
void web_points(Rng& rng, std::vector<P2>& haloes, std::vector<P2>& pts) {
    haloes = {{0.22, 0.28}, {0.68, 0.18}, {0.80, 0.62}, {0.42, 0.52}, {0.18, 0.78}, {0.58, 0.86}, {0.90, 0.36}};
    for (auto& h : haloes) h[0] += rng.normal(0.02), h[1] += rng.normal(0.02);
    for (const auto& [i, j] : nearest_pairs(haloes, 2)) {
        P2 normal{haloes[j][1] - haloes[i][1], haloes[i][0] - haloes[j][0]};
        const double len = std::hypot(normal[0], normal[1]);
        normal = {normal[0] / len, normal[1] / len};
        const double sign = rng.uniform() < 0.5 ? -1.0 : 1.0;
        for (int k = 0; k < 70; k++) {
            const double t = rng.uniform(), bend = 0.05 * std::sin(M_PI * t) * sign;   // filaments are not straight
            pts.push_back({haloes[i][0] + t * (haloes[j][0] - haloes[i][0]) + bend * normal[0] + rng.normal(0.02),
                           haloes[i][1] + t * (haloes[j][1] - haloes[i][1]) + bend * normal[1] + rng.normal(0.02)});
        }
    }
    for (const auto& h : haloes)
        for (int k = 0; k < 34; k++) pts.push_back({h[0] + rng.normal(0.04), h[1] + rng.normal(0.04)});
    for (int k = 0; k < 25; k++) pts.push_back({rng.uniform(0.02, 0.98), rng.uniform(0.02, 0.98)});   // the voids
    for (auto& q : pts) q = {std::clamp(q[0], 0.0, 1.0), std::clamp(q[1], 0.0, 1.0)};
}

}  // namespace

QImage draw_icon(int size) {
    QImage img(size, size, QImage::Format_ARGB32_Premultiplied);
    img.fill(Qt::transparent);
    QPainter p(&img);
    p.setRenderHint(QPainter::Antialiasing);
    const double s = size / 1024.0;
    const QRectF body(100 * s, 100 * s, 824 * s, 824 * s);          // Apple's grid: an 824 px body in 1024
    QPainterPath outline;
    outline.addRoundedRect(body, 185 * s, 185 * s);
    QRadialGradient bg(body.center() + QPointF(-140 * s, -160 * s), 760 * s);
    bg.setColorAt(0.0, QColor("#2a3a78"));
    bg.setColorAt(1.0, QColor("#060817"));
    p.fillPath(outline, QBrush(bg));
    p.setClipPath(outline);

    Rng rng{7};
    std::vector<P2> haloes, pts;
    web_points(rng, haloes, pts);
    auto xy = [&](const P2& q) { return QPointF(body.left() + q[0] * body.width(), body.top() + q[1] * body.height()); };
    // each particle to its 3 nearest neighbours: the look of a Delaunay tessellation, fainter for the long edges that
    // cross the voids
    for (const auto& [i, j] : nearest_pairs(pts, 3)) {
        const int alpha = int(std::clamp(200.0 * (1.0 - dist(pts[i], pts[j]) / 0.12), 12.0, 200.0));
        p.setPen(QPen(QColor(126, 178, 255, alpha), std::max(1.0, 1.8 * s)));
        p.drawLine(xy(pts[i]), xy(pts[j]));
    }
    p.setPen(Qt::NoPen);
    p.setBrush(QColor(200, 222, 255, 230));
    for (const auto& q : pts) p.drawEllipse(xy(q), 3.2 * s, 3.2 * s);
    for (const auto& h : haloes) {                                  // glowing haloes
        QRadialGradient glow(xy(h), 52 * s);
        glow.setColorAt(0.0, QColor(255, 226, 150, 255));
        glow.setColorAt(0.25, QColor(255, 196, 110, 170));
        glow.setColorAt(1.0, QColor(255, 170, 80, 0));
        p.setBrush(QBrush(glow));
        p.drawEllipse(xy(h), 52 * s, 52 * s);
    }
    p.setClipping(false);
    p.setPen(QPen(QColor(255, 255, 255, 40), 3 * s));                // a faint rim
    p.setBrush(Qt::NoBrush);
    p.drawPath(outline);
    p.end();
    return img;
}

int make_icon(const std::string& png, const std::string& iconset) {
    // (pixel size, file name) of a macOS .iconset
    static const std::pair<int, const char*> kIconset[] = {
        {16, "icon_16x16.png"},     {32, "icon_16x16@2x.png"},   {32, "icon_32x32.png"},
        {64, "icon_32x32@2x.png"},  {128, "icon_128x128.png"},   {256, "icon_128x128@2x.png"},
        {256, "icon_256x256.png"},  {512, "icon_256x256@2x.png"}, {512, "icon_512x512.png"},
        {1024, "icon_512x512@2x.png"}};
    const QImage big = draw_icon(1024);
    const QString out = QString::fromStdString(png);
    QDir().mkpath(QFileInfo(out).absolutePath());
    if (!big.save(out, "PNG")) return 1;
    if (!iconset.empty()) {
        const QString dir = QString::fromStdString(iconset);
        QDir().mkpath(dir);
        for (const auto& [px, name] : kIconset) {
            // small sizes drawn afresh (thin lines stay crisp), large ones scaled from 1024
            const QImage im = px <= 64 ? draw_icon(px) : big.scaled(px, px, Qt::KeepAspectRatio, Qt::SmoothTransformation);
            if (!im.save(dir + "/" + name, "PNG")) return 1;
        }
    }
    return 0;
}

}  // namespace lamina::app
