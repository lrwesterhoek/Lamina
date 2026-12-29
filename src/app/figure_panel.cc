#include "figure_panel.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>

#include <QPoint>
#include <QRect>
#include <QRgb>
#include <QString>

#include "../analysis/explore/explore_view.h"
#include "../analysis/base/json_get.h"
#include "figure_strokes.h"
#include "text.h"

namespace lamina::app::save::drawing {

namespace fs = std::filesystem;
namespace json = boost::json;

BoxOf box_of(const json::object& p) {
    BoxOf o;
    o.box = flag(p, "box", false);
    o.n = num(p, "n", 1);
    if (const auto* c = arr(p, "corner"); c && c->size() >= 2) o.lo = {num((*c)[0]), num((*c)[1])};
    if (const auto* l = arr(p, "length"); l && l->size() >= 2) o.length = {num((*l)[0]), num((*l)[1])};
    return o;
}

std::pair<UnitMap, std::string> unit_map(const BoxOf& o, const std::string& unit, std::optional<double> hubble) {
    UnitMap um;
    if (!o.box) {
        um.name = "cells";
        return {um, (unit == "cells" || unit == "mpc") ? "" : "box not known: axes in cells"};
    }
    if (unit == "cells") {
        um.name = "cells";
        um.k0 = o.length[0] > 0 ? o.n / o.length[0] : 1.0;
        um.k1 = o.length[1] > 0 ? o.n / o.length[1] : 1.0;
        um.o0 = o.lo[0];
        um.o1 = o.lo[1];
        return {um, ""};
    }
    if (unit == "mpc_h") {
        if (hubble && *hubble != 0.0) {
            um.name = "Mpc/h";
            um.k0 = um.k1 = *hubble;
            return {um, ""};
        }
        return {um, "h not known: axes in Mpc"};
    }
    return {um, ""};
}

std::optional<double> hubble_of(const json::object& o, const std::string& unit) {
    if (unit != "mpc_h") return std::nullopt;
    const json::value* h = o.if_contains("hubble");
    if (!h || !truthy(h)) return std::nullopt;
    return num(*h);
}

std::string axis_label(const json::object& opts, const json::object& p, const UnitMap& um, int i) {
    if (!flag(opts, "axis_names", true)) return "";
    const json::array* ns = arr(p, "names");
    const std::string name = ns && ns->size() > size_t(i) && (*ns)[size_t(i)].is_string() ? std::string((*ns)[size_t(i)].as_string()) : "";
    return flag(opts, "units", true) ? name + " [" + um.name + "]" : name;
}

std::string in_unit(std::string title, const json::object& slice, const std::string& unit, std::optional<double> hubble) {
    BoxOf o;
    o.box = flag(slice, "box", false);
    o.n = num(slice, "n", 1);
    o.lo = {num(slice, "lo"), num(slice, "lo")};
    o.length = {num(slice, "length", 1), num(slice, "length", 1)};
    const auto um = unit_map(o, unit, hubble).first;
    const std::string text = str(slice, "text"), there = str(slice, "name") + " = " + f2(um.x(num(slice, "pos"))) + " " + um.name;
    for (size_t at = text.empty() ? std::string::npos : title.find(text); at != std::string::npos; at = title.find(text, at + there.size()))
        title.replace(at, text.size(), there);
    return title;
}

std::string f2(double v) {
    char b[64];
    std::snprintf(b, sizeof b, "%.2f", v);
    return b;
}

std::vector<double> bar_ticks(const json::object& p, double lo, double hi, int nbins) {
    std::vector<double> t;
    if (any(&p, "bar_ticks")) {
        for (const auto& v : *arr(p, "bar_ticks")) t.push_back(num(v.as_array().at(0)));
        return t;
    }
    const explore::NamedColours* named = explore::named_colours(str(p, "cmap"));
    if (!named) return max_n_ticks(lo, hi, nbins);
    t.resize(named->names.size());
    for (size_t k = 0; k < t.size(); k++) t[k] = double(k);
    return t;
}

TickFmt bar_format(const json::object& p, const std::vector<double>& ticks, double lo, double hi) {
    TickFmt f;
    if (any(&p, "bar_ticks")) {
        for (const auto& v : *arr(p, "bar_ticks")) f.labels.push_back(qs(std::string(v.as_array().at(1).as_string())));
        return f;
    }
    const explore::NamedColours* named = explore::named_colours(str(p, "cmap"));
    if (!named) return scalar_format(ticks, lo, hi);
    for (const std::string& n : named->names) f.labels.push_back(QString::fromStdString(n));
    return f;
}

std::array<uint8_t, 768> lut_of(const json::object& p) {
    const auto& t = explore::lut(str(p, "cmap"));
    return flag(p, "full_bright", false) ? explore::full_bright(t) : t;
}

QImage colour_map(const std::string& folder, const json::object& p, double lo, double hi) {
    if (const json::object* ov = obj(p, "overlay"); ov && any(ov, "vectors")) return {};         // (arrows on the page)
    const Npy v = read_npy((fs::path(folder) / str(p, "values")).string());
    if (v.descr != "<f8" || v.shape.size() != 2) throw std::runtime_error("values of another kind");
    const int H = int(v.shape[0]), W = int(v.shape[1]);
    const double* d = reinterpret_cast<const double*>(v.data.data());
    const bool lg = flag(p, "log", false);
    const auto t = lut_of(p);
    std::optional<Npy> light;                     // the colours' brightness, where the density sets it
    if (any(&p, "light")) {
        light = read_npy((fs::path(folder) / str(p, "light")).string());
        if (light->descr != "<f8" || light->shape != v.shape) throw std::runtime_error("values of another kind");
    }
    const double* lit = light ? reinterpret_cast<const double*>(light->data.data()) : nullptr;
    QImage img(W, H, QImage::Format_RGB888);
    const double span = hi - lo;
    parallel(H, [&](int ya, int yb) {
        for (int y = ya; y < yb; y++) {
            uint8_t* row = img.scanLine(H - 1 - y);                        // origin at the bottom
            const double* src = d + size_t(y) * size_t(W);
            for (int x = 0; x < W; x++) {
                double val = src[x];
                if (lg) val = val > 0 ? std::log10(val) : std::numeric_limits<double>::quiet_NaN();
                if (!std::isfinite(val)) {                               // set_bad (0.5, 0.5, 0.5): 127 in bytes
                    row[3 * x] = row[3 * x + 1] = row[3 * x + 2] = 127;
                    continue;
                }
                double f = (val - lo) / span * 256.0;
                int i = f >= 256.0 ? 255 : f < 0 ? 0 : int(f);
                std::memcpy(row + 3 * x, t.data() + 3 * i, 3);
                if (lit)
                    for (int c = 0; c < 3; c++) row[3 * x + c] = uint8_t(row[3 * x + c] * lit[size_t(y) * size_t(W) + size_t(x)] + 0.5);
            }
        }
    });
    return img;
}

namespace {

// the map's picture for a rectangle 'dev_w' x 'dev_h' device pixels: 'src' of the data picture, resampled as imshow does
// (nearest when enlarged 3 times or more or when matched to the data, else smooth)
QImage resampled(const QImage& img, const QRectF& src, double dev_w, double dev_h, bool nearest) {
    const QRect s = src.toAlignedRect().intersected(img.rect());
    const QImage part = img.copy(s);
    const int w = std::max(1, int(std::lround(dev_w))), h = std::max(1, int(std::lround(dev_h)));
    const bool up = w >= 3 * part.width() && h >= 3 * part.height();
    if (nearest || up) return part.scaled(w, h, Qt::IgnoreAspectRatio, Qt::FastTransformation);
    return part.scaled(w, h, Qt::IgnoreAspectRatio, Qt::SmoothTransformation);
}

}  // namespace

void draw_axes_image(QPainter& g, const QImage& img, const QRectF& ext, const QRectF& clip, bool nearest, double ppt) {
    const QTransform T = g.combinedTransform();
    const QRectF e = T.mapRect(ext), c = e.intersected(T.mapRect(clip));
    if (c.isEmpty() || img.isNull()) return;
    if (!raster_dev(g)) {                         // (a PDF or an SVG: the part shown at 'ppt' pixels a point)
        const QRectF src((c.left() - e.left()) / e.width() * img.width(), (c.top() - e.top()) / e.height() * img.height(),
                         c.width() / e.width() * img.width(), c.height() / e.height() * img.height());
        const double k = ppt / std::max(dev_scale(g), 1e-12);
        g.save();
        g.setRenderHint(QPainter::SmoothPixmapTransform, false);
        g.drawImage(T.inverted().mapRect(c), resampled(img, src, c.width() * k, c.height() * k, nearest));
        g.restore();
        return;
    }
    const int x0 = int(std::floor(c.left() + 0.5)), x1 = int(std::floor(c.right() + 0.5 + 1e-8));
    const int y0 = int(std::floor(c.top() + 0.5)), y1 = int(std::floor(c.bottom() + 0.5 + 1e-8));
    if (x1 <= x0 || y1 <= y0) return;
    const int W = img.width(), H = img.height(), ow = x1 - x0, oh = y1 - y0;
    QImage out;
    if (nearest) {
        // (Agg's subpixel coordinate truncated, then floored to its pixel: q >> 8)
        auto sub = [](double v) {
            const long long q = (long long)(v * 256 + 1e-8);
            return int(q >= 0 ? q / 256 : -((-q + 255) / 256));
        };
        const double sx = e.width() / W, sy = e.height() / H;
        std::vector<int> col(static_cast<size_t>(ow)), row(static_cast<size_t>(oh));
        for (int i = 0; i < ow; i++) {            // matplotlib flips the columns so that an edge takes the left one
            const int k = W - 1 - sub(W - ((x0 + i + 0.5) - e.left()) / sx);
            col[size_t(i)] = k >= 0 && k < W ? k : -1;
        }
        for (int j = 0; j < oh; j++) {            // rows counted from the bottom (origin 'lower')
            const int k = sub((e.bottom() - (y0 + j + 0.5)) / sy);
            row[size_t(j)] = k >= 0 && k < H ? H - 1 - k : -1;
        }
        const QImage src = img.convertToFormat(QImage::Format_ARGB32_Premultiplied);
        out = QImage(ow, oh, QImage::Format_ARGB32_Premultiplied);
        out.fill(Qt::transparent);
        for (int j = 0; j < oh; j++) {
            if (row[size_t(j)] < 0) continue;
            const QRgb* s = reinterpret_cast<const QRgb*>(src.constScanLine(row[size_t(j)]));
            QRgb* d = reinterpret_cast<QRgb*>(out.scanLine(j));
            for (int i = 0; i < ow; i++)
                if (col[size_t(i)] >= 0) d[i] = s[col[size_t(i)]];
        }
    } else {
        const QRectF src((x0 - e.left()) / e.width() * W, (y0 - e.top()) / e.height() * H, ow / e.width() * W,
                         oh / e.height() * H);
        out = resampled(img, src, ow, oh, false);
    }
    g.save();
    g.resetTransform();
    g.drawImage(QPoint(x0, y0), out);
    g.restore();
}

bool auto_nearest(const QPainter& g, const QImage& img, const QRectF& ext, double ppt) {
    const QRectF e = g.combinedTransform().mapRect(ext);
    const double k = raster_dev(g) ? 1.0 : ppt / std::max(dev_scale(g), 1e-12);
    auto ok = [](double disp, int n) { return disp > 3.0 * n || disp == n || disp == 2.0 * n; };
    return ok(e.width() * k, img.width()) && ok(e.height() * k, img.height());
}

}  // namespace lamina::app::save::drawing
