// The files of a saved figure: its description's values, the .npy arrays read, the PNG, TIFF, SVG and PDF written.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <QColor>
#include <QImage>
#include <QPainter>
#include <QSizeF>

#include <boost/json.hpp>

#include "../analysis/base/json_get.h"

namespace lamina::app::save::drawing {

using jget::arr, jget::num, jget::obj, jget::str;



struct TooLargeError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

double num(const boost::json::value& v, double d = 0.0);        // (in a list a true counts as 1)
bool truthy(const boost::json::value* v);
bool flag(const boost::json::object& o, const char* k, bool d);
bool any(const boost::json::object* o, const char* k);
std::vector<double> nums(const boost::json::value& v);
QColor colour(const boost::json::value& v, double alpha = -1.0);
QColor grey(double v, double a = 1.0);
int n_threads();

// f(a, b) over [0, n) in up to n_threads() pieces
template <class F>
void parallel(int n, F f) {
    const int T = std::max(1, std::min(n_threads(), n));
    if (T == 1) {
        f(0, n);
        return;
    }
    std::vector<std::thread> th;
    for (int t = 0; t < T; t++) th.emplace_back([&, t] { f(int(int64_t(n) * t / T), int(int64_t(n) * (t + 1) / T)); });
    for (auto& x : th) x.join();
}

struct Npy {
    std::vector<size_t> shape;
    std::string descr;
    std::vector<char> data;
};

Npy read_npy(const std::string& path);
void write_png(const QImage& in, const std::string& path, double dpi);
bool tiff_ok();
void write_raster(QImage img, const std::string& path, const std::string& fmt, double dpi);

// an SVG of a page of 'size' points drawn by 'body' (in points): Qt's generator states the size in whole points (as
// millimetres); the file says the exact size in points, as matplotlib's does
void write_svg(const std::string& path, const QSizeF& size, const std::function<void(QPainter&)>& body);

// a PDF of a page of 'size' points drawn by 'body' (in points). Qt's writer makes the page whole points: it rounds the
// size and turns y about the rounded height. The file gets the exact page (its MediaBox and TrimBox rewritten in as
// many bytes, so the cross-reference table holds), and the drawing is moved by the rounding, as matplotlib's page is
// the figure's own.
void write_pdf(const std::string& path, const QSizeF& size, const std::function<void(QPainter&)>& body);

}  // namespace lamina::app::save::drawing
