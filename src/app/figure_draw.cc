#include "figure_draw.h"

#include <QBuffer>
#include <QFont>
#include <QFontDatabase>
#include <QFontMetricsF>
#include <QImage>
#include <QImageWriter>
#include <QPageSize>
#include <QPaintEngine>
#include <QPainter>
#include <QPainterPath>
#include <QPdfWriter>
#include <QRawFont>
#include <QTransform>
#ifdef LAMINA_HAVE_QTSVG
#include <QSvgGenerator>
#endif

#include <algorithm>
#include <chrono>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <boost/json.hpp>
#include <zlib.h>

#include "explore_save.h"
#include "quiver.h"
#include "stroke_fill.h"
#include "../analysis/explore_view.h"
#include "../analysis/jobs.h"
#include "../analysis/proc.h"

namespace lamina::app::save {

namespace {

namespace json = boost::json;
namespace fs = std::filesystem;

struct Unsupported : std::runtime_error {      // drawn by the Python script instead
    using std::runtime_error::runtime_error;
};
struct TooLargeError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// figsave.py's constants
constexpr double kFullDpi = 100.0, kMaxSidePx = 16384.0, kFlowRefIn = 4.34, kMarkPt = 3.2, kDpiMinF = 72.0,
                 kDpiMaxF = 1200.0;
// matplotlib's defaults (rcParams): tick length and pad, the axis names' and the title's pad, spine width, points
constexpr double kTickLen = 3.5, kTickPad = 3.5, kLabelPad = 4.0, kTitlePad = 6.0, kSpineW = 0.8, kOffsetPad = 3.0,
                 kSeam = 2.0;            // (between the tick labels of two merged panels)

// ------------------------------------------------------------------------------------------------ small helpers
double num(const json::value& v, double d = 0.0) {
    if (v.is_double()) return v.as_double();
    if (v.is_int64()) return double(v.as_int64());
    if (v.is_uint64()) return double(v.as_uint64());
    if (v.is_bool()) return v.as_bool() ? 1.0 : 0.0;
    return d;
}
double num(const json::object& o, const char* k, double d = 0.0) {
    const json::value* v = o.if_contains(k);
    return v ? num(*v, d) : d;
}
bool truthy(const json::value* v) {
    if (!v || v->is_null()) return false;
    if (v->is_bool()) return v->as_bool();
    if (v->is_string()) return !v->as_string().empty();
    if (v->is_array()) return !v->as_array().empty();
    if (v->is_object()) return !v->as_object().empty();
    return num(*v) != 0.0;
}
bool flag(const json::object& o, const char* k, bool d) {
    const json::value* v = o.if_contains(k);
    return v ? truthy(v) : d;
}
std::string str(const json::object& o, const char* k, const std::string& d = "") {
    const json::value* v = o.if_contains(k);
    return v && v->is_string() ? std::string(v->as_string()) : d;
}
const json::object* obj(const json::object& o, const char* k) {
    const json::value* v = o.if_contains(k);
    return v && v->is_object() ? &v->as_object() : nullptr;
}
const json::array* arr(const json::object& o, const char* k) {
    const json::value* v = o.if_contains(k);
    return v && v->is_array() ? &v->as_array() : nullptr;
}
bool any(const json::object* o, const char* k) {
    return o && truthy(o->if_contains(k));
}
QString qs(const std::string& s) { return QString::fromStdString(s); }
std::vector<double> nums(const json::value& v) {
    std::vector<double> out;
    if (v.is_array())
        for (const auto& x : v.as_array()) out.push_back(num(x));
    return out;
}
QColor colour(const json::value& v, double alpha = -1.0) {
    const auto c = nums(v);
    if (c.size() < 3) return QColor(Qt::white);
    const double a = alpha >= 0 ? alpha : (c.size() > 3 ? c[3] : 1.0);
    auto cl = [](double x) { return float(std::clamp(x, 0.0, 1.0)); };
    return QColor::fromRgbF(cl(c[0]), cl(c[1]), cl(c[2]), cl(a));
}
QColor grey(double v, double a = 1.0) { return QColor::fromRgbF(float(v), float(v), float(v), float(a)); }

int n_threads() {
    const unsigned h = std::thread::hardware_concurrency();
    return std::clamp(int(h ? h : 4), 1, 16);
}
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

// ------------------------------------------------------------------------------------------------ .npy
struct Npy {
    std::vector<size_t> shape;
    std::string descr;
    std::vector<char> data;
};
Npy read_npy(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    char magic[8];
    f.read(magic, 8);
    if (!f || std::memcmp(magic, "\x93NUMPY", 6) != 0) throw std::runtime_error("not a .npy file: " + path);
    uint32_t hl = 0;
    if (magic[6] == 1) {
        unsigned char b[2];
        f.read(reinterpret_cast<char*>(b), 2);
        hl = uint32_t(b[0]) | (uint32_t(b[1]) << 8);
    } else {
        unsigned char b[4];
        f.read(reinterpret_cast<char*>(b), 4);
        hl = uint32_t(b[0]) | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
    }
    std::string h(hl, ' ');
    f.read(h.data(), hl);
    Npy n;
    const auto d = h.find("'descr': '");
    if (d == std::string::npos) throw std::runtime_error("unreadable .npy header: " + path);
    n.descr = h.substr(d + 10, h.find('\'', d + 10) - d - 10);
    if (h.find("'fortran_order': True") != std::string::npos) throw Unsupported("a Fortran-order .npy");
    const auto s = h.find("'shape': (");
    if (s == std::string::npos) throw std::runtime_error("unreadable .npy header: " + path);
    const std::string sh = h.substr(s + 10, h.find(')', s) - s - 10);
    size_t total = 1;
    for (size_t a = 0; a < sh.size();) {
        size_t b = sh.find(',', a);
        if (b == std::string::npos) b = sh.size();
        const std::string t = sh.substr(a, b - a);
        if (t.find_first_not_of(' ') != std::string::npos) {
            n.shape.push_back(std::stoull(t));
            total *= n.shape.back();
        }
        a = b + 1;
    }
    size_t item = 0;
    if (n.descr == "<f8") item = 8;
    else if (n.descr == "|u1" || n.descr == "<u1") item = 1;
    else throw Unsupported("a .npy of " + n.descr);
    n.data.resize(total * item);
    f.read(n.data.data(), std::streamsize(n.data.size()));
    if (!f) throw std::runtime_error("short .npy file: " + path);
    return n;
}

// ------------------------------------------------------------------------------------------------ PNG and TIFF
// PNG: rows in chunks deflated side by side (pigz's way: each chunk ends on a byte with a sync flush, the last one
// ends the stream, the Adler-32 sums combined), each row with the adaptive filter of least absolute sum (libpng's);
// zlib level 3, as figsave.PNG_COMPRESS_LEVEL
void put32(std::string& s, uint32_t v) {
    for (int i = 3; i >= 0; i--) s.push_back(char((v >> (8 * i)) & 0xff));
}
void png_chunk(std::string& out, const char* type, const std::string& data) {
    put32(out, uint32_t(data.size()));
    const std::string td = std::string(type, 4) + data;
    out += td;
    put32(out, uint32_t(crc32(0, reinterpret_cast<const Bytef*>(td.data()), uInt(td.size()))));
}
void filter_row(const uint8_t* row, const uint8_t* prev, int bpp, size_t len, std::vector<uint8_t>& best,
                std::vector<uint8_t>& tmp) {
    uint64_t best_sum = UINT64_MAX;
    for (int ft = 0; ft < 5; ft++) {
        tmp[0] = uint8_t(ft);
        uint64_t sum = 0;
        for (size_t i = 0; i < len; i++) {
            const int a = i >= size_t(bpp) ? row[i - bpp] : 0, b = prev ? prev[i] : 0,
                      c = (prev && i >= size_t(bpp)) ? prev[i - bpp] : 0;
            int p;
            switch (ft) {
                case 0: p = 0; break;
                case 1: p = a; break;
                case 2: p = b; break;
                case 3: p = (a + b) / 2; break;
                default: {
                    const int pa = std::abs(b - c), pb = std::abs(a - c), pc = std::abs(a + b - 2 * c);
                    p = (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c);
                }
            }
            const uint8_t v = uint8_t(row[i] - p);
            tmp[i + 1] = v;
            sum += v < 128 ? v : 256 - v;
        }
        if (sum < best_sum) {
            best_sum = sum;
            best.swap(tmp);
        }
    }
}
void write_png(const QImage& in, const std::string& path, double dpi) {
    const bool alpha = in.hasAlphaChannel();
    const QImage img = in.convertToFormat(alpha ? QImage::Format_RGBA8888 : QImage::Format_RGB888);
    const int W = img.width(), H = img.height(), bpp = alpha ? 4 : 3;
    const size_t len = size_t(W) * size_t(bpp);
    const int T = std::max(1, std::min(n_threads(), H / 64 + 1));
    std::vector<std::string> parts(static_cast<size_t>(T));
    std::vector<uLong> adlers(static_cast<size_t>(T));
    std::vector<size_t> rawlen(static_cast<size_t>(T));
    parallel(T, [&](int t0, int t1) {
        for (int t = t0; t < t1; t++) {
            const int y0 = int(int64_t(H) * t / T), y1 = int(int64_t(H) * (t + 1) / T);
            std::vector<uint8_t> raw;
            raw.reserve(size_t(y1 - y0) * (len + 1));
            std::vector<uint8_t> best(len + 1), tmp(len + 1);
            for (int y = y0; y < y1; y++) {
                filter_row(img.constScanLine(y), y > 0 ? img.constScanLine(y - 1) : nullptr, bpp, len, best, tmp);
                raw.insert(raw.end(), best.begin(), best.end());
            }
            adlers[size_t(t)] = adler32(1L, raw.data(), uInt(raw.size()));
            rawlen[size_t(t)] = raw.size();
            z_stream z{};
            deflateInit2(&z, 3, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY);     // raw deflate
            std::string out(deflateBound(&z, uLong(raw.size())) + 64, '\0');
            z.next_in = raw.data();
            z.avail_in = uInt(raw.size());
            z.next_out = reinterpret_cast<Bytef*>(out.data());
            z.avail_out = uInt(out.size());
            deflate(&z, t == T - 1 ? Z_FINISH : Z_SYNC_FLUSH);
            out.resize(out.size() - z.avail_out);
            deflateEnd(&z);
            parts[size_t(t)] = std::move(out);
        }
    });
    std::string idat;
    idat.push_back(char(0x78));
    idat.push_back(char(0x5e));                                      // zlib header: deflate, 32K window, level 2-5
    uLong ad = adlers[0];
    for (int t = 0; t < T; t++) {
        idat += parts[size_t(t)];
        if (t > 0) ad = adler32_combine(ad, adlers[size_t(t)], static_cast<z_off_t>(rawlen[size_t(t)]));
    }
    put32(idat, uint32_t(ad));
    std::string png = "\x89PNG\r\n\x1a\n";
    std::string ihdr;
    put32(ihdr, uint32_t(W));
    put32(ihdr, uint32_t(H));
    ihdr += char(8);
    ihdr += char(alpha ? 6 : 2);
    ihdr += std::string(3, '\0');
    png_chunk(png, "IHDR", ihdr);
    std::string phys;
    const auto ppm = uint32_t(std::lround(dpi / 0.0254));
    put32(phys, ppm);
    put32(phys, ppm);
    phys += char(1);
    png_chunk(png, "pHYs", phys);
    for (size_t a = 0; a < idat.size(); a += (size_t(1) << 20)) png_chunk(png, "IDAT", idat.substr(a, size_t(1) << 20));
    png_chunk(png, "IEND", "");
    std::ofstream f(path, std::ios::binary);
    f.write(png.data(), std::streamsize(png.size()));
    f.close();
    if (!f) throw std::runtime_error("cannot write " + path);
}
bool tiff_ok() {
    static const bool ok = QImageWriter::supportedImageFormats().contains("tiff");
    return ok;
}
void write_raster(QImage img, const std::string& path, const std::string& fmt, double dpi) {
    const int dpm = int(std::lround(dpi / 0.0254));
    img.setDotsPerMeterX(dpm);
    img.setDotsPerMeterY(dpm);
    if (fmt == "png") {
        write_png(img, path, dpi);
        return;
    }
    QImageWriter w(qs(path), "tiff");
    w.setCompression(1);                                             // LZW: figsave.TIFF_COMPRESSION
    if (!w.write(img.hasAlphaChannel() ? img.convertToFormat(QImage::Format_ARGB32) : img.convertToFormat(QImage::Format_RGB32)))
        throw std::runtime_error("cannot write " + path + ": " + w.errorString().toStdString());
}

// an SVG of a page of 'size' points drawn by 'body' (in points): Qt's generator states the size in whole points (as
// millimetres); the file says the exact size in points, as matplotlib's does
void write_svg(const std::string& path, const QSizeF& size, const std::function<void(QPainter&)>& body) {
#ifdef LAMINA_HAVE_QTSVG
    QBuffer buf;
    buf.open(QIODevice::WriteOnly);
    {
        QSvgGenerator svg;
        svg.setOutputDevice(&buf);
        svg.setResolution(72);
        svg.setSize(QSize(int(std::ceil(size.width())), int(std::ceil(size.height()))));
        svg.setViewBox(QRectF(QPointF(0, 0), size));
        QPainter g(&svg);
        if (!g.isActive()) throw std::runtime_error("cannot write " + path);
        body(g);
        if (g.isActive()) g.end();
    }
    std::string text = buf.data().toStdString();
    const size_t at = text.find("<svg width=\""), hi = text.find("height=\"", at), end = text.find('"', hi + 8);
    if (at != std::string::npos && hi != std::string::npos && end != std::string::npos && hi < text.find('>', at)) {
        char b[96];
        std::snprintf(b, sizeof b, "<svg width=\"%.10gpt\" height=\"%.10gpt", size.width(), size.height());
        text.replace(at, end - at, b);
    }
    std::ofstream f(fs::path(path), std::ios::binary);
    f.write(text.data(), std::streamsize(text.size()));
    if (!f) throw std::runtime_error("cannot write " + path);
#else
    (void)path, (void)size, (void)body;
    throw Unsupported("this app cannot write SVG: choose PDF or PNG");
#endif
}

// a PDF of a page of 'size' points drawn by 'body' (in points). Qt's writer makes the page whole points: it rounds the
// size and turns y about the rounded height. The file gets the exact page (its MediaBox and TrimBox rewritten in as
// many bytes, so the cross-reference table holds), and the drawing is moved by the rounding, as matplotlib's page is
// the figure's own.
void write_pdf(const std::string& path, const QSizeF& size, const std::function<void(QPainter&)>& body) {
    QBuffer buf;
    buf.open(QIODevice::WriteOnly);
    {
        QPdfWriter pdf(&buf);
        pdf.setResolution(72);
        pdf.setCreator(QStringLiteral("Lamina"));
        pdf.setPageLayout(QPageLayout(QPageSize(size, QPageSize::Point, QString(), QPageSize::ExactMatch),
                                      QPageLayout::Portrait, QMarginsF(0, 0, 0, 0)));
        QPainter g(&pdf);
        if (!g.isActive()) throw std::runtime_error("cannot write " + path);
        const QSizeF whole = pdf.pageLayout().fullRectPoints().size();
        if (!whole.isEmpty()) g.translate(0, whole.height() - size.height());
        body(g);
        if (g.isActive()) g.end();
    }
    QByteArray b = buf.data();
    // each number in no more bytes than Qt's (its decimals shortened if need be), spaces after it
    auto fit = [](double v, qsizetype n) {
        for (int d = 6; d >= 1; d--) {
            QByteArray t = QByteArray::number(v, 'f', d);
            if (t.size() <= n) return t + QByteArray(n - t.size(), ' ');
        }
        return QByteArray();
    };
    // (newer Qt also writes a TrimBox of the whole-point page: the exact page too, or, where its numbers have no room,
    // none, as matplotlib writes none and a reader then takes the MediaBox)
    for (const char* name : {"/MediaBox [0 0 ", "/TrimBox [0 0 "}) {
        const QByteArray key(name);
        const qsizetype at = b.indexOf(key), from = at + key.size(), end = at < 0 ? -1 : b.indexOf(']', from);
        if (at < 0 || end <= from) continue;
        const QList<QByteArray> was = b.mid(from, end - from).trimmed().split(' ');
        const QByteArray w = was.size() == 2 ? fit(size.width(), was[0].size()) : QByteArray(),
                         h = was.size() == 2 ? fit(size.height(), was[1].size()) : QByteArray();
        if (!w.isEmpty() && !h.isEmpty() && w.size() + 1 + h.size() == end - from)
            b.replace(from, end - from, w + ' ' + h);
        else if (key.startsWith("/Trim"))
            b.replace(at, end + 1 - at, QByteArray(end + 1 - at, ' '));
    }
    std::ofstream f(fs::path(path), std::ios::binary);
    f.write(b.constData(), std::streamsize(b.size()));
    if (!f) throw std::runtime_error("cannot write " + path);
}

// ------------------------------------------------------------------------------------------------ units (figsave)
struct UnitMap {
    std::string name = "Mpc";
    double k0 = 1, k1 = 1, o0 = 0, o1 = 0;
    double x(double v) const { return (v - o0) * k0; }
    double y(double v) const { return (v - o1) * k1; }
    std::array<double, 4> ext(const std::array<double, 4>& e) const { return {x(e[0]), x(e[1]), y(e[2]), y(e[3])}; }
};
struct BoxOf {                    // plot_explore_figure.box_of
    bool box = false;
    double n = 1;
    std::array<double, 2> lo{0, 0}, length{1, 1};
};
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
// Python's '%.2f' (round half to even on the binary value, as printf)
std::string f2(double v) {
    char b[64];
    std::snprintf(b, sizeof b, "%.2f", v);
    return b;
}

// ------------------------------------------------------------------------------------------------ ticks
// CPython's float divmod and floor division
std::pair<double, double> py_divmod(double x, double y) {
    double mod = std::fmod(x, y);
    double div = (x - mod) / y;
    if (mod != 0.0) {
        if ((y < 0) != (mod < 0)) {
            mod += y;
            div -= 1.0;
        }
    } else {
        mod = std::copysign(0.0, y);
    }
    double fl;
    if (div != 0.0) {
        fl = std::floor(div);
        if (div - fl > 0.5) fl += 1.0;
    } else {
        fl = std::copysign(0.0, x / y);
    }
    return {fl, mod};
}
// matplotlib's MaxNLocator (nbins as AutoLocator's 'auto', steps 1 2 2.5 5 10, at least 2 ticks): every tick it
// returns, those just outside the view included (the formatter sees them all)
std::vector<double> max_n_ticks(double vmin, double vmax, int nbins) {
    if (vmax < vmin) std::swap(vmin, vmax);
    // transforms.nonsingular(expander 1e-13, tiny 1e-14)
    const double maxabs = std::max(std::abs(vmin), std::abs(vmax));
    if (maxabs < 1e-300 || vmax - vmin <= maxabs * 1e-14) {
        if (vmax == 0 && vmin == 0) vmin = -1e-13, vmax = 1e-13;
        else vmin -= 1e-13 * std::abs(vmin), vmax += 1e-13 * std::abs(vmax);
    }
    const double dv = std::abs(vmax - vmin), meanv = (vmax + vmin) / 2;
    double offset = 0;
    if (std::abs(meanv) / dv >= 100) offset = std::copysign(std::pow(10.0, py_divmod(std::log10(std::abs(meanv)), 1).first), meanv);
    const double scale = std::pow(10.0, py_divmod(std::log10(dv / nbins), 1).first);
    const double _vmin = vmin - offset, _vmax = vmax - offset;
    const std::array<double, 10> base{0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20};
    const double raw_step = (_vmax - _vmin) / nbins;
    size_t istep = base.size() - 1;
    for (size_t i = 0; i < base.size(); i++)
        if (base[i] * scale >= raw_step) {
            istep = i;
            break;
        }
    std::vector<double> ticks;
    for (size_t i = istep + 1; i-- > 0;) {
        const double step = base[i] * scale;
        const double best_vmin = py_divmod(_vmin, step).first * step;
        double tol = 1e-10;
        if (std::abs(offset) > 0) tol = std::min(0.4999, std::max(1e-10, std::pow(10.0, std::log10(std::abs(offset) / step) - 12)));
        auto le = [&](double x) {
            const auto [d, m] = py_divmod(x, step);
            return std::abs(m / step - 1) < tol ? d + 1 : d;
        };
        auto ge = [&](double x) {
            const auto [d, m] = py_divmod(x, step);
            return std::abs(m / step) < tol ? d : d + 1;
        };
        const double low = le(_vmin - best_vmin), high = ge(_vmax - best_vmin);
        ticks.clear();
        int inside = 0;
        for (double k = low; k <= high + 0.5; k += 1) {
            const double t = k * step + best_vmin;
            ticks.push_back(t + offset);
            if (t <= _vmax && t >= _vmin) inside++;
        }
        if (inside >= 2) break;
    }
    return ticks;
}
// the tick space of an axis 'length_pt' long with labels of 'size_pt' (XAxis: 3 sizes a tick, YAxis: 2), as nbins
int nbins_for(double length_pt, double size_pt, bool x_axis) {
    const double size = size_pt * (x_axis ? 3.0 : 2.0);
    const int space = size > 0 ? int(std::floor(length_pt / size)) : 9;
    return std::clamp(space, 1, 9);
}
// ScalarFormatter (useOffset, offset_threshold 4, powerlimits -5 6, no math text): the tick labels and the text
// beside the axis for an offset or a power of ten ('' for none)
struct TickFmt {
    std::vector<QString> labels;
    QString offset;
};
QString minus_fixed(std::string t) {
    QString q = QString::fromStdString(t);
    q.replace('-', QChar(0x2212));                                    // axes.unicode_minus
    return q;
}
// ScalarFormatter.format_data: '1e6', '2.5e-3', '1000'
std::string format_data(double value) {
    const int e = int(std::floor(std::log10(std::abs(value))));
    const double sv = std::nearbyint(value / std::pow(10.0, e) * 1e10) / 1e10;
    char b[64];
    if (std::fmod(sv, 1.0) == 0.0) std::snprintf(b, sizeof b, "%d", int(sv));
    else std::snprintf(b, sizeof b, "%1.10g", sv);
    if (e == 0) return b;
    return std::string(b) + "e" + std::to_string(e);
}
TickFmt scalar_format(const std::vector<double>& locs, double vmin, double vmax) {
    if (vmax < vmin) std::swap(vmin, vmax);
    TickFmt f;
    if (locs.empty()) return f;
    std::vector<double> in;
    for (double l : locs)
        if (vmin <= l && l <= vmax) in.push_back(l);
    // _compute_offset
    double offset = 0;
    if (!in.empty()) {
        const double lmin = *std::min_element(in.begin(), in.end()), lmax = *std::max_element(in.begin(), in.end());
        if (!(lmin == lmax || (lmin <= 0 && 0 <= lmax))) {
            const double a0 = std::min(std::abs(lmin), std::abs(lmax)), a1 = std::max(std::abs(lmin), std::abs(lmax));
            const double sign = std::copysign(1.0, lmin);
            auto fdiv = [](double x, double y) { return py_divmod(x, y).first; };
            const double oom_max = std::ceil(std::log10(a1));
            double oom = oom_max;
            for (int guard = 0; guard < 2000 && fdiv(a0, std::pow(10.0, oom)) == fdiv(a1, std::pow(10.0, oom)); guard++) oom -= 1;
            oom += 1;
            if ((a1 - a0) / std::pow(10.0, oom) <= 1e-2) {
                double o2 = oom_max;
                for (int guard = 0; guard < 2000 && !(fdiv(a1, std::pow(10.0, o2)) - fdiv(a0, std::pow(10.0, o2)) > 1); guard++) o2 -= 1;
                oom = o2 + 1;
            }
            const double lead = fdiv(a1, std::pow(10.0, oom));
            if (lead >= 1000.0) offset = sign * lead * std::pow(10.0, oom);
        }
    }
    // _set_order_of_magnitude
    int order = 0;
    if (!in.empty()) {
        int oom;
        if (offset != 0) {
            oom = int(std::floor(std::log10(vmax - vmin)));
        } else {
            double val = 0;
            for (double l : in) val = std::max(val, std::abs(l));
            oom = val == 0 ? 0 : int(std::floor(std::log10(val)));
        }
        if (oom <= -5 || oom >= 6) order = oom;
    }
    const double scale = std::pow(10.0, order);
    // _set_format
    std::vector<double> ls = locs;
    if (locs.size() < 2) ls.push_back(vmin), ls.push_back(vmax);
    for (double& l : ls) l = (l - offset) / scale;
    double range = *std::max_element(ls.begin(), ls.end()) - *std::min_element(ls.begin(), ls.end());
    if (range == 0)
        for (double l : ls) range = std::max(range, std::abs(l));
    if (range == 0) range = 1;
    if (locs.size() < 2) ls.resize(locs.size());
    const int room = int(std::floor(std::log10(range)));
    int sig = std::max(0, 3 - room);
    const double thresh = 1e-3 * std::pow(10.0, room);
    while (sig >= 0) {
        double worst = 0;
        const double p = std::pow(10.0, sig);
        for (double l : ls) worst = std::max(worst, std::abs(l - std::nearbyint(l * p) / p));
        if (worst < thresh) sig--;
        else break;
    }
    sig++;
    for (double l : locs) {
        double v = (l - offset) / scale;
        if (std::abs(v) < 1e-8) v = 0.0;
        char b[64];
        std::snprintf(b, sizeof b, "%1.*f", sig, v);
        f.labels.push_back(minus_fixed(b));
    }
    // get_offset
    if (order != 0 || offset != 0) {
        std::string off, sci;
        if (offset != 0) off = (offset > 0 ? "+" : "") + format_data(offset);
        if (order != 0) sci = "1e" + std::to_string(order);
        f.offset = minus_fixed(sci + off);
    }
    return f;
}
// ------------------------------------------------------------------------------------------------ fonts and text
std::mutex g_font_mutex;
bool g_fonts_found = false;
QString g_sans, g_serif;
// matplotlib 3.11's least ascent and descent of a line, and the gap between lines (Text._get_layout): the font's
// OS/2 typo values, else its hhea ones, as fractions of the em (asc < 0: none, "lp" measured instead)
struct VMetrics {
    double asc = -1, desc = 0, gap = 0;
};
VMetrics g_vm[2];

// Where matplotlib's own DejaVu fonts may be: LAMINA_FIGURE_FONTS, the analysis Python's site-packages (its prefix, on
// Windows often python.exe's own folder, and the real Python's behind a venv), then the user site (pip install --user, or a venv that sees it through
// include-system-site-packages): site.getusersitepackages() for macOS framework builds (~/Library/Python/3.X/lib/python),
// POSIX (~/.local/lib/python3.X) and Windows (%APPDATA%/Python/Python3X), or under $PYTHONUSERBASE.
std::vector<fs::path> font_dirs() {
    std::vector<fs::path> d;
    if (const char* e = std::getenv("LAMINA_FIGURE_FONTS"); e && *e) d.emplace_back(e);
    std::error_code ec;
    auto children = [&ec](const fs::path& dir, const char* starts) {
        std::vector<fs::path> out;
        if (!fs::is_directory(dir, ec)) return out;
        for (const auto& e : fs::directory_iterator(dir, ec))
            if (e.path().filename().string().rfind(starts, 0) == 0) out.push_back(e.path());
        std::sort(out.rbegin(), out.rend());      // the newest Python first (3.14 before 3.12 by name: good enough)
        return out;
    };
    auto site = [&d](const fs::path& sp) { d.push_back(sp / "matplotlib/mpl-data/fonts/ttf"); };
    fs::path py = jobs::analysis_python();
    if (!py.has_parent_path()) py = which(py.string());      // (PYTHON=python3: the one on PATH)
    std::vector<fs::path> prefixes{py.parent_path().parent_path(), py.parent_path()};
    const fs::path real = fs::canonical(py, ec);
    if (!ec) prefixes.insert(prefixes.end(), {real.parent_path().parent_path(), real.parent_path()});
    for (const auto& prefix : prefixes)
        for (const char* lib : {"lib", "Lib"}) {
            site(prefix / lib / "site-packages");
            for (const auto& v : children(prefix / lib, "python3")) site(v / "site-packages");
        }
    std::vector<fs::path> bases;
    if (const char* u = std::getenv("PYTHONUSERBASE"); u && *u) bases.emplace_back(u);
    if (const char* h = std::getenv("HOME"); h && *h) {
        for (const auto& v : children(fs::path(h) / "Library/Python", "3")) bases.push_back(v);
        bases.push_back(fs::path(h) / ".local");
    }
    if (const char* a = std::getenv("APPDATA"); a && *a) bases.push_back(fs::path(a) / "Python");
    for (const auto& b : bases) {
        site(b / "lib/python/site-packages");
        for (const auto& v : children(b / "lib", "python3")) site(v / "site-packages");
        for (const auto& v : children(b, "Python3")) site(v / "site-packages");
    }
    return d;
}
QString load_family(const QString& want, const char* file, const QString& fallback) {
    if (QFontDatabase::families().contains(want)) return want;
    for (const auto& dir : font_dirs()) {
        std::error_code ec;
        const fs::path f = dir / file;
        if (!fs::is_regular_file(f, ec)) continue;
        const int id = QFontDatabase::addApplicationFont(qs(f.string()));
        if (id < 0) continue;
        const QStringList fam = QFontDatabase::applicationFontFamilies(id);
        if (!fam.isEmpty()) return fam.front();
    }
    return fallback;
}
QFont make_font(double pt, bool serif) {
    QFont f(serif ? g_serif : g_sans);
    f.setPointSizeF(pt);
    f.setHintingPreference(QFont::PreferNoHinting);
    f.setStyleHint(serif ? QFont::Serif : QFont::SansSerif);
    return f;
}
VMetrics font_vmetrics(bool serif) {
    const QRawFont raw = QRawFont::fromFont(make_font(100, serif));
    VMetrics v;
    if (!raw.isValid()) return v;
    const QByteArray head = raw.fontTable("head"), os2 = raw.fontTable("OS/2"), hhea = raw.fontTable("hhea");
    auto i16 = [](const QByteArray& b, int at) { return double(int16_t(uint16_t(uchar(b[at])) << 8 | uchar(b[at + 1]))); };
    auto u16 = [](const QByteArray& b, int at) { return double(uint16_t(uchar(b[at])) << 8 | uchar(b[at + 1])); };
    const double upem = head.size() >= 20 ? u16(head, 18) : double(raw.unitsPerEm());
    if (upem <= 0) return v;
    if (os2.size() >= 74) v = {i16(os2, 68) / upem, -i16(os2, 70) / upem, i16(os2, 72) / upem};
    else if (hhea.size() >= 10) v = {i16(hhea, 4) / upem, -i16(hhea, 6) / upem, i16(hhea, 8) / upem};
    return v;
}
void find_fonts() {
    std::lock_guard<std::mutex> lock(g_font_mutex);
    if (g_fonts_found) return;
    g_sans = load_family("DejaVu Sans", "DejaVuSans.ttf", QFontDatabase::systemFont(QFontDatabase::GeneralFont).family());
    g_serif = load_family("DejaVu Serif", "DejaVuSerif.ttf", QStringLiteral("Times New Roman"));
    g_vm[0] = font_vmetrics(false);
    g_vm[1] = font_vmetrics(true);
    g_fonts_found = true;
}
// a line of text as matplotlib lays it out, in points: advance width, height and descent (at least those of "lp")
struct TM {
    double w = 0, h = 0, d = 0;
};
// the picture's pixels a point while a figure is laid out (0: none): matplotlib measures a text at the dpi it is
// drawn at (72 for a PDF or SVG), each glyph's advance a whole number of pixels (its hinting)
thread_local double g_text_k = 0;
// LAMINA_NATIVE_TIMES: the steps' seconds noted here (draw_native says them)
thread_local std::function<void(const char*)> g_lap;
void lap(const char* what) {
    if (g_lap) g_lap(what);
}
struct TextDpi {
    explicit TextDpi(double dpi) { g_text_k = dpi / 72; }
    void set(double dpi) { g_text_k = dpi / 72; }
    ~TextDpi() { g_text_k = 0; }
};
const QImage& device72() {
    static thread_local QImage dev = [] {
        QImage i(1, 1, QImage::Format_RGB32);
        i.setDotsPerMeterX(int(std::lround(72 / 0.0254)));
        i.setDotsPerMeterY(int(std::lround(72 / 0.0254)));
        return i;
    }();
    return dev;
}
// (multi: a line of a text of several lines, which matplotlib gives half the font's line gap above and below)
TM measure(const QString& s, double pt, bool serif, bool multi = false) {
    // measured 100 times larger: the outlines' own metrics, no hinting at a small size
    const QFont f = make_font(pt * 100, serif);
    const QFontMetricsF fm(f, &device72());
    const double dpiK = 72.0 / device72().logicalDpiY();
    const QRectF ink = s.isEmpty() ? QRectF() : fm.tightBoundingRect(s);
    const VMetrics& vm = g_vm[serif ? 1 : 0];
    double asc, desc, gap = 0;
    if (vm.asc > 0) {
        asc = std::max(-ink.top() * dpiK / 100, vm.asc * pt);
        desc = std::max(ink.bottom() * dpiK / 100, vm.desc * pt);
        if (multi) gap = vm.gap * pt;
    } else {
        const QRectF lp = fm.tightBoundingRect(QStringLiteral("lp"));
        asc = std::max(-ink.top(), -lp.top()) * dpiK / 100;
        desc = std::max(ink.bottom(), lp.bottom()) * dpiK / 100;
        if (multi) gap = 0.2 * (asc + desc);
    }
    TM t;
    if (g_text_k > 0) {
        // FT2Font.set_text: each glyph's advance hinted to whole pixels, and between two glyphs the font's kerning,
        // grid-fitted at matplotlib's 8 times horizontal hinting: in eighths of a pixel
        const QList<uint> cs = s.toUcs4();
        auto one = [](uint c) { return QString::fromUcs4(reinterpret_cast<const char32_t*>(&c), 1); };
        double prev_adv = 0;
        for (qsizetype i = 0; i < cs.size(); i++) {
            const uint c = cs[i];
            const double adv = fm.horizontalAdvance(one(c));
            t.w += std::round(adv / 100 * dpiK * g_text_k) / g_text_k;
            if (i > 0) {
                const double pair = fm.horizontalAdvance(one(cs[i - 1]) + one(c));
                const double kern = (pair - prev_adv - adv) / 100 * dpiK * g_text_k;     // pixels
                if (std::abs(kern) > 1e-9) t.w += std::round(kern * 8) / 8 / g_text_k;
            }
            prev_adv = adv;
        }
    } else {
        t.w = fm.horizontalAdvance(s) / 100 * dpiK;
    }
    t.d = desc + gap / 2;
    t.h = asc + desc + gap;
    return t;
}

// Text._get_wrapped_text for the title, centred: its words in lines no wider than 'width' points (whole pixels)
QString wrapped(const QString& text, double pt, bool serif, double width) {
    const double k = g_text_k > 0 ? g_text_k : 1.0, room = width * k;
    QStringList out;
    for (const QString& line : text.split('\n')) {
        QStringList words = line.split(' ');
        while (!words.isEmpty()) {
            if (words.size() == 1) {
                out << words.takeFirst();
                continue;
            }
            for (int i = 2; i <= words.size(); i++) {
                const QString l = words.mid(0, i).join(' ');
                if (std::ceil(measure(l, pt, serif).w * k) > room) {
                    out << words.mid(0, i - 1).join(' ');
                    words = words.mid(i - 1);
                    break;
                }
                if (i == words.size()) {
                    out << l;
                    words.clear();
                    break;
                }
            }
        }
    }
    return out.join('\n');
}
// the box of a text drawn from 'base' (its baseline's start) at 'angle' degrees counter-clockwise
QRectF text_box(const QPointF& base, const TM& t, double angle) {
    QTransform tr;
    tr.translate(base.x(), base.y());
    tr.rotate(-angle);
    return tr.mapRect(QRectF(0, -(t.h - t.d), t.w, t.h));
}

// ------------------------------------------------------------------------------------------------ data -> points
struct DMap {                     // data x0..x1 (right), y0..y1 (up) onto rectangle r (points, y down)
    double x0 = 0, x1 = 1, y0 = 0, y1 = 1;
    QRectF r;
    double sx() const { return r.width() / (x1 - x0); }
    double sy() const { return r.height() / (y1 - y0); }
    QPointF p(double x, double y) const { return {r.left() + (x - x0) * sx(), r.bottom() - (y - y0) * sy()}; }
    QTransform t() const { return QTransform(sx(), 0, 0, -sy(), r.left() - x0 * sx(), r.bottom() + y0 * sy()); }
};

// plot_explore_figure's style piece: an ellipse in axes of unequal scale (explore_style.scale_ellipse)
std::array<double, 3> scale_ellipse(double rx, double ry, double angle, double k0, double k1) {
    if (std::abs(k0 - k1) <= 1e-12 * std::max({std::abs(k0), std::abs(k1), 1e-300})) return {rx * k0, ry * k0, angle};
    const double t = angle * M_PI / 180.0, c = std::cos(t), s = std::sin(t);
    // M = D R diag(rx^2, ry^2) R^T D
    const double a = rx * rx, b = ry * ry;
    const double m00 = k0 * k0 * (c * c * a + s * s * b), m11 = k1 * k1 * (s * s * a + c * c * b),
                 m01 = k0 * k1 * (c * s * a - s * c * b);
    const double tr = m00 + m11, det = m00 * m11 - m01 * m01, disc = std::sqrt(std::max(tr * tr / 4 - det, 0.0));
    const double w1 = tr / 2 + disc, w0 = tr / 2 - disc;
    double vx, vy;                                                   // the eigenvector of w1
    if (std::abs(m01) > 1e-300) vx = w1 - m11, vy = m01;
    else if (m00 >= m11) vx = 1, vy = 0;
    else vx = 0, vy = 1;
    return {std::sqrt(std::max(w1, 0.0)), std::sqrt(std::max(w0, 0.0)), std::atan2(vy, vx) * 180.0 / M_PI};
}

// ------------------------------------------------------------------------------------------------ the overlays
// what the panel draws over its map, laid out once in points and drawn by parts: in bands side by side (raster), or
// whole (vector). Each layer draws what crosses 'clip'.
// a part of the drawing: painted by a painter; a layer of nothing but strokes also gives them whole ('ppt': device pixels
// a point), for a picture (fill_strokes: the same pixels, all of the lines at once)
struct Layer {
    std::function<void(QPainter&, const QRectF&)> draw;
    std::function<std::vector<StrokeSet>(double ppt)> strokes;
    Layer() = default;
    template <class Draw>
    Layer(Draw d) : draw(std::move(d)) {}
    template <class Draw, class Strokes>
    Layer(Draw d, Strokes s) : draw(std::move(d)), strokes(std::move(s)) {}
    void operator()(QPainter& g, const QRectF& clip) const { draw(g, clip); }
};
struct Scene {
    std::vector<Layer> layers;
    std::vector<Layer> flow_lines;            // (the flow lines' edges and colours: a picture in a PDF)
    size_t flow_at = 0;                       // where the flow lines go among 'layers'
    size_t vectors = 0;                       // how many of the first ones are a map of vectors
    bool see_through = false;                 // flow lines among them (else only the arrows: opaque, vectors in a PDF)
    void draw(QPainter& g, const QRectF& clip, bool with_flow = true) const {
        for (size_t i = 0; i <= layers.size(); i++) {
            if (i == flow_at && with_flow)
                for (const auto& l : flow_lines) l(g, clip);
            if (i < layers.size()) layers[i](g, clip);
        }
    }
    // a map of vectors is a map: 'l' (its axes' frame) goes over it
    void over_vectors(Layer l) {
        if (!vectors) return;
        layers.insert(layers.begin() + std::ptrdiff_t(vectors), std::move(l));
        flow_at++;
    }
    // the layers in the order 'draw' paints them
    std::vector<const Layer*> order(bool with_flow) const {
        std::vector<const Layer*> o;
        for (size_t i = 0; i <= layers.size(); i++) {
            if (i == flow_at && with_flow)
                for (const auto& l : flow_lines) o.push_back(&l);
            if (i < layers.size()) o.push_back(&layers[i]);
        }
        return o;
    }
};
struct Poly {
    QPolygonF pts;
    QRectF bb;
};
Poly poly_of(QPolygonF pts) {
    Poly p;
    p.bb = pts.boundingRect();
    p.pts = std::move(pts);
    return p;
}
bool near(const QRectF& bb, const QRectF& clip, double m) {
    return bb.right() >= clip.left() - m && bb.left() <= clip.right() + m && bb.bottom() >= clip.top() - m &&
           bb.top() <= clip.bottom() + m;
}
// ------------------------------------------------------------------------------------------------ Agg's strokes
// On a picture Qt's raster engine draws a pen no wider than a device pixel as a cosmetic hairline: lighter than Agg's
// coverage of a thin line, and small closed loops almost vanish. Such a pen is filled as its outline, as Agg fills it
// (a wider pen: Qt's stroke and Agg's agree). A PDF or an SVG gets the plain call.
bool raster_dev(const QPainter& g) { return g.paintEngine() && g.paintEngine()->type() == QPaintEngine::Raster; }
double dev_scale(const QPainter& g) {
    const QTransform t = g.combinedTransform();
    return std::sqrt(std::abs(t.m11() * t.m22() - t.m12() * t.m21()));
}
bool thin_pen(const QPainter& g) {
    const QPen& pen = g.pen();
    return pen.style() != Qt::NoPen && !pen.isCosmetic() && raster_dev(g) && pen.widthF() * dev_scale(g) <= 1.0;
}
void fill_stroke(QPainter& g, const QPainterPath& p) { g.fillPath(QPainterPathStroker(g.pen()).createStroke(p), g.pen().brush()); }
// a path of a painter's own: Qt makes a path's drawing data on its first use and keeps it in the path with no lock, so
// two bands that draw one path at the same moment can read it half made (a save that never ended)
QPainterPath own(const QPainterPath& p) {
    QPainterPath q;
    q.addPath(p);
    q.setFillRule(p.fillRule());
    return q;
}
void s_path(QPainter& g, const QPainterPath& p) {
    if (!thin_pen(g)) return g.drawPath(p);
    if (g.brush().style() != Qt::NoBrush) g.fillPath(p, g.brush());
    fill_stroke(g, p);
}
void s_line(QPainter& g, const QPointF& a, const QPointF& b) {
    if (!thin_pen(g)) return g.drawLine(a, b);
    QPainterPath p(a);
    p.lineTo(b);
    fill_stroke(g, p);
}
// matplotlib's simplification of a line of 128 vertices or more (Path.should_simplify; Agg, PDF and SVG alike): a run
// of pieces that stray less than 'tol' (path.simplify_threshold, 1/9 of a device pixel or point) from the first one's
// direction becomes one piece to the run's farthest reach forward, and back if it turned back (PathSimplifier's rules)
QPolygonF simplified(const QPolygonF& in, double tol) {
    if (in.size() < 128 || !(tol > 0)) return in;
    const double t2 = tol * tol;
    auto n2 = [](const QPointF& v) { return v.x() * v.x() + v.y() * v.y(); };
    QPolygonF out;
    out.reserve(in.size() / 2 + 4);
    out << in[0];
    QPointF last = in[0], o, start, next, back;
    double on2 = 0, fmax = 0, bmax = 0;
    bool last_f = false, last_b = false;
    for (qsizetype i = 1; i < in.size(); i++) {
        const QPointF p = in[i];
        if (on2 == 0) {                                  // no run yet: this piece starts one
            o = p - last;
            on2 = fmax = n2(o);
            bmax = 0;
            last_f = true, last_b = false;
            start = last;
            next = last = p;
            continue;
        }
        const QPointF v = p - start;
        const double dot = o.x() * v.x() + o.y() * v.y();
        const QPointF para = o * (dot / on2);
        if (n2(v - para) < t2) {                         // within the run: its farthest reach either way kept
            const double pn2 = n2(para);
            last_f = last_b = false;
            if (dot > 0) {
                if (pn2 > fmax) last_f = true, fmax = pn2, next = p;
            } else if (pn2 > bmax) {
                last_b = true, bmax = pn2, back = p;
            }
            last = p;
            continue;
        }
        if (bmax > 0) {                                  // the run drawn; a new one from its last point
            if (last_f) out << back << next;
            else out << next << back;
        } else {
            out << next;
        }
        if (!last_f && !last_b) out << last;
        start = out.back();
        o = p - last;
        on2 = fmax = n2(o);
        bmax = 0;
        last_f = true, last_b = false;
        last = next = p;
    }
    if (on2 != 0) {
        out << next;
        if (bmax > 0) out << back;
    }
    out << last;
    return out;
}
double line_tol(double scale) { return 1.0 / 9 / std::max(scale, 1e-12); }
// the lines of one pen as s_polyline draws them one after the other (a pair of points: as s_line does)
StrokeSet strokes_of(const QPen& pen, const std::vector<Poly>& lines, double ppt) {
    std::vector<QPolygonF> l(lines.size());
    parallel(int(lines.size()), [&](int a, int b) {
        for (int i = a; i < b; i++) l[size_t(i)] = simplified(lines[size_t(i)].pts, line_tol(ppt));
    });
    StrokeSet s;
    s.pen = pen, s.each = true, s.open = pen.widthF() * ppt > 1.0 && pen.style() == Qt::SolidLine;
    // (a thin pen's outline: see fill_stroke; a dash that goes all round a small closed line is joined where it closes)
    size_t n = 0;
    for (const auto& x : l) n += size_t(x.size());
    s.pts.reserve(n), s.ends.reserve(l.size());
    for (const auto& x : l) s.pts.insert(s.pts.end(), x.begin(), x.end()), s.end_line();
    return s;
}
void s_polyline(QPainter& g, const QPolygonF& line) {
    const QPolygonF l = simplified(line, line_tol(dev_scale(g)));
    if (!thin_pen(g)) return g.drawPolyline(l);
    QPainterPath p;
    p.addPolygon(l);
    fill_stroke(g, p);
}
void s_polygon(QPainter& g, const QPolygonF& l) {
    if (!thin_pen(g)) return g.drawPolygon(l);
    QPainterPath p;
    p.addPolygon(l);
    p.closeSubpath();
    s_path(g, p);
}
void s_rect(QPainter& g, const QRectF& r) {
    if (!thin_pen(g)) return g.drawRect(r);
    QPainterPath p;
    p.addRect(r);
    s_path(g, p);
}
void s_ellipse(QPainter& g, const QPointF& c, double rx, double ry) {
    if (!thin_pen(g)) return g.drawEllipse(c, rx, ry);
    QPainterPath p;
    p.addEllipse(c, rx, ry);
    s_path(g, p);
}
// Agg's pixel snapping (PathSnapper) of a path of horizontal and vertical pieces only: each vertex to floor(v + 0.5)
// device pixels, plus half a pixel when the line is an odd number of pixels wide (rounded)
double snap_of(double width_px) { return (int(std::floor(width_px + 0.5)) % 2) ? 0.5 : 0.0; }
QPointF snapped(const QPainter& g, const QPointF& p) {
    const QTransform t = g.combinedTransform();
    const double s = snap_of(g.pen().widthF() * dev_scale(g));
    const QPointF d = t.map(p);
    return t.inverted().map(QPointF(std::floor(d.x() + 0.5) + s, std::floor(d.y() + 0.5) + s));
}
void snap_line(QPainter& g, QPointF a, QPointF b) {
    if (raster_dev(g)) {
        const QTransform t = g.combinedTransform();
        const QPointF da = t.map(a), db = t.map(b);
        if (std::abs(da.x() - db.x()) < 1e-4 || std::abs(da.y() - db.y()) < 1e-4) a = snapped(g, a), b = snapped(g, b);
    }
    s_line(g, a, b);
}
void snap_rect(QPainter& g, const QRectF& r) {
    if (!raster_dev(g)) return g.drawRect(r);
    s_rect(g, QRectF(snapped(g, r.topLeft()), snapped(g, r.bottomRight())));
}
// a marker as Agg's draw_markers puts it on a picture: at the device pixel nearest 'at' (its centre; a marker of
// horizontal and vertical pieces only, '+' or a tick: at its corner, each vertex snapped), with the painter's pen and
// brush; 'm' in points about (0, 0)
void draw_marker(QPainter& g, const QPointF& at, const QPainterPath& m, bool hv) {
    if (!raster_dev(g)) {
        g.save();
        g.translate(at);
        g.drawPath(m);
        g.restore();
        return;
    }
    const QTransform t = g.combinedTransform();
    const double k = dev_scale(g);
    const QPointF d = t.map(at);
    const double X = std::floor(d.x() + 0.5), Y = std::floor(d.y() + 0.5);
    g.save();
    g.resetTransform();
    QPen pen = g.pen();
    pen.setWidthF(pen.widthF() * k);
    g.setPen(pen);
    QPainterPath p;
    if (hv) {
        const double s = snap_of(pen.widthF());
        for (int i = 0; i < m.elementCount(); i++) {
            const QPainterPath::Element e = m.elementAt(i);
            const QPointF v(X + std::floor(e.x * k + 0.5) + s, Y + std::floor(e.y * k + 0.5) + s);
            if (e.isMoveTo()) p.moveTo(v);
            else p.lineTo(v);
        }
    } else {
        QTransform mt;
        mt.translate(X + 0.5, Y + 0.5);
        mt.scale(k, k);
        p = mt.map(m);
    }
    s_path(g, p);
    g.restore();
}
// a tick: a marker of one piece from 'base', 'delta' long (points)
void tick_mark(QPainter& g, const QPointF& base, const QPointF& delta) {
    QPainterPath m;
    m.lineTo(delta);
    if (!raster_dev(g)) return g.drawLine(base, base + delta);
    draw_marker(g, base, m, true);
}

void text_at(QPainter& g, const QPointF& base, double angle, const QString& s, const QFont& f) {
    g.save();
    g.translate(base);
    if (angle != 0) g.rotate(-angle);
    if (g.paintEngine() && g.paintEngine()->type() == QPaintEngine::Raster) {
        // a picture: the glyphs' outlines filled, as Agg fills them (the platform's glyph drawing, a Mac's CoreText,
        // would make them heavier); in a PDF or an SVG the text stays text
        QPainterPath p;
        p.addText(QPointF(0, 0), QFont(f, &device72()), s);
        g.setRenderHint(QPainter::Antialiasing);
        g.fillPath(p, g.pen().color());
    } else {
        g.setFont(f);
        g.drawText(QPointF(0, 0), s);
    }
    g.restore();
}
bool light(const QColor& c) { return 0.2126 * c.redF() + 0.7152 * c.greenF() + 0.0722 * c.blueF() >= 0.5; }

// mpl markers, 'ms' points across: o x ^ + (markers.py paths), 'own' fill for o
QPainterPath marker_path(char m, double ms) {
    QPainterPath p;
    const double r = ms / 2;
    switch (m) {
        case 'o': p.addEllipse(QPointF(0, 0), r, r); break;
        case 'x':
            p.moveTo(-r, -r), p.lineTo(r, r);
            p.moveTo(-r, r), p.lineTo(r, -r);
            break;
        case '+':
            p.moveTo(-r, 0), p.lineTo(r, 0);
            p.moveTo(0, -r), p.lineTo(0, r);
            break;
        case '^':
            p.moveTo(0, -r), p.lineTo(-r, r), p.lineTo(r, r), p.closeSubpath();
            break;
        default: p.addEllipse(QPointF(0, 0), r, r);
    }
    return p;
}

struct OverlayOpts {
    bool arrows = true, voids = true, critical = true, serif = false, joined = true;
    double size = 6.0;                        // contour labels and keys, points
    double flow_w = 0.5;                      // the Flow line width option
    double flow_k = 1.0;                      // the map's side over the standard figure's (plot_explore_figure.flow_scale)
    double key_k = 1.0;                       // the words of the flow lines' key: at full resolution they grow with its box
};

// plot_explore_figure.overlays in points: 'm' maps the axes' unit (um applied to the data frame) to points; 'axes' the
// axes' rectangle (the keys' place); 'keep' = which contour labels stay (prune_labels)
class Overlays {
public:
    Overlays(const json::object* ov, const UnitMap& um, const DMap& m, const QRectF& axes, const OverlayOpts& o)
        : ov_(ov), um_(um), m_(m), axes_(axes), o_(o) {}

    Scene build() {
        Scene s;
        if (!ov_) return s;
        vectors(s);
        s.vectors = s.layers.size();
        contours(s);
        labels(s);
        if (o_.arrows) {
            const json::object* f = obj(*ov_, "flow");
            flow_geometry(f);
            s.flow_at = s.layers.size();          // (edges, then the velocity arrows, then the lines: their z-orders)
            arrows(s, f);
            flow_rest(s, f);
        } else {
            s.flow_at = s.layers.size();
        }
        marks(s);
        if (o_.voids) voids(s);
        if (o_.critical) critical(s);
        if (o_.arrows) flow_key(s, obj(*ov_, "flow"));
        mark_key(s);
        return s;
    }

private:
    QPointF P(double x, double y) const { return m_.p(um_.x(x), um_.y(y)); }

    // a map of vectors: filled arrows in their own colours
    void vectors(Scene& s) {
        const json::array* vs = arr(*ov_, "vectors");
        if (!vs) return;
        struct V {
            std::vector<Poly> shapes;
            std::vector<QColor> colours;
            std::optional<QRectF> clip;
        };
        for (const auto& value : *vs) {
            if (!value.is_object()) continue;
            const auto& a = value.as_object();
            const auto X = nums(a.at("x")), Y = nums(a.at("y")), U = nums(a.at("u")), V_ = nums(a.at("v")), C = nums(a.at("colours"));
            const double shaft = std::max(1e-9, num(a, "shaft") * std::abs(um_.k0 * m_.sx()));
            auto all = std::make_shared<V>();
            for (size_t i = 0; i < std::min({X.size(), Y.size(), U.size(), V_.size(), C.size()}); i++) {
                const double dx = U[i] * um_.k0 * m_.sx(), dy = -V_[i] * um_.k1 * m_.sy();
                all->shapes.push_back(poly_of(placed(arrow_poly(std::hypot(dx, dy) / shaft, 3, 5, 4.5, "middle"), P(X[i], Y[i]), dx, dy, shaft)));
                all->colours.push_back(QColor(QRgb(int64_t(C[i]))));
            }
            if (const json::array* c = arr(a, "clip"))
                if (const auto e = nums(*c); e.size() >= 4) all->clip = QRectF(P(e[0], e[3]), P(e[1], e[2])).normalized();
            s.layers.push_back([all](QPainter& g, const QRectF& clip) {
                g.save();
                if (all->clip) g.setClipRect(*all->clip, Qt::IntersectClip);
                g.setPen(Qt::NoPen);
                // (Qt writes no clipping in an SVG: the arrows themselves cut there)
                const bool cut = g.paintEngine() && g.paintEngine()->type() == QPaintEngine::SVG;
                const QRectF in = all->clip ? clip.intersected(*all->clip) : clip;
                for (size_t i = 0; i < all->shapes.size(); i++) {
                    const Poly& arrow = all->shapes[i];
                    if (!near(arrow.bb, in, cut ? 0 : 1)) continue;
                    g.setBrush(all->colours[i]);
                    g.drawPolygon(cut && !in.contains(arrow.bb) ? arrow.pts.intersected(QPolygonF(in)) : arrow.pts);
                }
                g.restore();
            });
        }
    }

    void contours(Scene& s) {
        const json::array* cs = arr(*ov_, "contours");
        if (!cs) return;
        struct C {
            QPen pen;
            std::vector<Poly> lines;
        };
        auto all = std::make_shared<std::vector<C>>();
        for (const auto& cv : *cs) {
            if (!cv.is_object()) continue;
            const auto& c = cv.as_object();
            C k;
            k.pen = QPen(colour(c.at("colour")), num(c, "width", 1.0), Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin);
            if (flag(c, "dashed", false)) k.pen.setDashPattern({4, 3});
            if (const auto* ls = arr(c, "lines"))
                for (const auto& lv : *ls) {
                    if (!lv.is_array() || lv.as_array().size() < 2) continue;
                    QPolygonF poly;
                    poly.reserve(int(lv.as_array().size()));
                    for (const auto& q : lv.as_array()) {
                        const auto xy = nums(q);
                        if (xy.size() >= 2) poly << P(xy[0], xy[1]);
                    }
                    if (poly.size() >= 2) k.lines.push_back(poly_of(std::move(poly)));
                }
            if (!k.lines.empty()) all->push_back(std::move(k));
        }
        if (all->empty()) return;
        s.layers.emplace_back([all](QPainter& g, const QRectF& clip) {
            g.setBrush(Qt::NoBrush);
            for (const auto& c : *all) {
                g.setPen(c.pen);
                const double m = c.pen.widthF() + 1;
                for (const auto& l : c.lines)
                    if (near(l.bb, clip, m)) s_polyline(g, l.pts);
            }
        }, [all](double ppt) {
            std::vector<StrokeSet> sets;
            for (const auto& c : *all) sets.push_back(strokes_of(c.pen, c.lines, ppt));
            return sets;
        });
    }

    void labels(Scene& s) {
        const json::array* ls = arr(*ov_, "labels");
        if (!ls || ls->empty()) return;
        struct L {
            QPointF base;
            double angle;
            QString text;
            QColor fill, halo;
            QRectF bb;
            QPainterPath path;            // the text at its place (its halo and its fill)
        };
        auto kept = std::make_shared<std::vector<L>>();
        // (the label's outlines at 72 dpi: a font with no device would take the platform's dpi)
        const QFont big(make_font(o_.size * 100, o_.serif), &device72());
        for (const auto& lv : *ls) {
            if (!lv.is_object()) continue;
            const auto& lb = lv.as_object();
            L l;
            l.text = qs(str(lb, "text"));
            l.fill = colour(lb.at("colour"));
            l.halo = light(l.fill) ? grey(0, 0.7) : grey(1, 0.8);
            l.angle = num(lb, "angle");
            const QPointF at = P(num(lb, "x"), num(lb, "y"));
            const TM t = measure(l.text, o_.size, o_.serif);
            // ha centre, va centre, rotated about the anchor: the baseline (h/2 - d) below the box's middle
            QTransform tr;
            tr.translate(at.x(), at.y());
            tr.rotate(-l.angle);
            l.base = tr.map(QPointF(-t.w / 2, t.h / 2 - t.d));
            l.bb = tr.mapRect(QRectF(-t.w / 2, -t.h / 2, t.w, t.h));
            // prune_labels: one overlapping a label kept before it is left out; a label off the axes is still
            // measured (clipped when drawn)
            if (std::any_of(kept->begin(), kept->end(), [&](const L& k) { return k.bb.intersects(l.bb); })) continue;
            QPainterPath path;
            path.addText(0, 0, big, l.text);
            QTransform pt;
            pt.translate(l.base.x(), l.base.y());
            pt.rotate(-l.angle);
            pt.scale(0.01, 0.01);
            l.path = pt.map(path);
            kept->push_back(std::move(l));
        }
        s.layers.push_back([kept](QPainter& g, const QRectF& clip) {
            for (const auto& l : *kept) {
                if (!near(l.bb, clip, 2)) continue;
                g.setBrush(Qt::NoBrush);
                g.setPen(QPen(l.halo, 1.8, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
                const QPainterPath path = own(l.path);
                s_path(g, path);
                // the text as its outline too, as matplotlib draws text with a path effect (so in a PDF or an SVG the
                // labels are no text to copy or find, as in the script's)
                g.setRenderHint(QPainter::Antialiasing);
                g.fillPath(path, l.fill);
            }
        });
    }

    // the flow lines: each group's pieces (joined into runs as the screen joins them, or each piece alone as the
    // Python figure draws them)
    struct FlowGroup {
        std::vector<Poly> runs;
        QPen edge, line;
    };
    std::shared_ptr<std::vector<FlowGroup>> groups_;
    void flow_geometry(const json::object* f) {
        groups_ = std::make_shared<std::vector<FlowGroup>>();
        const json::array* gs = f ? arr(*f, "groups") : nullptr;
        if (!gs) return;
        const double w = o_.flow_w, k = o_.flow_k, bold = num(*f, "width", 1.0);      // (bold: these lines' own width, their dark edge as it is)
        for (const auto& gv : *gs) {
            if (!gv.is_object()) continue;
            const auto& gr = gv.as_object();
            const json::array* sg = arr(gr, "segs");
            if (!sg || sg->empty()) continue;
            std::vector<double> flat;
            for (const auto& q : *sg) {
                if (q.is_array())
                    for (const auto& x : q.as_array()) {
                        if (x.is_array())
                            for (const auto& y : x.as_array()) flat.push_back(num(y));
                        else flat.push_back(num(x));
                    }
                else flat.push_back(num(q));
            }
            FlowGroup G;
            QPolygonF run;
            for (size_t i = 0; i + 3 < flat.size(); i += 4) {
                const QPointF a = P(flat[i], flat[i + 1]), b = P(flat[i + 2], flat[i + 3]);
                if (o_.joined && !run.isEmpty() && run.back() == a) {
                    run << b;
                    continue;
                }
                if (!run.isEmpty()) G.runs.push_back(poly_of(std::move(run)));
                run = QPolygonF{a, b};
            }
            if (!run.isEmpty()) G.runs.push_back(poly_of(std::move(run)));
            const double a = num(gr, "alpha", 1.0);
            const auto c = nums(gr.at("colour"));
            const bool white = c.size() >= 3 && c[0] > 0.99 && c[1] > 0.99 && c[2] > 0.99;
            const Qt::PenJoinStyle join = Qt::RoundJoin;
            G.edge = QPen(grey(0, 0.55 * a), ((white ? 0.7 : 1.1) * bold + 0.9) * w * k, Qt::SolidLine, Qt::RoundCap, join);
            G.line = QPen(colour(gr.at("colour"), a), (white ? 0.7 : 1.1) * bold * w * k, Qt::SolidLine, Qt::RoundCap, join);
            groups_->push_back(std::move(G));
        }
    }
    static void stroke_runs(QPainter& g, const QRectF& clip, const std::vector<FlowGroup>& gs, bool edge) {
        g.setBrush(Qt::NoBrush);
        for (const auto& G : gs) {
            const QPen& pen = edge ? G.edge : G.line;
            g.setPen(pen);
            const double m = pen.widthF() + 1;
            for (const auto& r : G.runs)
                if (near(r.bb, clip, m)) {
                    if (r.pts.size() == 2) s_line(g, r.pts[0], r.pts[1]);
                    else s_polyline(g, r.pts);
                }
        }
    }

    static std::vector<StrokeSet> run_strokes(const std::vector<FlowGroup>& gs, bool edge, double ppt) {
        std::vector<StrokeSet> sets;
        for (const auto& G : gs) sets.push_back(strokes_of(edge ? G.edge : G.line, G.runs, ppt));
        return sets;
    }

    void arrows(Scene& s, const json::object* /*flow*/) {
        // the velocity arrows (draw_arrows) sit between the flow lines' edges and their colours (z-order 5)
        auto gs = groups_;
        s.see_through = !gs->empty();
        auto layer = [gs](bool edge) {
            return Layer([gs, edge](QPainter& g, const QRectF& clip) { stroke_runs(g, clip, *gs, edge); },
                         [gs, edge](double ppt) { return run_strokes(*gs, edge, ppt); });
        };
        if (!gs->empty()) s.flow_lines.push_back(layer(true));
        const json::object* a = obj(*ov_, "arrows");
        std::shared_ptr<std::vector<Poly>> quiv;
        if (a && any(a, "x")) {
            const auto X = nums(a->at("x")), Y = nums(a->at("y")), U = nums(a->at("u")), V = nums(a->at("v"));
            const double shaft = 0.003 * axes_.width();
            quiv = std::make_shared<std::vector<Poly>>();
            for (size_t i = 0; i < std::min({X.size(), Y.size(), U.size(), V.size()}); i++) {
                const double dx = U[i] * um_.k0 * m_.sx(), dy = -V[i] * um_.k1 * m_.sy();
                const double len = std::hypot(dx, dy);
                quiv->push_back(poly_of(placed(arrow_poly(len / shaft, 3, 5, 4.5, "middle"), P(X[i], Y[i]), dx, dy, shaft)));
            }
        }
        // (z 5: the arrows, then the flow lines' colours)
        if (quiv) {
            auto q = quiv;
            s.flow_lines.push_back([q](QPainter& g, const QRectF& clip) {
                g.setPen(QPen(Qt::black, 0.3));
                g.setBrush(Qt::white);
                for (const auto& p : *q)
                    if (near(p.bb, clip, 1)) s_polygon(g, p.pts);
                g.setBrush(Qt::NoBrush);
            });
        }
        if (!gs->empty()) s.flow_lines.push_back(layer(false));
        // the arrows' key (quiverkey at 0.86, 0.05 of the axes, its label above; left of there where it would leave them), on a
        // dark ground: the arrows are white, a map may be too
        if (a && any(a, "x"))
            if (const json::object* key = obj(*a, "key")) {
                const double shaft = 0.003 * axes_.width();
                const double len = num(*key, "length") * um_.k0 * m_.sx();
                const QString text = qs(str(*key, "text"));
                const TM t = measure(text, o_.size, o_.serif);
                const double pad = 0.35 * o_.size, half = std::max(t.w, len) / 2 + pad;
                const QPointF at(axes_.left() + std::min(0.86 * axes_.width(), 0.98 * axes_.width() - half), axes_.bottom() - 0.05 * axes_.height());
                const QPolygonF kp = placed(arrow_poly(len / shaft, 3, 5, 4.5, "middle"), at, 1, 0, shaft);
                const QPointF base(at.x() - t.w / 2, at.y() - 7.2 - t.d);
                const QRectF ground(QPointF(at.x() - half, base.y() + t.d - t.h - pad), QPointF(at.x() + half, at.y() + 2.5 * shaft + pad));
                const QFont f = make_font(o_.size, o_.serif);
                key_layers_.push_back([kp, base, text, f, ground](QPainter& g, const QRectF&) {
                    g.setPen(Qt::NoPen);
                    g.setBrush(grey(0, 0.47));
                    g.drawRoundedRect(ground, 2, 2);
                    g.setPen(QPen(Qt::white, 0.3));
                    g.setBrush(Qt::white);
                    s_polygon(g, kp);
                    g.setBrush(Qt::NoBrush);
                    g.setPen(Qt::white);
                    text_at(g, base, 0, text, f);
                });
            }
    }
    std::vector<Layer> key_layers_;
    double key_bottom_ = 0.865;                 // of the flow lines' key, in the axes' fraction (flow_key)

    void flow_rest(Scene& s, const json::object* f) {
        for (auto& l : key_layers_) s.layers.push_back(std::move(l));    // (the arrows' key: z 6, before the heads)
        key_layers_.clear();
        if (!f) return;
        const double w = o_.flow_w, k = o_.flow_k;
        if (const json::array* hs = arr(*f, "heads"); hs && !hs->empty()) {
            auto heads = std::make_shared<std::vector<Poly>>();
            const double hw = std::sqrt(w), span = std::abs(m_.x1 - m_.x0);
            const double shaft = 0.0025 * w * axes_.width();
            for (const auto& hv : *hs) {
                const auto h = nums(hv);
                if (h.size() < 5) continue;
                const double dx0 = h[2] * um_.k0, dy0 = h[3] * um_.k1, nrm = std::hypot(dx0, dy0);
                if (!(nrm > 0)) continue;
                const double sz = std::min(0.012 * span * hw, 0.4 * h[4] * um_.k0);
                const double ux = dx0 / nrm * sz * m_.sx(), uy = -dy0 / nrm * sz * m_.sy();
                const double len = std::hypot(ux, uy);
                heads->push_back(poly_of(placed(arrow_poly(len / shaft, 4.5 / hw, 5 / hw, 4.5 / hw, "tip"),
                                                P(h[0], h[1]), ux, uy, shaft)));
            }
            const double lw = 0.3 * w * k;
            s.layers.push_back([heads, lw](QPainter& g, const QRectF& clip) {
                g.setPen(QPen(Qt::black, lw, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin));
                g.setBrush(Qt::white);
                for (const auto& p : *heads)
                    if (near(p.bb, clip, 1)) s_polygon(g, p.pts);
                g.setBrush(Qt::NoBrush);
            });
        }
        if (const json::array* ds = arr(*f, "dots"); ds && !ds->empty()) {
            auto dots = std::make_shared<std::vector<QPointF>>();
            for (const auto& dv : *ds) {
                const auto d = nums(dv);
                if (d.size() >= 2) dots->push_back(P(d[0], d[1]));
            }
            const double r = std::sqrt(5.0) * w * k / 2, lw = 0.3 * w * k;
            s.layers.push_back([dots, r, lw](QPainter& g, const QRectF& clip) {
                g.setPen(QPen(Qt::black, lw));
                g.setBrush(Qt::white);
                for (const auto& d : *dots)
                    if (near(QRectF(d.x() - r, d.y() - r, 2 * r, 2 * r), clip, 1)) s_ellipse(g, d, r, r);
                g.setBrush(Qt::NoBrush);
            });
        }
    }

    void flow_key(Scene& s, const json::object* f) {
        const json::object* key = f ? obj(*f, "key") : nullptr;
        if (!key) return;
        const QString lo = qs(str(*key, "lo")), hi = qs(str(*key, "hi")), label = qs(str(*key, "label"));
        const double sz = o_.size * o_.key_k;
        const bool serif = o_.serif;
        const TM tl = measure(lo, sz, serif), th = measure(hi, sz, serif), tt = measure(label, sz, serif);
        // a rounded box at (0.585, 0.865) of the axes, 0.385 x 0.125, black at 47 %; the colours' bar at (0.62, 0.925),
        // 0.3 x 0.025, white frame; lo and hi under its ends, the label above. Words that need more (a figure as wide as a
        // column) make the box wider and higher, its upper right corner where it is
        const QRectF& A = axes_;
        auto at = [&](double fx, double fy) { return QPointF(A.left() + fx * A.width(), A.bottom() - fy * A.height()); };
        constexpr double kRight = 0.97, kTop = 0.99, kEdge = 0.008;
        const double half = tt.w / 2 / A.width() + kEdge;
        double x1 = std::min(0.92, kRight - kEdge - th.w / 2 / A.width());
        x1 -= std::max(0.0, x1 - 0.15 + half - kRight);
        const double left = std::min({0.585, x1 - 0.15 - half, x1 - 0.3 - kEdge - tl.w / 2 / A.width()});
        const double y1 = std::min(0.95, kTop - (3 * o_.key_k + tt.h - tt.d) / A.height());
        key_bottom_ = std::min(0.865, y1 - 0.025 - (2 * o_.key_k + std::max(tl.h, th.h)) / A.height());
        const QRectF box(at(left, kTop), at(kRight, key_bottom_));
        const QRectF bar(at(x1 - 0.3, y1), at(x1, y1 - 0.025));
        QImage lut(256, 1, QImage::Format_RGB888);
        const auto L = nums(key->at("lut"));
        for (int i = 0; i < 256; i++)
            for (int c = 0; c < 3; c++)
                lut.scanLine(0)[3 * i + c] = uint8_t(size_t(3 * i + c) < L.size() ? std::clamp(L[size_t(3 * i + c)], 0.0, 255.0) : 0);
        // the ticks at the first and last colours' middles (imshow's -0.5 .. 255.5)
        const double x_lo = bar.left() + 0.5 / 256 * bar.width(), x_hi = bar.left() + 255.5 / 256 * bar.width();
        const double lab_top = bar.bottom() + 1.0 * o_.key_k;          // tick length 0, pad 1
        const QPointF b_lo(x_lo - tl.w / 2, lab_top + tl.h - tl.d), b_hi(x_hi - th.w / 2, lab_top + th.h - th.d);
        const QPointF b_t(bar.center().x() - tt.w / 2, bar.top() - 2.0 * o_.key_k); // the title 2 points above (va baseline)
        const QFont fnt = make_font(sz, serif);
        const double rr = 0.01;                                        // rounding_size in the axes' fraction
        const double rx = rr * A.width(), ry = rr * A.height();
        s.layers.push_back([=](QPainter& g, const QRectF&) {
            g.save();
            g.setClipping(false);
            g.setPen(Qt::NoPen);
            g.setBrush(grey(0, 0.47));
            g.drawRoundedRect(box, rx, ry);
            g.setBrush(Qt::NoBrush);
            g.setRenderHint(QPainter::SmoothPixmapTransform, false);
            g.drawImage(bar, lut);
            g.setPen(QPen(Qt::white, 0.5));
            snap_rect(g, bar);
            g.setPen(Qt::white);
            text_at(g, b_lo, 0, lo, fnt);
            text_at(g, b_hi, 0, hi, fnt);
            text_at(g, b_t, 0, label, fnt);
            g.restore();
        });
    }

    void voids(Scene& s) {
        const json::object* v = obj(*ov_, "voids");
        if (!v) return;
        struct R {
            QPainterPath path;
            QRectF bb;
            QColor colour;
            int style;                    // 0 solid, 1 dashed, 2 dotted
            double width = 1;             // of the usual line
        };
        auto rings = std::make_shared<std::vector<R>>();
        const QColor amber = QColor::fromRgbF(1.0f, 0.75f, 0.2f);
        const QTransform dt = m_.t();
        for (int which = 0; which < 2; which++) {
            const json::array* rs = arr(*v, which == 0 ? "rings" : "regions");
            if (!rs) continue;
            for (const auto& rv : *rs) {
                const auto r = nums(rv);
                if (r.size() < 5) continue;
                const bool dashed = r.size() > 5 && r[5] != 0;
                const auto e = scale_ellipse(r[2], r[3], r[4], um_.k0, um_.k1);
                QPainterPath p;
                p.addEllipse(QPointF(0, 0), e[0], e[1]);
                QTransform tr;
                tr.translate(um_.x(r[0]), um_.y(r[1]));
                tr.rotate(e[2]);
                p = (tr * dt).map(p);
                rings->push_back({p, p.boundingRect(), which == 1 ? amber : QColor(r.size() > 7 && r[7] != 0 ? Qt::black : Qt::white), which == 1 ? 2 : dashed ? 1 : 0,
                                  r.size() > 6 ? r[6] : 1});
            }
        }
        struct M {
            QPointF at;
            bool own;
        };
        auto marks = std::make_shared<std::vector<M>>(), points = std::make_shared<std::vector<M>>();
        if (const json::array* ms = arr(*v, "marks"))
            for (const auto& mv : *ms) {
                const auto d = nums(mv);
                if (d.size() >= 3) marks->push_back({P(d[0], d[1]), d[2] != 0});
            }
        if (const json::array* ps = arr(*v, "points"))
            for (const auto& pv : *ps) {
                const auto d = nums(pv);
                if (d.size() >= 3) points->push_back({P(d[0], d[1]), d[2] != 0});
            }
        s.layers.push_back([rings, marks, points, amber](QPainter& g, const QRectF& clip) {
            g.setBrush(Qt::NoBrush);
            for (const auto& r : *rings) {
                if (!near(r.bb, clip, 2)) continue;
                for (int pass = 0; pass < 2; pass++) {
                    QPen pen(pass ? r.colour : grey(r.colour == QColor(Qt::black) ? 1 : 0, 0.65), 0.7 * r.width + (pass ? 0 : 0.9), Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin);
                    if (r.style == 1) pen.setDashPattern({4, 3});
                    if (r.style == 2) pen.setDashPattern({1, 2});
                    g.setPen(pen);
                    s_path(g, own(r.path));
                }
            }
            const QPainterPath o = marker_path('o', kMarkPt);
            for (const auto& m : *marks) {
                if (!near(QRectF(m.at, m.at), clip, 4)) continue;
                g.save();
                g.setBrush(m.own ? QBrush(Qt::white) : QBrush());
                g.setPen(QPen(grey(0, 0.65), 1.6));
                draw_marker(g, m.at, o, false);
                g.setPen(QPen(Qt::white, 0.7));
                draw_marker(g, m.at, o, false);
                g.restore();
            }
            for (const auto& m : *points) {
                if (!near(QRectF(m.at, m.at), clip, 6)) continue;
                const QPainterPath plus = marker_path('+', m.own ? 6.0 : 4.0);
                g.save();
                g.setBrush(Qt::NoBrush);
                g.setPen(QPen(grey(0, 0.65), 2.0, Qt::SolidLine, Qt::FlatCap));
                draw_marker(g, m.at, plus, true);
                g.setPen(QPen(amber, 0.9, Qt::SolidLine, Qt::FlatCap));
                draw_marker(g, m.at, plus, true);
                g.restore();
            }
        });
    }

    void critical(Scene& s) {
        const json::array* cs = arr(*ov_, "critical");
        if (!cs || cs->empty()) return;
        struct K {
            QPointF at;
            int kind;
            bool own;
        };
        auto pts = std::make_shared<std::vector<K>>();
        for (const auto& cv : *cs) {
            const auto c = nums(cv);
            if (c.size() >= 4) pts->push_back({P(c[0], c[1]), int(c[2]), c[3] != 0});
        }
        s.layers.push_back([pts](QPainter& g, const QRectF& clip) {
            static const char mk[] = {'o', 'x', '^', '+'};
            static const int rgbs[4][3] = {{80, 150, 255}, {60, 200, 110}, {200, 110, 255}, {255, 90, 80}};
            g.setBrush(Qt::NoBrush);
            for (const auto& k : *pts) {
                if (!near(QRectF(k.at, k.at), clip, 6)) continue;
                const bool known = k.kind >= 0 && k.kind < 4;
                const QColor c = known ? QColor(rgbs[k.kind][0], rgbs[k.kind][1], rgbs[k.kind][2]) : QColor(Qt::white);
                const QPainterPath p = marker_path(known ? mk[k.kind] : 'o', k.own ? 5.0 : 3.2);
                const bool hv = known && mk[k.kind] == '+';
                g.save();
                g.setPen(QPen(grey(0, 0.7), k.own ? 2.2 : 1.6, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin));
                draw_marker(g, k.at, p, hv);
                g.setPen(QPen(c, k.own ? 1.1 : 0.7, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin));
                draw_marker(g, k.at, p, hv);
                g.restore();
            }
        });
    }

    // lines and dots over the map (MarkLayer), their widths and sizes at the map's own
    static constexpr double kMarkWidth = 0.7;     // (plot_explore_figure.MARK_WIDTH)
    void marks(Scene& s) {
        const json::array* ms = arr(*ov_, "marks");
        if (!ms) return;
        const double k = kMarkWidth * o_.flow_k;
        struct L {
            QPen edge, line;
            bool dark;
            std::vector<Poly> runs;
        };
        struct D {
            QColor colour;
            char shape;
            double size;
            std::vector<QPointF> at;
        };
        for (const auto& mv : *ms) {
            if (!mv.is_object()) continue;
            const auto& m = mv.as_object();
            auto lines = std::make_shared<std::vector<L>>();
            if (const auto* ls = arr(m, "lines"))
                for (const auto& lv : *ls) {
                    const auto& l = lv.as_object();
                    const double w = num(l, "width", 1.2) * k;
                    const bool dashed = flag(l, "dashed", false);
                    const Qt::PenCapStyle cap = dashed ? Qt::FlatCap : Qt::RoundCap;
                    L one{QPen(grey(0, 0.59), w + k, Qt::SolidLine, cap, Qt::RoundJoin), QPen(colour(l.at("colour")), w, Qt::SolidLine, cap, Qt::RoundJoin),
                          flag(l, "edge", true), {}};
                    if (dashed) {
                        one.line.setDashPattern({4, 3});
                        one.edge.setDashPattern({4 * w / (w + k), 3 * w / (w + k)});
                    }
                    QPolygonF run;
                    const auto done = [&] {
                        if (run.size() > 1) one.runs.push_back(poly_of(std::move(run)));
                        run = QPolygonF();
                    };
                    std::array<double, 2> last{};
                    if (const auto* segs = arr(l, "segs"))
                        for (const auto& sv : *segs) {
                            const auto q = nums(sv);
                            if (q.size() < 4) continue;
                            if (run.isEmpty() || last[0] != q[0] || last[1] != q[1]) done(), run << P(q[0], q[1]);
                            run << P(q[2], q[3]);
                            last = {q[2], q[3]};
                        }
                    done();
                    lines->push_back(std::move(one));
                }
            if (!lines->empty())
                s.layers.emplace_back([lines](QPainter& g, const QRectF& clip) {
                    g.setBrush(Qt::NoBrush);
                    for (const bool edge : {true, false})
                        for (const auto& l : *lines) {
                            if (edge && !l.dark) continue;
                            g.setPen(edge ? l.edge : l.line);
                            for (const auto& r : l.runs)
                                if (near(r.bb, clip, l.edge.widthF())) s_polyline(g, r.pts);
                        }
                }, [lines](double ppt) {
                    std::vector<StrokeSet> sets;
                    for (const bool edge : {true, false})
                        for (const auto& l : *lines)
                            if (!edge || l.dark) sets.push_back(strokes_of(edge ? l.edge : l.line, l.runs, ppt));
                    return sets;
                });
            auto dots = std::make_shared<std::vector<D>>();
            if (const auto* ds = arr(m, "dots"))
                for (const auto& dv : *ds) {
                    const auto& d = dv.as_object();
                    D one{colour(d.at("colour")), (str(d, "shape") + "o")[0], num(d, "size", 5) * k, {}};
                    if (const auto* at = arr(d, "at"))
                        for (const auto& q : *at)
                            if (const auto xy = nums(q); xy.size() >= 2) one.at.push_back(P(xy[0], xy[1]));
                    dots->push_back(std::move(one));
                }
            if (!dots->empty())
                s.layers.push_back([dots, k](QPainter& g, const QRectF& clip) {
                    for (const auto& d : *dots)
                        for (const QPointF& at : d.at)
                            if (near(QRectF(at, at), clip, d.size)) mark_dot(g, at, d.shape, d.size, d.colour, k);
                });
        }
    }
    // o: filled with a white rim; x: a cross
    static void mark_dot(QPainter& g, const QPointF& at, char shape, double size, const QColor& c, double k) {
        g.save();
        const QPainterPath p = marker_path(shape == 'x' ? 'x' : 'o', size);
        if (shape == 'o') {
            g.setPen(QPen(Qt::white, 0.9 * k));
            g.setBrush(c);
            draw_marker(g, at, p, false);
        } else {
            g.setBrush(Qt::NoBrush);
            for (const QPen& pen : {QPen(grey(0, 0.67), 2.4 * k, Qt::SolidLine, Qt::RoundCap), QPen(c, 1.3 * k, Qt::SolidLine, Qt::RoundCap)}) {
                g.setPen(pen);
                draw_marker(g, at, p, false);
            }
        }
        g.restore();
    }
    // what the marks' colours are: the axes' top-right corner, under the flow lines' key
    void mark_key(Scene& s) {
        const json::array* ms = arr(*ov_, "marks");
        if (!ms) return;
        struct K {
            QColor colour;
            char shape;
            QString text;
            TM size;
            double half;                          // a line to scale: half its length
        };
        std::vector<K> key;
        double w = 0, half = 0.9 * o_.size;
        for (const auto& mv : *ms)
            if (const auto* ks = mv.is_object() ? arr(mv.as_object(), "key") : nullptr)
                for (const auto& kv : *ks) {
                    const auto& a = kv.as_array();
                    K one{colour(a[0]), (std::string(a[1].as_string()) + "-")[0], qs(std::string(a[2].as_string())), {},
                          a.size() > 3 ? 0.5 * (P(num(a[3]), 0).x() - P(0, 0).x()) : 0};
                    one.size = measure(one.text, o_.size, o_.serif);
                    w = std::max(w, one.size.w), half = std::max(half, one.half);
                    key.push_back(std::move(one));
                }
        if (key.empty()) return;
        const json::object* flow = obj(*ov_, "flow");
        const bool under = o_.arrows && flow && obj(*flow, "key");
        const double line = 1.6 * o_.size, right = axes_.right() - 0.03 * axes_.width(),
                     top = axes_.top() + (under ? 1.015 - key_bottom_ : 0.02) * axes_.height();
        w += 1.8 * o_.size + 2 * half;
        const QRectF box(right - w, top, w, line * double(key.size()) + 0.6 * o_.size);
        s.layers.push_back([key, box, line, half, size = o_.size, fnt = make_font(o_.size, o_.serif)](QPainter& g, const QRectF&) {
            g.save();
            g.setClipping(false);
            g.setPen(Qt::NoPen);
            g.setBrush(grey(0, 0.59));
            g.drawRoundedRect(box, 2, 2);
            for (size_t j = 0; j < key.size(); j++) {
                const QPointF c(box.left() + 0.7 * size + half, box.top() + 0.3 * size + line * (double(j) + 0.5));
                if (key[j].shape == '-') {
                    g.setPen(QPen(key[j].colour, 0.2 * size, Qt::SolidLine, Qt::RoundCap));
                    const double h = key[j].half > 0 ? key[j].half : 0.9 * size;
                    g.drawLine(c - QPointF(h, 0), c + QPointF(h, 0));
                } else {
                    mark_dot(g, c, key[j].shape, 0.6 * size, key[j].colour, 0.12 * size);
                }
                g.setPen(Qt::white);
                text_at(g, QPointF(box.left() + 1.3 * size + 2 * half, c.y() + 0.36 * size), 0, key[j].text, fnt);
            }
            g.restore();
        });
    }

    const json::object* ov_;
    UnitMap um_;
    DMap m_;
    QRectF axes_;
    OverlayOpts o_;
};

// the overlays as a picture of the axes' device pixels: drawn in horizontal bands side by side (each band paints what
// crosses it, clipped to its rows), then put together. 'ppt' = device pixels per point, 'origin' = the device pixel
// of point (0, 0)
QImage overlay_picture(const Scene& sc, const QRectF& axes, double ppt, const QPointF& origin, QRect& where,
                       bool with_flow = true, bool flow_only = false) {
    const QRectF dev(origin.x() + axes.left() * ppt, origin.y() + axes.top() * ppt, axes.width() * ppt, axes.height() * ppt);
    where = dev.toAlignedRect();
    QImage layer(where.size(), QImage::Format_ARGB32_Premultiplied);
    layer.fill(Qt::transparent);
    if (where.isEmpty()) return layer;
    const int bands = std::max(1, std::min(n_threads() * 2, where.height() / 16 + 1)), bh = (where.height() + bands - 1) / bands;
    std::vector<const Layer*> order, some;        // 'some': the layers the bands paint next
    if (flow_only)
        for (const auto& l : sc.flow_lines) order.push_back(&l);
    else order = sc.order(with_flow);
    auto paint = [&] {
        if (!some.empty()) parallel(bands, [&](int b0, int b1) {
        for (int bi = b0; bi < b1; bi++) {
            const int y0 = bi * bh, h = std::min(bh, where.height() - y0);
            if (h <= 0) continue;
            QImage band(layer.scanLine(y0), where.width(), h, layer.bytesPerLine(), QImage::Format_ARGB32_Premultiplied);
            band.setDotsPerMeterX(int(std::lround(72 / 0.0254)));
            band.setDotsPerMeterY(int(std::lround(72 / 0.0254)));
            QPainter g(&band);
            g.setRenderHint(QPainter::Antialiasing);
            g.setRenderHint(QPainter::TextAntialiasing);
            g.translate(-where.left() + origin.x(), -where.top() - y0 + origin.y());
            g.scale(ppt, ppt);
            // the band's rows in points, within the axes
            const double top_pt = (where.top() + y0 - origin.y()) / ppt, bot_pt = (where.top() + y0 + h - origin.y()) / ppt;
            const QRectF clip = QRectF(axes.left(), top_pt, axes.width(), bot_pt - top_pt).intersected(axes);
            g.setClipRect(clip);
            for (const Layer* l : some) (*l)(g, clip);
            g.end();
        }
        });
        some.clear();
    };
    QTransform to_device;
    to_device.translate(-where.left() + origin.x(), -where.top() + origin.y());
    to_device.scale(ppt, ppt);
    const QRect clip = painter_clip(to_device, axes);
    static const bool qt_strokes = std::getenv("LAMINA_QT_STROKES") != nullptr;        // (to compare the two)
    for (const Layer* l : order) {
        if (l->strokes && !qt_strokes) {
            const std::vector<StrokeSet> sets = l->strokes(ppt);
            if (std::all_of(sets.begin(), sets.end(), [&](const StrokeSet& s) { return fills_strokes(layer, to_device, s.pen, true); })) {
                paint();
                fill_strokes(layer, to_device, clip, sets, n_threads());
                continue;
            }
        }
        some.push_back(l);
    }
    paint();
    return layer;
}

// ------------------------------------------------------------------------------------------------ the map's colours
// a colour bar's ticks and their texts: those the panel names, a class map's values and names, else a scale's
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
// plot_explore_figure.LIGHT_BAR, LIGHT_GAP: the brightness's small bar below the colours', in shares of their height
constexpr double kLightBar = 0.16, kLightGap = 0.06;
// a panel's colours: its colour map's, each at its fullest where a brightness goes with them
std::array<uint8_t, 768> lut_of(const json::object& p) {
    const auto& t = explore::lut(str(p, "cmap"));
    return flag(p, "full_bright", false) ? explore::full_bright(t) : t;
}

QImage colour_map(const std::string& folder, const json::object& p, double lo, double hi) {
    if (const json::object* ov = obj(p, "overlay"); ov && any(ov, "vectors")) return {};         // (arrows on the page)
    const Npy v = read_npy((fs::path(folder) / str(p, "values")).string());
    if (v.descr != "<f8" || v.shape.size() != 2) throw Unsupported("values of another kind");
    const int H = int(v.shape[0]), W = int(v.shape[1]);
    const double* d = reinterpret_cast<const double*>(v.data.data());
    const bool lg = flag(p, "log", false);
    const auto t = lut_of(p);
    std::optional<Npy> light;                     // the colours' brightness, where the density sets it
    if (any(&p, "light")) {
        light = read_npy((fs::path(folder) / str(p, "light")).string());
        if (light->descr != "<f8" || light->shape != v.shape) throw Unsupported("values of another kind");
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

// matplotlib's AxesImage on a picture (_make_image with round_to_pixel_border, Agg's resample, draw_image): 'img'
// (row 0 at the top) spans 'ext' and shows within 'clip' (both in the painter's units). The clipped box is rounded to
// whole device pixels as matplotlib rounds it; 'nearest': each device pixel takes the image pixel under its centre
// (accurate_interpolator_affine_nn: the centre in 1/256 pixels, an exact edge giving the left or lower pixel), else
// (matplotlib's hanning filter, scaling by less than 3) Qt's smooth scaling of the part shown to that box. In a PDF or
// an SVG the part shown is resampled to 'ppt' pixels a point (the save's dpi / 72), as matplotlib magnifies it.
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
// imshow's interpolation 'auto' (matplotlib _resample): nearest when the image is shown more than 3 times larger, or
// exactly 1 or 2 times, both ways (pixels per image pixel, at 'ppt' pixels a point in a PDF or an SVG); else hanning
bool auto_nearest(const QPainter& g, const QImage& img, const QRectF& ext, double ppt) {
    const QRectF e = g.combinedTransform().mapRect(ext);
    const double k = raster_dev(g) ? 1.0 : ppt / std::max(dev_scale(g), 1e-12);
    auto ok = [](double disp, int n) { return disp > 3.0 * n || disp == n || disp == 2.0 * n; };
    return ok(e.width() * k, img.width()) && ok(e.height() * k, img.height());
}

// ------------------------------------------------------------------------------------------------ the map figure
void check_pixels(double w_in, double h_in, double dpi) {
    const double w = w_in * dpi, h = h_in * dpi;
    if (std::max(w, h) > kMaxSidePx) {
        char b[256];
        std::snprintf(b, sizeof b, "too large: %.0f \xC3\x97 %.0f pixels, at most %d a side; choose a smaller width or dpi", w, h, int(kMaxSidePx));
        throw TooLargeError(b);
    }
}

struct TextItem {
    QString s;
    QPointF base;
    double angle = 0;
    TM t;
    QRectF box() const { return text_box(base, t, angle); }
};

// ------------------------------------------------------------------------------------------------ text layout
// matplotlib's Text._get_layout: a text placed at 'at' (points, y down), its lines' baselines and its window extent.
// ha 'l' 'c' 'r' (the lines aligned the same way); va 'b' bottom, 't' top, 'c' center, 'B' baseline, 'C'
// center_baseline; 'anchor' = rotation_mode 'anchor' (else 'default'); angle in degrees counter-clockwise
struct Laid {
    std::vector<std::pair<QString, QPointF>> lines;
    QRectF box;                       // the window extent
    QRectF frame;                     // the text-aligned box (unrotated texts: a bbox patch's, before its pad)
    double angle = 0, pt = 10;
    bool serif = false;
};
Laid lay_out(const QString& text, double pt, bool serif, const QPointF& at, char ha, char va, double angle = 0,
             bool anchor = false) {
    Laid L;
    L.angle = angle;
    L.pt = pt;
    L.serif = serif;
    const QStringList ls = text.split('\n');
    const bool multi = ls.size() > 1;
    std::vector<double> ws, ys;
    double thisy = 0, baseline = 0, descent = 0;
    for (const QString& l : ls) {
        const TM t = measure(l, pt, serif, multi);
        const double a = t.h - t.d, d = t.d;
        baseline = a - thisy;
        thisy -= a;
        ws.push_back(t.w);
        ys.push_back(thisy);
        thisy -= d;
        descent = d;
    }
    const double width = *std::max_element(ws.begin(), ws.end());
    const double ymin0 = ys.back() - descent, ymax0 = 0;
    const double th = angle * M_PI / 180, c = std::cos(th), s = std::sin(th);
    auto rot = [&](double x, double y) { return QPointF(x * c - y * s, x * s + y * c); };
    const std::array<QPointF, 4> corners{rot(0, ymin0), rot(0, ymax0), rot(width, ymax0), rot(width, ymin0)};
    double xmin = 1e300, xmax = -1e300, ymin = 1e300, ymax = -1e300;
    for (const auto& q : corners) {
        xmin = std::min(xmin, q.x()), xmax = std::max(xmax, q.x());
        ymin = std::min(ymin, q.y()), ymax = std::max(ymax, q.y());
    }
    const double wr = xmax - xmin, hr = ymax - ymin;
    double ox, oy;
    if (!anchor) {
        ox = ha == 'l' ? xmin : ha == 'r' ? xmax : (xmin + xmax) / 2;
        oy = va == 'b' ? ymin : va == 't' ? ymax : va == 'c' ? (ymin + ymax) / 2 : va == 'B' ? ymin + descent
                                                                                             : ymin + hr - baseline / 2;
    } else {
        const double ax = ha == 'l' ? 0 : ha == 'r' ? width : width / 2;
        const double ay = va == 'b' ? ymin0 : va == 't' ? ymax0 : va == 'c' ? (ymin0 + ymax0) / 2
                                                                  : va == 'B' ? ymax0 - baseline : ymax0 - baseline / 2;
        const QPointF r = rot(ax, ay);
        ox = r.x();
        oy = r.y();
    }
    L.box = QRectF(at.x() + xmin - ox, at.y() - (ymax - oy), wr, hr);
    for (size_t i = 0; i < size_t(ls.size()); i++) {
        const double x = ha == 'c' ? width / 2 - ws[i] / 2 : ha == 'r' ? width - ws[i] : 0.0;
        const QPointF r = rot(x, ys[i]);
        L.lines.push_back({ls[int(i)], QPointF(at.x() + r.x() - ox, at.y() - (r.y() - oy))});
    }
    L.frame = QRectF(at.x() - ox, at.y() - (ymax0 - oy), width, ymax0 - ymin0);
    return L;
}
void draw_laid(QPainter& g, const Laid& L, const QColor& colour = Qt::black) {
    const QFont f = make_font(L.pt, L.serif);
    g.setPen(colour);
    for (const auto& [s, b] : L.lines) text_at(g, b, L.angle, s, f);
}

// a one-line laid-out text as the map figure keeps its texts
TextItem item_of(const Laid& L) {
    TextItem t{L.lines.front().first, L.lines.front().second, L.angle, measure(L.lines.front().first, L.pt, L.serif)};
    return t;
}
// Bbox.intersection is not None: the boxes overlap or touch
bool meets(const QRectF& a, const QRectF& b) {
    return std::max(a.left(), b.left()) <= std::min(a.right(), b.right()) &&
           std::max(a.top(), b.top()) <= std::min(a.bottom(), b.bottom());
}

// ------------------------------------------------------------------------------------------------ a wall in phase space
// The chart under a map (the app's phase_chart.h; plot_explore_figure.draw_phase): the velocity of every stream along the
// dashed line in it, at the map's horizontal scale. Two panels of one width with a bar beside each; inches at 7 wide
constexpr double kPhaseLeft = 0.125, kPhaseWide = 0.62, kPhaseBar = 0.78375, kPhaseBarWide = 0.023;     // of the width
constexpr const char* kMapAlone = "the map alone";          // ... without margins, or as the data's own pixels
constexpr double kPhaseTop = 0.72, kPhaseBottom = 0.66, kPhaseHigh = 2.2, kPhaseGap = 0.14;
// in a narrow figure, or one with large type, the type takes more of it: more room between the panels, a higher chart, shorter names
struct PhaseSize {
    double type = 1, gap = kPhaseGap, high = kPhaseHigh;
    explicit PhaseSize(const json::object& o) {
        const double w = num(o, "width", 0), in = str(o, "width_unit", "in") == "in" ? w : w / num(o, "dpi", 200);
        type = num(o, "font_scale", 1.0) * (in > 0 ? 7 / in : 1);
        gap *= std::max(1.0, type), high *= std::max(1.0, 0.8 * type);
    }
    double figure(double aspect) const { return kPhaseTop + 7 * kPhaseWide * aspect + gap + high + kPhaseBottom; }
};

class PhasePanel {
public:
    PhasePanel(const std::string& folder, const json::object& d, const json::object& opts, const UnitMap& um) : d_(d), o_(opts), um_(um) {
        const auto read = [&](const char* k) {
            const Npy n = read_npy((fs::path(folder) / str(d, k)).string());
            if (n.descr != "<f8") throw std::runtime_error("the chart's numbers are no doubles");
            std::vector<double> v(n.data.size() / sizeof(double));
            std::memcpy(v.data(), n.data.data(), n.data.size());
            return v;
        };
        x_ = read("x"), v_ = read("v"), rho_ = read("density");
        const auto s = nums(d.at("speeds"));
        if (s.size() < 2 || !(s[1] > s[0]) || v_.size() != x_.size() || rho_.size() != x_.size()) throw std::runtime_error("the chart has no range");
        v0_ = s[0], v1_ = s[1];
        lo_ = num(d, "lo"), hi_ = num(d, "hi", 1);
        fs_ = 10 * num(opts, "font_scale", 1.0);
        serif_ = flag(opts, "serif", false);
    }
    void layout(const QRectF& ax, const QRectF& cax, double x0, double x1) {
        ax_ = ax, cax_ = cax, x0_ = x0, x1_ = x1;
        xt_.clear(), yt_.clear(), ct_.clear(), texts_.clear();
        const bool labels = flag(o_, "tick_labels", true);
        tl_ = flag(o_, "ticks", true) ? kTickLen : 0.0;
        const auto put = [&](const QString& s, const QPointF& at, char ha, char va, double angle = 0) {
            texts_.push_back(lay_out(s, fs_, serif_, at, ha, va, angle));
            return texts_.back().box;
        };
        const auto inside = [](double v, double a, double b) { return v >= a - 1e-10 * (b - a) && v <= b + 1e-10 * (b - a); };
        double under = ax.bottom(), left = ax.left(), right = cax.right();
        const auto xr = max_n_ticks(x0, x1, nbins_for(ax.width(), fs_, true));
        const auto xs = scalar_format(xr, x0, x1).labels;
        for (size_t i = 0; i < xr.size(); i++) {
            if (!inside(xr[i], x0, x1)) continue;
            xt_.push_back(X(xr[i]));
            if (labels) under = std::max(under, put(xs[i], {xt_.back(), ax.bottom() + tl_ + kTickPad}, 'c', 't').bottom());
        }
        const auto yr = max_n_ticks(v0_, v1_, nbins_for(ax.height(), fs_, false));
        const auto ys = scalar_format(yr, v0_, v1_).labels;
        for (size_t i = 0; i < yr.size(); i++) {
            if (!inside(yr[i], v0_, v1_)) continue;
            yt_.push_back(Y(yr[i]));
            if (labels) left = std::min(left, put(ys[i], {ax.left() - tl_ - kTickPad, yt_.back()}, 'r', 'C').left());
        }
        if (flag(o_, "axis_names", true)) {
            const auto name = [&](const std::string& n, const std::string& unit) { return qs(flag(o_, "units", true) ? n + " [" + unit + "]" : n); };
            put(name(str(d_, "name"), um_.name), {ax.center().x(), under + kLabelPad}, 'c', 't');
            put(name(str(d_, PhaseSize(o_).type > 1.05 ? "ylabel_short" : "ylabel"), str(d_, "yunit")), {left - kLabelPad, ax.center().y()}, 'r', 'c', 90);
        }
        if (!flag(o_, "colorbar", true)) return;
        const auto cr = max_n_ticks(lo_, hi_, nbins_for(cax.height(), fs_, false));
        const auto cs = scalar_format(cr, lo_, hi_).labels;
        for (size_t i = 0; i < cr.size(); i++) {
            if (!inside(cr[i], lo_, hi_)) continue;
            ct_.push_back(cax.bottom() - (cr[i] - lo_) / (hi_ - lo_) * cax.height());
            right = std::max(right, put(cs[i], {cax.right() + kTickLen + kTickPad, ct_.back()}, 'l', 'C').right());
        }
        if (flag(o_, "colorbar_label", true)) put(qs(str(d_, PhaseSize(o_).type > 1.35 ? "bar_short" : "bar_label")), {right + kLabelPad, cax.center().y()}, 'l', 'c', 90);
    }
    QRectF tight() const {
        QRectF bb = ax_.adjusted(-tl_, 0, 0, tl_);
        if (flag(o_, "colorbar", true)) bb |= cax_.adjusted(0, 0, kTickLen, 0);
        for (const auto& t : texts_) bb |= t.box;
        return bb;
    }
    void draw(QPainter& g) const {
        const double k = ax_.width() / 72 / kFlowRefIn;        // (the marks grow with the figure)
        g.save();
        g.setClipRect(ax_);
        if (!flag(o_, "transparent", false)) g.fillRect(ax_, Qt::white);
        if (const json::array* f = arr(d_, "folded"))
            for (const auto& b : *f) {
                const auto e = nums(b);
                g.fillRect(QRectF(QPointF(X(um_.x(e.at(0))), ax_.top()), QPointF(X(um_.x(e.at(1))), ax_.bottom())), QColor(228, 228, 231));
            }
        QPen zero(QColor(150, 150, 155), 0.6 * k, Qt::CustomDashLine, Qt::FlatCap);
        zero.setDashPattern({6, 4});
        g.setPen(zero);
        g.drawLine(QPointF(ax_.left(), Y(0)), QPointF(ax_.right(), Y(0)));
        g.setPen(Qt::NoPen);
        const auto dot = [&](size_t i, double wide) { g.drawEllipse(QPointF(X(um_.x(x_[i])), Y(v_[i])), 0.5 * wide * k, 0.5 * wide * k); };
        g.setBrush(QColor(25, 20, 35));
        for (size_t i = 0; i < x_.size(); i++) dot(i, 2.2);
        const auto& lut = explore::lut(str(d_, "cmap"));
        int now = -1;
        for (size_t i = 0; i < x_.size(); i++) {
            const int j = rho_[i] > 0 ? std::clamp(int((std::log10(rho_[i]) - lo_) / (hi_ - lo_) * 256), 0, 255) : 0;
            if (j != now) g.setBrush(QColor(lut[size_t(3 * j)], lut[size_t(3 * j + 1)], lut[size_t(3 * j + 2)])), now = j;
            dot(i, 1.45);
        }
        const QColor dark(40, 40, 45);
        const auto say = [&](const char* key, const QPointF& at, char ha, char va) {      // (readable also over the curve)
            const Laid t = lay_out(qs(str(d_, key)), 0.8 * fs_, serif_, at, ha, va);
            if (!flag(o_, "transparent", false)) g.fillRect(t.box.adjusted(-1.5, -1.5, 1.5, 1.5), QColor(255, 255, 255, 200));
            draw_laid(g, t, dark);
        };
        if (const double w = num(d_, "spacing") * um_.k0; w > 0 && w < 0.5 * (x1_ - x0_)) {
            const double a = ax_.left() + 8, b = a + w / (x1_ - x0_) * ax_.width(), y = ax_.bottom() - 9;
            g.setPen(QPen(dark, 1.0, Qt::SolidLine, Qt::FlatCap));
            g.drawLine(QPointF(a, y), QPointF(b, y));
            for (const double x : {a, b}) g.drawLine(QPointF(x, y - 2.2), QPointF(x, y + 2.2));
            say("spacing_label", {b + 5, y}, 'l', 'C');
        }
        if (!str(d_, "note").empty()) say("note", {ax_.right() - 6, ax_.top() + 5}, 'r', 't');
        g.restore();
        const QPen line(Qt::black, kSpineW, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin);
        g.setPen(line);
        g.setBrush(Qt::NoBrush);
        if (flag(o_, "frame", true)) snap_rect(g, ax_);
        if (tl_ > 0) {
            for (double x : xt_) tick_mark(g, QPointF(x, ax_.bottom()), QPointF(0, tl_));
            for (double y : yt_) tick_mark(g, QPointF(ax_.left(), y), QPointF(-tl_, 0));
        }
        if (flag(o_, "colorbar", true)) {
            QImage bar(1, 256, QImage::Format_RGB888);
            for (int i = 0; i < 256; i++) std::memcpy(bar.scanLine(255 - i), lut.data() + 3 * i, 3);
            g.save();
            g.setRenderHint(QPainter::SmoothPixmapTransform, false);
            g.drawImage(cax_, bar);
            g.restore();
            g.setPen(line);
            snap_rect(g, cax_);
            for (double y : ct_) tick_mark(g, QPointF(cax_.right(), y), QPointF(kTickLen, 0));
        }
        for (const auto& t : texts_) draw_laid(g, t);
    }

private:
    double X(double x) const { return ax_.left() + (x - x0_) / (x1_ - x0_) * ax_.width(); }
    double Y(double v) const { return ax_.bottom() - (v - v0_) / (v1_ - v0_) * ax_.height(); }
    const json::object& d_;
    const json::object& o_;
    const UnitMap& um_;
    std::vector<double> x_, v_, rho_;
    double v0_ = 0, v1_ = 1, lo_ = 0, hi_ = 1, x0_ = 0, x1_ = 1, fs_ = 10, tl_ = kTickLen;
    bool serif_ = false;
    QRectF ax_, cax_;
    std::vector<double> xt_, yt_, ct_;
    std::vector<Laid> texts_;
};

class MapFigure {
public:
    MapFigure(const std::string& folder, const json::object& b, const json::object& opts, const std::string& fmt)
        : folder_(folder), b_(b), o_(opts), fmt_(fmt) {
        const json::array* ps = arr(b, "panels");
        if (!ps || ps->empty() || !(*ps)[0].is_object()) throw std::runtime_error("the figure has no map");
        p_ = &(*ps)[0].as_object();
        ov_ = obj(*p_, "overlay");
        raw_ = obj(b, "options");
        unit_ = str(o_, "unit", "mpc");
        auto [um, note] = unit_map(box_of(*p_), unit_, hubble_of(b, unit_));
        um_ = um;
        note_ = note;
        const auto e = nums(p_->at("ext"));
        if (e.size() < 4) throw std::runtime_error("the map has no extent");
        ext_ = um_.ext({e[0], e[1], e[2], e[3]});
        vext_ = ext_;
        if (const json::array* v = arr(b, "view"); v && v->size() >= 4) {
            const auto f = nums(*v);
            if (!(f[0] == 0 && f[1] == 0 && f[2] == 1 && f[3] == 1)) {
                const double x0 = ext_[0], x1 = ext_[1], y0 = ext_[2], y1 = ext_[3];
                vext_ = {x0 + f[0] * (x1 - x0), x0 + f[2] * (x1 - x0), y1 - f[3] * (y1 - y0), y1 - f[1] * (y1 - y0)};
            }
        }
        lo_ = num(*p_, "lo");
        hi_ = num(*p_, "hi");
        if (!(hi_ > lo_)) throw Unsupported("a map without a range");
        s_ = num(o_, "font_scale", 1.0);
        fs_ = 10.0 * s_;
        serif_ = flag(o_, "serif", false);
        bare_ = str(o_, "margins") == "none";
        dpi_ = num(o_, "dpi", 200);
        if (const json::object* ph = obj(b, "phase")) {
            if (bare_) note_ = kMapAlone;
            else phase_.emplace(folder, *ph, o_, um_);
        }
        // the title: the map's own (its slice position in the axes' unit), the typed one, the overlays' words
        if (!bare_ && flag(o_, "title", true)) {
            const std::string autot = str(b, "title");
            std::string shown = autot;
            if (const json::object* sl = obj(b, "slice"); sl && unit_ != "mpc" && !autot.empty()) {
                BoxOf o;
                o.box = flag(*sl, "box", false);
                o.n = num(*sl, "n", 1);
                o.lo = {num(*sl, "lo"), num(*sl, "lo")};
                o.length = {num(*sl, "length", 1), num(*sl, "length", 1)};
                auto [sum, _n] = unit_map(o, unit_, hubble_of(b, unit_));
                const std::string text = str(*sl, "text");
                const std::string rep = str(*sl, "name") + " = " + f2(sum.x(num(*sl, "pos"))) + " " + sum.name;
                if (const auto at = shown.find(text); !text.empty() && at != std::string::npos) shown.replace(at, text.size(), rep);
            }
            title_ = title_text(o_, autot, shown) + overlay_words();
        }
    }

    std::string note() const { return note_; }

    void save(const std::string& out) {
        const bool match = flag(o_, "match_data", false);
        W_ = 7 * 72.0;
        H_ = 6 * 72.0;
        if (bare_) {
            const double aspect = (vext_[1] > vext_[0] && vext_[3] > vext_[2]) ? (vext_[3] - vext_[2]) / (vext_[1] - vext_[0]) : 1.0;
            H_ = 7 * 72.0 * aspect;
        }
        if (phase_) H_ = 72 * PhaseSize(o_).figure((vext_[3] - vext_[2]) / (vext_[1] - vext_[0]));
        const bool pixels = fmt_ == "png" || fmt_ == "tiff";
        TextDpi text_dpi(pixels ? dpi_ : 72);
        layout();
        fit_width();
        double dpi = dpi_;
        if (match) dpi = match_dpi();
        if (pixels && dpi != dpi_) {                 // (the texts as wide as at the dpi drawn at)
            text_dpi.set(dpi);
            layout();
        } else if (!pixels) {                        // (a PDF or an SVG: matplotlib's vector renderers measure the
            text_dpi.set(0);                         // outlines' own advances, no hinting, no whole points)
            layout();
        }
        check_pixels(W_ / 72, H_ / 72, dpi);
        lap("layout");
        map_img_ = colour_map(folder_, *p_, lo_, hi_);
        lap("colours");
        // the crop: the figure's tight box with its padding (bare: the whole figure)
        QRectF crop(0, 0, W_, H_);
        if (!bare_) {
            const double pad = str(o_, "margins") == "pad" ? num(o_, "pad", 0.1) * 72 : 7.2;
            crop = tight().adjusted(-pad, -pad, pad, pad);
            if (fitted_) {                       // figsave.crop_box: widened about its middle to the width asked
                const double width = std::max(crop.width(), target_in_ * 72) + 1e-3 / dpi * 72;
                crop = QRectF(crop.center().x() - width / 2, crop.top(), width, crop.height());
            }
        }
        if (fmt_ == "png" || fmt_ == "tiff") raster(out, crop, dpi, match);
        else if (fmt_ == "pdf") vector_pdf(out, crop, dpi, match);
        else if (fmt_ == "svg") vector_svg(out, crop, dpi, match);
        else throw Unsupported("format " + fmt_);
    }

private:
    std::string overlay_words() const {
        if (!flag(o_, "title_overlays", false)) return "";
        const bool arrows = flag(o_, "arrows", true), voids = flag(o_, "voids", true),
                   crit = raw_ ? flag(*raw_, "critical", true) : true;
        std::string out;
        if (const json::array* ws = arr(b_, "overlay_words"))
            for (const auto& w : *ws) {
                if (!w.is_array() || w.as_array().size() < 2) continue;
                const std::string k = w.as_array()[0].is_string() ? std::string(w.as_array()[0].as_string()) : "";
                const std::string t = w.as_array()[1].is_string() ? std::string(w.as_array()[1].as_string()) : "";
                const bool on = k == "arrows" ? arrows : k == "voids" ? voids : k == "critical" ? crit : true;
                if (on && !t.empty()) out += " \xC2\xB7 " + t;
            }
        return out;
    }
    std::string axis_label(int i) const {
        if (!flag(o_, "axis_names", true)) return "";
        const json::array* ns = arr(*p_, "names");
        const std::string name = ns && ns->size() > size_t(i) && (*ns)[size_t(i)].is_string() ? std::string((*ns)[size_t(i)].as_string()) : "";
        return flag(o_, "units", true) ? name + " [" + um_.name + "]" : name;
    }

    // ---- the layout at the figure's size W_ x H_ (points): plt.subplots(figsize) and fig.colorbar(ax=ax)
    void layout() {
        texts_.clear();
        xt_.clear();
        yt_.clear();
        ct_.clear();
        if (bare_) {
            ax_ = QRectF(0, 0, W_, H_);
            return;
        }
        const bool cbar = flag(o_, "colorbar", true);
        const QRectF box(0.125 * W_, (1 - 0.88) * H_, 0.775 * W_, 0.77 * H_);
        const QRectF pb1(box.left(), box.top(), box.width() * (cbar ? 0.8 : 1.0), box.height());
        const double aspect = (vext_[3] - vext_[2]) / (vext_[1] - vext_[0]);
        double w = pb1.width(), h = w * aspect;
        if (h > pb1.height()) h = pb1.height(), w = h / aspect;
        const double x0 = cbar ? pb1.right() - w : pb1.center().x() - w / 2;    // anchor (1, 0.5) with a colour bar
        ax_ = QRectF(x0, pb1.center().y() - h / 2, w, h);
        if (cbar) {
            const QRectF pbcb(box.left() + box.width() * 0.85, box.top(), box.width() * 0.15, box.height());
            double cw = pbcb.height() / 20, ch = pbcb.height();
            if (cw > pbcb.width()) cw = pbcb.width(), ch = 20 * cw;
            cax_ = QRectF(pbcb.left(), pbcb.center().y() - ch / 2, cw, ch);
            light_ = obj(*p_, "light_bar");
            if (light_) {                        // (map_bar: the brightness's small one below it)
                cax_ = QRectF(pbcb.left(), pbcb.top(), cw, ch * (1 - kLightBar - kLightGap));
                low_ = QRectF(cax_.left(), cax_.top() + ch * (1 - kLightBar), cw, ch * kLightBar);
            }
        }
        if (phase_) {
            const PhaseSize size(o_);
            const double in = W_ / 7, base = H_ - kPhaseBottom * in, high = size.high * in, wide = kPhaseWide * W_, bar = kPhaseBarWide * W_;
            phase_->layout({kPhaseLeft * W_, base - high, wide, high}, {kPhaseBar * W_, base - high, bar, high}, vext_[0], vext_[1]);
            ax_ = QRectF(kPhaseLeft * W_, base - high - size.gap * in - wide * aspect, wide, wide * aspect);
            cax_ = QRectF(kPhaseBar * W_, ax_.top(), bar, ax_.height());
        }
        const bool ticks = flag(o_, "ticks", true), labels = flag(o_, "tick_labels", true);
        tl_ = ticks ? kTickLen : 0.0;
        const DMap m = dmap();
        // x ticks and their labels
        const auto xr = max_n_ticks(vext_[0], vext_[1], nbins_for(ax_.width(), fs_, true));
        const TickFmt xf = scalar_format(xr, vext_[0], vext_[1]);
        const auto& xs = xf.labels;
        double xlab_bottom = -1;
        for (size_t i = 0; i < xr.size(); i++) {
            if (!in_view(xr[i], vext_[0], vext_[1])) continue;
            const double x = m.p(xr[i], vext_[2]).x();
            xt_.push_back(x);
            if (!labels || phase_) continue;         // (the chart's serve both)
            TextItem t{xs[i], {}, 0, measure(xs[i], fs_, serif_)};
            const double top = ax_.bottom() + tl_ + kTickPad;
            t.base = QPointF(x - t.t.w / 2, top + t.t.h - t.t.d);
            xlab_bottom = std::max(xlab_bottom, top + t.t.h);
            texts_.push_back(t);
        }
        // an offset or a power of ten: right-aligned 3 points below the tick labels
        if (labels && !phase_ && !xf.offset.isEmpty())
            texts_.push_back(item_of(lay_out(xf.offset, fs_, serif_, {ax_.right(), (xlab_bottom >= 0 ? xlab_bottom : ax_.bottom()) + kOffsetPad}, 'r', 't')));
        const auto yr = max_n_ticks(vext_[2], vext_[3], nbins_for(ax_.height(), fs_, false));
        const TickFmt yf = scalar_format(yr, vext_[2], vext_[3]);
        const auto& ys = yf.labels;
        double ylab_left = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < yr.size(); i++) {
            if (!in_view(yr[i], vext_[2], vext_[3])) continue;
            const double y = m.p(vext_[0], yr[i]).y();
            yt_.push_back(y);
            if (!labels) continue;
            TextItem t{ys[i], {}, 0, measure(ys[i], fs_, serif_)};
            const double right = ax_.left() - tl_ - kTickPad;
            t.base = QPointF(right - t.t.w, y + (t.t.h - t.t.d) / 2);
            ylab_left = std::min(ylab_left, right - t.t.w);
            texts_.push_back(t);
        }
        // (the y axis's: over the axes' top left corner, 3 points up)
        std::optional<QRectF> yoff;
        if (labels && !yf.offset.isEmpty()) {
            texts_.push_back(item_of(lay_out(yf.offset, fs_, serif_, {ax_.left(), ax_.top() - kOffsetPad}, 'l', 'B')));
            yoff = texts_.back().box();
        }
        // the axis names: below the tick labels (or the axes), left of them; the labelpad 4 points
        if (const std::string xn = axis_label(0); !xn.empty() && !phase_) {
            TextItem t{qs(xn), {}, 0, measure(qs(xn), fs_, serif_)};
            const double top = (xlab_bottom >= 0 ? xlab_bottom : ax_.bottom()) + kLabelPad;
            t.base = QPointF(ax_.center().x() - t.t.w / 2, top + t.t.h - t.t.d);
            texts_.push_back(t);
        }
        if (const std::string yn = axis_label(1); !yn.empty()) {
            TextItem t{qs(yn), {}, 90, measure(qs(yn), fs_, serif_)};
            const double anchor = (std::isfinite(ylab_left) ? ylab_left : ax_.left()) - kLabelPad;
            t.base = QPointF(anchor - t.t.d, ax_.center().y() + t.t.w / 2);
            texts_.push_back(t);
        }
        // the title: its last line's baseline 6 points over the axes, lines broken at ' · ' to fit (fit_title)
        if (!title_.empty()) {
            std::vector<QString> lines = fit_title(qs(title_));
            if (num(o_, "width", 0) > 0 || s_ != 1.0 || flag(o_, "match_data", false)) {       // (and to the figure's own width)
                const double mid = ax_.center().x();
                std::vector<QString> all;
                for (const QString& l : lines)
                    for (const QString& w : wrapped(l, fs_, serif_, 2 * std::min(mid, W_ - mid)).split('\n')) all.push_back(w);
                lines = all;
            }
            // (matplotlib 3.11: a line's baseline sits its own ascent below the descent of the line above)
            double base = ax_.top() - kTitlePad;
            const bool multi = lines.size() > 1;
            const size_t first = texts_.size();
            QRectF tb;
            for (size_t i = lines.size(); i-- > 0;) {
                TextItem t{lines[i], {}, 0, measure(lines[i], fs_, serif_, multi)};
                t.base = QPointF(ax_.center().x() - t.t.w / 2, base);
                texts_.push_back(t);
                tb |= t.box();
                if (i > 0) base -= (t.t.h - t.t.d) + measure(lines[i - 1], fs_, serif_, multi).d;
            }
            // (_update_title_position: a title over the y axis's offset text goes up over it)
            if (yoff && meets(*yoff, tb))
                for (size_t i = first; i < texts_.size(); i++) texts_[i].base.ry() += yoff->top() - ax_.top();
        }
        // the colour bar: ticks at the right, their labels, the bar's label
        if (cbar) {
            const auto cr = bar_ticks(*p_, lo_, hi_, nbins_for(cax_.height(), fs_, false));
            const TickFmt cf = bar_format(*p_, cr, lo_, hi_);
            const auto& cs = cf.labels;
            if (!cf.offset.isEmpty())             // (the bar's: right-aligned over its top, 3 points up)
                texts_.push_back(item_of(lay_out(cf.offset, fs_, serif_, {cax_.right(), cax_.top() - kOffsetPad}, 'r', 'B')));
            const auto beside = [&](const QRectF& bar, const std::vector<double>& at, const std::vector<QString>& names, double lo, double hi,
                                    const QString& label) {
                double right = -1;
                for (size_t i = 0; i < at.size(); i++) {
                    if (!in_view(at[i], lo, hi)) continue;
                    const double y = bar.bottom() - (at[i] - lo) / (hi - lo) * bar.height();
                    ct_.push_back(y);
                    TextItem t{names[i], {}, 0, measure(names[i], fs_, serif_)};
                    t.base = QPointF(bar.right() + kTickLen + kTickPad, y + (t.t.h - t.t.d) / 2);
                    right = std::max(right, t.base.x() + t.t.w);
                    texts_.push_back(t);
                }
                if (!flag(o_, "colorbar_label", true) || label.isEmpty()) return;
                const double anchor = (right >= 0 ? right : bar.right()) + kLabelPad;
                // two bars, one above the other: a label longer than its own stops where that does, on the other's side
                const auto lines = light_ && &bar == &cax_ ? in_two(label, bar.height()) : std::vector<QString>{label};
                double wide = 0, middle = bar.center().y();
                for (const QString& line : lines) wide = std::max(wide, measure(line, fs_, serif_).w);
                if (light_ && wide > bar.height()) middle = &bar == &cax_ ? bar.bottom() - wide / 2 : bar.top() + wide / 2;
                for (size_t i = 0; i < lines.size(); i++) {
                    TextItem t{lines[i], {}, 90, measure(lines[i], fs_, serif_)};
                    t.base = QPointF(anchor + t.t.h - t.t.d + 1.2 * fs_ * double(i), middle + t.t.w / 2);
                    texts_.push_back(t);
                }
            };
            beside(cax_, cr, cs, lo_, hi_, qs(str(*p_, "bar_label")));
            if (light_) {
                std::vector<double> at;
                std::vector<QString> names;
                for (const auto& v : *arr(*light_, "ticks")) at.push_back(num(v.as_array().at(0))), names.push_back(qs(std::string(v.as_array().at(1).as_string())));
                beside(low_, at, names, 0, 1, qs(str(*light_, "label")));
            }
        }
    }
    static bool in_view(double v, double a, double b) {
        if (a > b) std::swap(a, b);
        const double tol = 1e-10 * std::max(std::abs(b - a), 1e-300);
        return v >= a - tol && v <= b + tol;
    }
    // a colour bar's label in one line, or longer than 'room' in two: broken before what it has in brackets or its unit
    std::vector<QString> in_two(const QString& label, double room) const {
        std::vector<QString> best{label};
        double least = measure(label, fs_, serif_).w;
        if (least <= room) return best;
        for (const char* before : {" (", " ["})
            if (const auto i = label.indexOf(before); i > 0) {
                const QString a = label.left(i), b = label.mid(i + 1);
                if (const double w = std::max(measure(a, fs_, serif_).w, measure(b, fs_, serif_).w); w < least) least = w, best = {a, b};
            }
        return best;
    }
    DMap dmap() const { return DMap{vext_[0], vext_[1], vext_[2], vext_[3], ax_}; }
    // (the script breaks the title once, as the figure is made: against plt.subplots' axes at 7 inches, before the
    // colour bar and the map's aspect take their share, measured at matplotlib's 100 dpi)
    std::vector<QString> fit_title(const QString& text) const {
        const QStringList parts = text.split(QString::fromUtf8(" \xC2\xB7 "));
        if (parts.size() < 2 || text.contains('\n')) return {text};
        const double room = (phase_ ? kPhaseWide : 0.775) * 7 * 72, keep = g_text_k;
        g_text_k = 100.0 / 72;
        std::vector<QString> lines;
        if (measure(text, fs_, serif_).w <= room) {
            lines.push_back(text);
        } else {
            QString cur = parts[0];
            for (int i = 1; i < parts.size(); i++) {
                const QString t = cur + QString::fromUtf8(" \xC2\xB7 ") + parts[i];
                if (measure(t, fs_, serif_).w <= room) cur = t;
                else lines.push_back(cur), cur = parts[i];
            }
            lines.push_back(cur);
        }
        g_text_k = keep;
        return lines;
    }
    // the figure's tight box (points): the axes with their ticks, every text, the colour bar
    QRectF tight() const {
        QRectF bb = ax_;
        if (!bare_) {
            if (!xt_.empty()) bb |= QRectF(ax_.left(), ax_.bottom(), ax_.width(), tl_);
            if (!yt_.empty()) bb |= QRectF(ax_.left() - tl_, ax_.top(), tl_, ax_.height());
            if (flag(o_, "colorbar", true)) bb |= (light_ ? cax_ | low_ : cax_).adjusted(0, 0, ct_.empty() ? 0 : kTickLen, 0);
            for (const auto& t : texts_) bb |= t.box();
            if (phase_) bb |= phase_->tight();
        }
        return bb;
    }

    // figsave.fit_width: the figure scaled until the saved file is as wide as asked
    void fit_width() {
        const double w = num(o_, "width", 0);
        if (!(w > 0)) return;
        const double target = str(o_, "width_unit", "in") == "in" ? w : w / dpi_;
        target_in_ = target;
        double Wi = W_ / 72, Hi = H_ / 72;
        check_pixels(target, Hi * target / Wi, dpi_);
        if (bare_) {
            const double eps = 1e-3 / dpi_;
            set_size((target + eps) * 72, (Hi * target / Wi + eps) * 72);
            return;
        }
        fitted_ = true;
        const double pad = str(o_, "margins") == "pad" ? num(o_, "pad", 0.1) : 0.1;
        std::vector<std::pair<double, std::pair<double, double>>> rounds;
        std::optional<std::pair<double, double>> last;
        bool done = false;
        for (int r = 0; r < 8; r++) {
            check_pixels(W_ / 72, H_ / 72, dpi_);
            const double have = tight().width() / 72 + 2 * pad;
            Wi = W_ / 72;
            Hi = H_ / 72;
            rounds.push_back({have, {Wi, Hi}});
            if (std::abs(have - target) * dpi_ < 0.5) {
                done = true;
                break;
            }
            double slope = 1.0;
            if (last && std::abs(Wi - last->first) > 1e-9) {
                const double s = (have - last->second) / (Wi - last->first);
                if (s >= 0.1 && s <= 2.0) slope = s;
            }
            last = std::make_pair(Wi, have);
            const double f = std::max(0.1, (Wi + (target - have) / slope) / Wi);
            set_size(Wi * f * 72, Hi * f * 72);
        }
        if (!done) {
            std::optional<std::pair<double, std::pair<double, double>>> pick;
            for (const auto& r : rounds)
                if (r.first <= target + 0.5 / dpi_ && (!pick || r.first > pick->first)) pick = r;
            if (!pick) pick = *std::min_element(rounds.begin(), rounds.end());
            set_size(pick->second.first * 72, pick->second.second * 72);
        }
        check_pixels(W_ / 72, H_ / 72, dpi_);
    }
    void set_size(double w, double h) {
        W_ = w;
        H_ = h;
        layout();
    }
    // figsave.match_dpi: the dpi that puts one data pixel on one picture pixel across the map
    double match_dpi() {
        const json::value* vals = p_->if_contains("values");
        (void)vals;
        const Npy hdr_probe = read_npy_shape();
        const double n_across = double(hdr_probe.shape.size() == 2 ? hdr_probe.shape[1] : 1);
        const double across = ext_[1] > ext_[0] ? n_across * (vext_[1] - vext_[0]) / (ext_[1] - ext_[0]) : n_across;
        const double px = std::max(1.0, double(std::llround(across)));
        auto need = [&] { return ax_.width() > 0 ? px / (ax_.width() / 72) : 0.0; };
        double best = need();
        // (a hair more: a borderless picture must not lose its last pixel to a rounding)
        if (best >= kDpiMinF || best <= 0) return std::clamp(best * (1.0 + 1e-6), kDpiMinF, kDpiMaxF);
        auto exact = [&](double b) { return b > 0 && std::abs(px * (1.0 - kDpiMinF / b)) < 0.02; };
        for (int r = 0; r < 2; r++) {
            const double f = best / kDpiMinF;
            set_size(W_ * f, H_ * f);
            best = need();
            if (exact(best)) break;
        }
        const double eps = 1e-3 / kDpiMinF * 72;
        set_size(W_ + eps, H_ + eps);
        return kDpiMinF;
    }
    Npy read_npy_shape() const {
        // (only the header is needed; the values are read once more for the colours)
        Npy n = read_npy((fs::path(folder_) / str(*p_, "values")).string());
        n.data.clear();
        return n;
    }

    OverlayOpts overlay_opts() const {
        OverlayOpts oo;
        oo.arrows = flag(o_, "arrows", true);
        oo.voids = flag(o_, "voids", true);
        oo.critical = raw_ ? flag(*raw_, "critical", true) : true;
        oo.serif = serif_;
        oo.size = 6.0 * s_;
        oo.flow_w = num(o_, "flow_width", 0.5);
        oo.flow_k = std::sqrt(std::max(ax_.width() / 72, 1e-6) * std::max(ax_.height() / 72, 1e-6)) / kFlowRefIn;
        const char* jm = std::getenv("LAMINA_NATIVE_FLOW");
        oo.joined = !(jm && std::string(jm) == "pieces");
        return oo;
    }
    Scene scene() const {
        Scene s = Overlays(ov_, um_, dmap(), ax_, overlay_opts()).build();
        s.over_vectors([this](QPainter& g, const QRectF&) { draw_frame(g); });
        return s;
    }

    // everything but the overlays, in points; 'map_drawn' = the map already in place
    void draw_frame(QPainter& g) const {
        if (bare_) return;
        const QPen line(Qt::black, kSpineW, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin);
        g.setBrush(Qt::NoBrush);
        g.setPen(line);
        if (flag(o_, "frame", true)) snap_rect(g, ax_);
    }
    void draw_rest(QPainter& g) const {
        if (bare_) return;
        const QPen line(Qt::black, kSpineW, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin);
        g.setPen(line);
        if (tl_ > 0) {
            for (double x : xt_) tick_mark(g, QPointF(x, ax_.bottom()), QPointF(0, tl_));
            for (double y : yt_) tick_mark(g, QPointF(ax_.left(), y), QPointF(-tl_, 0));
        }
        if (flag(o_, "colorbar", true)) {
            QImage bar(1, 256, QImage::Format_RGB888);
            const auto t = lut_of(*p_);
            for (int i = 0; i < 256; i++) std::memcpy(bar.scanLine(255 - i), t.data() + 3 * i, 3);
            g.save();
            g.setRenderHint(QPainter::SmoothPixmapTransform, false);
            g.drawImage(cax_, bar);
            g.setClipRect(cax_);
            if (ov_)
                if (const json::array* cs = arr(*ov_, "contours"))      // mark_levels
                    for (const auto& cv : *cs) {
                        if (!cv.is_object()) continue;
                        const auto& c = cv.as_object();
                        const json::value* lv = c.if_contains("level");
                        if (!lv || lv->is_null()) continue;
                        const double l = num(*lv);
                        if (!(lo_ < l && l < hi_) || !any(&c, "lines")) continue;
                        const double y = cax_.bottom() - (l - lo_) / (hi_ - lo_) * cax_.height();
                        g.setPen(QPen(colour(c.at("colour")), num(c, "width", 1.0), Qt::SolidLine, Qt::FlatCap));
                        snap_line(g, QPointF(cax_.left(), y), QPointF(cax_.right(), y));
                    }
            g.restore();
            g.setPen(line);
            snap_rect(g, cax_);
            if (light_) {
                const std::vector<double> greys = nums(light_->at("greys"));
                QImage low(1, int(greys.size()), QImage::Format_RGB888);
                for (int i = 0; i < low.height(); i++) std::memset(low.scanLine(low.height() - 1 - i), int(std::lround(255 * std::clamp(greys[size_t(i)], 0.0, 1.0))), 3);
                g.save();
                g.setRenderHint(QPainter::SmoothPixmapTransform, false);
                g.drawImage(low_, low);
                g.restore();
                snap_rect(g, low_);
            }
            for (double y : ct_) tick_mark(g, QPointF(cax_.right(), y), QPointF(kTickLen, 0));
        }
        g.setPen(Qt::black);
        const QFont f = make_font(fs_, serif_);
        for (const auto& t : texts_) text_at(g, t.base, t.angle, t.s, f);
        if (phase_) phase_->draw(g);
    }

    // the map in the axes: the data picture's part the view shows, resampled to 'ppt' device pixels a point
    void draw_map(QPainter& g, double ppt, bool match) const {
        // the whole map's extent in points (the axes show vext_ of it)
        auto px = [&](double x) { return ax_.left() + (x - vext_[0]) / (vext_[1] - vext_[0]) * ax_.width(); };
        auto py = [&](double y) { return ax_.bottom() - (y - vext_[2]) / (vext_[3] - vext_[2]) * ax_.height(); };
        const QRectF ext(QPointF(px(ext_[0]), py(ext_[3])), QPointF(px(ext_[1]), py(ext_[2])));
        draw_axes_image(g, map_img_, ext, ax_, match || explore::named_colours(str(*p_, "cmap")) || auto_nearest(g, map_img_, ext, ppt), ppt);
    }

    void raster(const std::string& out, const QRectF& crop, double dpi, bool match) {
        const double ppt = dpi / 72;
        const int Wp = std::max(1, int(crop.width() / 72 * dpi)), Hp = std::max(1, int(crop.height() / 72 * dpi));
        const bool transparent = flag(o_, "transparent", false);
        QImage img(Wp, Hp, transparent ? QImage::Format_ARGB32_Premultiplied : QImage::Format_RGB32);
        img.fill(transparent ? QColor(Qt::transparent) : QColor(Qt::white));
        img.setDotsPerMeterX(int(std::lround(72 / 0.0254)));
        img.setDotsPerMeterY(int(std::lround(72 / 0.0254)));
        // point (x, y) -> pixel ((x - crop.left) ppt, Hp + (y - crop.bottom) ppt): the crop's bottom-left corner kept
        const QPointF origin(-crop.left() * ppt, Hp - crop.bottom() * ppt);
        const Scene sc = scene();
        lap("overlays");
        QRect where;
        const QImage layer = overlay_picture(sc, ax_, ppt, origin, where);
        lap("overlay picture");
        {
            QPainter g(&img);
            g.setRenderHint(QPainter::Antialiasing);
            g.setRenderHint(QPainter::TextAntialiasing);
            g.translate(origin);
            g.scale(ppt, ppt);
            draw_map(g, ppt, match);
            draw_frame(g);
            g.resetTransform();
            g.drawImage(where.topLeft(), layer);
            g.translate(origin);
            g.scale(ppt, ppt);
            draw_rest(g);
        }
        lap("draw");
        write_raster(img, out, fmt_, dpi);
        lap("write");
    }

    void vector_pdf(const std::string& out, const QRectF& crop, double dpi, bool match) {
        const Scene sc = scene();
        // the flow lines (see-through: Qt's PDF writer would outline every one) as a picture at the figure's dpi
        const double ppt = dpi / 72;
        QRect where;
        QImage flow;
        if (sc.see_through) flow = overlay_picture(sc, ax_, ppt, QPointF(-ax_.left() * ppt, -ax_.top() * ppt), where, true, true);
        write_pdf(out, crop.size(), [&](QPainter& g) {
            g.setRenderHint(QPainter::Antialiasing);
            g.setRenderHint(QPainter::LosslessImageRendering);
            g.translate(-crop.left(), -crop.top());
            if (flag(o_, "transparent", false) == false) g.fillRect(crop, Qt::white);
            draw_map(g, ppt, match);
            draw_frame(g);
            g.save();
            g.setClipRect(ax_);
            if (flow.isNull()) {
                sc.draw(g, ax_);
            } else {
                Scene first = sc;                      // the overlays below the flow lines, the picture, the rest
                first.layers.resize(sc.flow_at);
                first.flow_lines.clear();
                first.draw(g, ax_);
                g.drawImage(ax_, flow);
                for (size_t i = sc.flow_at; i < sc.layers.size(); i++) sc.layers[i](g, ax_);
            }
            g.restore();
            draw_rest(g);
        });
    }

    void vector_svg(const std::string& out, const QRectF& crop, double dpi, bool match) {
        const Scene sc = scene();
        write_svg(out, crop.size(), [&](QPainter& g) {
            g.setRenderHint(QPainter::Antialiasing);
            g.translate(-crop.left(), -crop.top());
            if (!flag(o_, "transparent", false)) g.fillRect(crop, Qt::white);
            draw_map(g, dpi / 72, match);
            draw_frame(g);
            g.save();
            g.setClipRect(ax_);
            sc.draw(g, ax_);
            g.restore();
            draw_rest(g);
        });
    }

    std::string folder_;
    const json::object& b_;
    json::object o_;
    std::string fmt_, unit_, note_, title_;
    const json::object* p_ = nullptr;
    const json::object* ov_ = nullptr;
    const json::object* raw_ = nullptr;
    UnitMap um_;
    std::array<double, 4> ext_{}, vext_{};
    double lo_ = 0, hi_ = 1, s_ = 1, fs_ = 10, dpi_ = 200, W_ = 504, H_ = 432, tl_ = kTickLen, target_in_ = 0;
    bool serif_ = false, bare_ = false, fitted_ = false;
    QRectF ax_, cax_, low_;                      // the axes, the colour bar, the brightness's below it
    const json::object* light_ = nullptr;
    std::vector<TextItem> texts_;
    std::vector<double> xt_, yt_, ct_;
    QImage map_img_;
    std::optional<PhasePanel> phase_;          // the chart under it
};

// ------------------------------------------------------------------------------------------------ full resolution
// figsave.write_pixels as a PDF or an SVG (matplotlib's figimage on a figure of 100 px an inch): a page of the picture's
// size at 100 dpi, the picture in it one image pixel per pixel, then 'over(g, page, pdf)' drawing the overlays as
// vectors in points
void pixels_vector(const QImage& img, const std::string& fmt, const std::string& out,
                   const std::function<void(QPainter&, const QRectF&, bool)>& over) {
    // (write_pixels' figure: (W + 1e-3) x (H + 1e-3) pixels at 100 dpi, so that no pixel is lost to rounding; the
    // picture, figimage's, at its bottom-left corner)
    const double k = 72 / kFullDpi;
    const QRectF page(0, 0, (img.width() + 1e-3) * k, (img.height() + 1e-3) * k);
    const QRectF pic(0, page.height() - img.height() * k, img.width() * k, img.height() * k);
    auto body = [&](QPainter& g, bool pdf) {
        if (!g.isActive()) throw std::runtime_error("cannot write " + out);
        g.setRenderHint(QPainter::Antialiasing);
        g.setRenderHint(QPainter::LosslessImageRendering);
        g.drawImage(pic, img);
        if (over) over(g, page, pdf);
        g.end();
    };
    if (fmt == "pdf") {
        write_pdf(out, page.size(), [&](QPainter& g) { body(g, true); });
    } else if (fmt == "svg") {
        write_svg(out, page.size(), [&](QPainter& g) { body(g, false); });
    } else {
        throw Unsupported("a full-resolution " + fmt);
    }
}

// figsave.write_pixels with plot_explore_figure.map_file's overlay: the screen's colours one picture pixel per data
// pixel, the overlays drawn at 100 dpi (in a PDF or an SVG as vectors, a PDF's flow lines a picture at 100 dpi)
void full_pixels(const std::string& folder, const json::object& b, const json::object& opts, const std::string& fmt,
                 const std::string& out) {
    const bool vec = fmt == "pdf" || fmt == "svg";
    if (fmt != "png" && fmt != "tiff" && !vec) throw Unsupported("a full-resolution " + fmt);
    const json::array* ps = arr(b, "panels");
    if (!ps || ps->empty() || !(*ps)[0].is_object()) throw std::runtime_error("the figure has no map");
    const json::object& p = (*ps)[0].as_object();
    const Npy rgb = read_npy((fs::path(folder) / str(p, "rgb")).string());
    if (rgb.descr == "<f8" || rgb.shape.size() != 3 || rgb.shape[2] != 3) throw Unsupported("colours of another kind");
    int ih = int(rgb.shape[0]), iw = int(rgb.shape[1]);
    QImage img(reinterpret_cast<const uchar*>(rgb.data.data()), iw, ih, iw * 3, QImage::Format_RGB888);
    auto e = nums(p.at("ext"));
    if (e.size() < 4) throw std::runtime_error("the map has no extent");
    std::array<double, 4> ext{e[0], e[1], e[2], e[3]};
    if (const json::array* a = arr(p, "rgb_ext"); a && a->size() >= 4) {      // (a picture of the part shown alone)
        const auto f = nums(*a);
        ext = {f[0], f[1], f[2], f[3]};
    } else if (const json::array* v = arr(b, "view"); v && v->size() >= 4) {
        const auto f = nums(*v);
        if (!(f[0] == 0 && f[1] == 0 && f[2] == 1 && f[3] == 1)) {
            const int c0 = int(std::floor(f[0] * iw + 1e-9)), r0 = int(std::floor(f[1] * ih + 1e-9));
            const int c1 = int(std::ceil(f[2] * iw - 1e-9)), r1 = int(std::ceil(f[3] * ih - 1e-9));
            const auto [x0, x1, y0, y1] = ext;
            ext = {x0 + double(c0) / iw * (x1 - x0), x0 + double(c1) / iw * (x1 - x0), y1 - double(r1) / ih * (y1 - y0),
                   y1 - double(r0) / ih * (y1 - y0)};
            img = img.copy(c0, r0, c1 - c0, r1 - r0);
            iw = img.width();
            ih = img.height();
        }
    }
    img = img.copy();                                                  // (owns its pixels)
    const json::object* raw = obj(b, "options");
    const json::object* ov = obj(p, "overlay");
    const bool arrows = flag(opts, "arrows", true), voids = flag(opts, "voids", true),
               crit = raw ? flag(*raw, "critical", true) : true;
    const bool need = ov && (any(ov, "vectors") || any(ov, "contours") || any(ov, "marks") || (arrows && (any(ov, "arrows") || any(ov, "flow"))) ||
                             (voids && any(ov, "voids")) || (crit && any(ov, "critical")));
    if (need) {
        const double ppt = kFullDpi / 72;
        const QRectF axes(0, 0, iw / ppt, ih / ppt);
        OverlayOpts oo;
        oo.arrows = arrows;
        oo.voids = voids;
        oo.critical = crit;
        oo.serif = flag(opts, "serif", false);
        oo.size = 6.0;
        oo.flow_w = num(opts, "flow_width", 0.5);
        oo.flow_k = std::sqrt(std::max(iw / kFullDpi, 1e-6) * std::max(ih / kFullDpi, 1e-6)) / kFlowRefIn;
        oo.key_k = std::max(1.0, oo.flow_k);
        const char* jm = std::getenv("LAMINA_NATIVE_FLOW");
        oo.joined = !(jm && std::string(jm) == "pieces");
        const Scene sc = Overlays(ov, UnitMap{}, DMap{ext[0], ext[1], ext[2], ext[3], axes}, axes, oo).build();
        if (vec) {
            pixels_vector(img, fmt, out, [&](QPainter& g, const QRectF&, bool pdf) {
                g.save();
                g.setClipRect(axes);
                if (pdf && sc.see_through) {   // (see-through lines: Qt's PDF writer would outline each one)
                    QRect where;
                    const QImage flow = overlay_picture(sc, axes, ppt, QPointF(0, 0), where, true, true);
                    Scene first = sc;
                    first.layers.resize(sc.flow_at);
                    first.flow_lines.clear();
                    first.draw(g, axes);
                    g.drawImage(axes, flow);
                    for (size_t i = sc.flow_at; i < sc.layers.size(); i++) sc.layers[i](g, axes);
                } else {
                    sc.draw(g, axes);
                }
                g.restore();
            });
            return;
        }
        QRect where;
        const QImage layer = overlay_picture(sc, axes, ppt, QPointF(0, 0), where);
        img = img.convertToFormat(QImage::Format_RGB32);
        QPainter g(&img);
        g.drawImage(where.topLeft(), layer);
    }
    if (vec) pixels_vector(img, fmt, out, nullptr);
    else write_raster(img, out, fmt, kFullDpi);
}

// GridSpec.get_grid_positions: the cells' edges in figure fractions (y upward); ratios empty = equal
struct Cells {
    std::vector<double> bottom, top, left, right;
};
Cells grid_cells(int rows, int cols, double left, double right, double bottom, double top, double wspace,
                 double hspace, std::vector<double> wr = {}, std::vector<double> hr = {}) {
    if (wr.empty()) wr.assign(size_t(cols), 1.0);
    if (hr.empty()) hr.assign(size_t(rows), 1.0);
    Cells c;
    const double cell_h = (top - bottom) / (rows + hspace * (rows - 1)), sep_h = hspace * cell_h;
    double sum = 0;
    for (double r : hr) sum += r;
    double acc = 0;
    for (int i = 0; i < rows; i++) {
        if (i > 0) acc += sep_h;
        c.top.push_back(top - acc);
        acc += hr[size_t(i)] * cell_h * rows / sum;
        c.bottom.push_back(top - acc);
    }
    const double cell_w = (right - left) / (cols + wspace * (cols - 1)), sep_w = wspace * cell_w;
    sum = 0;
    for (double r : wr) sum += r;
    acc = 0;
    for (int i = 0; i < cols; i++) {
        if (i > 0) acc += sep_w;
        c.left.push_back(left + acc);
        acc += wr[size_t(i)] * cell_w * cols / sum;
        c.right.push_back(left + acc);
    }
    return c;
}

// ------------------------------------------------------------------------------------------------ the figure grid
// plot_explore_figure.grid_file: the panels with their own axes and colour bars laid out by tight_layout, or tiled
// (merged axes, a nested zoom's panels with their squares and lines, a borderless figure) with the colour bars in one
// column at the right
class GridFigure {
public:
    GridFigure(const std::string& folder, const json::object& b, const json::object& opts, const std::string& fmt)
        : folder_(folder), b_(b), o_(opts), fmt_(fmt) {
        const json::array* ps = arr(b, "panels");
        if (!ps || ps->empty()) throw std::runtime_error("the figure grid has no panels");
        rows_ = int(num(b, "rows", 1));
        cols_ = int(num(b, "cols", 1));
        if (rows_ < 1 || cols_ < 1 || size_t(rows_ * cols_) < ps->size()) throw std::runtime_error("the grid's shape");
        merged_ = flag(b, "merged", false);
        const json::value* zv = b.if_contains("zoom");
        zoom_ = zv && !zv->is_null() && !merged_;
        s_ = num(o_, "font_scale", 1.0);
        serif_ = flag(o_, "serif", false);
        bare_ = str(o_, "margins") == "none";
        bars_on_ = flag(o_, "colorbar", true) && !bare_;
        tile_ = merged_ || bare_ || zoom_;
        dpi_ = num(o_, "dpi", 200);
        unit_ = str(o_, "unit", "mpc");
        std::vector<const json::object*> live;
        for (const auto& pv : *ps)
            if (pv.is_object()) live.push_back(&pv.as_object());
        if (live.empty()) throw std::runtime_error("the figure grid has no panels");
        if (unit_ == "mpc_h")
            for (const auto* p : live)
                if (!truthy(p->if_contains("hubble"))) {
                    unit_ = "mpc";
                    note_ = "h not known for a panel: axes in Mpc";
                    break;
                }
        int k = 0;
        for (const auto& pv : *ps) {
            Panel P;
            P.r = k / cols_;
            P.c = k % cols_;
            k++;
            if (pv.is_object()) {
                P.p = &pv.as_object();
                auto [um, _n] = unit_map(box_of(*P.p), unit_, hubble_of(*P.p, unit_));
                P.um = um;
                const auto e = nums(P.p->at("ext"));
                if (e.size() < 4) throw std::runtime_error("a panel without an extent");
                P.e = um.ext({e[0], e[1], e[2], e[3]});
                P.lo = num(*P.p, "lo");
                P.hi = num(*P.p, "hi");
                if (!(P.hi > P.lo)) P.hi = P.lo + 1.0;
            }
            panels_.push_back(P);
        }
        while (int(panels_.size()) < rows_ * cols_) {       // (missing slots: empty)
            Panel P;
            P.r = int(panels_.size()) / cols_;
            P.c = int(panels_.size()) % cols_;
            panels_.push_back(P);
        }
        if (merged_) {                       // shared axes: one view (the panels' extents alike)
            const Panel* last = nullptr;
            for (const auto& P : panels_)
                if (P.p) {
                    if (last && P.e != last->e) throw Unsupported("merged panels of different extents");
                    last = &P;
                }
        }
        // the title (the slice's place in the axes' unit)
        const std::string autot = str(b, "title");
        std::string shown = autot;
        if (const json::object* sl = obj(b, "slice"); sl && unit_ != "mpc" && !autot.empty()) {
            BoxOf o;
            o.box = flag(*sl, "box", false);
            o.n = num(*sl, "n", 1);
            o.lo = {num(*sl, "lo"), num(*sl, "lo")};
            o.length = {num(*sl, "length", 1), num(*sl, "length", 1)};
            auto [sum, _n] = unit_map(o, unit_, hubble_of(*live[0], unit_));
            const std::string text = str(*sl, "text");
            const std::string rep = str(*sl, "name") + " = " + f2(sum.x(num(*sl, "pos"))) + " " + sum.name;
            for (size_t at = text.empty() ? std::string::npos : shown.find(text); at != std::string::npos;
                 at = shown.find(text, at + rep.size()))
                shown.replace(at, text.size(), rep);
        }
        if (bare_) {
        } else if (tile_) {
            if (flag(o_, "title", true) && (!autot.empty() || !str(o_, "title_text").empty()))
                title_ = title_text(o_, autot, shown);
        } else if (flag(o_, "title", true)) {
            title_ = title_text(o_, autot, shown);
        }
        // the colour bars: one per panel, or one per quantity and range in a column (merged, nested zoom)
        if (tile_ && bars_on_) {
            for (size_t i = 0; i < panels_.size(); i++) {
                const Panel& P = panels_[i];
                if (!P.p) continue;
                const std::string q = str(*P.p, "quantity");
                const double lo = num(*P.p, "lo"), hi = num(*P.p, "hi");
                bool seen = false;
                for (const auto& B : bars_)
                    if (B.quantity == q && B.lo == lo && B.hi == hi) seen = true;
                if (seen) continue;
                Bar B;
                B.panel = int(i);
                B.quantity = q;
                B.lo = lo;
                B.hi = hi;
                bars_.push_back(B);
            }
        } else if (bars_on_) {
            for (size_t i = 0; i < panels_.size(); i++)
                if (panels_[i].p) {
                    Bar B;
                    B.panel = int(i);
                    B.lo = panels_[i].lo;
                    B.hi = panels_[i].hi;
                    bars_.push_back(B);
                }
        }
        // the tiles' size (inches) and margins
        const auto e0 = live[0]->at("ext");
        const auto e = nums(e0);
        const double aspect = std::clamp((e.size() >= 4 && e[1] > e[0] && e[3] > e[2]) ? (e[3] - e[2]) / (e[1] - e[0]) : 1.0, 0.25, 4.0);
        if (tile_) {
            pw_ = 4.2;
            ph_ = 4.2 * aspect;
            if (bare_) {
                ml_ = mr_ = mb_ = mt_ = zoom_ ? 0.03 : 0.0;
            } else {
                ml_ = 0.75, mr_ = bars_on_ ? 1.3 : 0.2, mb_ = 0.6, mt_ = flag(o_, "title", true) ? 0.55 : 0.2;
            }
            gap_ = zoom_ ? (bare_ ? 0.22 : 0.34) : 0.0;
            const double Wi = pw_ * (cols_ + gap_ * (cols_ - 1)) + ml_ + mr_, Hi = ph_ * (rows_ + gap_ * (rows_ - 1)) + mb_ + mt_;
            W_ = Wi * 72, H_ = Hi * 72;
            // gridspec fractions, fixed at the figure's first size (they scale with it)
            gl_ = ml_ / Wi, gr_ = 1.0 - mr_ / Wi, gb_ = mb_ / Hi, gt_ = 1.0 - mt_ / Hi;
            cbx_ = gr_ + 0.12 / Wi, cbw_ = 0.16 / Wi;
            barsgap_ = bars_.size() > 1 ? 0.25 / Hi : 0.0;
            sup_y_ = 1.0 - 0.17 / Hi;            // (the title's place, a fraction of the figure's first size)
        } else {
            W_ = 4.8 * cols_ * 72, H_ = 4.2 * (std::abs(aspect - 1) > 1e-6 ? 0.2 + 0.8 * aspect : 1.0) * rows_ * 72;
        }
    }

    std::string note() const { return note_; }

    void save(const std::string& out) {
        const bool pixels = fmt_ == "png" || fmt_ == "tiff";
        const bool match = flag(o_, "match_data", false);
        {
            TextDpi td(dpi_);                    // (the layout measured at the figure's dpi, as matplotlib's Agg)
            place();
            if (!tile_) tight_layout();
            fit_width();
        }
        double dpi = dpi_;
        if (match) {
            TextDpi td(kDpiMinF);
            dpi = match_dpi();
        }
        check_pixels(W_ / 72, H_ / 72, dpi);
        TextDpi td(pixels ? dpi : 0);            // the texts as wide as at the dpi drawn at (vectors: unhinted)
        place();
        lap("layout");
        QRectF crop(0, 0, W_, H_);
        if (!bare_) {
            const double pad = (str(o_, "margins") == "pad" ? num(o_, "pad", 0.1) : 0.1) * 72;
            crop = tight().adjusted(-pad, -pad, pad, pad);
            if (fitted_) {
                const double width = std::max(crop.width(), target_in_ * 72) + 1e-3 / dpi * 72;
                crop = QRectF(crop.center().x() - width / 2, crop.top(), width, crop.height());
            }
        }
        for (auto& P : panels_)
            if (P.p) P.img = colour_map(folder_, *P.p, P.lo, P.hi);
        lap("colours");
        if (pixels) raster(out, crop, dpi);
        else vector(out, crop, dpi);
    }

private:
    struct Panel {
        const json::object* p = nullptr;      // null: an empty slot (no axes drawn)
        int r = 0, c = 0;
        UnitMap um;
        std::array<double, 4> e{};
        double lo = 0, hi = 1;
        QRectF slot, ax;                      // the cell, the axes drawn (points, y down)
        std::vector<Laid> texts;              // tick labels, axis names, title
        std::optional<Laid> label;            // a tile's panel label (with its box)
        std::vector<double> xt, yt;
        double tl = 0;
        bool axison = false, frame = false;
        int xname_i = -1, yname_i = -1, title_i = -1;   // (in texts: counted one pixel across by tight_layout)
        QImage img;
    };
    struct Bar {
        int panel = 0;
        std::string quantity;
        double lo = 0, hi = 1;
        QRectF cax;
        std::vector<Laid> texts;              // tick labels, then the label (last, if any)
        bool has_label = false;
        std::vector<double> ct;
    };

    QPointF fig(double fx, double fy) const { return {fx * W_, (1 - fy) * H_}; }
    QRectF frac_rect(double l, double b, double r, double t) const { return QRectF(l * W_, (1 - t) * H_, (r - l) * W_, (t - b) * H_); }
    // apply_aspect, 'box' adjustable: the box shrunk to 'ratio' (height / width) and anchored (cx, cy; y upward)
    static QRectF shrunk(const QRectF& box, double ratio, double cx, double cy) {
        double w = box.width(), h = w * ratio;
        if (h > box.height()) h = box.height(), w = h / ratio;
        const double left = box.left() + cx * (box.width() - w);
        const double bottom = box.bottom() - cy * (box.height() - h);
        return QRectF(left, bottom - h, w, h);
    }
    std::string axis_label(const Panel& P, int i) const {
        if (!flag(o_, "axis_names", true)) return "";
        const json::array* ns = arr(*P.p, "names");
        const std::string name = ns && ns->size() > size_t(i) && (*ns)[size_t(i)].is_string() ? std::string((*ns)[size_t(i)].as_string()) : "";
        return flag(o_, "units", true) ? name + " [" + P.um.name + "]" : name;
    }
    static bool in_view(double v, double a, double b) {
        if (a > b) std::swap(a, b);
        const double tol = 1e-10 * std::max(std::abs(b - a), 1e-300);
        return v >= a - tol && v <= b + tol;
    }
    double px1() const { return g_text_k > 0 ? 1.0 / g_text_k : 1.0; }     // one pixel, in points

    // ---- every rectangle and text at the figure's size and the subplot parameters
    void place() {
        const double ts = 7 * s_, ns = 8 * s_;
        if (tile_) {
            const Cells cl = grid_cells(rows_, cols_, gl_, gr_, gb_, gt_, gap_, gap_);
            for (auto& P : panels_) {
                P.slot = frac_rect(cl.left[size_t(P.c)], cl.bottom[size_t(P.r)], cl.right[size_t(P.c)], cl.top[size_t(P.r)]);
                P.ax = P.p ? shrunk(P.slot, (P.e[3] - P.e[2]) / (P.e[1] - P.e[0]), 0.5, 0.5) : P.slot;
            }
            const double n = std::max<double>(double(bars_.size()), 1.0), span = gt_ - gb_;
            const double hh = (span - barsgap_ * (n - 1)) / n;
            for (size_t i = 0; i < bars_.size(); i++) {
                const double b0 = gt_ - (i + 1) * hh - i * barsgap_;
                bars_[i].cax = frac_rect(cbx_, b0, cbx_ + cbw_, b0 + hh);
            }
        } else {
            const Cells cl = grid_cells(rows_, cols_, sp_[0], sp_[1], sp_[2], sp_[3], sp_[4], sp_[5]);
            const double fr = 0.046, pad = 0.03, wh = 2 * pad / (1 - pad);
            for (auto& P : panels_) {
                const double l = cl.left[size_t(P.c)], r = cl.right[size_t(P.c)], b = cl.bottom[size_t(P.r)], t = cl.top[size_t(P.r)];
                P.slot = frac_rect(l, b, r, t);
                if (!P.p) {
                    P.ax = P.slot;
                    continue;
                }
                const double ratio = (P.e[3] - P.e[2]) / (P.e[1] - P.e[0]);
                if (!bars_on_) {
                    P.ax = shrunk(P.slot, ratio, 0.5, 0.5);
                    continue;
                }
                // make_axes_gridspec: the panel's cell split in a sub-gridspec, the bar beside the map
                const Cells sub = grid_cells(3, 2, l, r, b, t, wh, 0.0, {1 - fr - pad, fr}, {0.0, 1.0, 0.0});
                const QRectF main = frac_rect(sub.left[0], sub.bottom[2], sub.right[0], sub.top[0]);
                P.ax = shrunk(main, ratio, 1.0, 0.5);
                for (auto& B : bars_)
                    if (&panels_[size_t(B.panel)] == &P)
                        B.cax = shrunk(frac_rect(sub.left[1], sub.bottom[1], sub.right[1], sub.top[1]), 20.0, 0.0, 0.5);
            }
        }
        // the axes' decorations
        const bool ticks = flag(o_, "ticks", true), tlabels = flag(o_, "tick_labels", true);
        std::vector<std::vector<bool>> drawn(size_t(rows_), std::vector<bool>(size_t(cols_), false));
        for (const auto& P : panels_) drawn[size_t(P.r)][size_t(P.c)] = P.p && !(bare_ && !zoom_);
        for (auto& P : panels_) {
            P.texts.clear();
            P.xt.clear();
            P.yt.clear();
            P.label.reset();
            P.xname_i = P.yname_i = P.title_i = -1;
            P.axison = P.p && !(bare_ && !zoom_);
            P.frame = P.axison && (bare_ || flag(o_, "frame", true));
            P.tl = 0;
            if (!P.p) continue;
            const bool ticked = P.axison && !bare_;             // (a bare nested zoom: no ticks, the frame only)
            P.tl = ticked && ticks ? kTickLen : 0.0;
            bool lb = ticked && tlabels, ll = ticked && tlabels, xn = ticked, yn = ticked;
            if (merged_ && !bare_) {
                bool lowest = true, leftmost = true;
                for (int rr = P.r + 1; rr < rows_; rr++)
                    if (drawn[size_t(rr)][size_t(P.c)]) lowest = false;
                for (int cc = 0; cc < P.c; cc++)
                    if (drawn[size_t(P.r)][size_t(cc)]) leftmost = false;
                lb = lb && lowest;
                ll = ll && leftmost;
                xn = xn && lowest;
                yn = yn && leftmost;
            }
            const DMap m{P.e[0], P.e[1], P.e[2], P.e[3], P.ax};
            double xbottom = P.ax.bottom() + P.tl, yleft = P.ax.left() - P.tl;
            std::optional<QRectF> yoff;
            if (ticked) {
                const auto xr = max_n_ticks(P.e[0], P.e[1], nbins_for(P.ax.width(), ts, true));
                const TickFmt xf = lb ? scalar_format(xr, P.e[0], P.e[1]) : TickFmt{std::vector<QString>(xr.size()), {}};
                double labels_bottom = -1;
                std::vector<Laid> named;
                const auto keep = [&](bool met) {         // (merged: the last label gives way to the next panel's first)
                    if (met && named.size() > 1) named.pop_back();
                    for (Laid& t : named) P.texts.push_back(std::move(t));
                    named.clear();
                };
                for (size_t i = 0; i < xr.size(); i++) {
                    if (!in_view(xr[i], P.e[0], P.e[1])) continue;
                    const double x = m.p(xr[i], P.e[2]).x();
                    P.xt.push_back(x);
                    if (!lb) continue;
                    Laid t = lay_out(xf.labels[i], ts, serif_, {x, P.ax.bottom() + P.tl + kTickPad}, 'c', 't');
                    xbottom = std::max(xbottom, t.box.bottom());
                    labels_bottom = std::max(labels_bottom, t.box.bottom());
                    named.push_back(std::move(t));
                }
                keep(merged_ && P.c + 1 < cols_ && drawn[size_t(P.r)][size_t(P.c + 1)] && !named.empty() &&
                     named.back().box.right() + kSeam > named.front().box.left() + P.ax.width());
                // an offset or a power of ten (the rc's tick label size, not the panel's)
                if (lb && !xf.offset.isEmpty())
                    P.texts.push_back(lay_out(xf.offset, 10 * s_, serif_,
                                              {P.ax.right(), (labels_bottom >= 0 ? labels_bottom : P.ax.bottom()) + kOffsetPad}, 'r', 't'));
                const auto yr = max_n_ticks(P.e[2], P.e[3], nbins_for(P.ax.height(), ts, false));
                const TickFmt yf = ll ? scalar_format(yr, P.e[2], P.e[3]) : TickFmt{std::vector<QString>(yr.size()), {}};
                for (size_t i = 0; i < yr.size(); i++) {
                    if (!in_view(yr[i], P.e[2], P.e[3])) continue;
                    const double y = m.p(P.e[0], yr[i]).y();
                    P.yt.push_back(y);
                    if (!ll) continue;
                    Laid t = lay_out(yf.labels[i], ts, serif_, {P.ax.left() - P.tl - kTickPad, y}, 'r', 'C');
                    yleft = std::min(yleft, t.box.left());
                    named.push_back(std::move(t));
                }
                keep(merged_ && P.r > 0 && drawn[size_t(P.r - 1)][size_t(P.c)] && !named.empty() &&
                     named.back().box.top() < named.front().box.bottom() - P.ax.height());
                if (ll && !yf.offset.isEmpty()) {
                    P.texts.push_back(lay_out(yf.offset, 10 * s_, serif_, {P.ax.left(), P.ax.top() - kOffsetPad}, 'l', 'B'));
                    yoff = P.texts.back().box;
                }
                if (const std::string n = xn ? axis_label(P, 0) : ""; !n.empty()) {
                    Laid t = lay_out(qs(n), ns, serif_, {P.ax.center().x(), xbottom + kLabelPad}, 'c', 't');
                    P.xname_i = int(P.texts.size());
                    P.texts.push_back(std::move(t));
                }
                if (const std::string n = yn ? axis_label(P, 1) : ""; !n.empty()) {
                    Laid t = lay_out(qs(n), ns, serif_, {yleft - kLabelPad, P.ax.center().y()}, 'c', 'b', 90, true);
                    P.yname_i = int(P.texts.size());
                    P.texts.push_back(std::move(t));
                }
            }
            if (flag(o_, "panel_titles", true)) {
                if (tile_) {
                    P.label = lay_out(qs(str(*P.p, "label")), ns, serif_,
                                      {P.ax.left() + 0.03 * P.ax.width(), P.ax.bottom() - 0.97 * P.ax.height()}, 'l', 't');
                } else {
                    Laid t = lay_out(qs(str(*P.p, "title")), 9 * s_, serif_, {P.ax.center().x(), P.ax.top() - kTitlePad}, 'c', 'B');
                    if (yoff && !t.box.isEmpty() && meets(*yoff, t.box))      // (over the y axis's offset text)
                        t = lay_out(qs(str(*P.p, "title")), 9 * s_, serif_, {P.ax.center().x(), yoff->top() - kTitlePad}, 'c', 'B');
                    P.title_i = int(P.texts.size());
                    P.texts.push_back(std::move(t));
                }
            }
        }
        // the colour bars' ticks and labels
        for (auto& B : bars_) {
            B.texts.clear();
            B.ct.clear();
            B.has_label = false;
            const Panel& P = panels_[size_t(B.panel)];
            double lsize = ns, tsize = ts;
            std::string label = str(*P.p, "bar_label");
            if (tile_) {
                lsize = 8 * s_ * std::clamp(B.cax.height() / 72 / 1.6, 0.6, 1.0);
                tsize = std::min(7 * s_, lsize);
                label = str(*P.p, "bar_label_merged");
            }
            const double lo = B.lo, hi = B.hi > B.lo ? B.hi : B.lo + 1.0;
            const auto cr = bar_ticks(*P.p, lo, hi, nbins_for(B.cax.height(), tsize, false));
            const TickFmt cf = bar_format(*P.p, cr, lo, hi);
            const auto& cs = cf.labels;
            double right = B.cax.right() + kTickLen;
            for (size_t i = 0; i < cr.size(); i++) {
                if (!in_view(cr[i], lo, hi)) continue;
                const double y = B.cax.bottom() - (cr[i] - lo) / (hi - lo) * B.cax.height();
                B.ct.push_back(y);
                Laid t = lay_out(cs[i], tsize, serif_, {B.cax.right() + kTickLen + kTickPad, y}, 'l', 'C');
                right = std::max(right, t.box.right());
                B.texts.push_back(std::move(t));
            }
            if (!cf.offset.isEmpty())
                B.texts.push_back(lay_out(cf.offset, 10 * s_, serif_, {B.cax.right(), B.cax.top() - kOffsetPad}, 'r', 'B'));
            if (flag(o_, "colorbar_label", true) && !label.empty()) {
                B.texts.push_back(lay_out(qs(label), lsize, serif_, {right + kLabelPad, B.cax.center().y()}, 'c', 't', 90, true));
                B.has_label = true;
            }
        }
        sup_.reset();
        if (!title_.empty()) {
            const double y = tile_ ? sup_y_ : 0.995;
            sup_ = lay_out(wrap_ ? wrapped(qs(title_), 9 * s_, serif_, W_) : qs(title_), 9 * s_, serif_, fig(0.5, y), 'c', 't');
        }
    }

    // ---- tight_layout (matplotlib _tight_layout.get_tight_layout_figure): the subplot parameters that fit each
    // cell's axes with their decorations (axis names and titles counted one pixel across), pad 1.08 font sizes
    void tight_layout() {
        place();
        const double pad = 1.08 * 10 * s_;                       // points
        std::vector<std::vector<double>> hs(size_t(rows_), std::vector<double>(size_t(cols_ + 1), 0.0)),
            vs(size_t(rows_ + 1), std::vector<double>(size_t(cols_), 0.0));
        const Cells cl = grid_cells(rows_, cols_, sp_[0], sp_[1], sp_[2], sp_[3], sp_[4], sp_[5]);
        for (const auto& P : panels_) {
            const QRectF slot = frac_rect(cl.left[size_t(P.c)], cl.bottom[size_t(P.r)], cl.right[size_t(P.c)], cl.top[size_t(P.r)]);
            QRectF bb = layout_box(P);
            for (const auto& B : bars_)
                if (&panels_[size_t(B.panel)] == &P) {
                    bb |= B.cax;
                    for (size_t i = 0; i < B.texts.size(); i++) {
                        const bool lab = B.has_label && i + 1 == B.texts.size();
                        const QRectF t = B.texts[i].box;
                        bb |= lab ? QRectF(t.left(), t.center().y() - px1() / 2, t.width(), px1()) : t;
                    }
                }
            hs[size_t(P.r)][size_t(P.c)] += (slot.left() - bb.left()) / W_;
            hs[size_t(P.r)][size_t(P.c + 1)] += (bb.right() - slot.right()) / W_;
            vs[size_t(P.r)][size_t(P.c)] += (slot.top() - bb.top()) / H_;
            vs[size_t(P.r + 1)][size_t(P.c)] += (bb.bottom() - slot.bottom()) / H_;
        }
        double ml = 0, mr = 0, mt = 0, mb = 0;
        for (int r = 0; r < rows_; r++) ml = std::max(ml, hs[size_t(r)][0]), mr = std::max(mr, hs[size_t(r)][size_t(cols_)]);
        for (int c = 0; c < cols_; c++) mt = std::max(mt, vs[0][size_t(c)]), mb = std::max(mb, vs[size_t(rows_)][size_t(c)]);
        ml += pad / W_, mr += pad / W_, mt += pad / H_, mb += pad / H_;
        if (sup_) mt += sup_->box.height() / H_ + pad / H_;
        if (ml + mr >= 1 || mb + mt >= 1) {
            not_applied_ = true;
            return;
        }
        std::array<double, 6> np{ml, 1 - mr, mb, 1 - mt, sp_[4], sp_[5]};
        if (cols_ > 1) {
            double h = -1e300;
            for (int r = 0; r < rows_; r++)
                for (int c = 1; c < cols_; c++) h = std::max(h, hs[size_t(r)][size_t(c)]);
            h += pad / W_;
            const double axw = (1 - mr - ml - h * (cols_ - 1)) / cols_;
            if (axw < 0) {
                not_applied_ = true;
                return;
            }
            np[4] = h / axw;
        }
        if (rows_ > 1) {
            double v = -1e300;
            for (int r = 1; r < rows_; r++)
                for (int c = 0; c < cols_; c++) v = std::max(v, vs[size_t(r)][size_t(c)]);
            v += pad / H_;
            const double axh = (1 - mt - mb - v * (rows_ - 1)) / rows_;
            if (axh < 0) {
                not_applied_ = true;
                return;
            }
            np[5] = v / axh;
        }
        sp_ = np;
        place();
    }
    // a panel's axes as tight_layout sees them (_get_tightbbox_for_layout_only: the axis names and the title one
    // pixel across)
    QRectF layout_box(const Panel& P) const {
        QRectF bb = P.ax;
        if (!P.p) return bb;
        if (P.tl > 0 && !P.xt.empty()) bb |= QRectF(P.ax.left(), P.ax.bottom(), P.ax.width(), P.tl);
        if (P.tl > 0 && !P.yt.empty()) bb |= QRectF(P.ax.left() - P.tl, P.ax.top(), P.tl, P.ax.height());
        for (size_t i = 0; i < P.texts.size(); i++) {
            const QRectF r = P.texts[i].box;
            if (r.isEmpty()) continue;
            if (int(i) == P.xname_i) bb |= QRectF(r.center().x() - px1() / 2, r.top(), px1(), r.height());
            else if (int(i) == P.title_i) bb |= QRectF(r.center().x() - px1() / 2, r.top(), px1(), r.height());
            else if (int(i) == P.yname_i) bb |= QRectF(r.left(), r.center().y() - px1() / 2, r.width(), px1());
            else bb |= r;
        }
        if (P.label && !P.label->box.isEmpty()) bb |= P.label->box;
        return bb;
    }

    // the figure's tight box (points): every axes with its ticks and texts, the colour bars, the title
    QRectF tight() const {
        QRectF bb;
        for (const auto& P : panels_) {
            bb |= P.ax;
            if (!P.p) continue;
            if (P.tl > 0 && !P.xt.empty()) bb |= QRectF(P.ax.left(), P.ax.bottom(), P.ax.width(), P.tl);
            if (P.tl > 0 && !P.yt.empty()) bb |= QRectF(P.ax.left() - P.tl, P.ax.top(), P.tl, P.ax.height());
            for (const auto& t : P.texts)
                if (!t.box.isEmpty()) bb |= t.box;
            if (P.label && !P.label->box.isEmpty()) bb |= P.label->box;
        }
        for (const auto& B : bars_) {
            bb |= B.cax;
            for (const auto& t : B.texts)
                if (!t.box.isEmpty()) bb |= t.box;
        }
        if (sup_ && !sup_->box.isEmpty()) bb |= sup_->box;
        return bb;
    }

    void set_size(double w, double h) {
        W_ = w;
        H_ = h;
        place();
    }
    // figsave.fit_width (a figure laid out by tight_layout lays out again at each size)
    void fit_width() {
        const double w = num(o_, "width", 0);
        if (!(w > 0)) return;
        const double target = str(o_, "width_unit", "in") == "in" ? w : w / dpi_;
        target_in_ = target;
        double Wi = W_ / 72, Hi = H_ / 72;
        check_pixels(target, Hi * target / Wi, dpi_);
        if (bare_) {
            const double eps = 1e-3 / dpi_;
            set_size((target + eps) * 72, (Hi * target / Wi + eps) * 72);
            return;
        }
        fitted_ = true;
        wrap_ = true;                            // (a long title wraps rather than widening the figure)
        place();
        const double pad = str(o_, "margins") == "pad" ? num(o_, "pad", 0.1) : 0.1;
        std::vector<std::pair<double, std::pair<double, double>>> rounds;
        std::optional<std::pair<double, double>> last;
        bool done = false;
        for (int r = 0; r < 8; r++) {
            check_pixels(W_ / 72, H_ / 72, dpi_);
            if (!tile_) tight_layout();
            const double have = tight().width() / 72 + 2 * pad;
            Wi = W_ / 72;
            Hi = H_ / 72;
            rounds.push_back({have, {Wi, Hi}});
            if (std::abs(have - target) * dpi_ < 0.5) {
                done = true;
                break;
            }
            double slope = 1.0;
            if (last && std::abs(Wi - last->first) > 1e-9) {
                const double s = (have - last->second) / (Wi - last->first);
                if (s >= 0.1 && s <= 2.0) slope = s;
            }
            last = std::make_pair(Wi, have);
            const double f = std::max(0.1, (Wi + (target - have) / slope) / Wi);
            set_size(Wi * f * 72, Hi * f * 72);
        }
        if (!done) {
            std::optional<std::pair<double, std::pair<double, double>>> pick;
            for (const auto& r : rounds)
                if (r.first <= target + 0.5 / dpi_ && (!pick || r.first > pick->first)) pick = r;
            if (!pick) pick = *std::min_element(rounds.begin(), rounds.end());
            set_size(pick->second.first * 72, pick->second.second * 72);
        }
        check_pixels(W_ / 72, H_ / 72, dpi_);
        if (!tile_) tight_layout();
    }
    // figsave.match_dpi
    double match_dpi() {
        std::vector<double> px(panels_.size(), 0.0);
        for (size_t i = 0; i < panels_.size(); i++)
            if (panels_[i].p) {
                const Npy n = read_npy((fs::path(folder_) / str(*panels_[i].p, "values")).string());
                px[i] = n.shape.size() == 2 ? double(n.shape[1]) : 1.0;
            }
        auto need = [&](double& which) {
            double best = 0;
            which = 0;
            for (size_t i = 0; i < panels_.size(); i++) {
                const double w_in = panels_[i].ax.width() / 72;
                if (panels_[i].p && w_in > 0 && px[i] / w_in > best) best = px[i] / w_in, which = px[i];
            }
            return best;
        };
        auto exact = [](double b, double p) { return b > 0 && std::abs(p * (1.0 - kDpiMinF / b)) < 0.02; };
        double p = 0, best = need(p);
        // (a hair more: a borderless picture must not lose its last pixel to a rounding)
        if (best >= kDpiMinF || best <= 0) return std::clamp(best * (1.0 + 1e-6), kDpiMinF, kDpiMaxF);
        for (int r = 0; r < 8; r++) {
            const double f = best / kDpiMinF;
            set_size(W_ * f, H_ * f);
            best = need(p);
            if (tile_) break;
            not_applied_ = false;
            tight_layout();
            best = need(p);
            if (not_applied_ || exact(best, p)) break;
        }
        if (!exact(best, p)) {
            const double f = best / kDpiMinF;
            set_size(W_ * f, H_ * f);
        }
        const double eps = 1e-3 / kDpiMinF * 72;
        set_size(W_ + eps, H_ + eps);
        return kDpiMinF;
    }

    OverlayOpts overlay_opts() const {
        OverlayOpts oo;
        oo.arrows = false;
        oo.critical = false;
        oo.voids = flag(o_, "voids", true);
        oo.serif = serif_;
        oo.size = 5.0 * s_;
        return oo;
    }
    Scene scene(const Panel& P) const {
        Scene s = Overlays(obj(*P.p, "overlay"), P.um, DMap{P.e[0], P.e[1], P.e[2], P.e[3], P.ax}, P.ax, overlay_opts()).build();
        s.over_vectors([this, &P](QPainter& g, const QRectF&) { draw_frame(g, P); });
        return s;
    }
    // the nested zoom's squares (on their panel, clipped to it) and the lines between the panels, with a white halo
    struct Link {
        int a = 0, b = 0;
        std::array<double, 4> sq{};
        std::string side;
    };
    std::vector<Link> links() const {
        std::vector<Link> out;
        if (!zoom_) return out;
        const json::object* z = obj(b_, "zoom");
        const json::array* ps = z ? arr(*z, "pairs") : nullptr;
        if (!ps) return out;
        for (const auto& pv : *ps) {
            if (!pv.is_array() || pv.as_array().size() < 4) continue;
            const auto& a = pv.as_array();
            Link l;
            l.a = int(num(a[0]));
            l.b = int(num(a[1]));
            const auto sq = nums(a[2]);
            if (sq.size() < 4 || !a[3].is_string()) continue;
            l.sq = {sq[0], sq[1], sq[2], sq[3]};
            l.side = std::string(a[3].as_string());
            if (l.a < 0 || l.b < 0 || size_t(l.a) >= panels_.size() || size_t(l.b) >= panels_.size()) continue;
            out.push_back(l);
        }
        return out;
    }
    static QPointF at_frac(const QRectF& ax, double fx, double fy) { return {ax.left() + fx * ax.width(), ax.bottom() - fy * ax.height()}; }
    void draw_square(QPainter& g, const Link& l) const {
        const double lw = 1.0 * s_;
        const QRectF& ax = panels_[size_t(l.a)].ax;
        const QRectF r = QRectF(at_frac(ax, l.sq[0], l.sq[3]), at_frac(ax, l.sq[1], l.sq[2]));
        g.save();
        g.setClipRect(ax);
        g.setBrush(Qt::NoBrush);
        g.setPen(QPen(QColor::fromRgbF(1, 1, 1, 0.85f), 2.6 * lw, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin));
        snap_rect(g, r);
        g.setPen(QPen(Qt::black, lw, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin));
        snap_rect(g, r);
        g.restore();
    }
    void draw_lines(QPainter& g, const Link& l) const {
        const double lw = 1.0 * s_;
        const QRectF &axa = panels_[size_t(l.a)].ax, &axb = panels_[size_t(l.b)].ax;
        const double x0 = l.sq[0], x1 = l.sq[1], y0 = l.sq[2], y1 = l.sq[3];
        std::vector<std::pair<QPointF, QPointF>> ends;            // explore_grid.zoom_lines
        auto add = [&](double ax_, double ay, double bx, double by) { ends.push_back({at_frac(axa, ax_, ay), at_frac(axb, bx, by)}); };
        if (l.side == "right") add(x1, y1, 0, 1), add(x1, y0, 0, 0);
        else if (l.side == "left") add(x0, y1, 1, 1), add(x0, y0, 1, 0);
        else if (l.side == "below") add(x0, y0, 0, 1), add(x1, y0, 1, 1);
        else if (l.side == "above") add(x0, y1, 0, 0), add(x1, y1, 1, 0);
        for (const auto& [p, q] : ends) {
            g.setPen(QPen(QColor::fromRgbF(1, 1, 1, 0.85f), 2.6 * lw, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
            s_line(g, p, q);
            g.setPen(QPen(Qt::black, lw, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
            s_line(g, p, q);
        }
    }
    void draw_marks(QPainter& g, const Bar& B) const {          // mark_levels
        const Panel& P = panels_[size_t(B.panel)];
        const json::object* ov = obj(*P.p, "overlay");
        const json::array* cs = ov ? arr(*ov, "contours") : nullptr;
        if (!cs) return;
        const double lo = B.lo, hi = B.hi;
        g.save();
        g.setClipRect(B.cax);
        for (const auto& cv : *cs) {
            if (!cv.is_object()) continue;
            const auto& c = cv.as_object();
            const json::value* lv = c.if_contains("level");
            if (!lv || lv->is_null()) continue;
            const double l = num(*lv);
            if (!(lo < l && l < hi) || !any(&c, "lines")) continue;
            const double span = (B.hi > B.lo ? B.hi : B.lo + 1.0) - B.lo;
            const double y = B.cax.bottom() - (l - B.lo) / span * B.cax.height();
            g.setPen(QPen(colour(c.at("colour")), num(c, "width", 1.0), Qt::SolidLine, Qt::FlatCap));
            snap_line(g, QPointF(B.cax.left(), y), QPointF(B.cax.right(), y));
        }
        g.restore();
    }
    // everything but the maps and their overlays (points)
    void draw_axes_rest(QPainter& g, const Panel& P) const {
        const QPen line(Qt::black, kSpineW, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin);
        g.setPen(line);
        g.setBrush(Qt::NoBrush);
        if (P.tl > 0) {
            for (double x : P.xt) tick_mark(g, QPointF(x, P.ax.bottom()), QPointF(0, P.tl));
            for (double y : P.yt) tick_mark(g, QPointF(P.ax.left(), y), QPointF(-P.tl, 0));
        }
        for (const auto& t : P.texts) draw_laid(g, t);
    }
    void draw_label(QPainter& g, const Panel& P) const {
        if (!P.label || P.label->lines.empty() || P.label->frame.width() <= 0) return;
        g.save();
        g.setPen(Qt::NoPen);
        g.setBrush(QColor::fromRgbF(0, 0, 0, 0.45f));
        g.drawRect(P.label->frame.adjusted(-2, -2, 2, 2));
        g.restore();
        draw_laid(g, *P.label, Qt::white);
    }
    void draw_bar(QPainter& g, const Bar& B) const {
        const Panel& P = panels_[size_t(B.panel)];
        QImage bar(1, 256, QImage::Format_RGB888);
        const auto t = lut_of(*P.p);
        for (int i = 0; i < 256; i++) std::memcpy(bar.scanLine(255 - i), t.data() + 3 * i, 3);
        g.save();
        g.setRenderHint(QPainter::SmoothPixmapTransform, false);
        g.drawImage(B.cax, bar);
        g.restore();
        draw_marks(g, B);
        const QPen line(Qt::black, kSpineW, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin);
        g.setPen(line);
        g.setBrush(Qt::NoBrush);
        snap_rect(g, B.cax);
        for (double y : B.ct) tick_mark(g, QPointF(B.cax.right(), y), QPointF(kTickLen, 0));
        for (const auto& tx : B.texts) draw_laid(g, tx);
    }
    // (resampled as a single map's: cell by cell for classes and "match the data", else as imshow does by itself)
    void draw_map(QPainter& g, const Panel& P, double ppt) const {
        const bool nearest = flag(o_, "match_data", false) || explore::named_colours(str(*P.p, "cmap")) ||
                             auto_nearest(g, P.img, P.ax, ppt);
        draw_axes_image(g, P.img, P.ax, P.ax, nearest, ppt);
    }
    void draw_frame(QPainter& g, const Panel& P) const {
        if (!P.frame) return;
        g.setBrush(Qt::NoBrush);
        g.setPen(QPen(Qt::black, kSpineW, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin));
        snap_rect(g, P.ax);
    }

    void raster(const std::string& out, const QRectF& crop, double dpi) {
        const double ppt = dpi / 72;
        const int Wp = std::max(1, int(crop.width() / 72 * dpi)), Hp = std::max(1, int(crop.height() / 72 * dpi));
        const bool transparent = flag(o_, "transparent", false);
        QImage img(Wp, Hp, transparent ? QImage::Format_ARGB32_Premultiplied : QImage::Format_RGB32);
        img.fill(transparent ? QColor(Qt::transparent) : QColor(Qt::white));
        img.setDotsPerMeterX(int(std::lround(72 / 0.0254)));
        img.setDotsPerMeterY(int(std::lround(72 / 0.0254)));
        const QPointF origin(-crop.left() * ppt, Hp - crop.bottom() * ppt);
        const auto ls = links();
        {
            QPainter g(&img);
            g.setRenderHint(QPainter::Antialiasing);
            g.setRenderHint(QPainter::TextAntialiasing);
            for (const auto& P : panels_) {
                if (!P.p) continue;
                g.resetTransform();
                g.translate(origin);
                g.scale(ppt, ppt);
                draw_map(g, P, ppt);
                draw_frame(g, P);
                const Scene sc = scene(P);
                QRect where;
                const QImage layer = overlay_picture(sc, P.ax, ppt, origin, where);
                g.resetTransform();
                g.drawImage(where.topLeft(), layer);
                g.translate(origin);
                g.scale(ppt, ppt);
                draw_label(g, P);
                for (const auto& l : ls)
                    if (&panels_[size_t(l.a)] == &P) draw_square(g, l);
                draw_axes_rest(g, P);
            }
            g.resetTransform();
            g.translate(origin);
            g.scale(ppt, ppt);
            for (const auto& B : bars_) draw_bar(g, B);
            if (sup_) draw_laid(g, *sup_);
            for (const auto& l : ls) draw_lines(g, l);
        }
        lap("draw");
        write_raster(img, out, fmt_, dpi);
        lap("write");
    }

    void vector_body(QPainter& g, const QRectF& crop, double dpi) const {
        g.setRenderHint(QPainter::Antialiasing);
        g.translate(-crop.left(), -crop.top());
        if (!flag(o_, "transparent", false)) g.fillRect(crop, Qt::white);
        const auto ls = links();
        for (const auto& P : panels_) {
            if (!P.p) continue;
            draw_map(g, P, dpi / 72);
            draw_frame(g, P);
            g.save();
            g.setClipRect(P.ax);
            scene(P).draw(g, P.ax);
            g.restore();
            draw_label(g, P);
            for (const auto& l : ls)
                if (&panels_[size_t(l.a)] == &P) draw_square(g, l);
            draw_axes_rest(g, P);
        }
        for (const auto& B : bars_) draw_bar(g, B);
        if (sup_) draw_laid(g, *sup_);
        for (const auto& l : ls) draw_lines(g, l);
    }
    void vector(const std::string& out, const QRectF& crop, double dpi) {
        if (fmt_ == "pdf") {
            write_pdf(out, crop.size(), [&](QPainter& g) {
                g.setRenderHint(QPainter::LosslessImageRendering);
                vector_body(g, crop, dpi);
            });
        } else if (fmt_ == "svg") {
            write_svg(out, crop.size(), [&](QPainter& g) { vector_body(g, crop, dpi); });
        } else {
            throw Unsupported("format " + fmt_);
        }
    }

    std::string folder_;
    const json::object& b_;
    json::object o_;
    std::string fmt_, unit_, note_, title_;
    int rows_ = 1, cols_ = 1;
    bool merged_ = false, zoom_ = false, serif_ = false, bare_ = false, bars_on_ = true, tile_ = false, fitted_ = false,
         not_applied_ = false, wrap_ = false;
    double s_ = 1, dpi_ = 200, W_ = 0, H_ = 0, target_in_ = 0;
    double pw_ = 4.2, ph_ = 4.2, ml_ = 0, mr_ = 0, mb_ = 0, mt_ = 0, gap_ = 0;
    double gl_ = 0, gr_ = 1, gb_ = 0, gt_ = 1, cbx_ = 0, cbw_ = 0, barsgap_ = 0, sup_y_ = 0.995;
    std::array<double, 6> sp_{0.125, 0.9, 0.11, 0.88, 0.2, 0.2};     // left right bottom top wspace hspace (rc)
    std::vector<Panel> panels_;
    std::vector<Bar> bars_;
    std::optional<Laid> sup_;
};

// the figure grid at full resolution (plot_explore_figure.grid_file's pixels): the panels' picture, its contour lines,
// each panel's voids clipped to its tile and the nested zoom's squares and lines, drawn at 100 dpi (in a PDF or an SVG
// as vectors over the picture)
void grid_pixels(const std::string& folder, const json::object& b, const json::object& opts, const std::string& fmt,
                 const std::string& out) {
    const bool vec = fmt == "pdf" || fmt == "svg";
    if (fmt != "png" && fmt != "tiff" && !vec) throw Unsupported("a full-resolution " + fmt);
    const Npy rgb = read_npy((fs::path(folder) / str(b, "rgb", "rgb.npy")).string());
    if (rgb.descr == "<f8" || rgb.shape.size() != 3 || rgb.shape[2] != 3) throw Unsupported("colours of another kind");
    const int ih = int(rgb.shape[0]), iw = int(rgb.shape[1]);
    QImage img = QImage(reinterpret_cast<const uchar*>(rgb.data.data()), iw, ih, iw * 3, QImage::Format_RGB888).copy();
    json::object ov;                                 // the panels' vectors and contour lines
    if (any(&b, "pixel_vectors")) ov["vectors"] = b.at("pixel_vectors");
    if (any(&b, "pixel_contours")) ov["contours"] = b.at("pixel_contours");
    const bool lines = !ov.empty();
    const json::object* pv = flag(opts, "voids", true) ? obj(b, "pixel_voids") : nullptr;
    const json::object* links = obj(b, "pixel_links");
    if (!lines && !(pv && !pv->empty()) && !(links && !links->empty())) {
        if (vec) pixels_vector(img, fmt, out, nullptr);
        else write_raster(img, out, fmt, kFullDpi);
        return;
    }
    const double ppt = kFullDpi / 72;
    const QRectF axes(0, 0, iw / ppt, ih / ppt);
    std::optional<Scene> contours;
    if (lines) {
        OverlayOpts oo;
        oo.arrows = oo.voids = oo.critical = false;
        contours = Overlays(&ov, UnitMap{}, DMap{0, double(iw), double(ih), 0, axes}, axes, oo).build();
    }
    // the voids, squares and lines in picture pixels (y down); 'snapped': Agg's pixel snapping of straight lines
    auto marks = [&](QPainter& g, bool snapped) {
        g.setRenderHint(QPainter::Antialiasing);
        const QRectF all(0, 0, iw, ih);
        if (pv) {                                      // draw_pixel_voids
            auto clip_of = [&](const json::value& v) {
                const auto c = nums(v);
                return c.size() >= 4 ? QRectF(c[0], c[1], c[2], c[3]).intersected(all) : all;
            };
            if (const json::array* rs = arr(*pv, "rings"))
                for (const auto& rv : *rs) {
                    if (!rv.is_array() || rv.as_array().size() < 7) continue;
                    const auto& r = rv.as_array();
                    const double x = num(r[0]), y = num(r[1]), rx = num(r[2]), ry = num(r[3]), a = num(r[4]);
                    const bool dashed = truthy(&r[5]), dark = r.size() > 8 && truthy(&r[8]);
                    const double width = r.size() > 7 ? num(r[7]) : 1;
                    g.save();
                    g.setClipRect(clip_of(r[6]), Qt::IntersectClip);
                    g.translate(x, y);
                    g.rotate(-a);
                    for (int pass = 0; pass < 2; pass++) {
                        QPen pen(pass ? QColor(dark ? Qt::black : Qt::white) : grey(dark ? 1 : 0, 0.65), (0.7 * width + (pass ? 0 : 0.9)) * ppt, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin);
                        if (dashed) pen.setDashPattern({4, 3});
                        g.setPen(pen);
                        g.setBrush(Qt::NoBrush);
                        s_ellipse(g, QPointF(0, 0), rx, ry);
                    }
                    g.restore();
                }
            if (const json::array* ms = arr(*pv, "marks"))
                for (const auto& mv : *ms) {
                    if (!mv.is_array() || mv.as_array().size() < 4) continue;
                    const auto& m = mv.as_array();
                    const QPainterPath o = marker_path('o', kMarkPt * ppt);
                    const QPointF at(num(m[0]), num(m[1]));
                    g.save();
                    g.setClipRect(clip_of(m[3]), Qt::IntersectClip);
                    g.setBrush(truthy(&m[2]) ? QBrush(Qt::white) : QBrush());
                    g.setPen(QPen(grey(0, 0.65), 1.6 * ppt));
                    draw_marker(g, at, o, false);
                    g.setPen(QPen(Qt::white, 0.7 * ppt));
                    draw_marker(g, at, o, false);
                    g.restore();
                }
        }
        if (links) {                                   // draw_pixel_links
            const double lw = num(*links, "lw", 1.0) * ppt;
            const QColor halo = QColor::fromRgbF(1, 1, 1, 0.85f);
            // Agg's snapping of a path of straight horizontal and vertical pieces: each corner to a pixel's centre (an
            // odd line width) or edge (even) in the device's pixels, y down (write_pixels' figure is (W + 1e-3) x
            // (H + 1e-3) pixels with the picture filling it, put at its top). A PDF or an SVG: not snapped.
            auto snap = [&](QPointF q, double w) {
                if (!snapped) return q;
                const double s = snap_of(w);
                const double x = q.x() * (iw + 1e-3) / iw, y = ih - (ih - q.y()) * (ih + 1e-3) / ih;
                return QPointF(std::floor(x + 0.5) + s, std::floor(y + 0.5) + s);
            };
            g.setBrush(Qt::NoBrush);
            if (const json::array* rs = arr(*links, "rects"))
                for (const auto& rv : *rs) {
                    const auto r = nums(rv);
                    if (r.size() < 4) continue;
                    for (int pass = 0; pass < 2; pass++) {
                        const double w = pass ? lw : 2.6 * lw;
                        g.setPen(QPen(pass ? QColor(Qt::black) : halo, w, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin));
                        s_rect(g, QRectF(snap({r[0], r[1]}, w), snap({r[2], r[3]}, w)));
                    }
                }
            if (const json::array* ls = arr(*links, "lines"))
                for (const auto& lv : *ls) {
                    const auto l = nums(lv);
                    if (l.size() < 4) continue;
                    const bool straight = l[0] == l[2] || l[1] == l[3];
                    for (int pass = 0; pass < 2; pass++) {
                        const double w = pass ? lw : 2.6 * lw;
                        g.setPen(QPen(pass ? QColor(Qt::black) : halo, w, Qt::SolidLine, Qt::FlatCap, Qt::RoundJoin));
                        QPointF a(l[0], l[1]), b(l[2], l[3]);
                        if (straight) a = snap(a, w), b = snap(b, w);
                        s_line(g, a, b);
                    }
                }
        }
    };
    if (vec) {
        pixels_vector(img, fmt, out, [&](QPainter& g, const QRectF&, bool) {
            g.save();
            g.setClipRect(axes);
            if (contours) contours->draw(g, axes);
            g.scale(72 / kFullDpi, 72 / kFullDpi);
            marks(g, false);
            g.restore();
        });
        return;
    }
    img = img.convertToFormat(QImage::Format_RGB32);
    if (contours) {
        QRect where;
        const QImage layer = overlay_picture(*contours, axes, ppt, QPointF(0, 0), where);
        QPainter g(&img);
        g.drawImage(where.topLeft(), layer);
    }
    {
        QPainter g(&img);
        marks(g, true);
    }
    write_raster(img, out, fmt, kFullDpi);
}

}  // namespace

// ------------------------------------------------------------------------------------------------ the entry
bool native_figures_on() {
    const char* e = std::getenv("LAMINA_NATIVE_FIGURES");   // on unless "0" (then the Python script draws every save)
    return !(e && std::string(e) == "0");
}

void prepare_native_fonts() { find_fonts(); }

bool save_png(const QImage& img, const std::string& path) {
    try {
        write_png(img, path, img.dotsPerMeterX() * 0.0254);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

NativeResult draw_native(const std::string& folder, const std::string& out, const json::object* figure) {
    NativeResult r;
    // LAMINA_NATIVE_TIMES=1: each step's seconds on stderr
    const bool times = std::getenv("LAMINA_NATIVE_TIMES") != nullptr;
    auto t0 = std::chrono::steady_clock::now();
    std::string said;
    if (times)
        g_lap = [&](const char* what) {
            const auto t = std::chrono::steady_clock::now();
            char b[64];
            std::snprintf(b, sizeof b, " %s %.3f", what, std::chrono::duration<double>(t - t0).count());
            said += b;
            t0 = t;
        };
    try {
        find_fonts();
        lap("fonts");
        json::value bv;
        if (!figure) {
            std::ifstream f(fs::path(folder) / "figure.json", std::ios::binary);
            if (!f) throw std::runtime_error("cannot read the figure's data in " + folder);
            const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            boost::system::error_code ec;
            bv = json::parse(text, ec);
            if (ec || !bv.is_object()) throw std::runtime_error("unreadable figure data: " + ec.message());
        }
        const json::object& b = figure ? *figure : bv.as_object();
        const json::object opts = options(b.contains("options") ? b.at("options") : json::object());
        const std::string fmt = format_of(out, str(opts, "format", "png"));
        lap("json");
        if (std::getenv("LAMINA_TEST_NATIVE_UNSUPPORTED")) throw Unsupported("(test)");   // tests: the script's turn
        if ((fmt == "tiff") && !tiff_ok()) throw Unsupported("TIFF (no Qt TIFF writer)");
        if (str(b, "kind") == "grid") {
            if (writes_pixels(opts)) {
                grid_pixels(folder, b, opts, fmt, out);
                lap("pixels");
            } else {
                GridFigure gfig(folder, b, opts, fmt);
                lap("build");
                gfig.save(out);
                lap("save");
                r.note = gfig.note();
            }
        } else if (writes_pixels(opts)) {
            full_pixels(folder, b, opts, fmt, out);
            if (b.contains("phase")) r.note = kMapAlone;
            lap("pixels");
        } else {
            MapFigure m(folder, b, opts, fmt);
            lap("build");
            m.save(out);
            lap("save");
            r.note = m.note();
        }
        r.status = NativeResult::Status::written;
        r.text = out;
    } catch (const Unsupported& e) {
        r.status = NativeResult::Status::unsupported;
        r.text = e.what();
    } catch (const TooLargeError& e) {
        r.status = NativeResult::Status::too_large;
        r.text = e.what();
    } catch (const std::exception& e) {
        r.status = NativeResult::Status::failed;
        r.text = e.what();
    }
    if (times) std::fprintf(stderr, "native figure:%s\n", said.c_str());
    g_lap = nullptr;
    return r;
}

}  // namespace lamina::app::save
