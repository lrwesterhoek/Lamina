#include "figure_io.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <utility>

#include <QBuffer>
#include <QByteArray>
#include <QIODevice>
#include <QImageWriter>
#include <QList>
#include <QMarginsF>
#include <QPageLayout>
#include <QPageSize>
#include <QPdfWriter>
#include <QPointF>
#include <QRectF>
#include <QSize>
#include <QString>
#ifdef LAMINA_HAVE_QTSVG
#include <QSvgGenerator>
#endif

#include <zlib.h>

#include "text.h"

namespace lamina::app::save::drawing {

namespace fs = std::filesystem;
namespace json = boost::json;

double num(const json::value& v, double d) {             // (in a list a true counts as 1)
    if (v.is_double()) return v.as_double();
    if (v.is_int64()) return double(v.as_int64());
    if (v.is_uint64()) return double(v.as_uint64());
    if (v.is_bool()) return v.as_bool() ? 1.0 : 0.0;
    return d;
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

bool any(const json::object* o, const char* k) {
    return o && truthy(o->if_contains(k));
}

std::vector<double> nums(const json::value& v) {
    std::vector<double> out;
    if (v.is_array())
        for (const auto& x : v.as_array()) out.push_back(num(x));
    return out;
}

QColor colour(const json::value& v, double alpha) {
    const auto c = nums(v);
    if (c.size() < 3) return QColor(Qt::white);
    const double a = alpha >= 0 ? alpha : (c.size() > 3 ? c[3] : 1.0);
    auto cl = [](double x) { return float(std::clamp(x, 0.0, 1.0)); };
    return QColor::fromRgbF(cl(c[0]), cl(c[1]), cl(c[2]), cl(a));
}

QColor grey(double v, double a) { return QColor::fromRgbF(float(v), float(v), float(v), float(a)); }

int n_threads() {
    const unsigned h = std::thread::hardware_concurrency();
    return std::clamp(int(h ? h : 4), 1, 16);
}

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
    if (h.find("'fortran_order': True") != std::string::npos) throw std::runtime_error("a Fortran-order .npy: " + path);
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
    else throw std::runtime_error("a .npy of " + n.descr + ": " + path);
    n.data.resize(total * item);
    f.read(n.data.data(), std::streamsize(n.data.size()));
    if (!f) throw std::runtime_error("short .npy file: " + path);
    return n;
}

namespace {

// PNG: rows in chunks deflated side by side (pigz's way: each chunk ends on a byte with a sync flush, the last one
// ends the stream, the Adler-32 sums combined), each row with the adaptive filter of least absolute sum (libpng's);
// zlib level 3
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

}  // namespace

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
    w.setCompression(1);                                             // LZW
    if (!w.write(img.hasAlphaChannel() ? img.convertToFormat(QImage::Format_ARGB32) : img.convertToFormat(QImage::Format_RGB32)))
        throw std::runtime_error("cannot write " + path + ": " + w.errorString().toStdString());
}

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
    throw std::runtime_error("this app cannot write SVG: choose PDF or PNG");
#endif
}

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

}  // namespace lamina::app::save::drawing
