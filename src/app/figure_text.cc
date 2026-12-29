#include "figure_text.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <string>

#include <QByteArray>
#include <QChar>
#include <QFontDatabase>
#include <QFontMetricsF>
#include <QList>
#include <QPaintEngine>
#include <QPainterPath>
#include <QRawFont>
#include <QStringList>
#include <QTransform>

#include "../analysis/jobs/jobs.h"
#include "../analysis/base/proc.h"
#include "text.h"
#include "../env_knobs.h"

namespace lamina::app::save::drawing {

namespace fs = std::filesystem;

namespace {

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

}  // namespace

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

bool in_view(double v, double a, double b) {
    if (a > b) std::swap(a, b);
    const double tol = 1e-10 * std::max(std::abs(b - a), 1e-300);
    return v >= a - tol && v <= b + tol;
}

int nbins_for(double length_pt, double size_pt, bool x_axis) {
    const double size = size_pt * (x_axis ? 3.0 : 2.0);
    const int space = size > 0 ? int(std::floor(length_pt / size)) : 9;
    return std::clamp(space, 1, 9);
}

namespace {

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

}  // namespace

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

namespace {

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
    if (const char* e = Env::value("LAMINA_FIGURE_FONTS")) d.emplace_back(e);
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

}  // namespace

QFont make_font(double pt, bool serif) {
    QFont f(serif ? g_serif : g_sans);
    f.setPointSizeF(pt);
    f.setHintingPreference(QFont::PreferNoHinting);
    f.setStyleHint(serif ? QFont::Serif : QFont::SansSerif);
    return f;
}

namespace {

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

}  // namespace

void find_fonts() {
    std::lock_guard<std::mutex> lock(g_font_mutex);
    if (g_fonts_found) return;
    g_sans = load_family("DejaVu Sans", "DejaVuSans.ttf", QFontDatabase::systemFont(QFontDatabase::GeneralFont).family());
    g_serif = load_family("DejaVu Serif", "DejaVuSerif.ttf", QStringLiteral("Times New Roman"));
    g_vm[0] = font_vmetrics(false);
    g_vm[1] = font_vmetrics(true);
    g_fonts_found = true;
}

namespace {

thread_local double g_text_k = 0;           // (TextDpi)

}  // namespace

TextDpi::TextDpi(double dpi) : was_(g_text_k) { set(dpi); }
TextDpi::~TextDpi() { g_text_k = was_; }
void TextDpi::set(double dpi) { g_text_k = dpi / 72; }
double TextDpi::per_point() { return g_text_k; }

const QImage& device72() {
    static thread_local QImage dev = [] {
        QImage i(1, 1, QImage::Format_RGB32);
        i.setDotsPerMeterX(int(std::lround(72 / 0.0254)));
        i.setDotsPerMeterY(int(std::lround(72 / 0.0254)));
        return i;
    }();
    return dev;
}

TM measure(const QString& s, double pt, bool serif, bool multi) {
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

QRectF text_box(const QPointF& base, const TM& t, double angle) {
    QTransform tr;
    tr.translate(base.x(), base.y());
    tr.rotate(-angle);
    return tr.mapRect(QRectF(0, -(t.h - t.d), t.w, t.h));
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

Laid lay_out(const QString& text, double pt, bool serif, const QPointF& at, char ha, char va, double angle,
             bool anchor) {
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

void draw_laid(QPainter& g, const Laid& L, const QColor& colour) {
    const QFont f = make_font(L.pt, L.serif);
    g.setPen(colour);
    for (const auto& [s, b] : L.lines) text_at(g, b, L.angle, s, f);
}

TextItem item_of(const Laid& L) {
    TextItem t{L.lines.front().first, L.lines.front().second, L.angle, measure(L.lines.front().first, L.pt, L.serif)};
    return t;
}

bool meets(const QRectF& a, const QRectF& b) {
    return std::max(a.left(), b.left()) <= std::min(a.right(), b.right()) &&
           std::max(a.top(), b.top()) <= std::min(a.bottom(), b.bottom());
}

}  // namespace lamina::app::save::drawing
