// Many antialiased strokes at once: see stroke_fill.h.
#include "stroke_fill.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <thread>

#include <QPainterPath>
#include <QPainterPathStroker>

namespace lamina::app {

namespace {

constexpr int kOne = 256;                // a pixel in the outline's units

struct FixedPoint {
    int32_t x = 0, y = 0;                // 1/256 device pixel
    bool operator==(const FixedPoint&) const = default;
};

// a part of one set's outlines: closed contours, and the rows they reach
struct Outline {
    std::vector<FixedPoint> pts;
    std::vector<uint32_t> ends;
    std::vector<std::array<int32_t, 2>> rows;    // each contour's lowest and highest y
    std::vector<uint32_t> paints;                // where the contours painted together end in 'ends'
    int32_t y0 = INT32_MAX, y1 = INT32_MIN;
};

FixedPoint fixed(const QPointF& p) {
    // (a whole number of 1/64 first, as Qt hands its outlines to the rasterizer)
    return {qRound(p.x() * 64) * (kOne / 64), qRound(p.y() * 64) * (kOne / 64)};
}

struct Cubic {
    double x[4], y[4];
};

// a Bezier curve as line pieces, by halving until it is flat to 'threshold' (Qt's QBezier::addToPolygon, the same points)
template <class Add>
void flatten(const Cubic& curve, double threshold, Add&& add) {
    Cubic stack[10];
    int levels[10];
    stack[0] = curve, levels[0] = 9;
    for (int top = 0; top >= 0;) {
        Cubic& b = stack[top];
        const double dx = b.x[3] - b.x[0], dy = b.y[3] - b.y[0];
        double l = std::fabs(dx) + std::fabs(dy), d;
        if (l > 1.) {
            d = std::fabs(dx * (b.y[0] - b.y[1]) - dy * (b.x[0] - b.x[1])) +
                std::fabs(dx * (b.y[0] - b.y[2]) - dy * (b.x[0] - b.x[2]));
        } else {
            d = std::fabs(b.x[0] - b.x[1]) + std::fabs(b.y[0] - b.y[1]) + std::fabs(b.x[0] - b.x[2]) +
                std::fabs(b.y[0] - b.y[2]);
            l = 1.;
        }
        if (d < threshold * l || levels[top] == 0) {
            add(b.x[3], b.y[3]);
            --top;
            continue;
        }
        Cubic first, second;
        auto halve = [](const double* p, double* f, double* s) {
            const double m01 = (p[0] + p[1]) * .5, m12 = (p[1] + p[2]) * .5, m23 = (p[2] + p[3]) * .5;
            const double a = (m01 + m12) * .5, c = (m12 + m23) * .5, m = (a + c) * .5;
            f[0] = p[0], f[1] = m01, f[2] = a, f[3] = m;
            s[0] = m, s[1] = c, s[2] = m23, s[3] = p[3];
        };
        halve(b.x, first.x, second.x);
        halve(b.y, first.y, second.y);
        stack[top + 1] = first, stack[top] = second;
        levels[top + 1] = --levels[top];
        ++top;
    }
}

// lines [from, to) of a set outlined together by Qt's stroker, in device units, after what 'out' holds
void outline_together(const StrokeSet& s, size_t from, size_t to, const QTransform& tr, double threshold,
                      const QPainterPathStroker& stroker, Outline& out) {
    QPainterPath path;
    size_t i = from ? s.ends[from - 1] : 0;
    path.reserve(int(s.ends[to - 1] - i));
    for (size_t k = from; k < to; k++) {
        const size_t e = s.ends[k];
        if (i < e) path.moveTo(s.pts[i++]);
        const QPointF first = i ? s.pts[i - 1] : QPointF();
        bool moved = false;
        for (; i < e; i++) {
            QPointF p = s.pts[i];
            // (the stroker joins ends that are equal to 1 part in 10^12: these are not, and round to the same pixels)
            // (the last of several equal ones is the one that does it: the others are no piece of the line, and a line
            // that never leaves its first point is nothing to draw)
            moved = moved || p != first;
            if (s.open && moved && p == first && std::all_of(&s.pts[i], s.pts.data() + e, [&](const QPointF& q) { return q == p; })) {
                const QPointF way = p - path.currentPosition();       // (on along the line's last piece)
                p += way * (1e-10 * (1 + std::max(std::fabs(p.x()), std::fabs(p.y()))) / std::max(std::fabs(way.x()), std::fabs(way.y())));
                path.lineTo(p);
                i = e;
                break;
            }
            path.lineTo(p);
        }
    }
    const QPainterPath edge = stroker.createStroke(path);
    const int n = edge.elementCount();
    if (out.pts.empty()) out.pts.reserve(size_t(n));
    FixedPoint first, last;
    auto add = [&](const FixedPoint& p) {
        if (p == last) return;
        out.pts.push_back(p);
        last = p;
    };
    auto close = [&] {
        const uint32_t begin = out.ends.empty() ? 0 : out.ends.back();
        if (out.pts.size() <= begin) return;
        add(first);
        out.ends.push_back(uint32_t(out.pts.size()));
    };
    for (int k = 0; k < n; k++) {
        const QPainterPath::Element e = edge.elementAt(k);
        if (e.isMoveTo()) {
            close();
            first = last = fixed(tr.map(QPointF(e.x, e.y)));
            out.pts.push_back(first);
        } else if (e.isLineTo()) {
            add(fixed(tr.map(QPointF(e.x, e.y))));
        } else {
            const QPainterPath::Element p = edge.elementAt(k - 1), c = edge.elementAt(k + 1), q = edge.elementAt(k + 2);
            flatten({{p.x, e.x, c.x, q.x}, {p.y, e.y, c.y, q.y}}, threshold,
                    [&](double x, double y) { add(fixed(tr.map(QPointF(x, y)))); });
            k += 2;
        }
    }
    close();
    for (size_t c = out.rows.size(); c < out.ends.size(); c++) {
        uint32_t k = c ? out.ends[c - 1] : 0;
        int32_t lo = out.pts[k].y, hi = lo;
        for (; k < out.ends[c]; k++) lo = std::min(lo, out.pts[k].y), hi = std::max(hi, out.pts[k].y);
        out.rows.push_back({lo, hi});
        out.y0 = std::min(out.y0, lo), out.y1 = std::max(out.y1, hi);
    }
}

// Where a stroke must come to touch a pixel wanted: the parts of a line that stay out of it are not outlined (a map
// zoomed in deeply has nearly all of its lines there, each dash of them an outline)
struct Reach {
    double x0, x1, y0, y1;                       // logical coordinates
    bool line(const QPointF& a, const QPointF& b) const {
        return std::max(a.x(), b.x()) >= x0 && std::min(a.x(), b.x()) <= x1 && std::max(a.y(), b.y()) >= y0 &&
               std::min(a.y(), b.y()) <= y1;
    }
    bool holds(const QPointF& p) const { return p.x() >= x0 && p.x() <= x1 && p.y() >= y0 && p.y() <= y1; }
};
Reach reach_of(const QRect& box, const QTransform& tr, const QPen& pen) {
    const double w = pen.widthF() * (pen.joinStyle() == Qt::MiterJoin ? std::max(1.0, pen.miterLimit()) : 0.75);
    const QTransform back = tr.inverted();
    const QPointF a = back.map(QPointF(box.left() - 3, box.top() - 3)), b = back.map(QPointF(box.right() + 4, box.bottom() + 4));
    return {a.x() - w, b.x() + w, a.y() - w, b.y() + w};
}

// The runs of a line's pieces within reach, each a line of 'to' that ends out of reach (or at the line's own end):
// inside the picture its outline is the whole line's. 'phase': how far along the line each run starts, in pen widths.
void cut_line(const StrokeSet& s, const QPen& pen, size_t begin, size_t end, const Reach& reach, StrokeSet& to,
              std::vector<double>& phase) {
    const bool dashed = pen.style() != Qt::SolidLine;
    const QPointF* p = s.pts.data() + begin;
    const size_t n = end - begin, pieces = n - 1;
    // (a closed line's join at its first point is kept: its runs start after a piece out of reach)
    size_t start = 0;
    if (n > 2 && p[0] == p[n - 1] && !dashed && !s.open)
        while (start < pieces && reach.line(p[start], p[start + 1])) start++;
    const double sum = dashed ? [&] {
        double l = 0;
        for (const qreal d : pen.dashPattern()) l += d;
        return l * pen.widthF();
    }() : 0;
    double along = 0;
    bool open = false;
    for (size_t k = 0; k < pieces; k++) {
        const size_t i = (start + k) % pieces;
        if (reach.line(p[i], p[i + 1])) {
            if (!open) {
                to.end_line();
                to.pts.push_back(p[i]);
                phase.push_back(sum > 0 ? along / pen.widthF() : 0);
            }
            to.pts.push_back(p[i + 1]);
            open = true;
        } else {
            open = false;
        }
        if (sum > 0) along = std::fmod(along + std::hypot(p[i + 1].x() - p[i].x(), p[i + 1].y() - p[i].y()), sum);
    }
    to.end_line();
}

void outline_lines(const StrokeSet& s, size_t from, size_t to, const QTransform& tr, double threshold, const QRect& box,
                   Outline& out) {
    // (a pen of its own: a dashed QPen's copies share the pattern, made on first use without a guard)
    QPen pen(s.pen.color(), s.pen.widthF(), s.pen.style(), s.pen.capStyle(), s.pen.joinStyle());
    if (s.pen.style() == Qt::CustomDashLine) {
        QList<qreal> own;                        // (a list of its own, for the same reason)
        for (const qreal d : s.pen.dashPattern()) own.push_back(d);
        pen.setDashPattern(own);
        pen.setDashOffset(s.pen.dashOffset());
    }
    const QPainterPathStroker stroker(pen);
    const Reach reach = reach_of(box, tr, pen);
    auto painted = [&] { out.paints.push_back(uint32_t(out.ends.size())); };
    // lines [a, b) that never leave the reach, outlined together
    auto whole = [&](size_t a, size_t b) {
        if (a >= b) return;
        if (s.each) {
            for (size_t k = a; k < b; k++) outline_together(s, k, k + 1, tr, threshold, stroker, out), painted();
        } else {
            outline_together(s, a, b, tr, threshold, stroker, out);
        }
    };
    size_t done = from;
    for (size_t k = from; k < to; k++) {
        const size_t begin = k ? s.ends[k - 1] : 0, end = s.ends[k];
        if (std::all_of(s.pts.begin() + std::ptrdiff_t(begin), s.pts.begin() + std::ptrdiff_t(end),
                        [&](const QPointF& p) { return reach.holds(p); }))
            continue;
        whole(done, k);
        done = k + 1;
        if (end - begin < 2) continue;                 // (a point out of reach)
        StrokeSet runs;
        runs.pen = pen, runs.open = s.open;
        std::vector<double> phase;
        cut_line(s, pen, begin, end, reach, runs, phase);
        for (size_t r = 0; r < runs.ends.size(); r++) {
            QPainterPathStroker own(pen);
            if (phase[r] > 0) own.setDashOffset(pen.dashOffset() + phase[r]);
            outline_together(runs, r, r + 1, tr, threshold, phase[r] > 0 ? own : stroker, out);
        }
        if (s.each) painted();
    }
    whole(done, to);
    if (!s.each) painted();
}

// a floored quotient and its remainder
inline void div_floor(int64_t a, int64_t b, int64_t& q, int64_t& r) {
    q = a / b, r = a % b;
    if (r < 0) q--, r += b;
}

// The cells of a band of pixel rows: per pixel the outline's signed height in it ('cover') and twice the area to its
// left ('area'), and a bit for every cell touched. Column 0 stands for everything left of the band.
class Cells {
public:
    Cells(const QRect& band) : x0_(band.left()), y0_(band.top()), w_(band.width()), h_(band.height()) {
        words_ = size_t(w_ + 1 + 63) / 64;
        cell_.assign(size_t(h_) * size_t(w_ + 1), {});
        touched_.assign(size_t(h_) * words_, 0);
    }

    void line(const FixedPoint& a, const FixedPoint& b) {
        if (a.y == b.y) return;
        const int64_t ey1 = a.y >> 8, ey2 = b.y >> 8;
        if ((ey1 >= y0_ + h_ && ey2 >= y0_ + h_) || (ey1 < y0_ && ey2 < y0_)) return;
        const int64_t fy1 = a.y & 255, fy2 = b.y & 255;
        if (ey1 == ey2) {
            row(ey1, a.x, fy1, b.x, fy2);
            return;
        }
        const int64_t dx = int64_t(b.x) - a.x;
        int64_t dy = int64_t(b.y) - a.y;
        const int64_t first = dy > 0 ? kOne : 0, step = dy > 0 ? 1 : -1;
        if (dx == 0) {
            const int64_t ex = a.x >> 8, two = 2 * (a.x & 255);
            put(ex, ey1, first - fy1, two * (first - fy1));
            const int64_t whole = 2 * first - kOne;
            int64_t y = ey1 + step;
            const int64_t end = ey2;
            if (step > 0 ? y < y0_ : y > y0_ + h_ - 1) y = step > 0 ? std::min(y0_, end) : std::max(y0_ + h_ - 1, end);
            for (; y != end && in(y); y += step) put(ex, y, whole, two * whole);
            put(ex, ey2, fy2 - kOne + first, two * (fy2 - kOne + first));
            return;
        }
        int64_t p = dy > 0 ? (kOne - fy1) * dx : fy1 * dx;
        if (dy < 0) dy = -dy;
        int64_t delta, mod;
        div_floor(p, dy, delta, mod);
        int64_t x = a.x + delta, y = ey1 + step;
        row(ey1, a.x, fy1, x, first);
        if (y != ey2) {
            int64_t lift, rem;
            div_floor(kOne * dx, dy, lift, rem);
            do {
                delta = lift;
                mod += rem;
                if (mod >= dy) mod -= dy, delta++;
                row(y, x, kOne - first, x + delta, first);
                x += delta;
                y += step;
            } while (y != ey2);
        }
        row(y, x, kOne - first, b.x, fy2);
    }

    // the runs of one coverage along rows [from, to) of the picture, left to right (then their cells are empty again)
    template <class Run>
    void sweep(int64_t from, int64_t to, Run&& run) {
        for (int64_t y = std::max<int64_t>(0, from - y0_); y < std::min(h_, to - y0_); y++) {
            uint64_t* bits = touched_.data() + size_t(y) * words_;
            Cell* cells = cell_.data() + size_t(y) * size_t(w_ + 1);
            int64_t cover = 0, x = 1;            // (columns from 1: the band's own)
            for (size_t w = 0; w < words_; w++)
                while (bits[w]) {
                    const int64_t c = int64_t(w * 64) + std::countr_zero(bits[w]);
                    bits[w] &= bits[w] - 1;
                    Cell& q = cells[c];
                    if (c > x && cover != 0) span(run, x, y, cover * (kOne * 2), c - x);
                    cover += q.cover;
                    if (c > 0) span(run, c, y, cover * (kOne * 2) - q.area, 1);
                    x = c + 1;
                    q = {};
                }
            if (w_ + 1 > x && cover != 0) span(run, x, y, cover * (kOne * 2), w_ + 1 - x);
        }
    }

private:
    struct Cell {
        int32_t cover = 0, area = 0;
    };
    bool in(int64_t y) const { return y >= y0_ && y < y0_ + h_; }
    void put(int64_t ex, int64_t ey, int64_t cover, int64_t area) {
        const int64_t y = ey - y0_;
        int64_t x = ex - x0_ + 1;
        if (uint64_t(y) >= uint64_t(h_) || x > w_) return;
        if (x < 1) x = 0, area = 0;
        Cell& c = cell_[size_t(y * (w_ + 1) + x)];
        c.cover += int32_t(cover), c.area += int32_t(area);
        touched_[size_t(y) * words_ + size_t(x >> 6)] |= uint64_t(1) << (x & 63);
    }
    // the part of a line inside pixel row ey: from (x1, y1) to (x2, y2), y in the row
    void row(int64_t ey, int64_t x1, int64_t y1, int64_t x2, int64_t y2) {
        if (y1 == y2 || !in(ey)) return;
        int64_t ex1 = x1 >> 8;
        const int64_t ex2 = x2 >> 8;
        int64_t fx1 = x1 & 255;
        const int64_t fx2 = x2 & 255;
        if (ex1 != ex2) {
            int64_t dx = x2 - x1, p, first, step;
            const int64_t dy = y2 - y1;
            if (dx > 0) p = (kOne - fx1) * dy, first = kOne, step = 1;
            else p = fx1 * dy, first = 0, step = -1, dx = -dx;
            int64_t delta, mod;
            div_floor(p, dx, delta, mod);
            put(ex1, ey, delta, (fx1 + first) * delta);
            y1 += delta;
            ex1 += step;
            if (ex1 != ex2) {
                int64_t lift, rem;
                div_floor(kOne * dy, dx, lift, rem);
                do {
                    delta = lift;
                    mod += rem;
                    if (mod >= dx) mod -= dx, delta++;
                    put(ex1, ey, delta, kOne * delta);
                    y1 += delta;
                    ex1 += step;
                } while (ex1 != ex2);
            }
            fx1 = kOne - first;
        }
        put(ex2, ey, y2 - y1, (fx1 + fx2) * (y2 - y1));
    }
    template <class Run>
    void span(Run& run, int64_t x, int64_t y, int64_t area, int64_t n) const {
        int64_t c = area >> 9;                   // 0 .. 256
        if (c < 0) c = -c;
        if (c > 255) c = 255;
        if (c) run(int(x - 1 + x0_), int(y + y0_), int(n), uint32_t(c));
    }

    int64_t x0_, y0_, w_, h_;
    size_t words_ = 0;
    std::vector<Cell> cell_;
    std::vector<uint64_t> touched_;
};

// x * a / 255 of each of a pixel's four bytes, rounded as Qt's BYTE_MUL
inline uint32_t byte_mul(uint32_t x, uint32_t a) {
    uint32_t t = (x & 0xff00ff) * a;
    t = (t + ((t >> 8) & 0xff00ff) + 0x800080) >> 8;
    t &= 0xff00ff;
    x = ((x >> 8) & 0xff00ff) * a;
    x = x + ((x >> 8) & 0xff00ff) + 0x800080;
    return (x & 0xff00ff00) | t;
}

inline void blend(uint32_t* to, int n, uint32_t colour, uint32_t coverage) {
    const uint32_t c = coverage == 255 ? colour : byte_mul(colour, coverage);
    // (an opaque colour's rest is what the coverage leaves, as Qt has it; a translucent one's what its own alpha does)
    const uint32_t rest = (colour >> 24) == 255 ? 255 - coverage : 255 - (c >> 24);
    if (rest == 0) std::fill(to, to + n, c);
    else
        for (int i = 0; i < n; i++) to[i] = c + byte_mul(to[i], rest);
}

template <class Work>
void on_threads(int threads, size_t jobs, Work&& work) {
    std::atomic<size_t> next{0};
    auto run = [&] {
        for (size_t k; (k = next++) < jobs;) work(k);
    };
    threads = int(std::min<size_t>(size_t(std::max(1, threads)), jobs));
    std::vector<std::thread> pool;
    for (int i = 1; i < threads; i++) pool.emplace_back(run);
    run();
    for (auto& t : pool) t.join();
}

}  // namespace

QRect painter_clip(const QTransform& to_device, const QRectF& r) {
    return QRect(to_device.map(r.topLeft()).toPoint(), to_device.map(r.bottomRight()).toPoint() - QPoint(1, 1));
}

bool fills_strokes(const QImage& img, const QTransform& to_device, const QPen& pen, bool thin) {
    const auto f = img.format();
    const bool fits = f == QImage::Format_ARGB32_Premultiplied || f == QImage::Format_RGB32;
    return fits && to_device.type() <= QTransform::TxScale && to_device.m11() > 0 && to_device.m22() > 0 &&
           pen.brush().style() == Qt::SolidPattern && !pen.isCosmetic() && pen.style() != Qt::NoPen &&
           (thin || pen.widthF() * std::max(to_device.m11(), to_device.m22()) > 1.0);
}

void fill_strokes(QImage& img, const QTransform& tr, const QRect& clip, const std::vector<StrokeSet>& sets, int threads,
                  QPoint at) {
    const QRect box = clip & QRect(at, img.size());
    if (box.isEmpty() || sets.empty()) return;
    if (threads <= 0) threads = int(std::max(1u, std::min(32u, std::thread::hardware_concurrency())));
    const double scale = tr.type() <= QTransform::TxTranslate ? 1.0 : std::max(std::fabs(tr.m11()), std::fabs(tr.m22()));
    // the lines outlined, some thousand points a piece
    struct Piece {
        size_t set, from, to;
    };
    std::vector<Piece> pieces;
    for (size_t s = 0; s < sets.size(); s++) {
        const auto& ends = sets[s].ends;
        for (size_t a = 0; a < ends.size();) {
            const size_t begin = a ? ends[a - 1] : 0;
            size_t b = a + 1;
            while (b < ends.size() && ends[b] - begin <= 1024) b++;
            pieces.push_back({s, a, b});
            a = b;
        }
    }
    std::vector<Outline> outlines(pieces.size());
    on_threads(threads, pieces.size(), [&](size_t k) {
        const Piece& p = pieces[k];
        outline_lines(sets[p.set], p.from, p.to, tr, 0.25 / scale, box, outlines[k]);
    });
    // ... and their cells summed and painted, a band of rows at a time
    const int bands = (box.height() + 31) / 32;
    uchar* bits = img.bits();                    // (detached once here: the threads write its rows)
    const qsizetype stride = img.bytesPerLine();
    std::vector<uint32_t> colours;
    for (const StrokeSet& s : sets) colours.push_back(s.pen.color().rgba64().premultiplied().toArgb32());
    on_threads(threads, size_t(bands), [&](size_t b) {
        const int top = box.top() + int(b) * 32;
        const QRect band(box.left(), top, box.width(), std::min(32, box.bottom() + 1 - top));
        const int64_t y0 = int64_t(band.top()) * kOne, y1 = int64_t(band.bottom() + 1) * kOne;
        Cells cells(band);
        int64_t lo = INT64_MAX, hi = INT64_MIN;      // the rows the cells hold something in
        auto paint = [&](size_t set) {
            if (lo >= hi) return;
            const uint32_t colour = colours[set];
            cells.sweep(lo, hi, [&](int x, int y, int n, uint32_t coverage) {
                blend(reinterpret_cast<uint32_t*>(bits + (y - at.y()) * stride) + (x - at.x()), n, colour, coverage);
            });
            lo = INT64_MAX, hi = INT64_MIN;
        };
        for (size_t k = 0; k < pieces.size(); k++) {
            const size_t set = pieces[k].set;
            const bool each = sets[set].each;
            const Outline& o = outlines[k];
            if (o.y1 >= y0 && o.y0 < y1) {
                size_t c = 0;
                for (const uint32_t end : o.paints) {
                    for (; c < end; c++) {
                        if (o.rows[c][1] < y0 || o.rows[c][0] >= y1) continue;
                        for (uint32_t i = c ? o.ends[c - 1] : 0; i + 1 < o.ends[c]; i++) cells.line(o.pts[i], o.pts[i + 1]);
                        lo = std::min(lo, int64_t(o.rows[c][0] >> 8)), hi = std::max(hi, int64_t(o.rows[c][1] >> 8) + 1);
                    }
                    if (each) paint(set);
                }
            }
            if (k + 1 == pieces.size() || pieces[k + 1].set != set) paint(set);
        }
    });
}

}  // namespace lamina::app
