// The Explore tab's map (explore_canvas.h): the layers over the picture, made by a thread for the size
// and view the map has, and laid over it.
#include "explore_canvas.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include <QImage>
#include <QMetaObject>
#include <QPainter>
#include <QPointF>
#include <QRect>
#include <QRectF>
#include <QRegion>
#include <QTransform>
#include <QWidget>

#include "explore_canvas_paint.h"
#include "explore_canvas_strokes.h"
#include "../env_knobs.h"

namespace lamina::app {

namespace {

constexpr double kContourAlpha = 0.7;                   // the opacity of the contour layer laid over the map
// made in the paint event up to these sizes (some ms), by a thread beyond them
constexpr size_t kLinePointsNow = 8000;                  // contour points
constexpr size_t kArrowsNow = 300;
constexpr size_t kFlowPiecesNow = 1500;
constexpr size_t kOverNow = 1500;                        // pieces of the lines and dots of set_marks
constexpr double kShrinkNow = 1.6e6;                     // picture pixels shrunk to the screen's
constexpr double kShapeMs = 0.7;                         // a void with its tint
constexpr double kMarksNow = 6;                          // voids and critical points: ms, about, for those in view
constexpr double kMarkMs = 0.02, kRingMs = 0.005;        // ... of a mark, of an outline per device pixel of its radius
constexpr auto kLateAfter = std::chrono::milliseconds(80);       // flow lines for a view passed by are given up after this

}  // namespace

// Makes the layers for another content, size or view off the screen's thread: only for the last one asked for
struct MapCanvas::Maker {
    struct Job {
        Contents in;
        CanvasPlace at;
        Layers with;                         // the layers that the canvas has already
        Kinds need{};
    };
    explicit Maker(MapCanvas* c) : canvas(c), thread([this] { loop(); }) {}
    ~Maker() {
        {
            std::lock_guard<std::mutex> l(m);
            stop = newer = true;
        }
        cv.notify_all();
        thread.join();
    }
    // (what is on its way already is not asked for again)
    void ask(const Contents& in, const CanvasPlace& at, const Layers& with, const Kinds& need) {
        std::lock_guard<std::mutex> l(m);
        if (asked && asked->first == in.no && asked->second == at) return;
        asked = std::make_pair(in.no, at);
        next = Job{in, at, with, need};
        newer = true;
        cv.notify_all();
    }
    void loop() {
        Layers had;                          // what the job before made (the next may have asked for it too)
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> l(m);
                if (!next) had = Layers{};
                cv.wait(l, [this] { return stop || next; });
                if (stop) return;
                j = std::move(*next);
                next.reset();
                newer = false;
            }
            for (int i = 0; i < kKinds && !newer; i++) {
                const Kind k = Kind(i);
                if (!j.need[size_t(k)]) continue;
                if (fits(k, had, j.in, j.at)) copy(k, had, j.with);
                else {
                    const auto from = std::chrono::steady_clock::now();
                    make(k, j.in, j.at, j.with, [&] { return newer && std::chrono::steady_clock::now() - from > kLateAfter; });
                    if (!fits(k, j.with, j.in, j.at)) break;           // (given up)
                }
                copy(k, j.with, had);
                std::lock_guard<std::mutex> l(m);
                if (stop) return;
                QMetaObject::invokeMethod(canvas, [this, k, in = j.in, at = j.at, made = j.with] { canvas->take(k, in, at, made); },
                                          Qt::QueuedConnection);
            }
            std::lock_guard<std::mutex> l(m);
            if (!stop && !next)
                QMetaObject::invokeMethod(canvas, [this, no = j.in.no, at = j.at] {
                    std::lock_guard<std::mutex> l(m);
                    if (asked && asked->first == no && asked->second == at) asked.reset();
                }, Qt::QueuedConnection);
        }
    }
    MapCanvas* canvas;
    std::mutex m;
    std::condition_variable cv;
    std::optional<Job> next;
    std::optional<std::pair<uint64_t, CanvasPlace>> asked;             // until the canvas has its last layer
    std::atomic<bool> newer{false};          // another job waits, or none is to be made any more
    bool stop = false;
    std::thread thread;                      // (last: it uses all the others)
};

MapCanvas::~MapCanvas() = default;

MapCanvas::MapCanvas(QWidget* parent) : QWidget(parent) {
    setMouseTracking(true);
    setMinimumSize(320, 260);
    setAttribute(Qt::WA_OpaquePaintEvent, false);
}

namespace {

QImage canvas_picture(const ContourKey& key, QImage::Format format) {
    QImage pic(key.dev, format);
    pic.setDevicePixelRatio(key.dpr);
    const int dpm = int(std::lround(key.pt * 72 / 0.0254));
    pic.setDotsPerMeterX(dpm), pic.setDotsPerMeterY(dpm);
    return pic;
}

// a layer at (f, the place its whole picture has now): as it is where it was made for that, else moved and stretched there
void lay_at(QPainter& p, const QImage& pic, const ContourKey& made, const QRectF& f, bool exact) {
    if (pic.isNull()) return;
    if (exact) {
        p.drawImage(QPointF(0, 0), pic);
        return;
    }
    const QRectF& o = made.f;
    const double sx = f.width() / std::max(1e-9, o.width()), sy = f.height() / std::max(1e-9, o.height());
    const QPointF to(f.left() - o.left() * sx, f.top() - o.top() * sy);
    p.save();
    if (std::abs(sx - 1) * pic.width() < 0.1 && std::abs(sy - 1) * pic.height() < 0.1) {      // (a drag: whole pixels, no filter)
        p.drawImage(QPointF(std::round(to.x() * made.dpr) / made.dpr, std::round(to.y() * made.dpr) / made.dpr), pic);
    } else {
        p.setRenderHint(QPainter::SmoothPixmapTransform, true);
        p.translate(to);
        p.scale(sx, sy);
        p.drawImage(QPointF(0, 0), pic);
    }
    p.restore();
}

}  // namespace

bool MapCanvas::fits(Kind k, const Layers& L, const Contents& in, const CanvasPlace& at) {
    auto as_is = [&](const Layer& l, uint64_t no, const QRectF& f) {
        ContourKey key = at.key;
        key.f = f;
        return l.of == no && !l.pic.isNull() && l.key == key;
    };
    switch (k) {
    case kShrunk: return L.shrunk_of == in.image_no && !L.shrunk.isNull() && L.src == at.src && L.px == at.px;
    case kLines: return as_is(L.lines, in.lines_no, at.key.f);
    case kArrows: return as_is(L.arrows, in.arrows_no, at.key.f);
    case kFlow:
        return in.flow && as_is(L.flow, in.flow_no, flow_place(in.flow->part, in.flow_in, in.flow_own ? at.key.f : at.over));
    case kOver: return as_is(L.over, in.over_no, at.key.f) && L.over_at == at.over;
    case kMarks: return as_is(L.marks, in.marks_no, at.over);
    case kWhole: return L.whole_of == in.no && !L.whole.isNull() && L.whole_at == at;
    default: return true;
    }
}

void MapCanvas::copy(Kind k, const Layers& from, Layers& to) {
    switch (k) {
    case kShrunk: to.shrunk = from.shrunk, to.src = from.src, to.px = from.px, to.shrunk_of = from.shrunk_of; break;
    case kLines: to.lines = from.lines; break;
    case kArrows: to.arrows = from.arrows; break;
    case kFlow: to.flow = from.flow, to.flow_part = from.flow_part; break;
    case kOver: to.over = from.over, to.over_at = from.over_at, to.over_on = from.over_on; break;
    case kMarks: to.marks = from.marks; break;
    case kWhole: to.whole = from.whole, to.whole_at = from.whole_at, to.whole_of = from.whole_of; break;
    default: break;
    }
}

bool MapCanvas::many_marks(const CanvasPlace& at) const {
    static const bool here = Env::flag("LAMINA_NO_STROKE_THREAD");
    // (a fraction of a pixel: a layer would be drawn between the screen's pixels)
    if (here || at.key.dpr != std::floor(at.key.dpr)) return false;
    size_t all = in_.crit ? in_.crit->points.size() : 0;
    if (in_.voids) all += in_.voids->shapes.size() + in_.voids->marks.size() + in_.voids->regions.size() + in_.voids->points.size();
    if (all == 0) return false;
    const double s = at.over.width() / at.ow;
    const QRectF t = at.key.t.translated(-at.over.topLeft());
    double ms = 0;
    auto count = [&](double x, double y, double r, double takes) {
        if ((x + r) * s >= t.left() && (x - r) * s <= t.right() && (y + r) * s >= t.top() && (y - r) * s <= t.bottom()) ms += takes;
    };
    if (in_.voids) {
        for (const auto& o : in_.voids->shapes) {
            const QRectF r = o.area.controlPointRect();
            count(r.center().x(), r.center().y(), std::max(r.width(), r.height()) / 2, kShapeMs);
        }
        for (const auto& o : in_.voids->regions) count(o.x, o.y, std::max(o.rx, o.ry), kMarkMs + 2 * kRingMs * std::max(o.rx, o.ry) * s * at.key.dpr);
        for (const auto* of : {&in_.voids->marks, &in_.voids->points})
            for (const auto& m : *of) count(m.x, m.y, 0, kMarkMs);
    }
    if (in_.crit)
        for (const auto& c : in_.crit->points) count(c.x, c.y, 0, kMarkMs);
    return ms > kMarksNow;
}

MapCanvas::Kinds MapCanvas::missing(const CanvasPlace& at) const {
    Kinds need{};
    if (w_ <= 0) return need;
    need[kShrunk] = true;
    need[kLines] = !in_.lines->empty();
    need[kArrows] = in_.any_arrows();
    need[kFlow] = in_.flow != nullptr;
    need[kOver] = !in_.over->empty();
    need[kMarks] = need[kWhole] = many_marks(at);
    for (int k = 0; k < kKinds; k++) need[size_t(k)] = need[size_t(k)] && !fits(Kind(k), made_, in_, at);
    return need;
}

void MapCanvas::make(Kind k, Contents& in, const CanvasPlace& at, Layers& out, const std::function<bool()>& late) {
    const ContourKey& key = at.key;
    switch (k) {
    case kShrunk:          // shrunk by area where it is larger than the screen's part (no moire), else the cells as they are
        out.shrunk = shrink_shown(in.rgb->data(), in.w, in.h, at.src, at.px);
        if (out.shrunk.isNull()) out.shrunk = QImage(in.rgb->data(), in.w, in.h, 3 * in.w, QImage::Format_RGB888).copy(at.src);
        out.src = at.src, out.px = at.px, out.shrunk_of = in.image_no;
        break;
    case kLines: out.lines = Layer{stroke_contours(*in.lines, key), key, in.lines_no}; break;
    case kArrows:
        if (in.vectors && in.vectors_view != at.view) {
            in.arrows = std::make_shared<const ArrowLayer>(in.vectors(at.view));
            in.vectors_view = at.view;
        }
        out.arrows = Layer{in.panel_arrows ? stroke_arrows(*in.panel_arrows, key) : stroke_arrows(*in.arrows, key), key, in.arrows_no};
        break;
    case kFlow: {
        ContourKey own = key;
        own.f = flow_place(in.flow->part, in.flow_in, in.flow_own ? key.f : at.over);
        const double width = key.dev.width() / key.dpr;
        // in horizontal bands side by side (each its own picture and painter, the lines that cross it only): the
        // stroking is most of the time, and it is split between the cores
        const int bands = int(std::clamp<unsigned>(std::thread::hardware_concurrency(), 1u, 8u));
        const int band_px = (key.dev.height() + bands - 1) / bands;
        const FlowLayer& flow = *in.flow;
        std::vector<QImage> part(static_cast<size_t>(bands));
        std::atomic<bool> all{true};
#pragma omp parallel for schedule(dynamic, 1)
        for (int b = 0; b < bands; b++) {
            const int y0 = b * band_px, h = std::min(band_px, key.dev.height() - y0);
            if (h <= 0 || !all) continue;
            QImage img(key.dev.width(), h, QImage::Format_ARGB32_Premultiplied);
            img.setDevicePixelRatio(key.dpr);
            img.fill(Qt::transparent);
            QPainter q(&img);
            const QRectF band(0, y0 / key.dpr, width, h / key.dpr);
            q.translate(0, -y0 / key.dpr);
            q.setClipRect(key.t.intersected(band));
            if (!paint_flow(q, flow, key.t, own.f, band, late)) all = false;
            q.end();
            part[size_t(b)] = std::move(img);
        }
        if (!all) return;
        QImage pic = clear_layer(key.dev);
        pic.setDevicePixelRatio(key.dpr);
        {
            QPainter q(&pic);
            q.setCompositionMode(QPainter::CompositionMode_Source);
            for (int b = 0; b < bands; b++)
                if (!part[size_t(b)].isNull()) q.drawImage(QPointF(0, b * band_px / key.dpr), part[size_t(b)]);
        }
        out.flow_part = flow.part;
        out.flow = Layer{std::move(pic), own, in.flow_no};
        break;
    }
    case kOver: {
        QImage pic = clear_layer(key.dev);
        pic.setDevicePixelRatio(key.dpr);
        QPainter q(&pic);
        q.setClipRect(key.t);
        const bool all = std::all_of(in.over->begin(), in.over->end(), [&](const MarkLayer& m) {
            return paint_over(q, m, key.t, m.own ? key.f : at.over, key.pt, late);
        });
        q.end();
        if (all) out.over = Layer{pic, key, in.over_no}, out.over_at = at.over, out.over_on = in.image_no;
        break;
    }
    case kMarks: {
        ContourKey own = key;
        own.f = at.over;
        QImage pic = clear_layer(key.dev);
        pic.setDevicePixelRatio(key.dpr);
        QPainter q(&pic);
        q.setClipRect(key.t);
        const double s = at.over.width() / at.ow;
        if (in.voids) paint_voids(q, *in.voids, key.t, at.over, s);
        if (in.crit) paint_critical(q, *in.crit, key.t, at.over, s);
        q.end();
        out.marks = Layer{pic, own, in.marks_no};
        break;
    }
    case kWhole: {
        QImage pic = canvas_picture(key, QImage::Format_RGB32);
        pic.fill(at.window);
        QPainter q(&pic);
        q.setFont(at.font);
        lay(q, in, at, out, true);
        q.end();
        out.whole = pic, out.whole_at = at, out.whole_of = in.no;
        break;
    }
    default: break;
    }
}

void MapCanvas::take(Kind k, const Contents& in, const CanvasPlace& at, const Layers& made) {
    const bool same = k == kShrunk  ? in.image_no == in_.image_no
                      : k == kLines ? in.lines_no == in_.lines_no
                      : k == kArrows ? in.arrows_no == in_.arrows_no
                      : k == kFlow   ? in.flow_no == in_.flow_no
                      : k == kOver   ? in.over_no == in_.over_no ||
                                           (in.over_no > made_.over.of && in.image_no == in_.image_no && !in_.over->empty())
                      : k == kMarks  ? in.marks_no == in_.marks_no
                                     : in.no == in_.no;
    const CanvasPlace now = place();
    if (!same || fits(k, made_, in_, now) || (k == kWhole && !(at == now))) return;
    copy(k, made, made_);
    if (k == kArrows && in_.vectors && in.vectors_view == view_) in_.arrows = in.arrows, in_.vectors_view = view_;
    update();
}

// the picture and its layers in their order, each as it is where it was made for this place, else moved and stretched
// there; 'marks': the voids and critical points painted one by one, else as their layer
void MapCanvas::lay(QPainter& p, const Contents& in, const CanvasPlace& at, const Layers& L, bool marks,
                    const std::function<void(const char*)>& lap) {
    const QRectF &t = at.key.t, &f = at.key.f;
    auto done = [&](const char* what) {
        if (lap) lap(what);
    };
    if (fits(kShrunk, L, in, at)) {
        // shrunk by area already, or cells enlarged: drawn without filtering (a cell is a square of one colour)
        p.setRenderHint(QPainter::SmoothPixmapTransform, L.shrunk.width() < at.src.width());
        if (at.on != t) p.setClipRect(t);
        p.drawImage(at.on, L.shrunk);
        p.setClipRect(t);
    } else {
        // (its cells where the last shrunk one does not reach)
        const double sx = f.width() / in.w, sy = f.height() / in.h;
        const bool last = L.shrunk_of == in.image_no && !L.shrunk.isNull();
        const QRectF had = last ? QRectF(f.left() + L.src.left() * sx, f.top() + L.src.top() * sy, L.src.width() * sx, L.src.height() * sy)
                                : QRectF();
        const QRect whole = had.toAlignedRect().adjusted(1, 1, -1, -1);
        p.setClipRect(t);
        p.save();
        if (last) p.setClipRegion(QRegion(t.toAlignedRect()) - QRegion(whole), Qt::IntersectClip);
        p.setRenderHint(QPainter::SmoothPixmapTransform, false);
        p.drawImage(at.on, QImage(in.rgb->data(), in.w, in.h, 3 * in.w, QImage::Format_RGB888), at.src);
        p.restore();
        if (last) {
            p.setRenderHint(QPainter::SmoothPixmapTransform, true);
            p.drawImage(had, L.shrunk);
        }
        p.setRenderHint(QPainter::SmoothPixmapTransform, true);
    }
    done("image");
    if (marks && in.voids) {
        paint_under_lines(p, *in.voids, t, at.over, at.over.width() / at.ow);
        done("tints");
    }
    // stroked opaque on a layer, laid over the map at kContourAlpha (a translucent pen would darken every joint)
    if (!in.lines->empty() && L.lines.of == in.lines_no) {
        p.save();
        p.setOpacity(kContourAlpha);
        lay_at(p, L.lines.pic, L.lines.key, f, fits(kLines, L, in, at));
        p.restore();
    }
    if (!in.labels->empty()) {
        QTransform tr;
        tr.translate(f.left(), f.top());
        tr.scale(f.width() / in.w, f.height() / in.h);
        paint_labels(p, *in.labels, t, tr);
    }
    paint_after(p, in, at);
    done("contours");
    if (in.any_arrows() && L.arrows.of == in.arrows_no) lay_at(p, L.arrows.pic, L.arrows.key, f, fits(kArrows, L, in, at));
    done("arrows");
    if (in.flow) {
        if (fits(kFlow, L, in, at)) {
            p.drawImage(QPointF(0, 0), L.flow.pic);
        } else if (!L.flow.pic.isNull()) {
            // the lines before these stay until these are stroked: where they lie in the part shown now
            lay_at(p, L.flow.pic, L.flow.key, flow_place(L.flow_part, in.flow_in, in.flow_own ? f : at.over), false);
        }
    }
    done("flow");
    if (L.over.of == in.over_no || (L.over_on == in.image_no && !in.over->empty())) lay_at(p, L.over.pic, L.over.key, f, fits(kOver, L, in, at));
    done("over");
    if (marks) {
        const double s = at.over.width() / at.ow;
        if (in.voids) paint_voids(p, *in.voids, t, at.over, s);
        done("voids");
        if (in.crit) paint_critical(p, *in.crit, t, at.over, s);
        done("critical");
    } else if (L.marks.of == in.marks_no) {
        lay_at(p, L.marks.pic, L.marks.key, at.over, fits(kMarks, L, in, at));
        done("marks");
    }
}

// the painter as lay() leaves it to what is drawn over the layers
void MapCanvas::paint_after(QPainter& p, const Contents& in, const CanvasPlace& at) {
    p.setFont(at.font);
    if (!in.labels->empty() || in.any_arrows()) p.setRenderHint(QPainter::Antialiasing, true);
}

// the layers that a paint makes itself, some ms each; the others are the thread's
MapCanvas::Kinds MapCanvas::quick(const CanvasPlace& at) const {
    Kinds now{};
    static const bool here = Env::flag("LAMINA_NO_STROKE_THREAD");
    if (here) now.fill(true);
    if (here) return now;
    // (a picture just set is shrunk here, unless its maker did it already: no other of it is there to show)
    const bool shrinks = at.src.width() > at.px.width() || at.src.height() > at.px.height();
    now[kShrunk] = !shrinks || made_.shrunk_of != in_.image_no || double(at.src.width()) * at.src.height() <= kShrinkNow;
    now[kLines] = in_.line_points <= kLinePointsNow;
    now[kArrows] = !in_.panel_arrows && in_.arrows && in_.arrows->x.size() <= kArrowsNow && (!in_.vectors || in_.vectors_view == at.view);
    now[kFlow] = in_.flow_pieces <= kFlowPiecesNow;
    now[kOver] = in_.over_pieces <= kOverNow;
    return now;
}

bool MapCanvas::any(const Kinds& of) { return std::any_of(of.begin(), of.end(), [](bool b) { return b; }); }

void MapCanvas::ask(const CanvasPlace& at, const Kinds& need) {
    if (!maker_) maker_ = std::make_unique<Maker>(this);
    maker_->ask(in_, at, made_, need);
}

bool MapCanvas::strokes_coming() {
    if (w_ <= 0) return false;
    const CanvasPlace at = place();
    const Kinds need = missing(at), now = quick(at);
    Kinds wait = need;
    for (size_t k = 0; k < kKinds; k++) wait[k] = need[k] && !now[k];
    if (!need[kWhole]) wait[kMarks] = false;                 // (all is on the screen)
    if (!any(wait)) return false;
    ask(at, need);                                           // (a paint to come may not have yet)
    return true;
}

void MapCanvas::finish_strokes() {
    if (w_ <= 0) return;
    const CanvasPlace at = place();
    Kinds need = missing(at);
    need[kMarks] = false;                                    // (only for a view that moves)
    for (int k = 0; k < kKinds; k++)
        if (need[size_t(k)]) make(Kind(k), in_, at, made_, [] { return false; });
    if (any(need)) update();
}

}  // namespace lamina::app
