#include "explore_canvas.h"

#include <QFontMetricsF>
#include <QLinearGradient>
#include <QMouseEvent>
#include <QNativeGestureEvent>
#include <QPainter>
#include <QPainterPathStroker>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>

#include "../analysis/explore_view.h"

namespace lamina::app {

namespace ex = lamina::explore;

namespace {
constexpr double kContourAlpha = 0.7;                   // contours.ALPHA: the layer laid over the map
constexpr double kArrowLength = 0.9;                    // a unit vector: 0.9 of a block
constexpr int kMinViewPx = 8;                           // the view zoom shows at least this many picture pixels
constexpr double kMarginLeft = 54, kMarginBottom = 34, kMarginTop = 6, kMarginRight = 10;

QString num_text(double v, const std::vector<double>& ticks) { return QString::fromStdString(ex::tick_text(v, ticks)); }
}  // namespace

// ------------------------------------------------------------------------------------------------ MapCanvas
MapCanvas::MapCanvas(QWidget* parent) : QWidget(parent) {
    setMouseTracking(true);
    setMinimumSize(320, 260);
    setAttribute(Qt::WA_OpaquePaintEvent, false);
}

void MapCanvas::set_image(std::vector<uint8_t> rgb, int w, int h, const Axes& axes, bool keep_view) {
    const bool same_size = w == w_ && h == h_;
    rgb_ = std::move(rgb);
    w_ = w, h_ = h;
    image_ = QImage(rgb_.data(), w, h, 3 * w, QImage::Format_RGB888);
    scaled_ = QImage();
    axes_ = axes;
    message_.clear();
    if (!keep_view || !same_size) view_ = {0, 0, 1, 1};
    update();
}

void MapCanvas::clear(const QString& message) {
    rgb_.clear();
    w_ = h_ = 0;
    image_ = scaled_ = QImage();
    contours_.clear();
    labels_.clear();
    arrows_.reset();
    message_ = message;
    view_ = {0, 0, 1, 1};
    update();
}

void MapCanvas::set_contours(std::vector<ContourLayer> layers, std::vector<ContourLabel> labels) {
    contours_ = std::move(layers);
    labels_ = std::move(labels);
    update();
}

void MapCanvas::set_arrows(std::optional<ArrowLayer> arrows) {
    arrows_ = std::move(arrows);
    update();
}

QRect MapCanvas::source() const {
    const int x0 = int(std::floor(view_[0] * w_)), y0 = int(std::floor(view_[1] * h_));
    const int x1 = int(std::ceil(view_[2] * w_)), y1 = int(std::ceil(view_[3] * h_));
    return QRect(x0, y0, std::max(1, x1 - x0), std::max(1, y1 - y0));
}

QRectF MapCanvas::target() const {
    const QRectF area(kMarginLeft, kMarginTop, std::max(10.0, width() - kMarginLeft - kMarginRight),
                      std::max(10.0, height() - kMarginTop - kMarginBottom));
    if (w_ <= 0) return area;
    const QRect s = source();
    const double scale = std::min(area.width() / s.width(), area.height() / s.height());
    const double tw = s.width() * scale, th = s.height() * scale;
    return QRectF(area.left() + (area.width() - tw) / 2, area.top() + (area.height() - th) / 2, tw, th);
}

QRectF MapCanvas::full(const QRectF& t) const {
    const QRect s = source();
    const double sx = t.width() / s.width(), sy = t.height() / s.height();
    return QRectF(t.left() - s.left() * sx, t.top() - s.top() * sy, w_ * sx, h_ * sy);
}

QSize MapCanvas::target_pixels() const {
    const QRectF t = target();
    const double r = devicePixelRatioF();
    return QSize(std::max(1, int(t.width() * r)), std::max(1, int(t.height() * r)));
}

std::optional<QPoint> MapCanvas::pixel(const QPointF& pos) const {
    if (w_ <= 0) return std::nullopt;
    const QRectF t = target();
    if (!t.contains(pos)) return std::nullopt;
    const QRectF f = full(t);
    const int x = int(std::floor((pos.x() - f.left()) / f.width() * w_));
    const int y = int(std::floor((pos.y() - f.top()) / f.height() * h_));
    if (x < 0 || y < 0 || x >= w_ || y >= h_) return std::nullopt;
    return QPoint(x, y);
}

// the shown part at 'size' device pixels: shrunk by area when it is larger (no moire), else the cells as they are
const QImage& MapCanvas::scaled_image(const QRect& src, QSize size) {
    if (scaled_src_ == src && scaled_size_ == size && !scaled_.isNull()) return scaled_;
    scaled_src_ = src, scaled_size_ = size;
    const QImage part = image_.copy(src);
    if (src.width() > size.width() || src.height() > size.height()) {
        const int tw = std::min(src.width(), size.width()), th = std::min(src.height(), size.height());
        std::vector<uint8_t> rgb(size_t(src.width()) * size_t(src.height()) * 3);
        for (int y = 0; y < src.height(); y++)
            std::copy_n(part.constScanLine(y), size_t(3 * src.width()), rgb.begin() + std::ptrdiff_t(size_t(y) * 3 * size_t(src.width())));
        const auto small = ex::area_downscale(rgb, src.width(), src.height(), tw, th);
        QImage out(tw, th, QImage::Format_RGB888);
        for (int y = 0; y < th; y++) std::copy_n(small.begin() + std::ptrdiff_t(size_t(y) * 3 * size_t(tw)), size_t(3 * tw), out.scanLine(y));
        scaled_ = out;
    } else {
        scaled_ = part;
    }
    return scaled_;
}

void MapCanvas::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.fillRect(rect(), palette().window());
    if (w_ <= 0) {
        p.setPen(palette().color(QPalette::PlaceholderText));
        p.drawText(rect(), Qt::AlignCenter | Qt::TextWordWrap, message_);
        return;
    }
    const QRectF t = target();
    const QRect src = source();
    const QImage& img = scaled_image(src, target_pixels());
    // shrunk by area already, or cells enlarged: drawn without filtering (a cell is a square of one colour)
    p.setRenderHint(QPainter::SmoothPixmapTransform, img.width() < src.width());
    p.drawImage(t, img);
    p.save();
    p.setClipRect(t);
    draw_contours(p, t);
    draw_arrows(p, t);
    p.restore();
    draw_axes(p, t);
}

void MapCanvas::draw_contours(QPainter& p, const QRectF& t) {
    if (contours_.empty() && labels_.empty()) return;
    const QRectF f = full(t);
    QTransform tr;
    tr.translate(f.left(), f.top());
    tr.scale(f.width() / w_, f.height() / h_);
    // stroked opaque on a layer, laid over the map at contours.ALPHA (a translucent pen would darken every joint)
    const double r = devicePixelRatioF();
    QImage layer(QSize(int(width() * r), int(height() * r)), QImage::Format_ARGB32_Premultiplied);
    layer.setDevicePixelRatio(r);
    layer.fill(Qt::transparent);
    {
        QPainter q(&layer);
        q.setRenderHint(QPainter::Antialiasing, true);
        q.setClipRect(t);
        const double pt = logicalDpiY() / 72.0;
        for (const auto& c : contours_) {
            QPen pen(c.colour, std::max(0.6, c.width_pt * pt), c.dashed ? Qt::DashLine : Qt::SolidLine, Qt::RoundCap,
                     Qt::RoundJoin);
            q.setPen(pen);
            q.setBrush(Qt::NoBrush);
            q.drawPath(tr.map(c.path));
        }
    }
    p.save();
    p.setOpacity(kContourAlpha);
    p.drawImage(QPointF(0, 0), layer);
    p.restore();
    if (labels_.empty()) return;
    QFont font = p.font();
    font.setPointSizeF(std::max(7.0, font.pointSizeF() - 2));
    p.setFont(font);
    const QFontMetricsF fm(font);
    p.setRenderHint(QPainter::Antialiasing, true);
    std::vector<QPolygonF> taken;       // (choice 25: a label that would overlap one drawn already is left out)
    for (const auto& l : labels_) {
        const QPointF at = tr.map(QPointF(l.x, l.y));
        if (!t.contains(at)) continue;
        const QRectF box(-fm.horizontalAdvance(l.text) / 2 - 2, -fm.height() / 2, fm.horizontalAdvance(l.text) + 4,
                         fm.height());
        QTransform place;
        place.translate(at.x(), at.y());
        place.rotate(l.angle);
        const QPolygonF area = place.map(QPolygonF(box));
        if (std::any_of(taken.begin(), taken.end(), [&](const QPolygonF& q) { return q.intersects(area); })) continue;
        taken.push_back(area);
        p.save();
        p.translate(at);
        p.rotate(l.angle);
        QPainterPath path;
        path.addText(box.left() + 2, box.top() + fm.ascent(), font, l.text);
        const bool dark = qGray(l.colour.rgb()) < 128;
        p.setPen(QPen(dark ? QColor(255, 255, 255, 200) : QColor(0, 0, 0, 200), 2.5));
        p.setBrush(Qt::NoBrush);
        p.drawPath(path);
        p.fillPath(path, l.colour);
        p.restore();
    }
}

void MapCanvas::draw_arrows(QPainter& p, const QRectF& t) {
    if (!arrows_ || arrows_->x.empty()) return;
    const ArrowLayer& a = *arrows_;
    const QRectF f = full(t);
    const double s = f.width() / w_;
    const double unit = kArrowLength * a.spacing * s;            // one unit of dx, dy on screen
    std::vector<QLineF> lines;
    auto arrow = [&](double x0, double y0, double ex, double ey) {
        const double n = std::hypot(ex, ey);
        if (n < 0.5) return;
        const double x1 = x0 + ex, y1 = y0 + ey, head = std::min(0.35 * n, 6.0), ux = ex / n, uy = ey / n;
        lines.emplace_back(x0, y0, x1, y1);
        lines.emplace_back(x1, y1, x1 - head * (0.87 * ux - 0.5 * uy), y1 - head * (0.87 * uy + 0.5 * ux));
        lines.emplace_back(x1, y1, x1 - head * (0.87 * ux + 0.5 * uy), y1 - head * (0.87 * uy - 0.5 * ux));
    };
    for (size_t k = 0; k < a.x.size(); k++) {
        const double ex = a.dx[k] * unit, ey = a.dy[k] * unit;
        arrow(f.left() + a.x[k] * s - ex / 2, f.top() + a.y[k] * s - ey / 2, ex, ey);     // centred on the block
    }
    p.setRenderHint(QPainter::Antialiasing, true);
    auto stroke = [&](const std::vector<QLineF>& ls) {
        p.setPen(QPen(QColor(0, 0, 0, 170), 2.6, Qt::SolidLine, Qt::RoundCap));
        p.drawLines(ls.data(), int(ls.size()));
        p.setPen(QPen(QColor("white"), 1.2, Qt::SolidLine, Qt::RoundCap));
        p.drawLines(ls.data(), int(ls.size()));
    };
    stroke(lines);
    if (!(a.key_speed > 0 && a.key_length > 0)) return;
    // the key: a round speed's arrow and its value, in the lower-right corner
    const double len = a.key_length * unit;
    const QString text = QString::number(a.key_speed, 'g', 3) + " " + a.unit;
    const QFontMetricsF fm(p.font());
    const double bw = std::max(len, fm.horizontalAdvance(text)) + 16, bh = fm.height() + 18;
    const QRectF box(t.right() - bw - 6, t.bottom() - bh - 6, bw, bh);
    p.setPen(Qt::NoPen);
    p.setBrush(QColor(0, 0, 0, 120));
    p.drawRoundedRect(box, 4, 4);
    lines.clear();
    arrow(box.center().x() - len / 2, box.top() + 8, len, 0);
    stroke(lines);
    p.setPen(Qt::white);
    p.drawText(QRectF(box.left(), box.top() + 12, box.width(), fm.height() + 4), Qt::AlignCenter, text);
}

void MapCanvas::draw_axes(QPainter& p, const QRectF& t) {
    const QRect s = source();
    // the units of the part shown: x left to right, y bottom to top
    const double ax0 = axes_.x0 + (axes_.x1 - axes_.x0) * double(s.left()) / w_;
    const double ax1 = axes_.x0 + (axes_.x1 - axes_.x0) * double(s.left() + s.width()) / w_;
    const double ay1 = axes_.y1 - (axes_.y1 - axes_.y0) * double(s.top()) / h_;
    const double ay0 = axes_.y1 - (axes_.y1 - axes_.y0) * double(s.top() + s.height()) / h_;
    p.setRenderHint(QPainter::Antialiasing, false);
    const QColor ink = palette().color(QPalette::WindowText);
    p.setPen(ink);
    p.setBrush(Qt::NoBrush);
    p.drawRect(t);
    const QFontMetricsF fm(p.font());
    const auto xt = ex::nice_ticks(ax0, ax1, 6), yt = ex::nice_ticks(ay0, ay1, 6);
    double last_right = -1e9;
    for (double v : xt) {
        const double x = t.left() + (v - ax0) / (ax1 - ax0) * t.width();
        p.drawLine(QPointF(x, t.bottom()), QPointF(x, t.bottom() + 4));
        const QString text = num_text(v, xt);
        const double tw = fm.horizontalAdvance(text);
        if (x - tw / 2 > last_right + 6) {             // a label that would collide is dropped
            p.drawText(QPointF(x - tw / 2, t.bottom() + 5 + fm.ascent()), text);
            last_right = x + tw / 2;
        }
    }
    double last_top = 1e9;
    for (double v : yt) {
        const double y = t.bottom() - (v - ay0) / (ay1 - ay0) * t.height();
        p.drawLine(QPointF(t.left() - 4, y), QPointF(t.left(), y));
        const QString text = num_text(v, yt);
        if (y + fm.height() / 2 < last_top - 2) {
            p.drawText(QPointF(t.left() - 6 - fm.horizontalAdvance(text), y + fm.ascent() / 2 - 1), text);
            last_top = y - fm.height() / 2;
        }
    }
    const QString unit = axes_.unit.isEmpty() ? QString() : " (" + axes_.unit + ")";
    p.drawText(QRectF(t.left(), t.bottom() + 4 + fm.height(), t.width(), fm.height() + 2), Qt::AlignHCenter,
               axes_.x_name + unit);
    p.save();
    p.translate(12, t.center().y());
    p.rotate(-90);
    p.drawText(QRectF(-t.height() / 2, -fm.height(), t.height(), fm.height() + 2), Qt::AlignHCenter,
               axes_.y_name + unit);
    p.restore();
    // a scale bar of a round length in the lower-left corner
    const double span = ax1 - ax0;
    const double len = ex::nice_length(span, 0.2);
    if (len > 0 && !axes_.unit.isEmpty()) {
        const double px = len / span * t.width();
        const QPointF a(t.left() + 12, t.bottom() - 14), b(a.x() + px, a.y());
        p.setRenderHint(QPainter::Antialiasing, true);
        p.setPen(QPen(QColor(0, 0, 0, 170), 4.5, Qt::SolidLine, Qt::FlatCap));
        p.drawLine(a, b);
        p.setPen(QPen(Qt::white, 2.0, Qt::SolidLine, Qt::FlatCap));
        p.drawLine(a, b);
        const QString text = QString::fromStdString(ex::tick_text(len, {len})) + " " + axes_.unit;
        QPainterPath path;
        path.addText(a.x(), a.y() - 6, p.font(), text);
        p.setPen(QPen(QColor(0, 0, 0, 170), 2.5));
        p.drawPath(path);
        p.fillPath(path, Qt::white);
    }
}

void MapCanvas::resizeEvent(QResizeEvent*) { scaled_ = QImage(); }

void MapCanvas::set_view(std::array<double, 4> v) {
    const double w = std::clamp(v[2] - v[0], w_ > 0 ? std::min(1.0, double(kMinViewPx) / w_) : 0.01, 1.0);
    const double h = std::clamp(v[3] - v[1], h_ > 0 ? std::min(1.0, double(kMinViewPx) / h_) : 0.01, 1.0);
    double x0 = std::clamp(v[0], 0.0, 1.0 - w), y0 = std::clamp(v[1], 0.0, 1.0 - h);
    view_ = {x0, y0, x0 + w, y0 + h};
    if (w >= 1.0 && h >= 1.0) view_ = {0, 0, 1, 1};
    scaled_ = QImage();
    update();
    if (on_view_changed) on_view_changed();
}

void MapCanvas::zoom_by(double factor, std::optional<QPointF> about) {
    if (w_ <= 0 || factor <= 0) return;
    const QRectF t = target();
    const QPointF c = about.value_or(t.center());
    const QRectF f = full(t);
    const double fx = std::clamp((c.x() - f.left()) / f.width(), 0.0, 1.0);
    const double fy = std::clamp((c.y() - f.top()) / f.height(), 0.0, 1.0);
    const double w = (view_[2] - view_[0]) / factor, h = (view_[3] - view_[1]) / factor;
    // the point under 'about' stays put
    const double ox = fx - (fx - view_[0]) / factor, oy = fy - (fy - view_[1]) / factor;
    set_view({ox, oy, ox + w, oy + h});
}

void MapCanvas::reset_view() { set_view({0, 0, 1, 1}); }

void MapCanvas::wheelEvent(QWheelEvent* e) {
    const QPoint px = e->pixelDelta(), ang = e->angleDelta();
    if (!px.isNull() && !(e->modifiers() & Qt::ControlModifier)) {      // a trackpad's two-finger scroll pans
        const QRectF f = full(target());
        const double dx = -px.x() / f.width(), dy = -px.y() / f.height();
        set_view({view_[0] + dx, view_[1] + dy, view_[2] + dx, view_[3] + dy});
    } else if (ang.y() != 0) {
        zoom_by(std::pow(1.25, ang.y() / 120.0), e->position());
    }
    e->accept();
}

bool MapCanvas::event(QEvent* e) {
    if (e->type() == QEvent::NativeGesture) {
        auto* g = static_cast<QNativeGestureEvent*>(e);
        if (g->gestureType() == Qt::ZoomNativeGesture) {
            zoom_by(1.0 + g->value(), g->position());
            return true;
        }
    }
    return QWidget::event(e);
}

void MapCanvas::mousePressEvent(QMouseEvent* e) {
    if (e->button() != Qt::LeftButton) return;
    drag_from_ = e->position();
    drag_view_ = view_;
}

void MapCanvas::mouseMoveEvent(QMouseEvent* e) {
    if (drag_from_ && (e->buttons() & Qt::LeftButton) && view_ != std::array<double, 4>{0, 0, 1, 1}) {
        const QRectF f = full(target());
        const double dx = -(e->position().x() - drag_from_->x()) / f.width();
        const double dy = -(e->position().y() - drag_from_->y()) / f.height();
        set_view({drag_view_[0] + dx, drag_view_[1] + dy, drag_view_[2] + dx, drag_view_[3] + dy});
    }
    if (on_hover) {
        const auto px = pixel(e->position());
        on_hover(px ? px->x() : -1, px ? px->y() : -1);
    }
}

void MapCanvas::mouseReleaseEvent(QMouseEvent* e) {
    if (drag_from_ && (e->position() - *drag_from_).manhattanLength() < 4 && on_click) {
        if (const auto px = pixel(e->position())) on_click(px->x(), px->y());
    }
    drag_from_.reset();
}

void MapCanvas::mouseDoubleClickEvent(QMouseEvent*) { reset_view(); }

void MapCanvas::leaveEvent(QEvent*) {
    if (on_hover) on_hover(-1, -1);
}

// ------------------------------------------------------------------------------------------------ ColorBar
ColorBar::ColorBar(QWidget* parent) : QWidget(parent) { setMinimumHeight(54); }

void ColorBar::set(const std::array<uint8_t, 768>& lut, double lo, double hi, const QString& label, bool log,
                   int64_t nodata_cells, std::vector<std::pair<double, QColor>> level_marks) {
    lut_ = lut;
    lo_ = lo, hi_ = hi;
    label_ = label;
    log_ = log;
    nodata_ = nodata_cells;
    marks_ = std::move(level_marks);
    shown_ = true;
    update();
}

void ColorBar::clear() {
    shown_ = false;
    update();
}

void ColorBar::paintEvent(QPaintEvent*) {
    if (!shown_) return;
    QPainter p(this);
    const QFontMetricsF fm(p.font());
    const double key_w = nodata_ > 0 ? fm.horizontalAdvance("no value") + 26 : 0;
    const QRectF bar(kMarginLeft, 4, std::max(40.0, width() - kMarginLeft - kMarginRight - key_w), 14);
    QImage strip(256, 1, QImage::Format_RGB888);
    for (int i = 0; i < 256; i++) strip.setPixelColor(i, 0, QColor(lut_[size_t(3 * i)], lut_[size_t(3 * i + 1)], lut_[size_t(3 * i + 2)]));
    p.setRenderHint(QPainter::SmoothPixmapTransform, true);
    p.drawImage(bar, strip);
    const QColor ink = palette().color(QPalette::WindowText);
    // the contour levels drawn, marked across the bar
    for (const auto& [v, c] : marks_) {
        if (!(v >= lo_ && v <= hi_) || hi_ <= lo_) continue;
        const double x = bar.left() + (v - lo_) / (hi_ - lo_) * bar.width();
        p.setPen(QPen(c, 1.2));
        p.drawLine(QPointF(x, bar.top()), QPointF(x, bar.bottom()));
    }
    p.setPen(ink);
    p.drawRect(bar);
    // round ticks (whole decades, 10^k, on a log map), labels that would collide dropped
    double last_right = -1e9;
    if (hi_ > lo_)
        for (const auto& [v, text] : ex::colorbar_ticks(lo_, hi_, log_, 6)) {
            const double x = bar.left() + (v - lo_) / (hi_ - lo_) * bar.width();
            p.drawLine(QPointF(x, bar.bottom()), QPointF(x, bar.bottom() + 4));
            const QString t = QString::fromStdString(text);
            const double tw = fm.horizontalAdvance(t);
            if (x - tw / 2 > last_right + 6) {
                p.drawText(QPointF(x - tw / 2, bar.bottom() + 5 + fm.ascent()), t);
                last_right = x + tw / 2;
            }
        }
    p.drawText(QRectF(bar.left(), bar.bottom() + 5 + fm.height(), bar.width(), fm.height() + 2), Qt::AlignHCenter,
               label_);
    if (nodata_ > 0) {             // the "no value" grey: NaN, or a log map's cells <= 0
        const QRectF sw(bar.right() + 12, bar.top(), 14, bar.height());
        const auto g = ex::kNoDataRgb;
        p.fillRect(sw, QColor(g[0], g[1], g[2]));
        p.drawRect(sw);
        p.drawText(QPointF(sw.left() - 4, bar.bottom() + 5 + fm.ascent()), "no value");
    }
}

}  // namespace lamina::app
