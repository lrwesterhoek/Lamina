#include "phase_chart.h"

#include <QFontMetricsF>
#include <QPainter>
#include <QPen>

#include <algorithm>
#include <cmath>

#include "../analysis/explore/explore_view.h"
#include "explore_canvas_strokes.h"

namespace lamina::app {

namespace ex = lamina::explore;

namespace {
constexpr double kLeft = kMarginLeft, kRight = kMarginRight, kTop = 2, kBottom = kMarginBottom;      // the canvas's sides: the chart in line with the map
QString num(double v, const std::vector<double>& ticks) { return QString::fromStdString(ex::tick_text(v, ticks)); }
}  // namespace

PhaseChart::PhaseChart(QWidget* parent) : QWidget(parent) {
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    setToolTip("Every stream along the dashed line. Grey: three streams or more");
}

void PhaseChart::set(std::shared_ptr<const PhaseCurve> c) {
    curve_ = std::move(c);
    dots_ = QImage();
    update();
}

void PhaseChart::set_words(const QString& t) {
    if (t == words_) return;
    words_ = t;
    update();
}

void PhaseChart::set_span(double left, double right) {
    if (left == left_ && right == right_) return;
    left_ = left, right_ = right;
    update();
}

void PhaseChart::set_ends(double x0, double x1, const QString& name) {
    if (x0 == x0_ && x1 == x1_ && name == name_) return;
    x0_ = x0, x1_ = x1, name_ = name;
    update();
}

QRectF PhaseChart::plot() const {
    const bool span = left_ < right_;
    const double l = span ? left_ : kLeft, r = span ? right_ : width() - kRight;
    return QRectF(QPointF(l, kTop), QPointF(std::max(l + 10, r), std::max(kTop + 10.0, height() - kBottom)));
}

// all the dark edges first: where the curve crosses itself neither line cuts the other
void PhaseChart::draw_dots(QPainter& p, const QRectF& t) const {
    const PhaseCurve& c = *curve_;
    const double pt = logicalDpiY() / 72.0;
    std::vector<QPointF> dots(c.x.size());
    for (size_t k = 0; k < dots.size(); k++) dots[k] = {across(t, c.x[k]), up(t, c.v[k])};
    p.setPen(QPen(QColor(25, 20, 35), 3.1 * pt, Qt::SolidLine, Qt::RoundCap));
    p.drawPoints(dots.data(), int(dots.size()));
    const auto lut = ex::lut(kPhaseColours);
    const auto colour = [&](size_t k) {
        const double d = c.density[k] > 0 ? (std::log10(c.density[k]) - c.lo) / (c.hi - c.lo) : 0;
        return std::clamp(int(d * 256), 0, 255);
    };
    for (size_t k = 0; k < dots.size();) {              // (in the order of the density: runs of one colour)
        const int j = colour(k);
        size_t e = k;
        while (e < dots.size() && colour(e) == j) e++;
        p.setPen(QPen(QColor(lut[size_t(3 * j)], lut[size_t(3 * j + 1)], lut[size_t(3 * j + 2)]), 2.1 * pt, Qt::SolidLine, Qt::RoundCap));
        p.drawPoints(dots.data() + k, int(e - k));
        k = e;
    }
}

void PhaseChart::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.fillRect(rect(), palette().window());
    const QRectF t = plot();
    const QFontMetricsF fm(p.font());
    const QColor ink = palette().color(QPalette::WindowText);
    const double pt = logicalDpiY() / 72.0;
    p.fillRect(t, Qt::white);                           // (the dots' colours need a light ground, also in a dark window)
    if (curve_ && x1_ > x0_ && curve_->v1 > curve_->v0) {
        const PhaseCurve& c = *curve_;
        p.save();
        p.setClipRect(t);
        for (const auto& b : c.folded) p.fillRect(QRectF(QPointF(across(t, b[0]), t.top()), QPointF(across(t, b[1]), t.bottom())), QColor(228, 228, 231));
        p.setPen(QPen(QColor(150, 150, 155), 0.8, Qt::DashLine));
        p.drawLine(QPointF(t.left(), up(t, 0)), QPointF(t.right(), up(t, 0)));
        const double dpr = devicePixelRatioF();
        const std::array<double, 7> key{t.left(), t.right(), t.height(), dpr, x0_, x1_, double(width())};
        if (dots_.isNull() || key != dots_key_) {
            dots_ = QImage((QSizeF(size()) * dpr).toSize(), QImage::Format_ARGB32_Premultiplied);
            dots_.setDevicePixelRatio(dpr);
            dots_.fill(Qt::transparent);
            QPainter q(&dots_);
            q.setRenderHint(QPainter::Antialiasing, true);
            draw_dots(q, t);
            dots_key_ = key;
        }
        p.drawImage(QPointF(0, 0), dots_);
        p.setRenderHint(QPainter::Antialiasing, true);
        const QColor dark(40, 40, 45);
        const auto say = [&](const QString& text, QPointF at) {       // (readable also over the curve)
            p.fillRect(QRectF(at.x() - 3, at.y() - fm.ascent(), fm.horizontalAdvance(text) + 6, fm.height()), QColor(255, 255, 255, 200));
            p.setPen(dark);
            p.drawText(at, text);
        };
        if (c.spacing > 0 && c.spacing < 0.5 * (x1_ - x0_)) {      // the distance between the particles, bottom left
            const double w = c.spacing / (x1_ - x0_) * t.width(), x = t.left() + 12, y = t.bottom() - 12;
            p.setPen(QPen(dark, 1.2 * pt, Qt::SolidLine, Qt::FlatCap));
            p.drawLine(QPointF(x, y), QPointF(x + w, y));
            for (const double e : {x, x + w}) p.drawLine(QPointF(e, y - 3), QPointF(e, y + 3));
            say(kPhaseSpacing, QPointF(x + w + 7, y + 0.35 * fm.ascent()));
        }
        if (!c.note.isEmpty()) say(c.note, QPointF(t.right() - 8 - fm.horizontalAdvance(c.note), t.top() + 4 + fm.ascent()));      // (the curve falls: empty there)
        p.restore();
    } else if (!words_.isEmpty()) {
        p.setPen(QColor(90, 90, 95));
        p.drawText(t.adjusted(8, 8, -8, -8), Qt::AlignCenter | Qt::TextWordWrap, words_);
    }
    // the axes, as the map's
    p.setRenderHint(QPainter::Antialiasing, false);
    p.setPen(ink);
    p.setBrush(Qt::NoBrush);
    p.drawRect(t);
    if (!(x1_ > x0_)) return;
    const auto xt = ex::nice_ticks(x0_, x1_, 6);
    double last_right = -1e9;
    for (double v : xt) {
        const double x = across(t, v);
        p.drawLine(QPointF(x, t.bottom()), QPointF(x, t.bottom() + 4));
        const QString text = num(v, xt);
        const double w = fm.horizontalAdvance(text);
        if (x - w / 2 > last_right + 6) p.drawText(QPointF(x - w / 2, t.bottom() + 5 + fm.ascent()), text), last_right = x + w / 2;
    }
    if (curve_ && curve_->v1 > curve_->v0) {
        const auto yt = ex::nice_ticks(curve_->v0, curve_->v1, t.height() > 200 ? 6 : 4);
        double last_top = 1e9;
        for (double v : yt) {
            const double y = up(t, v);
            p.drawLine(QPointF(t.left() - 4, y), QPointF(t.left(), y));
            const QString text = num(v, yt);
            if (y + fm.height() / 2 < last_top - 2) p.drawText(QPointF(t.left() - 6 - fm.horizontalAdvance(text), y + fm.ascent() / 2 - 1), text), last_top = y - fm.height() / 2;
        }
    }
    if (!name_.isEmpty()) p.drawText(QRectF(t.left(), t.bottom() + 4 + fm.height(), t.width(), fm.height() + 2), Qt::AlignHCenter, name_ + " [Mpc]");
    const QString speed = QString(kPhaseSpeed) + " [km/s]";
    p.save();
    p.translate(t.left() - kLeft + 12, t.center().y());
    p.rotate(-90);
    p.drawText(QRectF(-0.5 * height(), -fm.height(), height(), fm.height() + 2), Qt::AlignHCenter | Qt::TextDontClip,
               fm.horizontalAdvance(speed) < height() ? speed : "velocity [km/s]");
    p.restore();
}

}  // namespace lamina::app
