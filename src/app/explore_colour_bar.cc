#include "explore_colour_bar.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <QColor>
#include <QFontMetricsF>
#include <QImage>
#include <QPaintEvent>
#include <QPainter>
#include <QPalette>
#include <QPen>
#include <QPointF>
#include <QRectF>
#include <QString>
#include <QWidget>

#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_view.h"
#include "explore_canvas_strokes.h"
#include "text.h"

namespace lamina::app {

namespace ex = lamina::explore;

ColorBar::ColorBar(QWidget* parent) : QWidget(parent) { setMinimumHeight(54); }

void ColorBar::set(const std::string& cmap, double lo, double hi, const QString& label, bool log, int64_t nodata_cells,
                   std::vector<std::pair<double, QColor>> level_marks) {
    lut_ = ex::lut_over(cmap, lo, hi);
    const ex::NamedColours* named = ex::named_colours(cmap);
    names_ = named ? named->names : std::vector<std::string>{};
    bands_ = ex::band_ticks(cmap, lo, hi, log);
    light_.reset();
    lo_ = lo, hi_ = hi;
    label_ = label;
    log_ = log;
    nodata_ = nodata_cells;
    marks_ = std::move(level_marks);
    ticks_.clear();
    shown_ = true;
    update();
}

void ColorBar::set(const std::array<uint8_t, 768>& lut, double lo, double hi, const QString& label, bool log,
                   std::vector<std::pair<double, std::string>> ticks) {
    set("", lo, hi, label, log, 0);
    lut_ = lut, ticks_ = std::move(ticks);
}

void ColorBar::set_light(double lo, double hi, double floor, bool full) {
    light_ = {lo, hi, floor};
    if (full) lut_ = ex::full_bright(lut_);
    update();
}

void ColorBar::set_span(double left, double right) {
    if (left == span_l_ && right == span_r_) return;
    span_l_ = left, span_r_ = right;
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
    const bool span = span_l_ < span_r_ && span_l_ >= 0 && span_r_ <= width();
    const double l = whole_ ? 1 : span ? span_l_ : kMarginLeft, r = whole_ ? width() - 2 : span ? span_r_ : width() - kMarginRight;
    const double light_w = light_ ? std::clamp(0.2 * (r - l), 70.0, 160.0) : 0;
    const QRectF bar(l, 4, std::max(40.0, r - l - key_w - (light_ ? light_w + 30 : 0)), 14);
    QImage strip(256, 1, QImage::Format_RGB888);
    for (int i = 0; i < 256; i++) strip.setPixelColor(i, 0, QColor(lut_[size_t(3 * i)], lut_[size_t(3 * i + 1)], lut_[size_t(3 * i + 2)]));
    p.setRenderHint(QPainter::SmoothPixmapTransform, names_.empty() && bands_.empty());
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
    // round ticks (whole decades, 10^k, on a log map), labels that would collide dropped; the names of the values
    const auto ticks_at = [&](const QRectF& b, double lo, double hi, const std::vector<std::pair<double, std::string>>& ticks) {
        double last_right = -1e9;
        if (!(hi > lo)) return;
        for (const auto& [v, text] : ticks) {
            const double x = b.left() + (v - lo) / (hi - lo) * b.width();
            p.drawLine(QPointF(x, b.bottom()), QPointF(x, b.bottom() + 4));
            const QString t = QString::fromStdString(text);
            const double tw = fm.horizontalAdvance(t);
            const double left = std::clamp(x - tw / 2, 0.0, std::max(0.0, width() - tw));        // (a label at the bar's end: whole)
            if (left > last_right + 6) {
                p.drawText(QPointF(left, b.bottom() + 5 + fm.ascent()), t);
                last_right = left + tw;
            }
        }
    };
    std::vector<std::pair<double, std::string>> ticks = bands_;
    for (size_t k = 0; k < names_.size(); k++)
        if (double(k) >= lo_ && double(k) <= hi_) ticks.emplace_back(double(k), names_[k]);
    if (names_.empty() && bands_.empty()) ticks = ticks_.empty() ? ex::colorbar_ticks(lo_, hi_, log_, 6) : ticks_;
    ticks_at(bar, lo_, hi_, ticks);
    if (label_on_)
        p.drawText(QRectF(bar.left(), bar.bottom() + 5 + fm.height(), bar.width(), fm.height() + 2), Qt::AlignHCenter | Qt::TextDontClip, drawn(label_));
    if (light_) {                  // the brightness: a grey as dark as the density makes the colours
        const QRectF b(bar.right() + 30, bar.top(), light_w, bar.height());
        const auto [lo, hi, floor] = *light_;
        for (int i = 0; i < 256; i++) {
            const int g = int(std::lround(255 * ex::lightness(std::pow(10.0, lo + (i + 0.5) / 256 * (hi - lo)), lo, hi, floor)));
            strip.setPixelColor(i, 0, QColor(g, g, g));
        }
        p.setRenderHint(QPainter::SmoothPixmapTransform, true);
        p.drawImage(b, strip);
        p.drawRect(b);
        ticks_at(b, lo, hi, ex::light_ticks(lo, hi));
        if (label_on_)
            p.drawText(QRectF(b.left(), b.bottom() + 5 + fm.height(), b.width(), fm.height() + 2), Qt::AlignHCenter | Qt::TextDontClip,
                       drawn(qs(ex::field_label_base("density"))));
    }
    if (nodata_ > 0) {             // the "no value" grey: NaN, or a log map's cells <= 0
        const QRectF sw(bar.right() + 12 + (light_ ? light_w + 30 : 0), bar.top(), 14, bar.height());
        const auto g = ex::kNoDataRgb;
        p.fillRect(sw, QColor(g[0], g[1], g[2]));
        p.drawRect(sw);
        p.drawText(QPointF(sw.left() - 4, bar.bottom() + 5 + fm.ascent()), "no value");
    }
}

}  // namespace lamina::app
