// The Explore tab's map (explore_canvas.h): its axes and scale bar, the keys of the arrows and marks, the labels of
// a figure grid's panels.
#include "explore_canvas.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include <QColor>
#include <QFont>
#include <QFontMetricsF>
#include <QImage>
#include <QLineF>
#include <QPainter>
#include <QPainterPath>
#include <QPalette>
#include <QPen>
#include <QPointF>
#include <QRectF>
#include <QString>
#include <QStringList>

#include "../analysis/explore/explore_view.h"
#include "explore_canvas_paint.h"
#include "explore_canvas_strokes.h"
#include "explore_void_draw.h"
#include "overlay_style.h"
#include "text.h"

namespace lamina::app {

namespace ex = lamina::explore;

namespace {

QString num_text(double v, const std::vector<double>& ticks) { return QString::fromStdString(ex::tick_text(v, ticks)); }

}  // namespace

// what the marks' colours are, in the picture's top-right corner, under the flow lines' key
void MapCanvas::draw_mark_key(QPainter& p, const QRectF& t) {
    std::vector<MarkLayer::Key> key;
    for (const auto& m : *in_.over) key.insert(key.end(), m.key.begin(), m.key.end());
    if (key.empty()) return;
    const QFontMetricsF fm(p.font());
    const double pt = logicalDpiY() / 72.0, line = fm.height() + 2;
    double w = 0, half = 8;                       // (a line's half length; one to scale has its own)
    for (const auto& k : key) w = std::max(w, fm.horizontalAdvance(k.text)), half = std::max(half, 0.5 * k.length * full(t).width());
    w += 2 * (half - 8);
    const double top = t.top() + 6 + (in_.flow && !in_.flow->key_label.isEmpty() ? 2 * fm.height() + 22 : 0);
    const QRectF box(t.right() - w - 42, top, w + 36, line * double(key.size()) + 8);
    if (box.left() < t.left() || box.bottom() > t.bottom()) return;
    p.save();
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setPen(Qt::NoPen);
    p.setBrush(QColor(0, 0, 0, 150));
    p.drawRoundedRect(box, 4, 4);
    for (size_t j = 0; j < key.size(); j++) {
        const double y = box.top() + 4 + line * (double(j) + 0.5);
        const QPointF c(box.left() + 7 + half, y);
        const double r = 2.5 * pt, h = key[j].length > 0 ? 0.5 * key[j].length * full(t).width() : 8;
        if (key[j].shape == 'o') {
            p.setPen(QPen(Qt::white, 0.9 * pt));
            p.setBrush(key[j].colour);
            p.drawEllipse(c, r, r);
        } else {
            p.setPen(QPen(key[j].colour, 1.8 * pt, Qt::SolidLine, Qt::RoundCap));
            p.setBrush(Qt::NoBrush);
            p.drawLine(c - QPointF(h, 0), c + QPointF(h, 0));
        }
        p.setPen(Qt::white);
        p.drawText(QRectF(box.left() + 14 + 2 * half, y - 0.5 * line, w + 4, line), Qt::AlignLeft | Qt::AlignVCenter, key[j].text);
    }
    p.restore();
}

// the nested zoom's squares and lines, black on a white edge (seen over a dark map)
void MapCanvas::draw_links(QPainter& p, const QRectF& t) {
    if (link_rects_.empty() && link_lines_.empty()) return;
    const QRectF f = full(t);
    const double s = f.width() / w_;
    p.save();
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setBrush(Qt::NoBrush);
    for (const QPen& pen : {QPen(QColor(255, 255, 255, 215), 3.4), QPen(QColor(Qt::black), 1.5)}) {
        p.setPen(pen);
        for (const auto& r : link_rects_)
            p.drawRect(QRectF(f.left() + r[0] * s, f.top() + r[1] * s, (r[2] - r[0]) * s, (r[3] - r[1]) * s));
        for (const auto& l : link_lines_)
            p.drawLine(QPointF(f.left() + l[0] * s, f.top() + l[1] * s), QPointF(f.left() + l[2] * s, f.top() + l[3] * s));
    }
    p.restore();
}

// how low the keys in the picture's top-right corner reach that the voids' come under
double MapCanvas::keys_height() const {
    const QFontMetricsF fm(font());
    double h = in_.flow && !in_.flow->key_label.isEmpty() ? 2 * fm.height() + 22 : 0;
    size_t lines = 0;
    for (const auto& m : *in_.over) lines += m.key.size();
    return lines ? h + (fm.height() + 2) * double(lines) + 14 : h;
}

// the chosen void over the others, the rest faded, and its number: in its emptiest place, above or below it where it is small
void MapCanvas::draw_void_mark(QPainter& p, const QRectF& t) {
    if (!in_.voids) return;
    const QRectF f = ofull(t);
    const double s = f.width() / ow();
    QTransform to;
    to.translate(f.left(), f.top());
    to.scale(s, s);
    if (void_mark_ && !void_mark_->over.shapes.empty()) paint_void_shapes(p, void_mark_->over, {to, t, 1, true});
    if (!in_.voids->keys.empty()) paint_void_keys(p, *in_.voids, t, to, keys_height());
    if (!void_mark_ || no_mark_) return;
    p.save();
    p.setRenderHint(QPainter::Antialiasing, true);
    QFont font = p.font();
    font.setBold(true);
    if (font.pointSizeF() > 0) font.setPointSizeF(font.pointSizeF() * 1.25);
    const QFontMetricsF fm(font);
    const double tw = fm.horizontalAdvance(void_mark_->text), th = fm.capHeight();
    auto number = [&](QPointF c) {
        const double dx = tw / 2 + 5, dy = th / 2 + 5;
        c.setX(std::clamp(c.x(), t.left() + dx, std::max(t.left() + dx, t.right() - dx)));
        c.setY(std::clamp(c.y(), t.top() + dy, std::max(t.top() + dy, t.bottom() - dy)));
        QPainterPath path;
        path.addText(c.x() - tw / 2, c.y() + th / 2, font, void_mark_->text);
        p.strokePath(path, QPen(QColor(0, 0, 0, 190), 3.5, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        p.fillPath(path, Qt::white);
    };
    for (const VoidShape& o : void_mark_->over.shapes) {
        const QRectF r = to.mapRect(o.area.boundingRect());
        if (!r.intersects(t)) continue;
        const QPointF c = to.map(o.middle);
        const bool small = std::min(r.width(), r.height()) < 1.6 * std::max(tw, 2 * th);
        const bool dot = std::any_of(void_mark_->over.marks.begin(), void_mark_->over.marks.end(),
                                     [&](const auto& m) { return QLineF(to.map(QPointF(m.x, m.y)), c).length() < th + 6; });
        const double beside = th / 2 + 6, room = r.top() - beside - th / 2 - 5 - t.top();
        number(small ? QPointF(r.center().x(), room < 0 ? r.bottom() + beside : r.top() - beside) : dot ? QPointF(c.x(), c.y() - th / 2 - 8) : c);
    }
    if (void_mark_->over.shapes.empty())
        for (const auto& m : void_mark_->over.marks) {
            const QPointF c = to.map(QPointF(m.x, m.y));
            if (t.contains(c)) number(QPointF(c.x(), c.y() - th / 2 - 8));
        }
    p.restore();
}

namespace {

constexpr double kSmallLabel = 0.85;       // of the font: a panel's bar's numbers, and its label where the tile is narrow

}  // namespace

// a panel's label, white on a dark box at its tile's corner (several lines: what differs), no wider than
// the tile: in smaller letters, then a long line broken once at a space, and what is still too long cut
void MapCanvas::draw_panel_labels(QPainter& p, const QRectF& t) {
    if (panel_labels_.empty()) return;
    const QRectF f = full(t);
    const double s = f.width() / w_;
    p.save();
    const QFont usual = p.font();
    for (const auto& l : panel_labels_) {
        const QRectF tile(f.left() + l.x * s, f.top() + l.y * s, l.w * s, l.h * s);
        QStringList lines = l.text.split('\n');
        const double room = std::max(0.0, tile.width() - 22);
        double w = 0;
        for (const auto& ln : lines) w = std::max(w, QFontMetricsF(usual).horizontalAdvance(ln));
        QFont font = usual;
        if (l.w > 0 && w > room && font.pointSizeF() > 0) font.setPointSizeF(std::max(kSmallLabel, 0.99 * room / w) * font.pointSizeF());
        p.setFont(font);
        const QFontMetricsF fm(font);
        if (l.w > 0) {
            QStringList broken;
            for (const auto& ln : lines) {
                qsizetype at = -1;
                if (fm.horizontalAdvance(ln) > room)
                    for (qsizetype k = ln.indexOf(' '); k > 0 && fm.horizontalAdvance(ln.left(k)) <= room; k = ln.indexOf(' ', k + 1)) at = k;
                if (at > 0) broken << ln.left(at);
                broken << ln.mid(at + 1);
            }
            if (fm.height() * broken.size() < 0.4 * tile.height()) lines = broken;
            for (auto& ln : lines) ln = fm.elidedText(ln, Qt::ElideRight, room);
        }
        w = 0;
        for (const auto& ln : lines) w = std::max(w, fm.horizontalAdvance(ln));
        const QRectF box(tile.left() + 6, tile.top() + 6, w + 10, fm.height() * lines.size() + 6);
        p.setPen(Qt::NoPen);
        p.setBrush(QColor(0, 0, 0, 165));
        p.setRenderHint(QPainter::Antialiasing, true);
        p.drawRoundedRect(box, 3, 3);
        p.setPen(Qt::white);
        p.drawText(box.adjusted(5, 3, -5, -3), Qt::AlignLeft | Qt::AlignTop, drawn(lines.join('\n')));
        p.setFont(usual);
        if (!l.cmap.empty()) draw_panel_bar(p, l, tile, box.bottom());
    }
    p.restore();
}

std::vector<std::pair<double, std::string>> PanelLabel::ticks() const {
    std::vector<std::pair<double, std::string>> t;
    if (const ex::NamedColours* named = ex::named_colours(cmap)) {
        for (size_t k = 0; k < named->names.size(); k++)
            if (double(k) >= lo && double(k) <= hi) t.emplace_back(double(k), named->names[k]);
        return t;
    }
    t = ex::band_ticks(cmap, lo, hi, log);
    return t.empty() ? ex::colorbar_ticks(lo, hi, log, 3) : t;
}

// a panel's own colour bar with its numbers, on a dark box as its label is ('under': the label's lower edge; none in a
// tile without the room)
void MapCanvas::draw_panel_bar(QPainter& p, const PanelLabel& l, const QRectF& tile, double under) const {
    p.save();
    QFont small = p.font();
    if (small.pointSizeF() > 0) small.setPointSizeF(kSmallLabel * small.pointSizeF());
    p.setFont(small);
    const QFontMetricsF fm(small);
    const auto ticks = l.ticks();
    const auto* named = ex::named_colours(l.cmap);
    double names = 0;
    if (named) {
        for (const auto& [_, name] : ticks) names = std::max(names, fm.horizontalAdvance(QString::fromStdString(name)) + 8);
        names *= double(ticks.size());
    }
    // (a flat colour for each count of streams: each its number)
    const bool bands = !ex::band_ticks(l.cmap, l.lo, l.hi, l.log).empty();
    double least = names;
    if (bands) least = double(ticks.size()) * (0.5 * (fm.horizontalAdvance("9") + fm.horizontalAdvance(QString::fromStdString(ticks.back().second))) + 7);
    const double room = tile.width() - 12 - 16, bw = std::min(room, std::max(least, std::clamp(0.45 * tile.width(), 90.0, 180.0)));
    if (names > room) {                      // the names do not fit side by side: one under the other
        const double line = fm.height() + 1, wide = names / double(ticks.size()) - 8, tall = line * double(ticks.size()) + 6;
        const QRectF box(tile.left() + 6, tile.bottom() - 6 - tall, std::min(wide + 34, tile.width() - 12), tall);
        if (box.top() >= under + 4) {
            p.setPen(Qt::NoPen);
            p.setBrush(QColor(0, 0, 0, 165));
            p.drawRoundedRect(box, 3, 3);
            for (size_t k = 0; k < ticks.size(); k++) {
                const auto& c = named->rgb[size_t(ticks[k].first)];
                const double top = box.top() + 3 + line * double(k);
                p.setPen(Qt::white);
                p.setBrush(QColor(c[0], c[1], c[2]));
                p.drawRect(QRectF(box.left() + 7, top + 0.5 * line - 4.5, 12, 9));
                p.drawText(QPointF(box.left() + 26, top + fm.ascent()), fm.elidedText(QString::fromStdString(ticks[k].second), Qt::ElideMiddle, box.width() - 32));
            }
        }
        p.restore();
        return;
    }
    const double unit = l.unit.isEmpty() ? 0 : fm.horizontalAdvance(l.unit) + 6;
    const bool say = bw + unit <= room;
    const double height = 5 + 8 + 4 + fm.height() + 2;
    const QRectF box(tile.left() + 6, tile.bottom() - 6 - height, bw + (say ? unit : 0) + 16, height);
    if (bw < 60 || box.top() < under + 4) {
        p.restore();
        return;
    }
    p.setPen(Qt::NoPen);
    p.setBrush(QColor(0, 0, 0, 165));
    p.drawRoundedRect(box, 3, 3);
    const QRectF bar(box.left() + 8, box.top() + 5, bw, 8);
    const auto lut = ex::lut_over(l.cmap, l.lo, l.hi);
    QImage strip(256, 1, QImage::Format_RGB888);
    for (int i = 0; i < 256; i++) strip.setPixelColor(i, 0, QColor(lut[size_t(3 * i)], lut[size_t(3 * i + 1)], lut[size_t(3 * i + 2)]));
    p.setRenderHint(QPainter::SmoothPixmapTransform, names == 0 && !bands);
    p.drawImage(bar, strip);
    p.setPen(Qt::white);
    p.setBrush(Qt::NoBrush);
    p.drawRect(bar);
    if (say) p.drawText(QPointF(bar.right() + 6, bar.center().y() + 0.5 * fm.ascent() - 1), l.unit);
    double last_right = -1e9;
    size_t left_over = ticks.size();
    for (const auto& [v, text] : ticks) {
        if (!(l.hi > l.lo)) break;
        const double x = bar.left() + (v - l.lo) / (l.hi - l.lo) * bar.width();
        p.drawLine(QPointF(x, bar.bottom()), QPointF(x, bar.bottom() + 3));
        if (left_over--; bands && least > bw && left_over % 2) continue;       // (no room for all: every other one, the last among them)
        const QString t = QString::fromStdString(text);
        const double tw = fm.horizontalAdvance(t), left = std::clamp(x - tw / 2, box.left() + 3, box.right() - 3 - tw);
        if (left < last_right + 6) continue;
        p.drawText(QPointF(left, bar.bottom() + 4 + fm.ascent()), t);
        last_right = left + tw;
    }
    p.restore();
}

// the arrows' key: a round speed's arrow and its value, in the lower-right corner
void MapCanvas::draw_arrow_key(QPainter& p, const QRectF& t) {
    if (!in_.arrows || in_.arrows->x.empty()) return;
    const ArrowLayer& a = *in_.arrows;
    if (!(a.key_speed > 0 && a.key_length > 0)) return;
    p.setRenderHint(QPainter::Antialiasing, true);
    const double len = a.key_length * arrow_unit(a, full(t), w_, h_);
    const QString text = QString::number(a.key_speed, 'g', 6) + " " + a.unit;
    const QFontMetricsF fm(p.font());
    const double bw = std::max(len, fm.horizontalAdvance(text)) + 16, bh = fm.height() + 18;
    const QRectF box(t.right() - bw - 6, t.bottom() - bh - 6, bw, bh);
    p.setPen(Qt::NoPen);
    p.setBrush(QColor(0, 0, 0, 120));
    p.drawRoundedRect(box, 4, 4);
    std::vector<QLineF> lines;
    add_arrow(lines, box.center().x() - len / 2, box.top() + 8, len, 0);
    for (const QPen& pen : arrow_pens()) p.setPen(pen), p.drawLines(lines.data(), int(lines.size()));
    p.setPen(Qt::white);
    p.drawText(QRectF(box.left(), box.top() + 12, box.width(), fm.height() + 4), Qt::AlignCenter, text);
}

void MapCanvas::draw_axes(QPainter& p, const QRectF& t) {
    // the units of the part shown: x left to right, y bottom to top
    const double ax0 = axes_.x0 + (axes_.x1 - axes_.x0) * view_[0], ax1 = axes_.x0 + (axes_.x1 - axes_.x0) * view_[2];
    const double ay1 = axes_.y1 - (axes_.y1 - axes_.y0) * view_[1], ay0 = axes_.y1 - (axes_.y1 - axes_.y0) * view_[3];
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
        if (!x_axis_) continue;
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
    const QString unit = axes_.unit.isEmpty() ? QString() : " [" + axes_.unit + "]";
    if (x_axis_)
        p.drawText(QRectF(t.left(), t.bottom() + 4 + fm.height(), t.width(), fm.height() + 2), Qt::AlignHCenter,
                   axes_.x_name + unit);
    p.save();
    p.translate(t.left() - kMarginLeft + 12, t.center().y());   // (beside its numbers, also where the picture is centred)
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
        const bool on_white = axes_.light || (in_.arrows && in_.arrows->painted);
        const QColor bar = on_white ? Qt::black : Qt::white, halo = on_white ? QColor(255, 255, 255, 230) : QColor(0, 0, 0, 170);
        p.setRenderHint(QPainter::Antialiasing, true);
        p.setPen(QPen(halo, on_white ? 7.0 : 4.5, Qt::SolidLine, Qt::FlatCap));
        p.drawLine(a, b);
        p.setPen(QPen(bar, 2.0, Qt::SolidLine, Qt::FlatCap));
        p.drawLine(a, b);
        const QString text = QString::fromStdString(ex::tick_text(len, {len})) + " " + axes_.unit;
        QPainterPath path;
        path.addText(a.x(), a.y() - 6, p.font(), text);
        p.setPen(QPen(halo, on_white ? 5.0 : 2.5));
        p.drawPath(path);
        p.fillPath(path, bar);
    }
}

}  // namespace lamina::app
