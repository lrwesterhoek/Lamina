// The Explore tab's 3D page (explore_3d_ui.h): the transfer function (the range, its boxes and sliders, the opacity).
#include "explore_3d_ui.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <QCheckBox>
#include <QColor>
#include <QLineEdit>
#include <QSlider>
#include <QString>

#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_view.h"
#include "../analysis/explore/presets3d.h"
#include "../analysis/explore/volume3d.h"
#include "app_style.h"
#include "explore_3d_make.h"
#include "explore_colour_bar.h"
#include "explore_map_titles.h"
#include "explore_rows.h"
#include "explore_tab.h"
#include "text.h"
#include "view3d_ui.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace vol = lamina::explore::vol;
namespace ps = lamina::explore::presets;

namespace {

// a value s on the volume's scale (a slider's; an end of the range at the start) as the shortest number of the field's unit
// within a tenth of 'step', the slider's: the box says what is drawn
double short_value(double s, double step, bool log) {
    const double v = log ? std::pow(10.0, s) : s, room = 0.1 * step * (log ? std::log(10.0) * v : 1.0);
    if (!log && std::abs(v) <= room) return 0.0;
    for (int digits = 1; digits <= 15; digits++)
        if (const double t = QString::number(v, 'g', digits).toDouble(); std::abs(t - v) <= room) return log ? std::log10(t) : t;
    return s;
}

}  // namespace

std::pair<double, double> View3DPanel::span() const {
    if (!res_ || !res_->prep) return {0.0, 1.0};
    const auto [a, b] = res_->prep->qrange;
    if (res_->req.c.symmetric) return {0.0, std::max({std::abs(a), std::abs(b), 1e-30})};
    if (const auto* named = ex::named_colours(res_->req.c.cmap)) return named->range();
    return {a, b};
}

void View3DPanel::sliders() {
    if (!tf_) return;
    const auto [a, b] = span();
    for (auto [sl, val] : {std::pair<QSlider*, double>{lo_, tf_->lo}, {hi_, tf_->hi}}) {
        sl->blockSignals(true);
        sl->setValue(int(std::lround(std::clamp((val - a) / (b - a), 0.0, 1.0) * sl->maximum())));
        sl->blockSignals(false);
    }
}

int View3DPanel::opacity_position(double opacity) {
    const double lo = vol::kOpacityMin, hi = vol::kOpacityMax;
    return int(std::lround(100.0 * std::log(std::clamp(opacity, lo, hi) / lo) / std::log(hi / lo)));
}

double View3DPanel::opacity_value() const {
    const double lo = vol::kOpacityMin, hi = vol::kOpacityMax;
    return lo * std::pow(hi / lo, opacity_->value() / 100.0);
}

// an end of the range in the field's own unit: a number as it was typed, any other to six digits; of a class map the first
// or the last class shown
QString View3DPanel::value_text(double s, bool top) const {
    if (const auto* named = res_ ? ex::named_colours(res_->req.c.cmap) : nullptr)
        return QString::number(std::clamp<int>(int(top ? std::ceil(s - 0.5) : std::floor(s + 0.5)), 0, int(named->names.size()) - 1));
    const double v = res_ && res_->req.c.log ? std::pow(10.0, s) : s;
    for (int digits = 6; digits <= 9; digits++)
        if (const QString t = QString::number(v, 'g', digits); std::abs(t.toDouble() - v) <= 1e-12 * std::abs(v)) return t;
    return QString::number(v, 'g', 6);
}

// what is typed in a box, on the volume's scale; none, and why, when it will not do
std::optional<double> View3DPanel::typed(const QLineEdit* box, bool top, std::string& why) const {
    bool number = false;
    const double v = box->text().trimmed().toDouble(&number);
    const Ctx3D& c = res_->req.c;
    if (const auto* named = ex::named_colours(c.cmap)) {
        const int last = int(named->names.size()) - 1;
        if (number && v == std::floor(v) && v >= 0 && v <= last) return v + (top ? 0.5 : -0.5);
        why = "Type 0 to " + std::to_string(last);
    } else if (!number || !std::isfinite(v)) {
        why = "Type a number";
    } else if (c.log && !(v > 0)) {
        why = "Type a number above 0: the scale is logarithmic";
    } else if (c.symmetric && v < 0) {
        why = "Type 0 or more: |value| is shown";
    } else {
        return c.log ? std::log10(v) : v;
    }
    return std::nullopt;
}

// a number typed in either box: taken when both will do. One beyond the values there are holds, its slider at its end
void View3DPanel::range_typed() {
    if (!ranged()) return;
    const bool new_lo = lo_box_->text() != lo_said_, new_hi = hi_box_->text() != hi_said_;
    std::string bad_lo, bad_hi;
    const std::optional<double> lo = new_lo ? typed(lo_box_, false, bad_lo) : tf_->lo;
    const std::optional<double> hi = new_hi ? typed(hi_box_, true, bad_hi) : tf_->hi;
    if (lo && hi && !(*hi > *lo)) {
        if (new_lo && !new_hi) bad_lo = "Must be below the high end";
        else bad_hi = "Must be above the low end";
    }
    for (const bool top : {false, true}) {
        const std::string& bad = top ? bad_hi : bad_lo;
        QLineEdit* box = top ? hi_box_ : lo_box_;
        AppStyle::mark_wrong(box, !bad.empty());
        box->setToolTip(qs(bad));
    }
    if (!bad_lo.empty() || !bad_hi.empty()) return;
    if (new_lo || new_hi) {
        tf_->lo = *lo, tf_->hi = *hi;
        tf_kept(new_lo ? End::set : End::own, new_hi ? End::set : End::own);
        sliders();
    }
    range_texts(true);
    if (new_lo || new_hi) apply_tf();
}

void View3DPanel::range_texts(bool anew) {
    if (!anew && (lo_box_->text() != lo_said_ || hi_box_->text() != hi_said_)) return;
    const bool there = ranged();
    const auto* named = there ? ex::named_colours(res_->req.c.cmap) : nullptr;
    for (const bool top : {false, true}) {
        QLineEdit* box = top ? hi_box_ : lo_box_;
        const QString t = there ? value_text(top ? tf_->hi : tf_->lo, top) : QString();
        (top ? hi_said_ : lo_said_) = t;
        if (box->text() != t) box->setText(t);
        AppStyle::mark_wrong(box, false);
        box->setToolTip(!there ? QString(kNoRange) : named ? qs(named->names[size_t(t.toInt())])
                        : res_->built ? qs(sentence(res_->built->field)) : QString());       // (a preset's own field)
    }
}

void View3DPanel::tf_moved(QSlider* mover) {
    if (left_behind()) return;
    if (!shown_ || !tf_ || !res_ || !res_->prep) {
        apply_tf();
        return;
    }
    const auto ends = span();
    const double a = ends.first, b = ends.second;
    int lk = lo_->value(), hk = hi_->value();
    const bool beyond = mover == hi_ ? tf_->lo < a : tf_->hi > b;       // (the other end, typed: past the sliders' reach)
    const bool pushed = lk >= hk && !beyond;
    if (pushed) {                                // pushed against each other: the one not moved gives way
        if (mover == hi_) {
            hk = std::max(1, hk);
            lk = hk - 1;
        } else {
            hk = std::min(hi_->maximum(), lk + 1);
            lk = hk - 1;
        }
        for (auto [sl, k] : {std::pair<QSlider*, int>{lo_, lk}, {hi_, hk}}) {
            sl->blockSignals(true);
            sl->setValue(k);
            sl->blockSignals(false);
        }
    }
    const bool named = ex::named_colours(res_->req.c.cmap) != nullptr;
    auto value = [&](int k, QSlider* sl) {
        const double s = a + double(k) / sl->maximum() * (b - a);
        return named || k <= 0 || k >= sl->maximum() ? s : short_value(s, (b - a) / sl->maximum(), res_->req.c.log);
    };
    if (mover != hi_ || pushed) tf_->lo = value(lk, lo_);
    if (mover == hi_ || pushed) tf_->hi = value(hk, hi_);
    tf_kept(mover != hi_ || pushed ? lk <= 0 ? End::edge : End::set : End::own,
            mover == hi_ || pushed ? hk >= hi_->maximum() ? End::edge : End::set : End::own);
    range_texts(true);
    apply_tf();
}

void View3DPanel::tf_kept(End lo, End hi) {
    if (res_->built) return;                     // (a preset starts with its own)
    if (tf_first_) {                             // (kept once the volume itself is there)
        if (lo != End::own) tf_ends_[0] = lo;
        if (hi != End::own) tf_ends_[1] = hi;
        if (tf_ends_ != std::array{End::set, End::set}) return;
    }
    ranges_[tf_->of] = {tf_->lo, tf_->hi};
}

// the transfer function's range at the start: a preset's, a class map's whole range, else the volume's own
void View3DPanel::tf_whole() {
    if (const ps::Built* b = res_->built.get()) {
        tf_->lo = b->look.lo, tf_->hi = b->look.hi;
        return;
    }
    const Ctx3D& c = res_->req.c;
    if (const auto* named = ex::named_colours(c.cmap)) {
        std::tie(tf_->lo, tf_->hi) = named->range();
        return;
    }
    const auto [lo, hi] = vol::default_range(*res_->prep, c.field, c.symmetric);
    const auto ends = span();
    const double step = std::min((ends.second - ends.first) / lo_->maximum(), 0.01 * (hi - lo));
    tf_->lo = short_value(lo, step, c.log), tf_->hi = short_value(hi, step, c.log);
}

void View3DPanel::tf_default() {
    if (left_behind()) return;
    if (!shown_ || !res_ || !res_->prep || !tf_) return;
    const ps::Built* b = res_->built.get();
    tf_whole();
    tf_ends_ = {End::own, End::own};
    ranges_.erase(tf_->of);
    sliders();
    range_texts(true);
    opacity_->blockSignals(true);
    opacity_->setValue(opacity_position(b ? b->look.opacity : vol::kDefaultOpacity));
    opacity_->blockSignals(false);
    apply_tf();
}

void View3DPanel::apply_tf() {
    const double opacity = opacity_value(), pct = 100.0 * opacity;
    opacity_text_->setText(qs(pct >= 10 ? fmt("%.0f%%", pct) : fmt("%.2g%%", pct)));
    if (!shown_ || !res_ || !res_->prep || !tf_) return;
    if (own_ && !res_->built) own_ = Look{opacity_->value(), shade_->isChecked(), tf_, tf_first_, tf_ends_};   // (a preset chosen, not there yet)
    const auto& q = res_->req;
    Transfer3D t;
    t.lo = tf_->lo, t.hi = tf_->hi, t.opacity = opacity, t.cmap = q.c.cmap, t.symmetric = q.c.symmetric, t.shade = shade_->isChecked();
    const ps::Built* b = res_->built.get();
    if (b) {
        t.gamma = b->look.gamma, t.colours = b->look.colours;
        t.opacity = opacity_->value() == opacity_position(b->look.opacity) ? b->look.opacity : opacity;
    }
    v3_->set_transfer(t);
    range_texts(false);
    const double vlo = q.c.symmetric ? -tf_->hi : tf_->lo;
    std::vector<std::pair<double, QColor>> marks;
    shells(marks);
    if (b) {
        View3D::ShellKey k;
        k.head = qs(b->head);
        for (const auto& m : b->key) k.items.emplace_back(QColor(m.rgb[0], m.rgb[1], m.rgb[2]), qs(m.text));
        if (!k.items.empty()) v3_->shell_key = k;
        std::array<uint8_t, 768> lut{};
        auto fill = [&](const std::vector<std::array<uint8_t, 3>>& c) {
            for (size_t i = 0; i < 768; i++) lut[i] = c[i / 3][i % 3];
        };
        if (b->bar) {
            fill(b->bar->colours);
            view_->colorbar->set(lut, b->bar->lo, b->bar->hi, qs(screen_bar_label(b->bar->label, b->bar->log)), b->bar->log, b->bar->ticks);
        } else if (b->volume_bar) {
            fill(b->look.colours);
            const std::string label = ex::colourbar_label(q.c.out->field_label(b->field, ""), b->field, "", q.c.log);
            view_->colorbar->set(lut, tf_->lo, tf_->hi, qs(screen_bar_label(label, q.c.log)), q.c.log);
        } else {
            view_->colorbar->clear();
        }
        state_line();
        return;
    }
    const std::string bar = ex::colourbar_label(q.c.label, q.c.field, q.c.component, q.c.log) + (q.c.symmetric ? " (|value| shown)" : "");
    view_->colorbar->set(q.c.cmap, vlo, tf_->hi, qs(screen_bar_label(bar, q.c.log)), q.c.log, 0, marks);
    state_line();
}

std::string View3DPanel::how_much() const {
    const auto& p = *res_->prep;
    const ps::Built* b = res_->built.get();
    std::string t;
    if (res_->req.preset.id != "folds") {        // (its streams are left out where no void is)
        const double pct = 100.0 * vol::share_above(p, tf_->lo, res_->req.c.symmetric);
        t = (pct > 0 && pct < 0.01 ? "under 0.01%" : pct < 100 && pct > 99.9 ? "over 99.9%" : fmt("%.3g%%", pct)) +
            " of the volume" + (b ? " with " + b->field : "") + " above the low end";
    }
    std::array<double, 3> each{};
    for (size_t a = 0; a < 3; a++) each[a] = double(p.cells[a]) / double(std::max<int64_t>(p.shape[a], 1));
    if (*std::max_element(each.begin(), each.end()) > 1.0 + 1e-9)
        t += (t.empty() ? "each" : " · each") + std::string(" cell averages ") +
             (each[0] == each[1] && each[1] == each[2] ? fmt("%.3g³", each[0])
                                                       : fmt("%.3g", each[0]) + "×" + fmt("%.3g", each[1]) + "×" + fmt("%.3g", each[2])) +
             " grid cells";
    return sentence(t);
}

void View3DPanel::state_line() {
    buttons();
    if (!res_ || !res_->prep) return;
    if (ranged()) seen_->setText(qs(how_much()));
    const auto& q = res_->req;
    title(q.c, "");
    std::string note = q.note;
    auto add = [&](const std::string& t) { note += (note.empty() || t.empty() ? "" : " · ") + t; };
    if (res_->built) add(res_->built->note);
    if (!q.stored_why.empty()) add("no mean field: " + q.stored_why);
    say(note);
}

}  // namespace lamina::app
