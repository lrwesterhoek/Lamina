// The Explore tab's colours: each field's colour map, scale and clipping, and the range the colours span.
#include "explore_tab.h"

#include <array>
#include <cmath>
#include <map>
#include <string>

#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLineEdit>
#include <QSignalBlocker>
#include <QStandardItemModel>
#include <QString>
#include <QToolButton>
#include <QVBoxLayout>
#include <QVariant>
#include <QWidget>

#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_view.h"
#include "../analysis/base/json_get.h"
#include "app_style.h"
#include "explore_3d_ui.h"
#include "explore_canvas.h"
#include "explore_colour_bar.h"
#include "explore_colours.h"
#include "explore_grid_ui.h"
#include "explore_map.h"
#include "explore_map_arrows.h"
#include "explore_map_ranges.h"
#include "explore_rows.h"
#include "explore_stacks.h"
#include "explore_zoom_steps.h"
#include "explore_zoom_ui.h"
#include "text.h"
#include "wrap_row.h"

namespace lamina::app {

namespace ex = lamina::explore;

void MapColours::build(QFormLayout* df) {
    cmap_ = new QComboBox;
    for (const auto& c : ex::cmap_names()) cmap_->addItem(qs(c), qs(c));
    log_ = new QCheckBox(QString::fromUtf8("log₁₀"));
    auto* cm = new WrapRow;
    cm->addWidget(cmap_, 1);
    cm->addWidget(log_);
    df->addRow("Colours", cm);
    light_ = new WrapCheck("Brightness from density");
    df->addRow("", light_);
    range_mode_ = new QComboBox;
    range_mode_->addItem("whole cube", "cube");
    range_mode_->addItem("this slice", "slice");
    range_mode_->addItem("this zoom", "zoom");
    range_mode_->addItem("fixed", "fixed");
    clip_ = new QDoubleSpinBox;
    clip_->setRange(0.0, 20.0);
    clip_->setDecimals(1);
    clip_->setSingleStep(0.5);
    clip_->setValue(0.0);
    clip_->setSuffix(" % clipped each end");
    vmin_ = new QLineEdit;
    vmin_->setPlaceholderText("min");
    vmax_ = new QLineEdit;
    vmax_->setPlaceholderText("max");
    for (auto* e : {vmin_, vmax_}) e->setMaximumWidth(90);
    take_range_ = new QToolButton;
    take_range_->setText("This map's");
    auto* rg = new WrapRow;
    rg->addWidget(range_mode_, 1);
    rg->addWidget(clip_);
    rg->addWidget(vmin_);
    rg->join();
    rg->addWidget(vmax_);
    rg->addWidget(take_range_);
    df->addRow("Range", rg);
    for (QWidget* w : {static_cast<QWidget*>(vmin_), static_cast<QWidget*>(vmax_), static_cast<QWidget*>(take_range_)})
        w->setVisible(false);
    range_timer_ = new QTimer(&c_);
    range_timer_->setSingleShot(true);
    QObject::connect(range_timer_, &QTimer::timeout, &c_, [this] {
        if (range_now() != range_asked_) c_.render();
    });
    QObject::connect(cmap_, qOverload<int>(&QComboBox::currentIndexChanged), &c_, [this] {
        if (c_.building_) return;
        c_.sync_controls();                          // (some have their own range)
        c_.render();
    });
    QObject::connect(log_, &QCheckBox::toggled, &c_, [this] {
        if (!c_.building_) c_.sync_controls();
        c_.render();
    });
    QObject::connect(light_, &QCheckBox::toggled, &c_, [this] { c_.render(); });
    QObject::connect(clip_, qOverload<double>(&QDoubleSpinBox::valueChanged), &c_, [this] { c_.render(); });
    for (auto* e : {vmin_, vmax_})
        QObject::connect(e, &QLineEdit::editingFinished, &c_, [this] {
            if (range_fixed()) c_.render();
        });
    QObject::connect(range_mode_, qOverload<int>(&QComboBox::currentIndexChanged), &c_, [this] {
        const std::string to = ss(range_mode_->currentData().toString());
        const bool zoomed = map_zoomed();
        if (to == "zoom") zoom_range_ = true, fixed_zoom_ = fixed_on_;
        else if (to == "fixed") fixed_on_ = true, fixed_zoom_ = false, range_first();
        else auto_range_ = to, fixed_on_ = false, zoom_range_ = zoom_range_ && !zoomed;    // (the next zoom takes it again)
        range_timer_->stop();
        range_boxes();
        if (!c_.building_) c_.render();
    });
    QObject::connect(take_range_, &QToolButton::clicked, &c_, [this] {
        if (!c_.shown_ || c_.v3d_->shown() || c_.grid_->shown()) return;
        const bool lg = c_.shown_->log_scale;
        const auto view = c_.view_->canvas->view();
        const auto r = !c_.shown_->req.fixed && !c_.view_->canvas->view_zoomed() ? std::pair(c_.shown_->lo, c_.shown_->hi)
                       : c_.shown_->vectors ? speed_range(*c_.shown_->vectors, vector_view(*c_.shown_, view), lg, clip_->value())
                                         : part_range(*c_.shown_->plane, view, lg, clip_->value(), c_.shown_->sym);      // (of what is on screen)
        range_from(r.first, r.second, lg);
        range_mode_->setCurrentIndex(range_mode_->findData("fixed"));
        c_.render();
    });
}

void MapColours::keep_look(std::map<std::string, Look>& in) const {
    if (look_of_.empty()) return;
    const Look now = look_now();
    if (now == look_own_) in.erase(look_of_);
    else in[look_of_] = now;
}

namespace {

// percent of the values left out of the colour range at each end: a signed field of velocity derivatives (a few cells in
// clusters hold values many times those of the cosmic web) and what is never negative
constexpr double kClipSigned = 2.0, kClipTails = 0.5;

}  // namespace

MapColours::Look MapColours::own_look(const ex::OutputSet& o, const std::string& name, const std::string& comp) {
    const bool sym = o.diverging(name, comp), shear = comp == "magnitude" && ex::is_shear_field(name);
    const bool dark = name == "density" || name == "dispersion" || name == "gas_density" || name == "tng_dispersion";
    return {sym ? "RdBu_r" : shear ? "plasma" : dark ? "magma" : name == "gas_temperature" ? "inferno" : "viridis",
            o.log_default(name, comp) && !sym, sym && ex::field_unit(name) == "km/s/Mpc" ? kClipSigned : shear || comp == ex::kVectors ? kClipTails : 0.0};
}

MapColours::Look MapColours::look_kept(const ex::OutputSet& o, const std::string& name, const std::string& comp) const {
    const Look own = own_look(o, name, comp);
    const auto it = looks_.find(look_key(o, name, comp));
    if (it == looks_.end()) return own;
    Look l = it->second;
    if (l.clip < 0) l.clip = own.clip;
    return l;
}

void MapColours::take_look() {
    const std::string key = look_key();
    if (!c_.current_ || key == look_of_) return;
    keep_look(looks_);
    look_of_ = key;
    look_own_ = own_look(*c_.current_, ss(c_.field_->currentData().toString()), ss(c_.component_->currentData().toString()));
    const Look l = look_kept(*c_.current_, ss(c_.field_->currentData().toString()), ss(c_.component_->currentData().toString()));
    const bool was = c_.building_;
    c_.building_ = true;
    if (const int i = cmap_->findData(qs(l.cmap)); i >= 0) cmap_->setCurrentIndex(i);
    log_->setChecked(l.log);
    clip_->setValue(l.clip);
    c_.building_ = was;
}

std::string MapColours::look_key(const ex::OutputSet& o, const std::string& name, const std::string& comp) {
    const auto all = ex::components(name, o.ncomp(name), o.dim);
    const bool one = comp != "norm" && comp != "magnitude" && comp != ex::kVectors && std::find(all.begin(), all.end(), "norm") != all.end();
    return name + (name == "scalar" ? ":" + o.scalar_dataset() : "") +
           (one ? "|component" : comp == ex::kVectors ? "|vectors" : comp == "magnitude" && ex::is_shear_field(name) ? "|magnitude" : "");
}

std::string MapColours::look_key() const {
    const std::string name = ss(c_.field_->currentData().toString());
    return c_.current_ && !name.empty() ? look_key(*c_.current_, name, ss(c_.component_->currentData().toString())) : name;
}

// a figure grid's panel in the colours, scale and fixed range of its own field, as the map shows that field
void MapColours::panel_look(GridPanelSpec& p) const {
    const std::string component = p.vectors ? ex::kVectors : p.component, key = look_key(*p.out, p.field, component);
    const Look l = key == look_of_ ? Look{ss(cmap_->currentData().toString()), log_->isChecked(), clip_->value()}
                                   : look_kept(*p.out, p.field, component);
    const auto range = fixed_kept_.find(key);
    const FixedRange f = key == fixed_of_ ? fixed_now()
                         : range != fixed_kept_.end() ? range->second : FixedRange{};
    p.cmap = l.cmap, p.log = l.log, p.clip = l.clip, p.fixed = ex::stream_bands(p.field, l.cmap, l.log) ? ex::kStreamRange : f.use(l.log);
    if (const std::string own = ex::class_cmap(p.field, p.component, p.out->dim); !own.empty())
        p.cmap = own, p.log = false, p.fixed = ex::named_colours(own)->range();
}

bool MapColours::map_zoomed() const { return !c_.grid_->shown() && c_.steps_->zoomed_in(); }

std::string MapColours::range_mode(bool zoomed) const {
    if (fixed_on_ && !(zoomed && fixed_zoom_)) return "fixed";
    return zoomed && (fixed_on_ || zoom_range_) ? "zoom" : auto_range_;
}

MapColours::RangeOf MapColours::range_now(bool new_picture) const {
    const auto z = c_.zoom_->shown();
    const std::array<double, 4> whole{0, 0, 1, 1};
    std::array<double, 4> view = whole;               // (a carried zoom window is magnified once its map is drawn)
    const ZoomStep* s = c_.zoom_->step();
    if (const auto& at = c_.steps_->carried(); at && c_.stacks_->chosen().empty()) view = in_picture(*at, z.get());
    else if (!new_picture && z == c_.steps_->drawn_zoom()) view = c_.view_->canvas->view();
    else if (s && !(z && s->shot == z)) view = in_picture(s->at, z.get());
    for (double& x : view) x = std::round(x * 1e12) / 1e12;       // (of the slice or of a zoom: the same part)
    const std::string mode = range_mode(!c_.grid_->shown() && !c_.v3d_->shown() && (z || view != whole));
    return {mode, mode == "zoom" ? view : whole};
}

void MapColours::range_follow() {
    if (c_.grid_->shown() || c_.v3d_->shown() || !c_.current_) return;
    const std::string mode = range_mode();
    if (mode != ss(range_mode_->currentData().toString()) || (map_zoomed() != range_mode_->itemData(range_mode_->findData("zoom"), Qt::ToolTipRole).isNull()))
        range_boxes();
    if (range_now() == range_asked_) range_timer_->stop();
    else range_timer_->start(mode == "zoom" ? 150 : 0);
}

std::optional<std::pair<double, double>> MapColours::FixedRange::use(bool log) const {
    bool a = false, b = false;
    const double x = lo.toDouble(&a), y = hi.toDouble(&b);
    if (!on || !a || !b || !(y > x) || (log && !(x > 0))) return std::nullopt;
    return log ? std::pair<double, double>{std::log10(x), std::log10(y)} : std::pair<double, double>{x, y};
}

MapColours::FixedRange MapColours::fixed_now() const { return {fixed_on_, vmin_->text(), vmax_->text(), fixed_zoom_}; }

MapColours::FixedRange MapColours::fixed_range(const std::string& of) const {
    const std::string key = fixed_key(of);
    if (key == fixed_of_) return fixed_now();
    const auto it = fixed_kept_.find(key);
    return it == fixed_kept_.end() ? FixedRange{} : it->second;
}

void MapColours::show_fixed(const std::string& of) {
    const std::string key = fixed_key(of);
    if (key == fixed_of_) return;
    const FixedRange r = fixed_range(of);
    fixed_kept_[fixed_of_] = fixed_now();
    fixed_of_ = key;
    fixed_on_ = r.on, fixed_zoom_ = r.zoom;
    vmin_->setText(r.lo);
    vmax_->setText(r.hi);
    range_boxes();
}

void MapColours::range_first() {
    if (!range_fixed() || !vmin_->text().isEmpty() || !vmax_->text().isEmpty()) return;
    if (!c_.v3d_->shown() && !c_.grid_->shown() && (c_.drawn_serial_ < c_.serial_ || c_.provisional_)) return;      // (once the map is drawn)
    if (c_.grid_->shown()) {                         // (the bar under its panels: maybe of none of them)
        const auto now = c_.map_now();
        if (const auto r = c_.grid_->range_of(now.field, now.component)) range_from(r->lo, r->hi, r->log);
    } else if (const auto r = c_.view_->colorbar->range()) range_from(r->first, r->second, c_.view_->colorbar->log());
}

void MapColours::range_boxes() {
    {
        const QSignalBlocker quiet(range_mode_);
        const int zoom = range_mode_->findData("zoom");
        const bool zoomed = map_zoomed();
        if (auto* m = qobject_cast<QStandardItemModel*>(range_mode_->model())) m->item(zoom)->setEnabled(zoomed);
        QString why = c_.away().empty() ? "Zoom in first" : qs(c_.away());
        why[0] = why[0].toUpper();
        range_mode_->setItemData(zoom, zoomed ? QVariant() : QVariant(why), Qt::ToolTipRole);
        range_mode_->setCurrentIndex(range_mode_->findData(qs(range_mode())));
    }
    const bool on = range_fixed();
    clip_->setVisible(!on);
    if (range_mode_->isEnabled())
        set_use(take_range_, c_.shown_ != nullptr, c_.away());
    for (QWidget* w : {static_cast<QWidget*>(vmin_), static_cast<QWidget*>(vmax_), static_cast<QWidget*>(take_range_)})
        w->setVisible(on);
    bool a = false, b = false;
    const double lo = vmin_->text().toDouble(&a), hi = vmax_->text().toDouble(&b);
    const bool log = log_->isChecked() && fixed_of_ == fixed_key("");
    const bool order = a && b && !(hi > lo);
    AppStyle::mark_wrong(vmin_, !a || (log && !(lo > 0)));
    AppStyle::mark_wrong(vmax_, !b || order || (log && !(hi > 0)));
}

void MapColours::range_from(double lo, double hi, bool log) {
    auto text = [&](double v) { return QString::number(log ? std::pow(10.0, v) : v, 'g', 6); };
    vmin_->setText(text(lo));
    vmax_->setText(text(hi));
}

QWidget* MapColours::widget(const std::string& name) const {
    const std::map<std::string, QWidget*> w{{"cmap", cmap_}, {"log", log_}, {"light", light_}, {"range_mode", range_mode_}, {"clip", clip_},
                                            {"vmin", vmin_}, {"vmax", vmax_}, {"take_range", take_range_}};
    const auto it = w.find(name);
    return it == w.end() ? nullptr : it->second;
}

// what is remembered of them
void MapColours::state(json::object& d) const {
    std::map<std::string, Look> looks = looks_;
    keep_look(looks);
    json::object lk;                              // the colours and scale picked, by field
    for (const auto& [k, l] : looks) {
        lk[k] = json::object{{"cmap", l.cmap}, {"log", l.log}};
        if (l.clip >= 0) lk[k].as_object()["clip"] = l.clip;
    }
    d["looks"] = lk;
    d["range_mode"] = auto_range_;
    d["range_zoom"] = zoom_range_;
    std::map<std::string, FixedRange> fixed = fixed_kept_;
    fixed[fixed_of_] = fixed_now();
    json::object ranges;                          // the fixed ranges, by field
    for (const auto& [k, f] : fixed) {
        if (k.empty() || (!f.on && f.lo.isEmpty() && f.hi.isEmpty())) continue;
        json::object r{{"on", f.on}, {"min", ss(f.lo)}, {"max", ss(f.hi)}};
        if (f.zoom) r["zoom"] = true;
        ranges[k] = r;
    }
    d["ranges"] = ranges;
}

MapColours::FixedRange MapColours::read_range(const json::object& o, const char* on, const char* lo, const char* hi) {
    return FixedRange{jget::flag(o, on), qs(jget::str(o, lo)), qs(jget::str(o, hi)), jget::flag(o, "zoom")};
}

void MapColours::restore(const json::object& d) {
    if (const json::value* v = d.if_contains("looks"); v && v->is_object()) {
        looks_.clear();
        for (const auto& [k, f] : v->as_object()) {
            if (!f.is_object()) continue;
            const json::value *c = f.as_object().if_contains("cmap"), *l = f.as_object().if_contains("log"), *p = f.as_object().if_contains("clip");
            if (c && c->is_string() && l && l->is_bool() && cmap_->findData(qs(std::string(c->as_string()))) >= 0)
                looks_[std::string(k)] = {std::string(c->as_string()), l->as_bool(), p && p->is_number() ? p->to_number<double>() : -1.0};
        }
        look_of_.clear();                         // (the field's shown, taken afresh)
        take_look();
    }
    if (const json::value* v = d.if_contains("range_mode"); v && v->is_string() && (*v == "cube" || *v == "slice")) {
        auto_range_ = std::string(v->as_string());
        range_boxes();
    }
    {
        const json::value *v = d.if_contains("range_zoom"), *z = d.if_contains("zoom");
        if (!v && z && z->is_object()) v = z->as_object().if_contains("stretch");      // (older versions: a tick on the Zoom page)
        if (v && v->is_bool()) zoom_range_ = v->as_bool();
    }
    if (const json::value* v = d.if_contains("ranges"); v && v->is_object()) {
        fixed_kept_.clear();
        for (const auto& [k, f] : v->as_object())
            if (f.is_object()) fixed_kept_[std::string(k)] = read_range(f.as_object(), "on", "min", "max");
        fixed_of_.clear();                        // (the boxes: the field's shown, taken afresh)
        show_fixed("");
    }
}

// ... as older versions kept it: the range of the field shown only
void MapColours::restore_fixed(const json::object& d) {
    show_fixed("");
    fixed_kept_[fixed_of_] = read_range(d, "fixed", "vmin", "vmax");
    fixed_of_.clear();
}

bool MapColours::waiting() const { return range_timer_->isActive(); }

void MapColours::dump(json::object& d) const {
    json::array bad;                              // the numbers shown red
    if (range_fixed()) {
        if (AppStyle::is_wrong(vmin_)) bad.emplace_back("min");
        if (AppStyle::is_wrong(vmax_)) bad.emplace_back("max");
    }
    d["range"] = json::object{{"mode", ss(range_mode_->currentData().toString())}, {"min", ss(vmin_->text())},
                              {"max", ss(vmax_->text())}, {"numbers", !vmin_->isHidden()}, {"clip", !clip_->isHidden()},
                              {"bad", bad}};
    d["zoom_range_why"] = ss(range_mode_->itemData(range_mode_->findData("zoom"), Qt::ToolTipRole).toString());
}

bool MapColours::lit(const ex::OutputSet& o, const std::string& field, bool not_here) const {
    return light_->isChecked() && !not_here && field != "density" && o.dim == 3 && o.has("density");
}

// what does nothing on the map shown, greyed with the reason: the colours of classes have their own, 'no_light' of the brightness
void MapColours::sync(bool classes, bool compared, const std::string& no_light) {
    const std::string name = ss(c_.field_->currentData().toString()), own = classes ? kClassColours : "";
    set_use(cmap_, true, own);
    set_use(log_, true, own);
    const bool bands = ex::stream_bands(name, cmap(), log_->isChecked());
    for (QWidget* w : std::initializer_list<QWidget*>{range_mode_, clip_, vmin_, vmax_, take_range_})
        set_use(w, true, compared ? "" : bands ? "One colour for each stream count" : own);
    c_.map_form_->setRowVisible(light_, c_.current_->dim == 3 && c_.current_->has("density") && name != "density");
    set_use(light_, true, no_light);
    range_boxes();
}

std::string MapColours::cmap() const { return ss(cmap_->currentData().toString()); }

MapColours::Look MapColours::look_now() const { return {cmap(), log_->isChecked(), clip_->value()}; }

// the range that the map 'q' is asked for in; 'of': whose fixed range it takes (fixed_range)
void MapColours::ask_range(MapRequest& q, const std::string& of) {
    if (!range_timer_->isActive()) range_asked_ = range_now(pic_key(q) != c_.pic_key_);      // (a map being moved keeps its colours)
    q.range_mode = range_asked_.first == "fixed" ? auto_range_ : range_asked_.first;
    q.range_view = range_asked_.second;
    if (range_asked_.first == "fixed") q.fixed = fixed_range(of).use(q.log && of.empty());
}

}  // namespace lamina::app
