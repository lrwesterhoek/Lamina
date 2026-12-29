// The Explore tab's hi-res slices and slice stacks: their menu, and the slice controls over a stack's cells.
#include "explore_tab.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <utility>

#include <QButtonGroup>
#include <QComboBox>
#include <QFormLayout>
#include <QPushButton>
#include <QRadioButton>
#include <QSpinBox>
#include <QString>
#include <QVBoxLayout>
#include <QWidget>

#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_hires.h"
#include "../analysis/explore/grid_planes.h"
#include "../analysis/grids/pointstack.h"
#include "../analysis/base/util.h"
#include "app_style.h"
#include "explore_ahead.h"
#include "explore_canvas.h"
#include "explore_map_ahead.h"
#include "explore_presets_ui.h"
#include "explore_stacks.h"
#include "explore_zoom_steps.h"
#include "explore_zoom_ui.h"
#include "off_window.h"
#include "text.h"
#include "wrap_row.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace json = boost::json;

void StackMenu::build(QFormLayout* mf) {
    menu_ = new QComboBox;
    menu_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    menu_->setMinimumContentsLength(12);
    mean_ = new WrapRadio("mean of the slab");
    central_ = new WrapRadio("central plane");
    mean_->setChecked(true);
    auto* hrow = below();
    hrow->addWidget(menu_);
    auto* choice = new WrapRow;
    hrow->addLayout(choice);
    auto* slab = new QButtonGroup(&c_);
    for (QRadioButton* b : {mean_, central_}) slab->addButton(b), choice->addWidget(b);
    label_ = new QLabel("Hi-res slice");
    mf->addRow(label_, hrow);
    label_->setVisible(false);
    for (QWidget* w : {static_cast<QWidget*>(menu_), static_cast<QWidget*>(mean_), static_cast<QWidget*>(central_)})
        w->setVisible(false);
    QObject::connect(menu_, qOverload<int>(&QComboBox::currentIndexChanged), &c_, [this] {
        if (c_.building_) return;
        c_.steps_->drop_kept_zoom();                        // another picture
        c_.zoom_->clear_steps();
        c_.zoom_->show(nullptr);
        c_.view_->canvas->reset_view();
        sync();
        c_.fill_component();
        c_.component_changed();
    });
    QObject::connect(central_, &QRadioButton::toggled, &c_, [this] { c_.render(); });
}

void StackMenu::build_copies(QFormLayout* mf) {
    columns_btn_ = new QPushButton("Make column copy");
    columns_btn_->setToolTip("Queues a copy that makes cuts across the slices fast");
    columns_btn_->setVisible(false);
    QObject::connect(columns_btn_, &QPushButton::clicked, &c_, [this] {
        if (columns_for_.empty() || !c_.queue_job) return;
        c_.queue_job("columns", json::object{{"path", columns_for_}, {"fields", json::array{}}});
        columns_btn_->setText("Column copy queued");
        columns_btn_->setEnabled(false);
    });
    copies_btn_ = new QPushButton("Make fast-read copies");
    copies_btn_->setVisible(false);
    QObject::connect(copies_btn_, &QPushButton::clicked, &c_, [this] {
        if (!c_.current_ || !c_.queue_job || !copies_queued_.insert(c_.current_->root).second) return;
        const ex::OutputSet& o = *c_.current_;
        std::string title = o.sim.empty() ? o.prefix : o.sim;
        if (o.snap) {
            char b[24];
            std::snprintf(b, sizeof b, " %03lld", static_cast<long long>(*o.snap));
            title += b;
        }
        if (!o.sim.empty()) title += " (" + o.prefix + ")";
        c_.queue_job("copies", json::object{{"root", o.root}, {"title", title}});
        copies_sync();
    });
    mf->addRow("", columns_btn_);
    mf->addRow("", copies_btn_);
}

std::string StackMenu::chosen() const {
    return menu_ && menu_->currentIndex() > 0 ? ss(menu_->currentData().toString()) : std::string();
}

void StackMenu::fill(bool read) {
    // what is known of the output's hi-res slices at once; they are looked for again on another thread, which reads its
    // folder and its run's
    const QString keep = menu_->currentData().toString();
    std::shared_ptr<const HiresMenu> menu;
    if (c_.current_) {
        auto& known = menus_[c_.current_->root];
        if (read) known = HiresMenu::of(*c_.current_, c_.data_root_ ? c_.data_root_() : std::string());
        menu = known;
    }
    const bool was = c_.building_;
    c_.building_ = true;
    menu_->clear();
    menu_->addItem("off", "");
    if (menu) {
        for (const auto& e : menu->planes) {
            menu_->addItem(qs(e.label), qs(e.sidecar));
            if (e.stale) menu_->setItemData(menu_->count() - 1, "Run the hi-res slice again", Qt::ToolTipRole);
        }
        for (const auto& [label, data] : menu->stacks) menu_->addItem(qs(label), qs(data));
    }
    const int j = keep.isEmpty() ? 0 : menu_->findData(keep);
    menu_->setCurrentIndex(std::max(j, 0));
    if (menu || !c_.current_) {                      // (not known yet: the row stays as it is, rather than come and go)
        menu_->setVisible(menu_->count() > 1);
        label_->setVisible(menu_->count() > 1);
    }
    c_.building_ = was;
    sync();
}

void StackMenu::look() {
    if (!c_.current_) return;
    looks_++;
    off_window(&c_, [o = c_.current_, root = c_.data_root_ ? c_.data_root_() : std::string()] { return HiresMenu::of(*o, root); },
               [o = c_.current_](ExploreControls& x, const std::shared_ptr<const HiresMenu>& menu) {
        x.stacks_->looks_--;
        if (!menu) return;                           // (nothing to be read there)
        auto& known = x.stacks_->menus_[o->root];
        const bool same = known && known->same(*menu);
        known = menu;
        if (x.current_ != o) return;
        const std::string wait = std::exchange(x.stacks_->wait_, ""), chosen = x.stacks_->chosen();
        // (the one shown on the output before, unless values or a preset without one were asked for since)
        const auto* on = x.presets_->preset_now();
        const bool come = chosen.empty() && !wait.empty() && menu->has(wait) && !x.zoom_->shown() && !x.zoom_->running() &&
                          !(on && on->set.contains("hires"));
        if (same && !come) return;
        x.stacks_->fill();
        if (come) {
            const bool was = std::exchange(x.building_, true);
            x.stacks_->menu_->setCurrentIndex(x.stacks_->menu_->findData(qs(wait)));
            x.building_ = was;
            x.stacks_->sync();
        }
        if (x.stacks_->chosen() != chosen) x.field_changed();       // (the one shown has gone)
    });
}

std::shared_ptr<const json::object> plane_side(const std::string& data) {
    using Kept = std::pair<std::string, std::shared_ptr<const json::object>>;
    static Kept& kept = *new Kept;
    const lamina::FileStamp st = lamina::file_stamp(data);
    const std::string key = data + "|" + std::to_string(st.size) + "|" + std::to_string(st.mtime_ns);
    if (key == kept.first) return kept.second;
    const auto v = read_json_file(data);
    kept = {key, v && v->is_object() ? std::make_shared<const json::object>(v->as_object()) : nullptr};
    return kept.second;
}

int64_t slices_written(const std::string& stack) {
    using Kept = std::pair<std::string, int64_t>;
    static Kept& kept = *new Kept;
    const auto s = ex::open_stack(stack);
    const lamina::FileStamp st = lamina::file_stamp(s->path + "/done.u8");
    const std::string key = stack + "|" + std::to_string(st.size) + "|" + std::to_string(st.mtime_ns);
    if (key != kept.first) {
        int64_t n = 0;
        for (auto b : s->done()) n += b;
        kept = {key, n};
    }
    return kept.second;
}

void StackMenu::sync() {
    const std::string data = chosen();
    const bool on = !data.empty(), stack = ex::is_stack(data);
    const bool flat = c_.current_ && c_.current_->dim == 2;
    slices(stack && !flat ? data : std::string());
    int64_t planes = 1;
    c_.plane_at_.reset();
    if (on && !stack) {
        if (const auto side = plane_side(data)) {
            const auto& d = *side;
            if (const auto* p = d.if_contains("planes"); p && p->is_number()) planes = json_int(*p);
            const std::string ax = d.contains("axis") ? json_str(d.at("axis")) : "z";
            if (const auto* c = d.if_contains("center"); c && c->is_number()) c_.plane_at_ = {ax == "x" ? 0 : ax == "y" ? 1 : 2, json_num(*c)};
        }
    }
    for (QRadioButton* b : {mean_, central_}) b->setVisible(on && !stack && planes > 1);
    columns_btn_->setVisible(false);
    columns_btn_->setEnabled(true);
    columns_btn_->setText("Make column copy");
    if (!stack) c_.ahead_->planes().clear();                  // the planes made ahead: their memory goes
}

void StackMenu::slices(const std::string& data) {
    // the slice spin box and slider over a stack's cells along the axis shown (its slices along its own) or the
    // grid's, at the place shown before
    if (!c_.current_) return;
    const ex::OutputSet& o = *c_.current_;
    const int a = c_.axis_->currentIndex();
    if (data == shown_ && (data.empty() || a == axis_)) return;
    const auto lo = o.lo(), len = o.length();
    int64_t top = o.n - 1, value = std::min<int64_t>(c_.index_->value(), o.n - 1);
    std::string use = data;
    try {
        double pos = !shown_.empty() ? ex::stack_position(shown_, c_.index_->value(), axis_)
                                           : lo[size_t(a)] + (c_.index_->value() + 0.5) * len[size_t(a)] / double(o.n);
        const int was = !shown_.empty() ? axis_ : a;
        if (was != a)                             // the axis changed: the same fraction of the box
            pos = lo[size_t(a)] + (pos - lo[size_t(was)]) / len[size_t(was)] * len[size_t(a)];
        if (!data.empty()) {
            top = ex::stack_cells(data, a) - 1;
            value = ex::stack_index_at(data, pos, a);
        } else {
            value = std::clamp<int64_t>(int64_t(std::floor((pos - lo[size_t(a)]) / len[size_t(a)] * double(o.n))), 0, top);
        }
    } catch (const std::exception& e) {          // a stack folder gone or unreadable: the grid's controls
        if (c_.status) c_.status(std::string("Slice stack not read: ") + e.what());
        use.clear();
        top = o.n - 1;
    }
    for (QWidget* w : {static_cast<QWidget*>(c_.index_), static_cast<QWidget*>(c_.slider_)}) w->blockSignals(true);
    c_.index_->setRange(0, int(top));
    c_.slider_->setRange(0, int(top));
    c_.index_->setValue(int(value));
    c_.slider_->setValue(int(value));
    for (QWidget* w : {static_cast<QWidget*>(c_.index_), static_cast<QWidget*>(c_.slider_)}) w->blockSignals(false);
    shown_ = use;
    axis_ = use.empty() ? -1 : a;
}

QWidget* StackMenu::widget(const std::string& name) const {
    const std::map<std::string, QWidget*> w{{"hires", menu_}, {"hires_mean", mean_}, {"hires_central", central_}, {"columns", columns_btn_},
                                            {"copies", copies_btn_}};
    const auto it = w.find(name);
    return it == w.end() ? nullptr : it->second;
}

bool StackMenu::listed(const std::string& data) const { return menu_->findData(qs(data)) >= 0; }

json::object StackMenu::dump() const {
    json::array items;
    for (int i = 1; i < menu_->count(); i++)
        items.push_back(json::array{ss(menu_->itemText(i)), ss(menu_->itemData(i).toString())});
    json::object h{{"items", items}, {"data", chosen()}, {"visible", !menu_->isHidden()},
                   {"central_visible", !central_->isHidden()}, {"index_max", c_.index_->maximum()},
                   {"index", c_.index_->value()}, {"columns_button", !columns_btn_->isHidden()},
                   {"ahead", c_.ahead_->planes().stats()}};
    if (c_.shown_ && c_.shown_->hires) {
        const auto& g = *c_.shown_->hires;
        h["where"] = ex::hires_where(g);
        h["n0"] = c_.shown_->plane->n0, h["n1"] = c_.shown_->plane->n1;
        h["factor"] = g.factor;
        h["rest"] = json::array{g.rest[0], g.rest[1]};
        h["e0"] = json::array{g.e0[0], g.e0[1]};
        h["e1"] = json::array{g.e1[0], g.e1[1]};
        h["center"] = g.center;
        h["aspect"] = c_.shown_->cell1 > 0 ? c_.shown_->cell1 / c_.shown_->cell : 1.0;
        h["range_note"] = c_.shown_->range_note;
        h["stack_index"] = c_.shown_->req.stack_index;
        h["layers"] = int64_t(c_.shown_->layers.size());
        h["prepared"] = !c_.shown_->prep.contours.isNull() || !c_.shown_->prep.scaled.isNull();
        h["grid_index"] = c_.shown_->req.index;
    }
    return h;
}

// the menu of the output shown now, with the slice of the one before it where it has it
void StackMenu::keep() {
    const std::string had = chosen().empty() ? wait_ : chosen();
    fill();
    wait_ = chosen().empty() ? had : "";       // (maybe one of this output too, not known yet: look)
}

void StackMenu::left() {
    shown_.clear();
    axis_ = -1;
}

void StackMenu::off() { menu_->setCurrentIndex(0); }

// the slice 'data' chosen again; where its menu is still looked up, look() brings it
void StackMenu::again(const json::value& data) {
    c_.set_value(menu_, data);
    if (chosen().empty() && looks_ > 0) wait_ = json_str(data);
}

bool StackMenu::central() const { return !central_->isHidden() && central_->isChecked(); }

// a cut that needs the stack's column copy: the button that queues it
void StackMenu::offer_columns(const std::string& data) {
    columns_for_ = data.substr(std::string(ex::kStackPrefix).size());
    columns_btn_->setVisible(bool(c_.queue_job));
}

// the outputs whose maps just read a whole grid file
void StackMenu::note_slow() {
    for (const auto& root : ex::take_whole_reads()) slow_outputs_.insert(root);
    copies_sync();
}

void StackMenu::copies_made() {
    for (const std::string& root : copies_queued_) slow_outputs_.erase(root);      // (made now, or found slow again)
    copies_sync();
}

// Make fast-read copies: beside the z-slices of an output one of which had to read a whole grid file
void StackMenu::copies_sync() {
    const bool queued = c_.current_ && copies_queued_.count(c_.current_->root);
    copies_btn_->setText(queued ? "Fast-read copies queued" : "Make fast-read copies");
    copies_btn_->setEnabled(!queued);
    copies_btn_->setVisible(c_.queue_job && c_.current_ && slow_outputs_.count(c_.current_->root) && c_.current_->has("density") &&
                            c_.axis_->currentIndex() == 2 && chosen().empty());
}

// the hi-res slices of the output 'root', found elsewhere; 'again': also where they are known
void StackMenu::known(const std::string& root, std::shared_ptr<const HiresMenu> menu, bool again) {
    auto& m = menus_[root];
    if (again || !m) m = std::move(menu);
}

}  // namespace lamina::app
