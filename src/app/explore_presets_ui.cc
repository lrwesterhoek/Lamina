// Explore's presets for the map, the zooms and the figure grid: how one is chosen, kept and ended (explore_presets_ui.h).
// What each one is: explore_preset_{maps,overlays,zooms,phase,grids,pages}.cc.
#include "explore_presets_ui.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <set>
#include <utility>

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QLabel>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QStandardItemModel>
#include <QTimer>

#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_hires.h"
#include "../analysis/base/json_get.h"
#include "../analysis/explore/presets3d.h"
#include "explore_3d_ui.h"
#include "explore_3d_voids.h"
#include "explore_canvas.h"
#include "explore_layers.h"
#include "explore_colours.h"
#include "explore_flow_ui.h"
#include "explore_grid_ui.h"
#include "explore_marks_ui.h"
#include "explore_outputs.h"
#include "explore_rows.h"
#include "explore_stacks.h"
#include "explore_tab.h"
#include "explore_tables.h"
#include "explore_voids_ui.h"
#include "explore_zoom_ui.h"
#include "folders.h"
#include "off_window.h"
#include "text.h"
#include "wrap_row.h"

namespace lamina::app {

namespace json = boost::json;
namespace ex = lamina::explore;

namespace {
bool loose(std::string_view key) { return !key.empty() && key[0] == '~'; }
std::string control(std::string_view key) { return std::string(loose(key) ? key.substr(1) : key); }
constexpr std::string_view kPanels = "grid_rows";      // among a preset's settings: the figure grid's panels (GridPanel::rows)
const std::set<std::string> kLook{"cmap", "log", "clip", "range_mode", "vmin", "vmax"};

// of two states: what is another in 'now' than in 'was', in 'to' too
void take_change(json::object& to, const json::object& was, const json::object& now) {
    for (const auto& [k, v] : now) {
        const json::value *w = was.if_contains(k), *t = to.if_contains(k);
        if (w && *w == v) continue;
        if (w && t && w->is_object() && v.is_object() && t->is_object()) take_change(to[k].as_object(), w->as_object(), v.as_object());
        else to[k] = v;
    }
    for (const auto& [k, _] : was)
        if (!now.contains(k)) to.erase(k);
}
// the state 'now', where it still is as 'set' put back as it was 'before' that
json::object put_back(const json::object& before, const json::object& set, const json::object& now) {
    json::object out;
    for (const auto& [k, v] : now) {
        const json::value *s = set.if_contains(k), *b = before.if_contains(k);
        if (!s || (*s != v && !(s->is_object() && v.is_object()))) out[k] = v;
        else if (*s != v) out[k] = put_back(b && b->is_object() ? b->as_object() : json::object(), s->as_object(), v.as_object());
        else if (b) out[k] = *b;
    }
    for (const auto& [k, b] : before)
        if (!now.contains(k) && !set.contains(k)) out[k] = b;
    return out;
}
// ... of everything remembered (a slice and its axis, a field and its component go together)
json::object own_state(const json::object& before, const json::object& set, const json::object& now) {
    json::object out = put_back(before, set, now);
    for (const auto& [a, b] : {std::pair{"axis", "index"}, {"field", "component"}})
        for (const char* k : {a, b})
            if (const json::value *n = now.if_contains(k), *s = set.if_contains(k); n && s && *n != *s) {
                for (const char* both : {a, b})
                    if (const json::value* v = now.if_contains(both)) out[both] = *v;
                break;
            }
    for (const char* k : {"looks", "ranges"})             // (of one field: together)
        if (const json::value *n = now.if_contains(k), *s = set.if_contains(k); n && s)
            for (const auto& [field, v] : n->as_object())
                if (const json::value* w = s->as_object().if_contains(field); !w || *w != v) out[k].as_object()[field] = v;
    for (const char* k : {"page", "tessellation", "opened"})
        if (const json::value* v = now.if_contains(k)) out[k] = *v;
    return out;
}
double hundredths(double mpc) { return std::round(100 * mpc) / 100; }      // (as the Smooth box holds it)
// the menus' order (the figure grid's: as they were added)
constexpr std::array<std::string_view, 16> kOrder{"voids", "void_basins", "void_depths", "void_surroundings", "void_expansion", "void_flow", "tides",
                                                 "caustic_skeleton", "expansion", "density_streams",
                                                 "void_close", "into_void", "box_void_wall_fold", "lowest_wall", "wall_phase_space", "into_cluster"};
}  // namespace

void MapPresets::add_menu(QFormLayout* form, const std::string& menu) {
    if (all_.empty()) {
        add_overlay_presets(all_);
        add_void_presets(all_);
        add_map_presets(all_);
        add_zoom_presets(all_);
        add_phase_preset(all_);
        add_grid_presets(all_);
        add_page_presets(all_);
        add_void_pages(all_);
        const auto place = [](const ViewPreset& p) { return std::find(kOrder.begin(), kOrder.end(), p.id); };
        std::stable_sort(all_.begin(), all_.end(), [&](const ViewPreset& a, const ViewPreset& b) { return place(a) < place(b); });
        preset_later_ = new QTimer(&c_);
        preset_later_->setSingleShot(true);
        preset_later_->setInterval(0);
        QObject::connect(preset_later_, &QTimer::timeout, &c_, [this] { preset_follow(); });
    }
    auto* box = preset_menus_[menu] = new QComboBox;
    box->addItem("none", QString());
    for (const auto& p : all_)
        if (p.menu == menu) box->addItem(qs(p.name), qs(p.id));
    QObject::connect(box, qOverload<int>(&QComboBox::currentIndexChanged), &c_, [this, box] {
        const std::string id = ss(box->currentData().toString());
        preset_new_ = true;
        if (id.empty()) end_preset(true);
        else choose_preset(id);
    });
    QObject::connect(box, qOverload<int>(&QComboBox::activated), &c_, [this, box] {
        // (the same one again, which could not be placed or waits for a search that was stopped or refused)
        if (std::exchange(preset_new_, false) || !preset_on_ || preset_on_->id != ss(box->currentData().toString())) return;
        if (!c_.marks_->again() && preset_on_->why.empty() && (!preset_on_->waiting || c_.voids_->searching())) return;
        preset_on_->why.clear();
        c_.tables_->again();
        if (preset(preset_on_->id)->voids) c_.voids_->try_again();
        preset_place();
    });
    auto* row = new WrapRow;
    row->addWidget(box, 1);
    row->addWidget(missing_[menu] = new MissingPresets(menu, [this] { return missing_shown(); }, [this] { return missing_queue(); }));
    form->addRow("Preset", row);
    QComboBox* voids = VoidMenu::combo();
    void_menus_[menu] = {form, voids};
    QObject::connect(voids, qOverload<int>(&QComboBox::activated), &c_, [this, voids](int j) {
        if (const QVariant d = voids->itemData(j); d.isValid()) choose_void(d.toLongLong());
        list_voids();
    });
    form->addRow("Void", voids);
    list_voids();
    if (menu == "zoom") add_cluster_menu(form);
}

void MapPresets::list_voids() {
    const auto* p = preset();
    QComboBox* box = nullptr;
    for (const auto& [menu, its] : void_menus_) {
        const bool on = p && p->one_void && p->menu == menu;
        its.form->setRowVisible(its.box, on);
        if (on) box = its.box;
    }
    if (!box) return;
    std::vector<VoidMenu::Line> first;
    if (p->whole) first.push_back({"Whole slice", VoidMenu::kWhole});
    const auto cat = c_.voids_->shown_catalogue();
    if (!cat) {
        if (const std::string why = c_.voids_->state_text(); !why.empty()) first.push_back({qs(sentence(preset_words(why))), std::nullopt});
        all_voids_.reset();
    } else if (const auto look = c_.voids_->look(); look != listed_of_ || !all_voids_) {     // (whatever the Sizes of those drawn)
        VoidLook all = *look;
        all.rows = ex::void_rows(drawable(all), all.radius, 0, 0);
        all_voids_ = std::make_shared<VoidSource3D>();
        all_voids_->key = c_.voids_->shown_key(), all_voids_->look = std::make_shared<const VoidLook>(std::move(all));
        listed_of_ = look;
    }
    auto row = cat ? c_.voids_->picked_row() : std::nullopt;
    if (cat && !row && !p->whole && void_shown_ && size_t(*void_shown_) < cat->size()) row = void_shown_;
    auto* menu = static_cast<VoidMenu*>(box->model());
    const int none = first.empty() ? -1 : 0;
    menu->set(box, std::move(first), all_voids_.get(), row, [&] { return row ? menu->place(*row) : none; });
}

void MapPresets::choose_void(int64_t row) {
    whole_slice_ = row == VoidMenu::kWhole;
    asked_void_ = !whole_slice_;
    if (!whole_slice_) return c_.voids_->pick_row(row);          // (the preset follows the void chosen)
    c_.voids_->unpick();
    preset_place();
}

MissingPresets::Shown MapPresets::missing_shown() const {
    MissingPresets::Shown s;
    s.out = c_.current_;
    for (const auto& [_, o] : c_.outputs_->list()) s.all.push_back(o);
    if (c_.current_) std::tie(s.at.ics, s.at.roots) = c_.v3d_->ics(*c_.current_);
    s.at.tessellations = {folders().tessellation, folders().scratch};
    s.data_root = c_.data_root_ ? c_.data_root_() : std::string();
    return s;
}

void MapPresets::add_preset(ViewPreset p) {
    if (const auto it = preset_menus_.find(p.menu); it != preset_menus_.end()) it->second->addItem(qs(p.name), qs(p.id));
    all_.push_back(std::move(p));
    list_presets();
}

const ViewPreset* MapPresets::preset(const std::string& id) const {
    for (const auto& p : all_)
        if (p.id == id) return &p;
    return nullptr;
}

std::string MapPresets::preset_why(const ViewPreset& p) const { return !c_.current_ ? "needs an output" : p.why ? p.why() : ""; }

// ... if the output shown had these fields too: is that all the preset lacks?
bool MapPresets::preset_with(const ViewPreset& p, const std::vector<std::string>& more) {
    const std::shared_ptr<ex::OutputSet> shown = c_.current_;
    c_.current_ = shown->with(more);
    const auto back = std::shared_ptr<void>(nullptr, [&](void*) { c_.current_ = shown; });
    return preset_why(p).empty();
}

// the menus as the output shown can have them, and the one preset in use
void MapPresets::list_presets() {
    for (const auto& [menu, box] : preset_menus_) {
        const QSignalBlocker quiet(box);
        auto* model = qobject_cast<QStandardItemModel*>(box->model());
        int at = 0;
        std::vector<MissingPresets::Grey> grey;
        for (int j = 1; j < box->count(); j++) {
            const auto* p = preset(ss(box->itemData(j).toString()));
            const std::string why = preset_why(*p);
            box->setItemText(j, qs(p->name + (why.empty() ? "" : " (" + why + ")")));
            if (model && model->item(j)) model->item(j)->setEnabled(why.empty());
            if (preset_on_ && preset_on_->id == p->id) at = j;
            if (!why.empty() && c_.current_) grey.push_back({p->name, p->needs, [this, id = p->id](const auto& more) { return preset_with(*preset(id), more); }});
        }
        box->setCurrentIndex(at);
        missing_.at(menu)->set(std::move(grey));
    }
    list_voids();
}

void MapPresets::choose_preset(const std::string& id) {
    const auto* p = preset(id);
    if (!p || !preset_why(*p).empty()) {
        list_presets();
        return;
    }
    if (preset_waits_) preset_on_ = std::exchange(preset_waits_, std::nullopt);
    // (another view opened by hand since: that one)
    const bool still = preset_shown();
    const Picture was = still ? preset_on_->view : c_.steps_->picture();
    const auto out = still ? preset_on_->out : c_.current_;
    const bool steps = !still && was == Picture::grid;
    const auto panels_steps = steps ? std::optional(c_.steps_->grid_steps()) : still && !preset_on_->turned ? preset_on_->grid_steps : std::nullopt;
    // (what the preset before this one chose is nobody's choice)
    const bool its = preset_on_ && c_.voids_->picked_row() == preset_on_->picked;
    const auto chosen = its ? preset_on_->chosen : c_.voids_->picked_row();
    const std::string chosen_of = its ? preset_on_->chosen_of : c_.voids_->shown_key();
    if (p->voids) c_.voids_->want(true, VoidsPanel::map);           // (first: the void chosen stays)
    json::object own = end_preset(true, true);
    c_.voids_->want(p->voids, VoidsPanel::map);
    preset_applying_++;
    preset_on_ = PresetOn{.id = id, .view = was, .own = std::move(own), .chosen = chosen, .chosen_of = chosen_of, .place = c_.keep_frac_,
                          .axis_own = c_.keep_axis_, .out = out, .last = c_.current_, .led = c_.grid_->led(), .grid_steps = panels_steps};
    preset_on_->shown = own_shown();
    void_shown_.reset();
    if (!c_.stacks_->chosen().empty() && !c_.zoom_->steps().empty()) preset_on_->steps = c_.steps_->slice_kept();
    const json::array rows = c_.grid_->rows();                      // (the panels before the view opens, which fills them)
    zooms_before();
    c_.steps_->show_picture(p->view);
    const json::object settings = p->settings ? p->settings() : json::object();
    for (const auto& [key, value] : settings) {
        if (key == kPanels) {
            preset_on_->before[key] = rows;
            c_.grid_->put_rows(value.as_array());
            preset_on_->set[key] = c_.grid_->rows();
        }
        QWidget* w = c_.widget(control(key));
        if (!w) continue;
        preset_on_->before[key] = c_.value_of(w);
        if (c_.compare_->currentIndex() <= 0)       // (a comparison taken off: its ticks can be set now, not at the next map)
            c_.voids_->set_compared(false), c_.marks_->set_compared(false);
        c_.set_value(w, value);
    }
    for (const auto& [key, _] : settings)
        if (QWidget* w = c_.widget(control(key))) preset_on_->set[key] = c_.value_of(w);
    if (p->view == Picture::grid && !preset_on_->before.contains(kPanels)) preset_on_->before[kPanels] = rows;
    preset_on_->as_set = c_.controls_state();
    preset_on_->place_set = c_.keep_frac_, preset_on_->axis_set = c_.keep_axis_;
    preset_on_->picked = c_.voids_->picked_row();
    preset_applying_--;
    list_presets();
    preset_place();
}

std::shared_ptr<void> MapPresets::by_preset() {
    return {nullptr, [this, was = c_.controls_state(), place = c_.keep_frac_, axis = c_.keep_axis_, picked = c_.voids_->picked_row()](void*) {
        if (!preset_on_) return;
        take_change(preset_on_->as_set, was, c_.controls_state());
        if (c_.keep_frac_ != place) preset_on_->place_set = c_.keep_frac_;
        if (c_.keep_axis_ != axis) preset_on_->axis_set = c_.keep_axis_, preset_on_->turned = preset_on_->squares_over = false;
        if (c_.voids_->picked_row() != picked) preset_on_->picked = c_.voids_->picked_row();
    }};
}

json::object MapPresets::own_now(const PresetOn& on, json::object now) const {
    // (its field is not among those of the output shown: what the menu went to is nobody's choice)
    if (const json::value* f = on.as_set.if_contains("field"); f && f->is_string() && c_.field_->findData(qs(json_str(*f))) < 0)
        for (const char* k : {"field", "component"})
            if (const json::value* v = on.as_set.if_contains(k)) now[k] = *v;
    json::object own = own_state(on.own, on.as_set, now);
    const auto other = [&](const char* k) {
        const json::value *n = now.if_contains(k), *s = on.as_set.if_contains(k);
        return n && s && *n != *s;
    };
    bool by_hand = other("axis") || other("index");
    // the slice by its place in the box: the output shown may have other cells than the one it was set on
    if (c_.current_ && c_.current_->dim == 3 && c_.stacks_->shown().empty() && on.place >= 0) {
        const bool moved = c_.keep_frac_ != on.place_set, turned = c_.keep_axis_ != on.axis_set;       // (by hand)
        by_hand = moved || turned;
        if (const json::value* v = (moved || turned ? now : on.own).if_contains("axis")) own["axis"] = *v;
        if (const json::value* v = (moved ? now : on.own).if_contains("index")) own["index"] = *v;
        const json::value* hires = own.if_contains("hires");         // (a slice of a stack: its own number)
        if (!moved && (turned || !(hires && hires->is_string()))) own["index"] = std::min<int64_t>(c_.current_->n - 1, int64_t(on.place * double(c_.current_->n)));
    }
    // (a cell of the grid, chosen while the preset had a stack off: the stack's slice there)
    if (const json::value *h = own.if_contains("hires"), *a = own.if_contains("axis"), *k = own.if_contains("index");
        by_hand && c_.current_ && c_.current_->dim == 3 && c_.stacks_->shown().empty() && h && h->is_string() && ex::is_stack(json_str(*h)) && a && a->is_int64() && k && k->is_int64())
        try {
            own["index"] = ex::stack_index_for(*c_.current_, json_str(*h), k->as_int64(), int(a->as_int64()));
        } catch (const std::exception&) {        // (it has gone)
        }
    return own;
}

// back: 'none' was chosen, or another preset ('next': which opens its own view), or the output shown cannot have it
json::object MapPresets::end_preset(bool back, bool next) {
    if (!preset_on_) return c_.controls_state();
    const bool still = preset_shown();                 // (else another view was opened by hand: that one stays)
    const bool users = own_panels(*preset_on_);
    squares_over(*preset_on_);
    if (preset_on_->turned) preset_on_->grid_steps.reset();
    const bool its_void = c_.voids_->picked_row() == preset_on_->picked;        // (its own Sizes or tick, put back, may let it go)
    const PresetOn on = *std::exchange(preset_on_, std::nullopt);
    whole_slice_ = false;
    const auto* p = preset(on.id);
    json::object own = own_now(on, c_.controls_state());
    const bool flat = c_.current_ && c_.current_->dim != 3;
    const bool place = on.place >= 0 && c_.keep_frac_ == on.place_set, stays = place && c_.keep_axis_ == on.axis_set;       // (the slice, likewise)
    bool page = false;                                 // the panels are the preset's
    const auto component = [&] {
        const json::value *f = own.if_contains("field"), *c = own.if_contains("component");
        if (!f || !c || !c->is_string() || c_.value_of(c_.field_) != *f) return;
        c_.set_value(c_.component_, *c);
        if (c_.value_of(c_.component_) != *c) c_.component_kept_ = qs(json_str(*c)), c_.fill_component();       // (not in this view's menu: there again where it is)
    };
    // the user's field is not among those of the output shown, and the preset's is: the first, as show_output has it
    const auto field_there = [&] {
        const json::value *f = own.if_contains("field"), *set = on.as_set.if_contains("field");
        if (f && f->is_string() && set && *set != *f && c_.value_of(c_.field_) == *set && c_.field_->findData(qs(json_str(*f))) < 0) c_.field_->setCurrentIndex(0);
    };
    // (panels opened by hand since: the user's own stay, others go back with the map from the preset's field)
    grid_apart_ = back && !still && c_.grid_->shown() && c_.grid_follow_ && (users || !c_.grid_->shows({c_.grid_follow_->field, c_.grid_follow_->component}));
    const bool hires_off = c_.stacks_->chosen().empty();       // (by the preset: its zoom went with it)
    preset_applying_++;
    preset_back_ = back, preset_slice_ = stays && !on.restored, preset_turned_ = on.turned, preset_zoomed_ = false;
    if (back && on.restored) {            // (what it moved in the last session is known by the state alone)
        c_.restore_state(own);
        field_there();
        if (const json::value* rows = own.if_contains(kPanels); p && p->view == Picture::grid && rows) c_.grid_->put_rows(rows->as_array());
    } else if (back) {
        const json::value *rows = on.before.if_contains(kPanels), *panels = on.set.if_contains(kPanels);
        page = rows && panels && c_.grid_->rows() == *panels;
        if (const json::value* z = own.if_contains("zoom")) c_.zoom_->restore_state(z->as_object());      // (first: it greys the thickness)
        // the last one set first; not the colours and ranges, which are each field's own
        std::vector<std::string> keys;
        for (const auto& [key, _] : on.before) keys.emplace_back(key);
        for (auto key = keys.rbegin(); key != keys.rend(); ++key) {
            if (kLook.count(control(*key)) || control(*key) == "smooth3d") continue;
            QWidget* w = c_.widget(control(*key));
            if (w == c_.widget("hires") || (flat && (w == c_.index_ || w == c_.axis_))) continue;
            if (w == c_.index_ && on.place >= 0 && c_.stacks_->shown().empty()) {        // (on another grid by now: another cell)
                if (place) c_.index_->setValue(int(std::min<int64_t>(c_.current_->n - 1, int64_t(on.place * double(c_.current_->n)))));
                continue;
            }
            const json::value* set = on.set.if_contains(*key);
            const bool lost = w == c_.field_ && set && set->is_string() && c_.field_->findData(qs(json_str(*set))) < 0;      // (not here: own_now)
            if (!w || !set || (c_.value_of(w) != *set && !lost)) continue;
            const bool grey = !w->isEnabled();       // (by the preset's picture)
            if (grey) w->setEnabled(true);
            c_.set_value(w, on.before.at(*key));
            if (grey) w->setEnabled(false);
        }
        // (what was chosen, also where the output or its field shown cannot have it)
        if (const json::value* v = own.if_contains("smooth3d"); v && v->is_bool() && v->as_bool() != c_.smooth3d_chosen_) c_.smooth_in_3d(v->as_bool());
        field_there();
        component();
        // (the axis turned by hand: leave() puts the zoom back alone. A zoom made since is on this slice)
        if (!flat && place && !stays && c_.stacks_->shown().empty() && !on.before.contains("~index") && c_.zoom_->steps().empty())
            c_.index_->setValue(int(std::min<int64_t>(c_.current_->n - 1, int64_t(on.place * double(c_.current_->n)))));
        if (const json::value* f = own.if_contains("flow"); f && f->is_object()) c_.flow_->prefer(f->as_object());
        // the hi-res slice, also one that a place in the box took away; of a stack its own slice
        if (const json::value* h = own.if_contains("hires"); h && h->is_string() && c_.value_of(c_.widget("hires")) != *h) {
            c_.stacks_->again(*h);
            const json::value *a = own.if_contains("axis"), *k = own.if_contains("index");
            if (stays && !c_.stacks_->shown().empty() && a && k && a->is_int64() && k->is_int64())
                c_.axis_->setCurrentIndex(int(a->as_int64())), c_.index_->setValue(int(k->as_int64()));
        }
        if (page) c_.grid_->put_rows(rows->as_array());           // (last: an empty table greys the other controls)
    }
    const auto zoom_ids = [this] {
        std::vector<decltype(ZoomStep::id)> ids;
        for (const ZoomStep& s : c_.zoom_->steps()) ids.push_back(s.id);
        return ids;
    };
    const auto zoomed = zoom_ids();
    if (p && p->leave) p->leave();        // (its slice and zoom go back with the field they were made for)
    if (back && p && p->view != Picture::map && (still || page)) c_.grid_->set_led(on.led);
    // (a figure grid opened by hand since, with the preset's zoom: another output has ended that on the map, maybe)
    if (back && !next && !still && c_.steps_->picture() == Picture::grid && ((p && p->menu == "zoom") || zoom_ids() != zoomed)) {
        if (on.grid_steps) c_.steps_->set_grid_steps(*on.grid_steps);
        else c_.steps_->take_grid_steps();
        c_.steps_->sync_line();
    }
    // (the zoom on a hi-res slice, which went when that was turned off)
    if (back && !on.restored && stays && on.steps && c_.zoom_->steps().empty() && hires_off && !c_.stacks_->chosen().empty() && c_.current_->root == on.out->root) on.steps(false);
    // the place that was chosen, not this grid's cell of it (as show_output)
    if (back && place && !preset_zoomed_ && (flat || c_.grid_index() == std::min<int64_t>(c_.current_->n - 1, int64_t(on.place * double(c_.current_->n))))) {
        c_.keep_frac_ = on.place;
        if (stays && (flat || c_.axis_->currentIndex() == on.axis_own)) c_.keep_axis_ = on.axis_own;
    }
    if (back) {
        if (!next && still) {
            const bool grid = c_.steps_->picture() == Picture::grid;
            c_.steps_->show_picture(c_.steps_->picture_why(on.view).empty() ? on.view : Picture::map), component();        // (the panels have no arrows to choose)
            if (!grid && c_.steps_->picture() == Picture::grid && on.grid_steps) c_.steps_->set_grid_steps(*on.grid_steps), c_.steps_->sync_line();
        }
        c_.colours_->restore(own);
        if (const json::value* t = own.if_contains("thickness_mpc"); t && t->is_number()) c_.slab_mpc_ = t->to_number<double>(), c_.thickness_follow();
        else c_.slab_mpc_.reset();               // (so many cells, as set on an output without a box)
    }
    preset_applying_--;
    const bool said = std::exchange(marks_said_, false);
    if ((std::exchange(preset_said_, false) || said) && c_.status) c_.status("");       // (what it waited for, or why it was not placed or drawn)
    if (!next) c_.voids_->want(false, VoidsPanel::map);
    // the void chosen before it; for the next preset the one that this one chose will do
    if (back && its_void && on.picked != on.chosen) {
        const auto rows = c_.voids_->shown_rows();
        if (on.chosen && on.chosen_of == c_.voids_->shown_key() && std::find(rows.begin(), rows.end(), *on.chosen) != rows.end()) c_.voids_->pick_row(*on.chosen);
        else if (!next && on.picked) c_.voids_->unpick();
    }
    list_presets();
    c_.sync_controls();
    c_.render();
    grid_apart_ = false;
    c_.voids_redraw();
    return own;
}

// a control the preset's picture needs is another now: no preset is on
void MapPresets::preset_follow() {
    if (!preset_on_ || preset_applying_ || c_.building_) return;
    for (const auto& [key, value] : preset_on_->set) {
        if (loose(key)) continue;
        const QWidget* w = c_.widget(control(key));
        if (key == kPanels ? json::value(c_.grid_->rows()) != value : w && c_.value_of(w) != value) {
            end_preset(false);
            return;
        }
    }
    field_along();
    // the slices along another axis: through the void again (one that follows chose its own)
    if (const auto* p = preset(preset_on_->id); p && (p->voids || p->turns) && !p->follows && preset_on_->axis >= 0 && preset_on_->axis != c_.axis_->currentIndex()) preset_place();
    if (const auto* p = preset(preset_on_->id); p && (p->follows || p->one_void || p->ground) && preset_on_->sigma != c_.voids_->sigma_now()) preset_place();
    // (a page of the smoothed density draws the voids as the menus have them now)
    if (const auto* p = preset(preset_on_->id); p && p->ground && p->menu == "grid" && !preset_on_->waiting && c_.voids_->shown_catalogue() && preset_on_->look != c_.voids_->look()) preset_place();
}

void MapPresets::preset_place() {
    if (!preset_on_ || preset_applying_) return;
    const auto* p = preset(preset_on_->id);
    if (!p || !p->place) return;
    preset_on_->waiting = p->voids && !c_.voids_->shown_catalogue();
    if (preset_on_->waiting) {
        if (!c_.waits_->isActive()) c_.waits_->start();
        if (p->follows) zooms_wait(c_.voids_->searching());
        const auto* tick = qobject_cast<const QCheckBox*>(c_.voids_->widget("voids"));         // (its rows say how far the search is)
        if (const std::string why = c_.voids_->state_text(); !(c_.voids_->searching() && tick->isChecked()) && !why.empty() && c_.status) c_.status(p->name + ": " + preset_words(why)), preset_said_ = true;
        return;
    }
    preset_applying_++;
    preset_on_->sigma = c_.voids_->sigma_now();
    auto its = by_preset();
    if (p->ground) preset_again("smooth", hundredths(c_.voids_->sigma()));
    preset_on_->look = p->ground ? c_.voids_->look() : nullptr;
    const ViewPreset::Placed placed = p->place();
    its.reset();
    if (p->one_void) preset_on_->picked = c_.voids_->picked_row();            // (its own menu chose it)
    preset_applying_--;
    if (p->one_void && !p->whole) list_voids();
    preset_on_->axis = c_.axis_->currentIndex();
    preset_placed(placed.why, placed.coming);
}

// 'why': it could not be placed; coming: not yet
void MapPresets::preset_placed(const std::string& why, bool coming) {
    if (!preset_on_) return;
    preset_on_->waiting = coming;
    preset_on_->why = coming ? "" : why;
    if (c_.status && !why.empty()) c_.status(preset(preset_on_->id)->name + ": " + why), preset_said_ = true;
    else if (c_.status && !coming && std::exchange(preset_said_, false)) c_.status("");
}

// another output is shown, or its files were read again
void MapPresets::preset_output(bool other) {
    if (preset_on_) {
        const auto* p = preset(preset_on_->id);
        // (not behind another view opened by hand; panels that are shown went along)
        if (other && preset_shown() && preset_on_->last && preset_on_->last->root != c_.current_->root) panels_along(preset_on_->last, preset_on_->shown);
        preset_on_->last = c_.current_;
        if (!p || !preset_why(*p).empty()) end_preset(true);
        else if (other) preset_place();
        else if (p->follows) zooms_again();
        else if (phase_) phase_again();
    }
    list_presets();
}

// (unless the preset turns the slice itself: nor have the panels before it their zooms)
void MapPresets::preset_turned_by_hand() {
    if (!preset_on_ || preset_applying_) return;
    preset_on_->turned = true;
    preset_on_->squares_over |= preset_on_->view == Picture::nested && preset_shown();
}

// the view p is opened by hand while a preset is on
void MapPresets::preset_view(Picture p) {
    const auto* its = preset();
    if (!its || preset_applying_) return;
    PresetOn& on = *preset_on_;
    on.left = p != its->view;
    if (p == Picture::nested && p != its->view) squares_over(on);
    // (the preset has panels too: those that led are each one's own)
    if (its->view != Picture::map && its->view != on.view) {
        if (c_.steps_->picture() == on.view) on.led = c_.grid_->led();
        else if (p == on.view) c_.grid_->set_led(on.led);
    }
}

bool MapPresets::preset_shown() const {
    const auto* p = preset();
    return p && c_.steps_->picture() == p->view && !preset_on_->left;
}

// from: the output shown before, was: the user's field then (on.shown: now)
void MapPresets::panels_along(const std::shared_ptr<const ex::OutputSet>& from, const std::array<std::string, 2>& was) {
    PresetOn& on = *preset_on_;
    const Picture its = preset(on.id)->view;
    if ((on.view != Picture::grid && on.view != Picture::nested) || on.shown[0].empty()) return;
    const GridPanel::Step step{from, c_.current_, was, on.shown};
    if (its == Picture::nested && on.view == its) {
        zooms_along(from, was);
    } else if (its == Picture::grid && on.view == its) {
        for (json::object* d : {&on.before, &on.own})
            if (json::value* rows = d->if_contains(kPanels); rows && rows->is_array()) {
                auto led = on.led;
                c_.grid_->go_along(rows->as_array(), step, led);
                if (d == &on.own) on.led = std::move(led);
            }
    } else {
        c_.grid_->go_along(on.view == Picture::nested, step, its == Picture::map ? nullptr : &on.led);
    }
}

std::array<std::string, 2> MapPresets::own_shown() const {
    const PresetOn& on = *preset_on_;
    const std::string its = jget::str(on.as_set, "field");
    const std::string shows = c_.component_kept_.isEmpty() ? ss(c_.component_->currentData().toString()) : ss(c_.component_kept_);
    if (!its.empty() && c_.field_->findData(qs(its)) >= 0 && (ss(c_.field_->currentData().toString()) != its || shows != jget::str(on.as_set, "component"))) {
        const ExploreControls::GridFollow now = c_.map_now();          // (another one by hand)
        return {now.field, now.component};
    }
    const std::string field = jget::str(on.own, "field"), component = jget::str(on.own, "component");
    return {field, component == "magnitude" && !ex::is_shear_field(field) ? "norm" : component};
}

void MapPresets::field_along() {
    PresetOn& on = *preset_on_;
    const auto now = own_shown(), was = std::exchange(on.shown, now);
    if (now == was || was[0].empty()) return;
    if (c_.steps_->picture() == Picture::grid && own_panels(on)) c_.grid_->go_along(false, {c_.current_, c_.current_, was, now});
    else if (preset_shown()) panels_along(c_.current_, was);
}

bool MapPresets::own_panels(const PresetOn& on) const {
    const auto* p = preset(on.id);
    const json::value* then = on.as_set.if_contains(kPanels);
    return p && p->view != Picture::grid && c_.steps_->picture() == Picture::grid && then && then->is_array() && !then->as_array().empty();
}

void MapPresets::squares_over(PresetOn& on) {
    if (!std::exchange(on.squares_over, false)) return;
    const auto* p = preset(on.id);
    if (p && p->view == Picture::nested) zooms_turned();
    else c_.grid_->squares_over();
}

void MapPresets::leave_panels() {
    if (c_.grid_->shown()) c_.grid_->leave();
    else if (preset_shown() && (preset_on_->view == Picture::grid || preset_on_->view == Picture::nested)) preset_on_->view = Picture::map;
}

json::object void_ground(double sigma) {
    return {{"hires", 0}, {"compare", 0}, {"field", "density"}, {"~thickness", 1}, {"~cmap", "gray_r"}, {"~log", true}, {"~range_mode", "cube"}, {"~clip", 0.1},
            {"~smooth", hundredths(sigma)}, {"~smooth3d", true}, {"~contours", true}};
}

// the void a preset is about: the one chosen, else the largest
std::optional<int64_t> MapPresets::preset_void() const {
    const auto cat = c_.voids_->shown_catalogue();
    if (!cat) return std::nullopt;
    if (const auto row = c_.voids_->picked_row()) return row;
    const auto rows = ex::presets::largest_voids(*cat, 1);
    return rows.empty() ? std::nullopt : std::optional<int64_t>(rows.front());
}

// a control free to change that still stands as the preset set it: set again, for another output
void MapPresets::preset_again(const std::string& name, const json::value& to) {
    const std::string key = "~" + name;
    QWidget* w = c_.widget(name);
    const json::value* was = preset_on_->set.if_contains(key);
    if (!w || !was || c_.value_of(w) != *was || *was == to) return;
    c_.set_value(w, to);
    preset_on_->set[key] = c_.value_of(w);
}

// the figure grid's layout and panels: the preset's from here on
void MapPresets::preset_page(const std::string& layout, const json::array& rows) {
    QWidget* w = c_.grid_->widget("grid_layout");
    if (c_.value_of(w) != json::value(layout)) c_.set_value(w, json::value(layout));
    if (!preset_on_->before.contains(kPanels)) preset_on_->before[kPanels] = c_.grid_->rows();
    if (json::value(c_.grid_->rows()) != json::value(rows)) c_.grid_->put_rows(rows);
    preset_on_->set["grid_layout"] = c_.value_of(w), preset_on_->set[kPanels] = c_.grid_->rows();
}

void MapPresets::preset_read(std::function<void()> read, std::function<void()> done) {
    preset_reads_++;
    off_window(&c_, [read = std::move(read)] { return read(), true; }, [done = std::move(done)](ExploreControls& x, bool) {
        x.presets_->preset_reads_--;
        done();
    });
}

void MapPresets::marks_redraw(const std::optional<SliceGeom>& g) {
    c_.marks_of_ = g ? std::make_shared<const SliceGeom>(*g) : nullptr;
    std::vector<MarkLayer> all;
    if (g)
        for (const auto& [_, source] : c_.mark_sources_)
            if (auto layer = source(*g)) {
                layer->own = true;
                all.push_back(std::move(*layer));
            }
    c_.view_->canvas->set_marks(std::move(all));
}

json::value MapPresets::preset_dump() const {
    json::object d;
    for (const auto& [menu, box] : preset_menus_) {
        json::array items;
        const auto* model = qobject_cast<const QStandardItemModel*>(box->model());
        for (int j = 0; j < box->count(); j++)
            items.push_back(json::array{ss(box->itemData(j).toString()), ss(box->itemText(j)), model->item(j)->isEnabled()});
        d[menu] = items;
    }
    d["on"] = preset_on_ ? json::value(preset_on_->id) : json::value(nullptr);
    for (const auto& [_, its] : void_menus_)
        if (const QComboBox* b = its.box; its.form->isRowVisible(its.box))
            d["void"] = json::object{{"now", ss(b->currentText())}, {"first", json::array{ss(b->itemText(0)), ss(b->itemText(1))}}, {"lines", b->count()}};
    d["waiting"] = preset_on_ && preset_on_->waiting;
    d["zooms"] = zoom_presets_dump();
    json::object lacks;                                // (only where a button is there)
    for (const auto& [menu, b] : missing_)
        if (json::value v = b->dump(); !v.is_null()) lacks[menu] = std::move(v);
    if (!lacks.empty()) d["missing"] = std::move(lacks);
    return d;
}

// (a zoom's steps are not kept, so neither is a preset of them: the controls as they were before it)
void MapPresets::preset_state(json::object& d) const {
    const PresetOn* on = preset_waits_ ? &*preset_waits_ : preset_on_ ? &*preset_on_ : nullptr;
    const auto* p = on ? preset(on->id) : nullptr;
    json::object own = p ? own_now(*on, d) : json::object();
    if (p && p->menu == "zoom") d = std::exchange(own, {});
    d["preset"] = own.empty() ? json::value(nullptr)
                              : json::object{{"id", on->id}, {"view", kPictureKeys[size_t(on->view)]}, {"before", on->before}, {"set", on->set}, {"own", own}};
}

void MapPresets::presets_listed() {
    for (const auto& [_, m] : missing_) m->forget();
    c_.v3d_->outputs_listed();
    if (preset_waits_) put_on(*std::exchange(preset_waits_, std::nullopt));
    list_presets();
}

// d: what is remembered; the controls stand so ('as_set')
void MapPresets::restore_preset(const json::object& d, json::object as_set) {
    const auto of = [&](const char* k) { return d.if_contains(k); };
    const json::value *id = of("id"), *view = of("view"), *before = of("before"), *set = of("set"), *own = of("own");
    if (!id || !id->is_string() || !before || !before->is_object() || !set || !set->is_object() || !own || !own->is_object()) return;
    PresetOn on{.id = json_str(*id), .before = before->as_object(), .set = set->as_object(), .own = own->as_object(), .as_set = std::move(as_set),
                .restored = true, .place_set = c_.keep_frac_, .axis_own = c_.keep_axis_, .axis_set = c_.keep_axis_, .out = c_.current_, .last = c_.current_};
    for (size_t k = 0; k < kPictureKeys.size(); k++)
        if (view && view->is_string() && view->as_string() == kPictureKeys[k]) on.view = Picture(k);
    const json::value *axis = on.own.if_contains("axis"), *index = on.own.if_contains("index"), *hires = on.own.if_contains("hires");
    if (c_.current_->dim == 3 && axis && axis->is_int64() && index && index->is_int64() && !(hires && hires->is_string()))
        on.axis_own = int(axis->as_int64()), on.place = (double(index->as_int64()) + 0.5) / double(c_.current_->n);
    put_on(std::move(on));
}

void MapPresets::put_on(PresetOn on) {
    const auto* p = preset(on.id);                    // (null: of another version)
    if (p && c_.outputs_->partial() && (p->view == Picture::grid || !preset_why(*p).empty())) {       // (what it lacks may still be listed)
        preset_waits_ = std::move(on);
        return;
    }
    preset_on_ = std::move(on);
    preset_on_->shown = own_shown();
    if (!p || !preset_why(*p).empty()) {              // (asked while it is on: what it still waits for is no reason then)
        const json::object own = own_now(*std::exchange(preset_on_, std::nullopt), c_.controls_state());
        if (const json::value* rows = own.if_contains(kPanels); rows && rows->is_array()) c_.grid_->put_rows(rows->as_array());
        c_.restore_state(own);
        return;
    }
    preset_follow();
    if (preset_on_) c_.voids_->want(p->voids, VoidsPanel::map);
    if (preset_on_) preset_place();
    list_presets();
}

// something of a preset is still being found, read or drawn
bool MapPresets::busy() const {
    return preset_later_->isActive() || preset_reads_ > 0 || folds_busy() || phase_busy() || preset_finding();
}

QWidget* MapPresets::widget(const std::string& name) const {
    if (name.ends_with("_preset")) {
        const auto it = preset_menus_.find(name.substr(0, name.size() - 7));
        if (it != preset_menus_.end()) return it->second;
    }
    if (name == "zoom_cluster") return zoom_cluster_box();
    if (name.ends_with("_void"))
        if (const auto it = void_menus_.find(name.substr(0, name.size() - 5)); it != void_menus_.end()) return it->second.box;
    if (name.starts_with("missing_")) {
        const auto it = missing_.find(name.substr(8));
        return it == missing_.end() ? c_.v3d_->widget("missing") : it->second;
    }
    return name.starts_with("wall_") ? wall_widget(name) : nullptr;
}

bool MapPresets::missing_looking() const {
    return std::any_of(missing_.begin(), missing_.end(), [](const auto& m) { return m.second->looking(); });
}

MissingPresets::Queue MapPresets::missing_queue() const { return {c_.queue_job, c_.run_again}; }

// the one on is placed again once what changes now has changed
void MapPresets::preset_soon() {
    if (preset_on_) preset_later_->start();
}

// ... or now, where it waited for what has just come
void MapPresets::preset_waited() {
    if (preset_waiting()) preset_place();
}

void MapPresets::preset_map_drawn() {
    if (std::exchange(place_when_drawn_, false)) preset_waited();
}

// the output shown has other files than before: the preset on may be none for it now
void MapPresets::preset_files() {
    if (const auto* p = preset(); p && !preset_why(*p).empty()) end_preset(true);
    else list_presets();
}

// the note of the skeleton or the tides also in the status bar while their preset is on (it stands under Overlays; a preset is
// chosen under Display)
void MapPresets::marks_say(const std::string& row, const std::string& text) {
    const auto* p = preset();
    const bool its = p && p->id == (row == "skeleton" ? "caustic_skeleton" : "tides");
    if (c_.status && its && !text.empty()) c_.status(p->name + ": " + preset_words(text)), marks_said_ = true;
    else if (c_.status && std::exchange(marks_said_, false)) c_.status("");
}

}  // namespace lamina::app
