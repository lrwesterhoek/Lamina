// Explore's presets for the map, the zooms and the figure grid: how one is chosen, kept and ended (explore_presets_ui.h).
// What each one is: explore_preset_{maps,overlays,zooms,phase,grids,pages}.cc.
#include "explore_presets_ui.h"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QLabel>
#include <QPointer>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QStandardItemModel>
#include <QTimer>

#include <algorithm>
#include <array>
#include <set>
#include <thread>
#include <utility>

#include "../analysis/explore_data.h"
#include "../analysis/explore_hires.h"
#include "../analysis/explore_voids.h"
#include "../analysis/presets3d.h"
#include "explore_3d_ui.h"
#include "explore_canvas.h"
#include "explore_flow_ui.h"
#include "explore_grid_ui.h"
#include "explore_marks_ui.h"
#include "explore_tab.h"
#include "explore_voids_ui.h"
#include "explore_zoom_ui.h"
#include "folders.h"
#include "widgets.h"
#include "wrap_row.h"

namespace lamina::app {

namespace json = boost::json;
namespace ex = lamina::explore;

namespace {
std::string ss_of(const json::value& v) { return std::string(v.as_string()); }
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
// the menus' order (the figure grid's: as they were added)
constexpr std::array<std::string_view, 8> kOrder{"caustic_skeleton", "expansion", "density_streams", "void_flow", "tides",
                                                 "lowest_wall", "wall_phase_space", "box_void_wall_fold"};
}  // namespace

QLayout* ExploreControls::preset_row(const std::string& menu) {
    if (presets_.empty()) {
        add_overlay_presets(presets_);
        add_map_presets(presets_);
        add_zoom_presets(presets_);
        add_phase_preset(presets_);
        add_grid_presets(presets_);
        add_page_presets(presets_);
        const auto place = [](const ViewPreset& p) { return std::find(kOrder.begin(), kOrder.end(), p.id); };
        std::stable_sort(presets_.begin(), presets_.end(), [&](const ViewPreset& a, const ViewPreset& b) { return place(a) < place(b); });
        preset_later_ = new QTimer(this);
        preset_later_->setSingleShot(true);
        preset_later_->setInterval(0);
        connect(preset_later_, &QTimer::timeout, this, [this] { preset_follow(); });
    }
    auto* box = preset_menus_[menu] = new QComboBox;
    box->addItem("none", QString());
    for (const auto& p : presets_)
        if (p.menu == menu) box->addItem(qs(p.name), qs(p.id));
    connect(box, qOverload<int>(&QComboBox::currentIndexChanged), this, [this, box] {
        const std::string id = ss(box->currentData().toString());
        preset_new_ = true;
        if (id.empty()) end_preset(true);
        else choose_preset(id);
    });
    connect(box, qOverload<int>(&QComboBox::activated), this, [this, box] {
        // (the same one again, which could not be placed or waits for a search that was stopped or refused)
        if (std::exchange(preset_new_, false) || !preset_on_ || preset_on_->id != ss(box->currentData().toString())) return;
        if (!marks_->again() && preset_on_->why.empty() && (!preset_on_->waiting || voids_->searching())) return;
        preset_on_->why.clear();
        tables_->again();
        if (preset(preset_on_->id)->voids) voids_->try_again();
        preset_place();
    });
    auto* row = new WrapRow;
    row->addWidget(new QLabel("Preset"));
    row->join();
    row->addWidget(box, 1);
    row->addWidget(missing_[menu] = new MissingPresets(menu, [this] { return missing_shown(); }, [this] { return missing_queue(); }));
    return row;
}

MissingPresets::Shown ExploreControls::missing_shown() const {
    MissingPresets::Shown s;
    s.out = current_;
    for (const auto& [_, o] : outputs_) s.all.push_back(o);
    if (current_) std::tie(s.at.ics, s.at.roots) = v3d_->ics(*current_);
    s.at.tessellations = {folders().tessellation, folders().scratch};
    s.data_root = data_root_ ? data_root_() : std::string();
    return s;
}

void ExploreControls::add_preset(ViewPreset p) {
    if (const auto it = preset_menus_.find(p.menu); it != preset_menus_.end()) it->second->addItem(qs(p.name), qs(p.id));
    presets_.push_back(std::move(p));
    list_presets();
}

const ViewPreset* ExploreControls::preset(const std::string& id) const {
    for (const auto& p : presets_)
        if (p.id == id) return &p;
    return nullptr;
}

std::string ExploreControls::preset_why(const ViewPreset& p) const { return !current_ ? "needs an output" : p.why ? p.why() : ""; }

// ... if the output shown had these fields too: is that all the preset lacks?
bool ExploreControls::preset_with(const ViewPreset& p, const std::vector<std::string>& more) {
    const std::shared_ptr<ex::OutputSet> shown = current_;
    current_ = shown->with(more);
    const auto back = std::shared_ptr<void>(nullptr, [&](void*) { current_ = shown; });
    return preset_why(p).empty();
}

// the menus as the output shown can have them, and the one preset in use
void ExploreControls::list_presets() {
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
            if (!why.empty() && current_) grey.push_back({p->name, p->needs, [this, id = p->id](const auto& more) { return preset_with(*preset(id), more); }});
        }
        box->setCurrentIndex(at);
        missing_.at(menu)->set(std::move(grey));
    }
}

void ExploreControls::choose_preset(const std::string& id) {
    const auto* p = preset(id);
    if (!p || !preset_why(*p).empty()) {
        list_presets();
        return;
    }
    if (preset_waits_) preset_on_ = std::exchange(preset_waits_, std::nullopt);
    // (another view opened by hand since: that one)
    const bool still = preset_shown();
    const Picture was = still ? preset_on_->view : picture();
    const auto out = still ? preset_on_->out : current_;
    const bool steps = !still && was == Picture::grid;
    const auto grid_steps = steps ? std::optional(grid_steps_) : still && !preset_on_->turned ? preset_on_->grid_steps : std::nullopt;
    const int grid_at = still ? preset_on_->grid_at : grid_at_, grid_axis = still ? preset_on_->grid_axis : grid_axis_;
    // (what the preset before this one chose is nobody's choice)
    const bool its = preset_on_ && voids_->picked_row() == preset_on_->picked;
    const auto chosen = its ? preset_on_->chosen : voids_->picked_row();
    const std::string chosen_of = its ? preset_on_->chosen_of : voids_->shown_key();
    if (p->voids) voids_->want(true, VoidsPanel::map);           // (first: the void chosen stays)
    json::object own = end_preset(true, true);
    voids_->want(p->voids, VoidsPanel::map);
    preset_applying_++;
    preset_on_ = PresetOn{.id = id, .view = was, .own = std::move(own), .chosen = chosen, .chosen_of = chosen_of, .place = keep_frac_,
                          .axis_own = keep_axis_, .out = out, .last = current_, .led = grid_->led(), .grid_steps = grid_steps, .grid_at = grid_at, .grid_axis = grid_axis};
    preset_on_->shown = own_shown();
    if (!hires_data().empty() && !zoom_->steps().empty()) preset_on_->steps = slice_kept();
    const json::array rows = grid_->rows();                      // (the panels before the view opens, which fills them)
    zooms_before();
    show_picture(p->view);
    const json::object settings = p->settings ? p->settings() : json::object();
    for (const auto& [key, value] : settings) {
        if (key == kPanels) {
            preset_on_->before[key] = rows;
            grid_->put_rows(value.as_array());
            preset_on_->set[key] = grid_->rows();
        }
        QWidget* w = widget(control(key));
        if (!w) continue;
        preset_on_->before[key] = value_of(w);
        if (compare_->currentIndex() <= 0)       // (a comparison taken off: its ticks can be set now, not at the next map)
            voids_->set_compared(false), marks_->set_compared(false);
        set_value(w, value);
    }
    for (const auto& [key, _] : settings)
        if (QWidget* w = widget(control(key))) preset_on_->set[key] = value_of(w);
    if (p->view == Picture::grid && !preset_on_->before.contains(kPanels)) preset_on_->before[kPanels] = rows;
    preset_on_->as_set = controls_state();
    preset_on_->place_set = keep_frac_, preset_on_->axis_set = keep_axis_;
    preset_on_->picked = voids_->picked_row();
    preset_applying_--;
    list_presets();
    preset_place();
}

std::shared_ptr<void> ExploreControls::by_preset() {
    return {nullptr, [this, was = controls_state(), place = keep_frac_, axis = keep_axis_, picked = voids_->picked_row()](void*) {
        if (!preset_on_) return;
        take_change(preset_on_->as_set, was, controls_state());
        if (keep_frac_ != place) preset_on_->place_set = keep_frac_;
        if (keep_axis_ != axis) preset_on_->axis_set = keep_axis_, preset_on_->turned = preset_on_->squares_over = false;
        if (voids_->picked_row() != picked) preset_on_->picked = voids_->picked_row();
    }};
}

json::object ExploreControls::own_now(const PresetOn& on, json::object now) const {
    // (its field is not among those of the output shown: what the menu went to is nobody's choice)
    if (const json::value* f = on.as_set.if_contains("field"); f && f->is_string() && field_->findData(qs(ss_of(*f))) < 0)
        for (const char* k : {"field", "component"})
            if (const json::value* v = on.as_set.if_contains(k)) now[k] = *v;
    json::object own = own_state(on.own, on.as_set, now);
    const auto other = [&](const char* k) {
        const json::value *n = now.if_contains(k), *s = on.as_set.if_contains(k);
        return n && s && *n != *s;
    };
    bool by_hand = other("axis") || other("index");
    // the slice by its place in the box: the output shown may have other cells than the one it was set on
    if (current_ && current_->dim == 3 && stack_shown_.empty() && on.place >= 0) {
        const bool moved = keep_frac_ != on.place_set, turned = keep_axis_ != on.axis_set;       // (by hand)
        by_hand = moved || turned;
        if (const json::value* v = (moved || turned ? now : on.own).if_contains("axis")) own["axis"] = *v;
        if (const json::value* v = (moved ? now : on.own).if_contains("index")) own["index"] = *v;
        const json::value* hires = own.if_contains("hires");         // (a slice of a stack: its own number)
        if (!moved && (turned || !(hires && hires->is_string()))) own["index"] = std::min<int64_t>(current_->n - 1, int64_t(on.place * double(current_->n)));
    }
    // (a cell of the grid, chosen while the preset had a stack off: the stack's slice there)
    if (const json::value *h = own.if_contains("hires"), *a = own.if_contains("axis"), *k = own.if_contains("index");
        by_hand && current_ && current_->dim == 3 && stack_shown_.empty() && h && h->is_string() && ex::is_stack(ss_of(*h)) && a && a->is_int64() && k && k->is_int64())
        try {
            own["index"] = ex::stack_index_for(*current_, ss_of(*h), k->as_int64(), int(a->as_int64()));
        } catch (const std::exception&) {        // (it has gone)
        }
    return own;
}

// back: 'none' was chosen, or another preset ('next': which opens its own view), or the output shown cannot have it
json::object ExploreControls::end_preset(bool back, bool next) {
    if (!preset_on_) return controls_state();
    const bool still = preset_shown();                 // (else another view was opened by hand: that one stays)
    const bool users = own_panels(*preset_on_);
    squares_over(*preset_on_);
    if (preset_on_->turned) preset_on_->grid_steps.reset();
    const PresetOn on = *std::exchange(preset_on_, std::nullopt);
    const auto* p = preset(on.id);
    json::object own = own_now(on, controls_state());
    const bool flat = current_ && current_->dim != 3;
    const bool place = on.place >= 0 && keep_frac_ == on.place_set, stays = place && keep_axis_ == on.axis_set;       // (the slice, likewise)
    bool page = false;                                 // the panels are the preset's
    const auto component = [&] {
        const json::value *f = own.if_contains("field"), *c = own.if_contains("component");
        if (!f || !c || !c->is_string() || value_of(field_) != *f) return;
        set_value(component_, *c);
        if (value_of(component_) != *c) component_kept_ = qs(ss_of(*c)), fill_component();       // (not in this view's menu: there again where it is)
    };
    // the user's field is not among those of the output shown, and the preset's is: the first, as show_output has it
    const auto field_there = [&] {
        const json::value *f = own.if_contains("field"), *set = on.as_set.if_contains("field");
        if (f && f->is_string() && set && *set != *f && value_of(field_) == *set && field_->findData(qs(ss_of(*f))) < 0) field_->setCurrentIndex(0);
    };
    // (panels opened by hand since: the user's own stay, others go back with the map from the preset's field)
    grid_apart_ = back && !still && grid_->shown() && grid_follow_ && (users || !grid_->shows({grid_follow_->field, grid_follow_->component}));
    const bool hires_off = hires_data().empty();       // (by the preset: its zoom went with it)
    preset_applying_++;
    preset_back_ = back, preset_slice_ = stays && !on.restored, preset_turned_ = on.turned, preset_zoomed_ = false;
    if (back && on.restored) {            // (what it moved in the last session is known by the state alone)
        restore_state(own);
        field_there();
        if (const json::value* rows = own.if_contains(kPanels); p && p->view == Picture::grid && rows) grid_->put_rows(rows->as_array());
    } else if (back) {
        const json::value *rows = on.before.if_contains(kPanels), *panels = on.set.if_contains(kPanels);
        page = rows && panels && grid_->rows() == *panels;
        if (const json::value* z = own.if_contains("zoom")) zoom_->restore_state(z->as_object());      // (first: it greys the thickness)
        // the last one set first; not the colours and ranges, which are each field's own
        std::vector<std::string> keys;
        for (const auto& [key, _] : on.before) keys.emplace_back(key);
        for (auto key = keys.rbegin(); key != keys.rend(); ++key) {
            if (kLook.count(control(*key))) continue;
            QWidget* w = widget(control(*key));
            if (w == hires_ || (flat && (w == index_ || w == axis_))) continue;
            if (w == index_ && on.place >= 0 && stack_shown_.empty()) {        // (on another grid by now: another cell)
                if (place) index_->setValue(int(std::min<int64_t>(current_->n - 1, int64_t(on.place * double(current_->n)))));
                continue;
            }
            const json::value* set = on.set.if_contains(*key);
            const bool lost = w == field_ && set && set->is_string() && field_->findData(qs(ss_of(*set))) < 0;      // (not here: own_now)
            if (!w || !set || (value_of(w) != *set && !lost)) continue;
            const bool grey = !w->isEnabled();       // (by the preset's picture)
            if (grey) w->setEnabled(true);
            set_value(w, on.before.at(*key));
            if (grey) w->setEnabled(false);
        }
        field_there();
        component();
        // (the axis turned by hand: leave() puts the zoom back alone. A zoom made since is on this slice)
        if (!flat && place && !stays && stack_shown_.empty() && !on.before.contains("~index") && zoom_->steps().empty())
            index_->setValue(int(std::min<int64_t>(current_->n - 1, int64_t(on.place * double(current_->n)))));
        if (const json::value* f = own.if_contains("flow"); f && f->is_object()) flow_->prefer(f->as_object());
        // the hi-res slice, also one that a place in the box took away; of a stack its own slice
        if (const json::value* h = own.if_contains("hires"); h && h->is_string() && value_of(hires_) != *h) {
            set_value(hires_, *h);
            if (hires_data().empty() && hires_looks_ > 0) hires_wait_ = ss_of(*h);        // (its menu is still looked up: hires_look brings it)
            const json::value *a = own.if_contains("axis"), *k = own.if_contains("index");
            if (stays && !stack_shown_.empty() && a && k && a->is_int64() && k->is_int64())
                axis_->setCurrentIndex(int(a->as_int64())), index_->setValue(int(k->as_int64()));
        }
        if (page) grid_->put_rows(rows->as_array());           // (last: an empty table greys the other controls)
    }
    const auto zoom_ids = [this] {
        std::vector<decltype(ZoomStep::id)> ids;
        for (const ZoomStep& s : zoom_->steps()) ids.push_back(s.id);
        return ids;
    };
    const auto zoomed = zoom_ids();
    if (p && p->leave) p->leave();        // (its slice and zoom go back with the field they were made for)
    if (back && p && p->view != Picture::map && (still || page)) grid_->set_led(on.led);
    // (a figure grid opened by hand since, with the preset's zoom: another output has ended that on the map, maybe)
    if (back && !next && !still && picture() == Picture::grid && ((p && p->menu == "zoom") || zoom_ids() != zoomed)) {
        if (on.grid_steps) grid_steps_ = *on.grid_steps, grid_at_ = on.grid_at, grid_axis_ = on.grid_axis;
        else take_grid_steps();
        sync_line();
    }
    // (the zoom on a hi-res slice, which went when that was turned off)
    if (back && !on.restored && stays && on.steps && zoom_->steps().empty() && hires_off && !hires_data().empty() && current_->root == on.out->root) on.steps(false);
    // the place that was chosen, not this grid's cell of it (as show_output)
    if (back && place && !preset_zoomed_ && (flat || grid_index() == std::min<int64_t>(current_->n - 1, int64_t(on.place * double(current_->n))))) {
        keep_frac_ = on.place;
        if (stays && (flat || axis_->currentIndex() == on.axis_own)) keep_axis_ = on.axis_own;
    }
    if (back) {
        if (!next && still) {
            const bool grid = picture() == Picture::grid;
            show_picture(picture_why(on.view).empty() ? on.view : Picture::map), component();        // (the panels have no arrows to choose)
            if (!grid && picture() == Picture::grid && on.grid_steps) grid_steps_ = *on.grid_steps, grid_at_ = on.grid_at, grid_axis_ = on.grid_axis, sync_line();
        }
        restore_looks(own);
        if (const json::value* t = own.if_contains("thickness_mpc"); t && t->is_number()) slab_mpc_ = t->to_number<double>(), thickness_follow();
        else slab_mpc_.reset();               // (so many cells, as set on an output without a box)
    }
    preset_applying_--;
    const bool said = std::exchange(marks_said_, false);
    if ((std::exchange(preset_said_, false) || said) && status) status("");       // (what it waited for, or why it was not placed or drawn)
    if (!next) voids_->want(false, VoidsPanel::map);
    // the void chosen before it; for the next preset the one that this one chose will do
    if (back && voids_->picked_row() == on.picked && on.picked != on.chosen) {
        const auto rows = voids_->shown_rows();
        if (on.chosen && on.chosen_of == voids_->shown_key() && std::find(rows.begin(), rows.end(), *on.chosen) != rows.end()) voids_->pick_row(*on.chosen);
        else if (!next && on.picked) voids_->unpick();
    }
    list_presets();
    sync_controls();
    render();
    grid_apart_ = false;
    voids_redraw();
    return own;
}

// a control the preset's picture needs is another now: no preset is on
void ExploreControls::preset_follow() {
    if (!preset_on_ || preset_applying_ || building_) return;
    for (const auto& [key, value] : preset_on_->set) {
        if (loose(key)) continue;
        const QWidget* w = widget(control(key));
        if (key == kPanels ? json::value(grid_->rows()) != value : w && value_of(w) != value) {
            end_preset(false);
            return;
        }
    }
    field_along();
    // the slices along another axis: through the void again (one that follows chose its own)
    if (const auto* p = preset(preset_on_->id); p && p->voids && !p->follows && preset_on_->axis >= 0 && preset_on_->axis != axis_->currentIndex()) preset_place();
    if (const auto* p = preset(preset_on_->id); p && p->follows && preset_on_->sigma != voids_->sigma_now()) preset_place();
}

void ExploreControls::preset_place() {
    if (!preset_on_ || preset_applying_) return;
    const auto* p = preset(preset_on_->id);
    if (!p || !p->place) return;
    preset_on_->waiting = p->voids && !voids_->shown_catalogue();
    if (preset_on_->waiting) {
        if (!waits_->isActive()) waits_->start();
        if (p->follows) zooms_wait(voids_->searching());
        const auto* tick = qobject_cast<const QCheckBox*>(voids_->widget("voids"));         // (its rows say how far the search is)
        if (const std::string why = voids_->state_text(); !(voids_->searching() && tick->isChecked()) && !why.empty() && status) status(p->name + ": " + preset_words(why)), preset_said_ = true;
        return;
    }
    preset_applying_++;
    preset_on_->sigma = voids_->sigma_now();
    auto its = by_preset();
    const ViewPreset::Placed placed = p->place();
    its.reset();
    preset_applying_--;
    preset_on_->axis = axis_->currentIndex();
    preset_placed(placed.why, placed.coming);
}

// 'why': it could not be placed; coming: not yet
void ExploreControls::preset_placed(const std::string& why, bool coming) {
    if (!preset_on_) return;
    preset_on_->waiting = coming;
    preset_on_->why = coming ? "" : why;
    if (status && !why.empty()) status(preset(preset_on_->id)->name + ": " + why), preset_said_ = true;
    else if (status && !coming && std::exchange(preset_said_, false)) status("");
}

// another output is shown, or its files were read again
void ExploreControls::preset_output(bool other) {
    if (preset_on_) {
        const auto* p = preset(preset_on_->id);
        // (not behind another view opened by hand; panels that are shown went along)
        if (other && preset_shown() && preset_on_->last && preset_on_->last->root != current_->root) panels_along(preset_on_->last, preset_on_->shown);
        preset_on_->last = current_;
        if (!p || !preset_why(*p).empty()) end_preset(true);
        else if (other) preset_place();
        else if (p->follows) zooms_again();
        else if (phase_) phase_again();
    }
    list_presets();
}

bool ExploreControls::preset_shown() const {
    const auto* p = preset();
    return p && picture() == p->view && !preset_on_->left;
}

// from: the output shown before, was: the user's field then (on.shown: now)
void ExploreControls::panels_along(const std::shared_ptr<const ex::OutputSet>& from, const std::array<std::string, 2>& was) {
    PresetOn& on = *preset_on_;
    const Picture its = preset(on.id)->view;
    if ((on.view != Picture::grid && on.view != Picture::nested) || on.shown[0].empty()) return;
    const GridPanel::Step step{from, current_, was, on.shown};
    if (its == Picture::nested && on.view == its) {
        zooms_along(from, was);
    } else if (its == Picture::grid && on.view == its) {
        for (json::object* d : {&on.before, &on.own})
            if (json::value* rows = d->if_contains(kPanels); rows && rows->is_array()) {
                auto led = on.led;
                grid_->go_along(rows->as_array(), step, led);
                if (d == &on.own) on.led = std::move(led);
            }
    } else {
        grid_->go_along(on.view == Picture::nested, step, its == Picture::map ? nullptr : &on.led);
    }
}

std::array<std::string, 2> ExploreControls::own_shown() const {
    const PresetOn& on = *preset_on_;
    const auto of = [](const json::object& d, const char* k) {
        const json::value* v = d.if_contains(k);
        return v && v->is_string() ? ss_of(*v) : std::string();
    };
    const std::string its = of(on.as_set, "field");
    const std::string shows = component_kept_.isEmpty() ? ss(component_->currentData().toString()) : ss(component_kept_);
    if (!its.empty() && field_->findData(qs(its)) >= 0 && (ss(field_->currentData().toString()) != its || shows != of(on.as_set, "component"))) {
        const GridFollow now = map_now();          // (another one by hand)
        return {now.field, now.component};
    }
    const std::string field = of(on.own, "field"), component = of(on.own, "component");
    return {field, component == "magnitude" && !ex::is_shear_field(field) ? "norm" : component};
}

void ExploreControls::field_along() {
    PresetOn& on = *preset_on_;
    const auto now = own_shown(), was = std::exchange(on.shown, now);
    if (now == was || was[0].empty()) return;
    if (picture() == Picture::grid && own_panels(on)) grid_->go_along(false, {current_, current_, was, now});
    else if (preset_shown()) panels_along(current_, was);
}

bool ExploreControls::own_panels(const PresetOn& on) const {
    const auto* p = preset(on.id);
    const json::value* then = on.as_set.if_contains(kPanels);
    return p && p->view != Picture::grid && picture() == Picture::grid && then && then->is_array() && !then->as_array().empty();
}

void ExploreControls::squares_over(PresetOn& on) {
    if (!std::exchange(on.squares_over, false)) return;
    const auto* p = preset(on.id);
    if (p && p->view == Picture::nested) zooms_turned();
    else grid_->squares_over();
}

void ExploreControls::leave_panels() {
    if (grid_->shown()) grid_->leave();
    else if (preset_shown() && (preset_on_->view == Picture::grid || preset_on_->view == Picture::nested)) preset_on_->view = Picture::map;
}

// the void a preset is about: the one chosen, else the largest
std::optional<int64_t> ExploreControls::preset_void() const {
    const auto cat = voids_->shown_catalogue();
    if (!cat) return std::nullopt;
    if (const auto row = voids_->picked_row()) return row;
    const auto rows = ex::presets::largest_voids(*cat, 1);
    return rows.empty() ? std::nullopt : std::optional<int64_t>(rows.front());
}

// a control free to change that still stands as the preset set it: set again, for another output
void ExploreControls::preset_again(const std::string& name, const json::value& to) {
    const std::string key = "~" + name;
    QWidget* w = widget(name);
    const json::value* was = preset_on_->set.if_contains(key);
    if (!w || !was || value_of(w) != *was || *was == to) return;
    set_value(w, to);
    preset_on_->set[key] = value_of(w);
}

// the figure grid's layout and panels: the preset's from here on
void ExploreControls::preset_page(const std::string& layout, const json::array& rows) {
    QWidget* w = grid_->widget("grid_layout");
    if (value_of(w) != json::value(layout)) set_value(w, json::value(layout));
    if (!preset_on_->before.contains(kPanels)) preset_on_->before[kPanels] = grid_->rows();
    if (json::value(grid_->rows()) != json::value(rows)) grid_->put_rows(rows);
    preset_on_->set["grid_layout"] = value_of(w), preset_on_->set[kPanels] = grid_->rows();
}

void ExploreControls::preset_read(std::function<void()> read, std::function<void()> done) {
    preset_reads_++;
    std::thread([self = QPointer<ExploreControls>(this), read = std::move(read), done = std::move(done)] {
        read();
        QMetaObject::invokeMethod(qApp, [self, done] {
            if (!self) return;
            self->preset_reads_--;
            done();
        });
    }).detach();
}

void ExploreControls::marks_redraw(const std::optional<SliceGeom>& g) {
    marks_of_ = g ? std::make_shared<const SliceGeom>(*g) : nullptr;
    std::vector<MarkLayer> all;
    if (g)
        for (const auto& [_, source] : mark_sources_)
            if (auto layer = source(*g)) {
                layer->own = true;
                all.push_back(std::move(*layer));
            }
    view_->canvas->set_marks(std::move(all));
}

json::value ExploreControls::preset_dump() const {
    json::object d;
    for (const auto& [menu, box] : preset_menus_) {
        json::array items;
        const auto* model = qobject_cast<const QStandardItemModel*>(box->model());
        for (int j = 0; j < box->count(); j++)
            items.push_back(json::array{ss(box->itemData(j).toString()), ss(box->itemText(j)), model->item(j)->isEnabled()});
        d[menu] = items;
    }
    d["on"] = preset_on_ ? json::value(preset_on_->id) : json::value(nullptr);
    d["waiting"] = preset_on_ && preset_on_->waiting;
    d["zooms"] = zoom_presets_dump();
    json::object lacks;                                // (only where a button is there)
    for (const auto& [menu, b] : missing_)
        if (json::value v = b->dump(); !v.is_null()) lacks[menu] = std::move(v);
    if (!lacks.empty()) d["missing"] = std::move(lacks);
    return d;
}

// (a zoom's steps are not kept, so neither is a preset of them: the controls as they were before it)
void ExploreControls::preset_state(json::object& d) const {
    const PresetOn* on = preset_waits_ ? &*preset_waits_ : preset_on_ ? &*preset_on_ : nullptr;
    const auto* p = on ? preset(on->id) : nullptr;
    json::object own = p ? own_now(*on, d) : json::object();
    if (p && p->menu == "zoom") d = std::exchange(own, {});
    d["preset"] = own.empty() ? json::value(nullptr)
                              : json::object{{"id", on->id}, {"view", kPictureKeys[size_t(on->view)]}, {"before", on->before}, {"set", on->set}, {"own", own}};
}

void ExploreControls::presets_listed() {
    for (const auto& [_, m] : missing_) m->forget();
    v3d_->outputs_listed();
    if (preset_waits_) put_on(*std::exchange(preset_waits_, std::nullopt));
    list_presets();
}

// d: what is remembered; the controls stand so ('as_set')
void ExploreControls::restore_preset(const json::object& d, json::object as_set) {
    const auto of = [&](const char* k) { return d.if_contains(k); };
    const json::value *id = of("id"), *view = of("view"), *before = of("before"), *set = of("set"), *own = of("own");
    if (!id || !id->is_string() || !before || !before->is_object() || !set || !set->is_object() || !own || !own->is_object()) return;
    PresetOn on{.id = ss_of(*id), .before = before->as_object(), .set = set->as_object(), .own = own->as_object(), .as_set = std::move(as_set),
                .restored = true, .place_set = keep_frac_, .axis_own = keep_axis_, .axis_set = keep_axis_, .out = current_, .last = current_};
    for (size_t k = 0; k < kPictureKeys.size(); k++)
        if (view && view->is_string() && view->as_string() == kPictureKeys[k]) on.view = Picture(k);
    const json::value *axis = on.own.if_contains("axis"), *index = on.own.if_contains("index"), *hires = on.own.if_contains("hires");
    if (current_->dim == 3 && axis && axis->is_int64() && index && index->is_int64() && !(hires && hires->is_string()))
        on.axis_own = int(axis->as_int64()), on.place = (double(index->as_int64()) + 0.5) / double(current_->n);
    put_on(std::move(on));
}

void ExploreControls::put_on(PresetOn on) {
    const auto* p = preset(on.id);                    // (null: of another version)
    if (p && partial_ && (p->view == Picture::grid || !preset_why(*p).empty())) {       // (what it lacks may still be listed)
        preset_waits_ = std::move(on);
        return;
    }
    preset_on_ = std::move(on);
    preset_on_->shown = own_shown();
    if (!p || !preset_why(*p).empty()) {              // (asked while it is on: what it still waits for is no reason then)
        const json::object own = own_now(*std::exchange(preset_on_, std::nullopt), controls_state());
        if (const json::value* rows = own.if_contains(kPanels); rows && rows->is_array()) grid_->put_rows(rows->as_array());
        restore_state(own);
        return;
    }
    preset_follow();
    if (preset_on_) voids_->want(p->voids, VoidsPanel::map);
    if (preset_on_) preset_place();
    list_presets();
}

}  // namespace lamina::app
