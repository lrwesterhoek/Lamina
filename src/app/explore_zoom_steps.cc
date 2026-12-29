// What stands in the map's place in Explore (the map, the nested zoom, the figure grid or 3D) and the steps of the zoom on
// the map: the line over the picture (view_line.h) kept in step with both. A step is a part of the slice, magnified or
// with values of its own (ZoomStep). A rectangle dragged adds one after the step shown; a view zoomed or moved by hand
// changes the last magnified one, or adds one to a picture shown whole.
#include "explore_tab.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include <QComboBox>
#include <QSpinBox>
#include <QTabWidget>
#include <QTimer>

#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_zoom.h"
#include "explore_3d_ui.h"
#include "explore_canvas.h"
#include "explore_grid_ui.h"
#include "explore_map.h"
#include "explore_outputs.h"
#include "explore_presets_ui.h"
#include "explore_previews.h"
#include "explore_server_ui.h"
#include "explore_stacks.h"
#include "explore_zoom_steps.h"
#include "explore_zoom_ui.h"

namespace lamina::app {

namespace ex = lamina::explore;

std::array<double, 4> in_picture(const std::array<double, 4>& at, const ZoomShot* z) {
    if (!z) return at;
    const auto w = z->window();
    std::array<double, 4> v{};
    for (size_t j = 0; j < 4; j++) {
        const size_t a = j % 2;
        v[j] = std::clamp((at[j] - w[a]) / (w[a + 2] - w[a]), 0.0, 1.0);
    }
    return v;
}

namespace {
std::string times_text(const ZoomStep& s) {
    const double times = 1.0 / std::max({s.at[2] - s.at[0], s.at[3] - s.at[1], 1e-9});
    char b[48];
    std::snprintf(b, sizeof b, times < 99.95 ? "×%.1f" : "×%.0f", times);
    return b;
}
}  // namespace

// ---- the views
void ZoomSteps::build() {
    run_wait_ = new QTimer(&c_);
    run_wait_->setSingleShot(true);
    run_wait_->setInterval(300);
    QObject::connect(run_wait_, &QTimer::timeout, &c_, [this] {
        run_shown_ = true;
        sync_line();
    });
    zoom_follow_ = new QTimer(&c_);
    zoom_follow_->setSingleShot(true);
    zoom_follow_->setInterval(150);
    QObject::connect(zoom_follow_, &QTimer::timeout, &c_, [this] { zoom_follow(); });
}

Picture ZoomSteps::picture() const {
    if (c_.v3d_->shown()) return Picture::d3;
    return !c_.grid_->shown() ? Picture::map : c_.grid_->zoom_on() ? Picture::nested : Picture::grid;
}

std::string ZoomSteps::picture_why(Picture p) const {
    if (p == picture()) return "";
    if (!c_.outputs_->has_outputs()) return "No grids yet";
    return p == Picture::d3 ? View3DPanel::applicable(c_.current_.get()) : "";
}

void ZoomSteps::show_picture(Picture p) {
    if (p != picture() && picture_why(p).empty()) {
        c_.presets_->preset_view(p);
        if (p == Picture::d3) c_.v3d_->show(true);
        else if (p == Picture::nested) c_.grid_->open(true, zoomed_squares());
        else if (p == Picture::grid) take_grid_steps(), c_.grid_->open(false);
        else if (c_.v3d_->shown()) c_.v3d_->show(false);
        else c_.grid_->leave();
        if (p == picture() && p != Picture::map && !std::exchange(page_opened_[size_t(p)], true)) {
            const char* page = p == Picture::nested ? "zoom" : p == Picture::grid ? "compare" : "3d";
            for (int i = 0; i < c_.pages_->count(); i++)
                if (c_.pages_->widget(i)->objectName() == page) c_.pages_->setCurrentIndex(i);
        }
        c_.presets_->preset_waited();                         // (one that waited for its view)
    }
    sync_line();
}

std::optional<ZoomSteps::SliceFrame> ZoomSteps::slice_frame() const {
    if (!c_.current_) return std::nullopt;
    SliceFrame f;
    if (!c_.stacks_->chosen().empty()) {
        if (!c_.shown_ || !c_.shown_->hires) return std::nullopt;
        f.rest = c_.shown_->hires->rest, f.e0 = c_.shown_->hires->e0, f.e1 = c_.shown_->hires->e1;
        f.n = {c_.shown_->w, c_.shown_->h};
        return f;
    }
    const bool drawn = c_.shown_ && c_.shown_->req.out == c_.current_ && !c_.shown_->req.zoom && !c_.shown_->hires;
    f.n = drawn ? std::array<int64_t, 2>{c_.shown_->w, c_.shown_->h} : std::array<int64_t, 2>{c_.map_cells(), c_.map_cells()};
    if (c_.current_->dim == 3) f.rest = rest_of(c_.axis_->currentIndex());
    const auto lo = c_.current_->lo(), len = c_.current_->length();
    const auto ends = [&](int a) {
        const double l = c_.current_->box ? lo[size_t(a)] : 0.0;
        return std::array<double, 2>{l, l + (c_.current_->box ? len[size_t(a)] : double(c_.current_->n))};
    };
    f.e0 = ends(f.rest[0]), f.e1 = ends(f.rest[1]);
    return f;
}

// ---- the steps
std::array<double, 4> ZoomSteps::to_slice(const std::array<double, 4>& v) const {
    const auto z = drawn_zoom();
    if (!z) return v;
    const auto w = z->window();
    std::array<double, 4> at{};
    for (size_t j = 0; j < 4; j++) at[j] = w[j % 2] + v[j] * (w[j % 2 + 2] - w[j % 2]);
    return at;
}

std::vector<ex::Square> ZoomSteps::zoomed_squares(bool cells) const {
    std::vector<ex::Square> out;
    const auto f = slice_frame();
    if (!f || !c_.current_) return out;
    if (const int axis = c_.panels_axis(); c_.current_->dim == 3 && (f->rest[0] == axis || f->rest[1] == axis)) return out;      // (a slice across the panels')
    const auto lo = c_.current_->lo(), len = c_.current_->length();
    const auto of_box = [&](size_t j, const std::array<double, 2>& e, double frac) {
        const double l = c_.current_->box ? lo[size_t(f->rest[j])] : 0.0, n = c_.current_->box ? len[size_t(f->rest[j])] : double(c_.current_->n);
        return std::clamp((e[0] + frac * (e[1] - e[0]) - l) / n, 0.0, 1.0);
    };
    for (const ZoomStep& s : c_.zoom_->steps()) {
        std::array<double, 4> at = s.at;
        for (size_t j = 0; j < 4 && cells && !s.shot && !s.base; j++)
            if (const double m = double(f->n[j % 2]); m > 0) at[j] = (j < 2 ? std::floor(at[j] * m + 1e-6) : std::ceil(at[j] * m - 1e-6)) / m;
        out.push_back({of_box(0, f->e0, at[0]), of_box(0, f->e0, at[2]), of_box(1, f->e1, 1 - at[3]), of_box(1, f->e1, 1 - at[1])});
    }
    return out;
}

void ZoomSteps::take_grid_steps() {
    grid_steps_.steps.clear(), grid_steps_.at = 0;
    grid_steps_.axis = c_.panels_axis();
    const auto parts = zoomed_squares(true);
    for (size_t k = 0; k < parts.size(); k++) {
        const ZoomStep& s = c_.zoom_->steps()[k];
        grid_steps_.steps.push_back({parts[k], times_text(s), step_place(s.at)});
    }
    grid_steps_.at = parts.empty() ? 0 : c_.zoom_->at();
}

bool ZoomSteps::on_grid_steps() const {
    return picture() == Picture::grid && c_.current_ && !grid_steps_.steps.empty() && grid_steps_.axis == c_.panels_axis();
}

std::string ZoomSteps::step_place(const std::array<double, 4>& at) const {
    const auto f = slice_frame();
    if (!f || !c_.current_) return "";
    ZoomShot z;
    z.out = c_.current_;
    z.region.rest = f->rest;
    const double w = f->e0[1] - f->e0[0], h = f->e1[1] - f->e1[0];
    z.region.a0 = {f->e0[0] + at[0] * w, f->e0[0] + at[2] * w};
    z.region.a1 = {f->e1[1] - at[3] * h, f->e1[1] - at[1] * h};
    return z.where();
}

void ZoomSteps::go_step(int k) {
    if (on_grid_steps() && k >= 0 && k <= int(grid_steps_.steps.size()) && k != grid_steps_.at) {
        grid_steps_.at = k;
        c_.grid_->refresh();
        sync_line();
    }
    if (picture() != Picture::map || k < 0 || k > int(c_.zoom_->steps().size()) || k == c_.zoom_->at()) return;
    drop_kept_zoom();
    c_.zoom_->set_at(k);
    show_step();
}

void ZoomSteps::map_whole() {
    if (picture() == Picture::map) return whole_slice();
    drop_kept_zoom();
    if (!c_.zoom_->carrying()) c_.zoom_->cancel();     // (it would bring its window back)
    c_.zoom_->set_at(0), c_.zoom_->show(nullptr);
    carry_view_ = std::array<double, 4>{0, 0, 1, 1};
    sync_line();
}

bool ZoomSteps::can_step_zoom(int delta) const {
    if (picture() == Picture::grid) return on_grid_steps() && grid_steps_.at + delta >= 0 && grid_steps_.at + delta <= int(grid_steps_.steps.size());
    const int k = c_.zoom_->at() + delta;
    return picture() == Picture::map && !c_.zoom_->run() && k >= 0 && k <= int(c_.zoom_->steps().size());
}

void ZoomSteps::step_zoom(int delta) {
    if (can_step_zoom(delta)) go_step((picture() == Picture::grid ? grid_steps_.at : c_.zoom_->at()) + delta);
}

void ZoomSteps::show_step() {
    const ZoomStep* s = c_.zoom_->step();
    const auto here = [this](const std::shared_ptr<ZoomShot>& z) { return z && c_.stacks_->chosen().empty() && zoom_matches(*z); };
    carry_view_.reset();
    if (s && s->shot && !here(s->shot)) {         // evaluated on another slice or output: its window on this one
        const auto z = s->shot;
        keep_zoom(*z, z->out->root == c_.current_->root ? "" : z->out->title.empty() ? z->out->prefix : z->out->title);
        c_.zoom_->show(nullptr);
        carry_zoom();
    } else {
        const auto z = !s ? nullptr : s->shot ? s->shot : here(s->base) ? s->base : nullptr;
        if (s && !s->shot) carry_view_ = s->at;
        c_.zoom_->show(z);
    }
    if (c_.zoom_->shown() == drawn_zoom() && c_.view_->canvas->image_width() > 0) {       // (else once it is drawn)
        stepping_ = true;
        if (carry_view_) magnify_carried();
        else c_.view_->canvas->reset_view();
        stepping_ = false;
    }
    sync_line();
}

void ZoomSteps::magnify_carried() {
    const auto f = in_picture(*std::exchange(carry_view_, std::nullopt), drawn_zoom().get());
    if (!(f[2] > f[0]) || !(f[3] > f[1])) return;
    const bool was = std::exchange(stepping_, true);
    c_.view_->canvas->set_view(f);
    stepping_ = was;
}

void ZoomSteps::view_moved() {
    if (stepping_ || picture() != Picture::map || c_.view_->canvas->image_width() <= 0) return;
    leave_carried();
    const auto z = drawn_zoom();
    const auto base = z && z == c_.zoom_->shown() ? c_.zoom_->shown_shot() : nullptr;
    const bool whole = !c_.view_->canvas->view_zoomed();
    ZoomStep* s = c_.zoom_->step();
    if (s && !s->shot && !whole) {
        s->at = to_slice(c_.view_->canvas->view());
    } else if (s && !s->shot) {                   // the whole picture again: the step it is of
        c_.zoom_->drop_step();
        int k = base ? c_.zoom_->at() : 0;
        while (k > 0 && c_.zoom_->steps()[size_t(k - 1)].shot != base) k--;
        c_.zoom_->set_at(k);
    } else if (!whole) {
        c_.zoom_->add_step(to_slice(c_.view_->canvas->view()), base);
    } else if (!z) {
        c_.zoom_->set_at(0);
    }
    sync_line();
}

void ZoomSteps::evaluate() {
    if (c_.grid_->shown()) {
        c_.grid_->zoom_evaluate();
        return;
    }
    const ZoomStep* s = c_.zoom_->step();
    if (!s || c_.v3d_->shown()) return;
    const auto v = c_.view_->canvas->view();
    const auto px = [](double f, int n) {         // (the picture's cells the view was made of)
        const double x = f * n;
        return std::fabs(x - std::round(x)) < 1e-4 ? std::round(x) : x;
    };
    const int w = c_.view_->canvas->image_width(), h = c_.view_->canvas->image_height();
    evaluate_region(px(v[0], w), px(v[1], h), px(v[2], w), px(v[3], h), s->id);
}

// ---- the line over the picture
void ZoomSteps::sync_line() {
    if (!run_wait_) return;                       // (still being built)
    const Picture p = picture();
    ViewLine* line = c_.view_->line;
    line->set_shown(p);
    for (size_t k = 0; k < kPictureKeys.size(); k++) line->set_why(Picture(k), picture_why(Picture(k)));
    std::vector<ViewLine::Step> steps;
    if (p == Picture::map && c_.outputs_->has_outputs() && !c_.zoom_->steps().empty()) {
        steps.push_back({"Whole slice", ""});
        for (const ZoomStep& s : c_.zoom_->steps()) {
            const bool values = s.shot && c_.stacks_->chosen().empty() && zoom_matches(*s.shot);
            steps.push_back({(!values ? "" : s.shot->exact ? "exact " : "points ") + times_text(s), step_place(s.at)});
        }
    } else if (on_grid_steps()) {
        steps.push_back({"Whole slice", ""});
        for (const GridStep& s : grid_steps_.steps) steps.push_back({s.text, s.tip});
    }
    line->set_steps(steps, p == Picture::grid ? grid_steps_.at : c_.zoom_->at());
    auto run = c_.zoom_->run();
    if (!run) run = c_.grid_->zoom_run();
    if (!run) run_shown_ = false, run_wait_->stop();
    else if (!run_shown_ && !run_wait_->isActive()) run_wait_->start();
    line->set_run(run_shown_ ? run : std::nullopt);
    c_.zoom_->set_nested(p == Picture::nested);
    const ZoomStep* s = c_.zoom_->step();
    const bool made = s && s->shot && c_.stacks_->chosen().empty() && zoom_matches(*s->shot) && s->shot->exact == (c_.zoom_->kind() == "exact") &&
                      s->shot->region.res == c_.zoom_->res();
    c_.zoom_->set_evaluate(p == Picture::nested ? c_.grid_->evaluate_why() : p == Picture::grid ? "not in the figure grid"
                           : c_.zoom_->at() == 0 ? "Zoom in first" : made ? "This region is evaluated" : "");
    c_.presets_->phase_follow();
}

std::function<void(bool)> ZoomSteps::slice_kept() {
    return [this, out = c_.current_, axis = c_.axis_->currentIndex(), index = c_.index_->value(), cell = c_.grid_index(), at = c_.zoom_->at(),
            steps = c_.zoom_->steps(), kept = kept_zoom_, note = carried_note_](bool slice) {
        drop_kept_zoom();
        if (c_.zoom_->carrying()) c_.zoom_->drop_carried();
        else if (c_.zoom_->running()) c_.zoom_->cancel();
        if (picture() == Picture::map) c_.zoom_->set_at(0), show_step();        // (else a zoom shown goes along to the slice)
        const bool flat = c_.current_->dim != 3 || out->dim != 3;          // (one of the two without slices)
        if (slice && !flat) {
            c_.axis_->setCurrentIndex(axis);
            c_.index_->setValue(c_.current_->root == out->root ? index : int((double(cell) + 0.5) / double(out->n) * double(c_.current_->n)));
        }
        const bool fits = !c_.presets_->preset_was_turned() && same_box(*c_.current_, *out) && (flat || c_.axis_->currentIndex() == axis);
        std::vector<ZoomStep> back = fits ? steps : std::vector<ZoomStep>();
        if (c_.current_->root != out->root || !slice)            // (magnified: the values are another slice's)
            for (ZoomStep& s : back) s.shot.reset(), s.base.reset();
        // (magnified: on another output the whole slice is shown first, as show_output does)
        const bool valued = at > 0 && size_t(at) <= steps.size() && (steps[size_t(at - 1)].shot || steps[size_t(at - 1)].base);
        c_.zoom_->set_steps(std::move(back), fits && (c_.current_->root == out->root || (!flat && valued)) ? at : 0);
        if (c_.current_ != out) c_.zoom_->renew(c_.current_);          // (read again meanwhile: the values are still its own)
        if (picture() != Picture::map) {                      // (the map is drawn at its step when it is back)
            const auto here = [this](const std::shared_ptr<ZoomShot>& z) { return z && c_.stacks_->chosen().empty() && zoom_matches(*z); };
            const ZoomStep* s = c_.zoom_->step();
            const std::shared_ptr<ZoomShot> z = !s ? nullptr : here(s->shot) ? s->shot : here(s->base) ? s->base : nullptr;
            carry_view_ = s ? s->at : std::array<double, 4>{0, 0, 1, 1};
            c_.zoom_->show(z);
            sync_line();
        } else {
            show_step();
            if (!c_.zoom_->step() && c_.zoom_->shown() == drawn_zoom()) c_.view_->canvas->reset_view();
        }
        if (kept && slice && fits && c_.current_->root == out->root) {       // (the part evaluated on another output, which goes along)
            kept_zoom_ = kept, carried_note_ = note;
            if (!note.empty()) c_.zoom_->set_state(note, ZoomPanel::Line::kept);
        }
    };
}

void ZoomSteps::keep_zoom(const ZoomShot& z, const std::string& from) {
    KeptZoom k;
    k.axis = z.region.axis, k.res = z.region.res, k.dim = z.out->dim;
    k.rest = z.region.rest, k.a0 = z.region.a0, k.a1 = z.region.a1;
    k.exact = z.exact;
    k.unit = z.out->box ? "Mpc" : "cells";
    k.from = from;
    kept_zoom_ = k;
}

// another output: the window of the zoom shown on the one left goes along
void ZoomSteps::leave_output(const ex::OutputSet& was, const ex::OutputSet& now) {
    const std::string from = was.title.empty() ? was.prefix : was.title;
    zoom_follow_->stop();
    c_.zoom_->drop_carried();
    const auto z = c_.zoom_->shown();
    const bool carried = z ? z->out && z->out->root == was.root : !carried_note_.empty();
    if (z && carried) keep_zoom(*z, from);
    else if (kept_zoom_ && kept_zoom_->from.empty()) kept_zoom_->from = from;
    if (!same_box(was, now)) drop_kept_zoom(), c_.zoom_->clear_steps();
    else if (!carried) c_.zoom_->set_at(0);
    carry_view_.reset();
    carried_note_.clear();
}

void ZoomSteps::slice_moved() {
    if (kept_zoom_ && !c_.zoom_->shown()) {          // (a zoom shown: render)
        if (carried_note_.empty() && !c_.zoom_->carrying()) drop_kept_zoom();     // (the view has moved on from it)
        else c_.zoom_->drop_carried(), zoom_follow_->start();
    }
    c_.render();
}

void ZoomSteps::zoom_follow() {
    if (!kept_zoom_ || c_.zoom_->shown() || c_.grid_->shown() || c_.v3d_->shown()) return;
    if (c_.zoom_->carrying()) {                      // the values of the slice before
        c_.zoom_->drop_carried();
        zoom_follow_->start();
    } else if (c_.drawn_serial_ < c_.serial_) {         // (the map first: the zoom takes its colours)
        zoom_follow_->start();
    } else {
        carry_zoom(true);
    }
}

void ZoomSteps::drop_kept_zoom() {
    if (!kept_zoom_) return;
    zoom_follow_->stop();
    c_.zoom_->drop_carried();
    kept_zoom_.reset();
    carry_view_.reset();
    c_.zoom_->drop_kept_line();
    carried_note_.clear();                // (a magnified window stays magnified)
}

// the slice stands along another axis: the zooms go with the old one
void ZoomSteps::forget() {
    drop_kept_zoom();
    carry_view_.reset();
    c_.zoom_->clear_steps();
    grid_steps_.steps.clear(), grid_steps_.at = 0;
}

void ZoomSteps::leave_carried() {
    if (carried_note_.empty()) return;
    zoom_follow_->stop();
    c_.zoom_->drop_carried();
    if (kept_zoom_ && kept_zoom_->from.empty()) kept_zoom_.reset(), carry_view_.reset();
    carried_note_.clear();
    c_.zoom_->drop_kept_line();
}

void ZoomSteps::carry_zoom(bool evaluate_only) {
    if (!kept_zoom_ || !c_.current_ || c_.zoom_->shown() || (c_.zoom_->running() && !c_.zoom_->carrying())) return;
    const KeptZoom& w = *kept_zoom_;
    const ex::OutputSet& o = *c_.current_;
    const int axis = o.dim == 2 ? 2 : c_.axis_->currentIndex();
    char where[160];
    std::snprintf(where, sizeof where, "%c %.2f–%.2f, %c %.2f–%.2f %s", "xyz"[w.rest[0]], w.a0[0], w.a0[1],
                  "xyz"[w.rest[1]], w.a1[0], w.a1[1], w.unit.c_str());
    std::string why;
    if (o.dim != w.dim)
        why = o.dim == 2 ? "2D output" : "made on a 2D output";
    else if (w.unit != (o.box ? "Mpc" : "cells"))
        why = "box size not known";
    else if (axis != w.axis)
        why = "another slice axis";
    else if (!c_.stacks_->chosen().empty())
        why = "hi-res slice shown";
    if (why.empty()) {
        ex::ZoomRegion z;
        z.axis = axis;
        z.index = c_.index_->value();
        z.thickness = o.dim == 3 && c_.thickness_->isEnabled() ? c_.slab_on(o.n) : 1;
        z.rest = w.rest;
        z.a0 = w.a0, z.a1 = w.a1;
        z.res = w.res;
        // from memory, or point values from this output's tessellation; never an exact run (choosing an output must
        // not start a run over the whole snapshot, nor ask about one)
        // another slice of the same output: its colours, as a rectangle dragged there; an exact zoom's stays magnified
        std::optional<ZoomColours> colours;
        if (w.from.empty() && c_.shown_ && !c_.shown_->compared && !c_.shown_->req.zoom)
            colours = colours_of(*c_.shown_);
        if (c_.zoom_->carrying() || (w.from.empty() && !evaluate_only)) {
            zoom_follow_->start();                // magnified first
        } else if (c_.zoom_->carry(c_.current_, z, w.exact, !w.exact || !w.from.empty(), colours)) {
            carry_view_.reset();
            return;
        }
        if (evaluate_only) return;
        // not dropped but shown, magnified from this output's own grid cells (labelled)
        carry_view_ = zoom_window(o, w.rest, w.a0, w.a1);
        c_.zoom_->stand_at(*carry_view_);
        const bool here = w.from.empty() || w.from == (o.title.empty() ? o.prefix : o.title);
        const bool coming = w.from.empty() && !w.exact && c_.server_->running_for(c_.current_.get());     // (zoom_follow)
        const auto& v = *carry_view_;
        const bool narrow = std::min(v[2] - v[0], v[3] - v[1]) * double(c_.map_cells()) < MapCanvas::kMinViewPx - 1e-6;
        carried_note_ = std::string("Zoom window ") + where + (here ? "" : " from " + w.from) +
                        (coming ? "" : narrow ? ": its surroundings magnified, not evaluated here" : ": magnified, not evaluated here");
        c_.zoom_->set_state(carried_note_, ZoomPanel::Line::kept);
        if (c_.status && !w.from.empty()) c_.status(carried_note_);
        sync_line();
        return;
    }
    if (evaluate_only) return;
    carry_view_.reset();
    c_.zoom_->set_at(0);
    const std::string text = std::string("Zoom window ") + where + " kept, not shown: " + why;
    c_.zoom_->set_state(text, ZoomPanel::Line::kept);
    if (c_.status) c_.status(text);
}

bool ZoomSteps::following() const { return zoom_follow_->isActive(); }

void ZoomSteps::dump(json::object& d) const {
    if (kept_zoom_)
        d["kept_zoom"] = json::object{{"axis", kept_zoom_->axis}, {"a0", json::array{kept_zoom_->a0[0], kept_zoom_->a0[1]}},
                                      {"a1", json::array{kept_zoom_->a1[0], kept_zoom_->a1[1]}},
                                      {"exact", kept_zoom_->exact}, {"from", kept_zoom_->from}};
    else
        d["kept_zoom"] = nullptr;
    d["carried_note"] = carried_note_;
}

// the zoom kept from the output left, on the one shown now: at once, or when the figure grid is left
void ZoomSteps::carry_to_output(bool another) {
    carry_later_ = another && c_.grid_->shown();
    if (another && !carry_later_) carry_zoom();
}

void ZoomSteps::carry_waited() {
    if (std::exchange(carry_later_, false)) carry_zoom();
}

// a part of the picture shown by 'set', which is not the user's doing (view_moved)
void ZoomSteps::set_view(const std::function<void()>& set) {
    stepping_ = true;
    set();
    stepping_ = false;
}

// a new picture on screen: the part of it that the zoom's step shows
void ZoomSteps::carry_step(const MapResult& r, bool same_picture) {
    if (const ZoomStep* s = c_.zoom_->step(); s && !same_picture && !carry_view_ && !(s->shot && s->shot == c_.zoom_->shown())) carry_view_ = s->at;
    if (carry_view_ && r.req.out == c_.current_ && r.req.zoom == c_.zoom_->shown()) magnify_carried();
}

void ZoomSteps::zoom_new() {
    if (c_.zoom_->shown()) carried_note_.clear();
}

bool ZoomSteps::zoom_matches(const ZoomShot& z) const {
    if (!c_.current_ || z.out != c_.current_) return false;
    const int axis = c_.current_->dim == 2 ? 2 : c_.axis_->currentIndex();
    const int64_t k = c_.thickness_->isEnabled() ? c_.slab_on(c_.current_->n) : 1;
    return c_.current_->dim == 2 || (z.region.axis == axis && z.region.index == c_.index_->value() && z.region.thickness == k);
}

bool ZoomSteps::zoom_planned() const { return !c_.zoom_->planning() && !c_.grid_->zoom_planning(); }

std::shared_ptr<const ZoomShot> ZoomSteps::drawn_zoom() const { return c_.shown_ ? c_.shown_->req.zoom : nullptr; }

bool ZoomSteps::can_magnify() const { return (c_.shown_ || c_.previews_->coarse_shown()) && !c_.grid_->shown() && !c_.v3d_->shown(); }

bool ZoomSteps::can_zoom_out() const { return can_magnify() && c_.view_->canvas->view_zoomed(); }

void ZoomSteps::dragged(double x0, double y0, double x1, double y1) {
    if (!(c_.previews_->pointed_at() || c_.previews_->coarse_shown()) || c_.grid_->shown()) return;
    if (c_.zoom_->kind() != "view" || !(c_.shown_ || c_.previews_->coarse_shown())) {
        evaluate_region(x0, y0, x1, y1, 0);
        return;
    }
    leave_carried();                                // the picture magnified: nothing evaluated again
    set_view([&] { c_.view_->canvas->zoom_to(x0, y0, x1, y1); });
    if (!c_.view_->canvas->view_zoomed()) return view_moved();
    c_.zoom_->add_step(to_slice(c_.view_->canvas->view()), c_.shown_ && c_.shown_->req.zoom ? c_.zoom_->shown_shot() : nullptr);
    sync_line();
}

// A rectangle dragged on a hi-res slice (a point-evaluated plane or a stack's): the same zoom as on the grid slice
// holding the plane (exact cell averages or points, at least the slice's own side, up to 4096 per side), shown in
// place of the slice: the menu goes back to the grid slice, at the plane's axis and cell
void ZoomSteps::hires_dragged(const MapResult& r, double x0, double y0, double x1, double y1, int step) {
    const ex::OutputSet& o = *r.req.out;
    const ex::HiresGeom& g = *r.hires;
    if (o.dim != 3 || g.axis < 0 || g.axis > 2 || r.compared) {
        if (c_.status) c_.status("This slice can only be magnified: choose Magnify");
        return;
    }
    const int64_t w = r.w, h = r.h;
    if (w <= 0 || h <= 0) return;
    const int64_t c0 = std::clamp<int64_t>(int64_t(std::floor(x0)), 0, w - 1);
    const int64_t c1 = std::clamp<int64_t>(int64_t(std::ceil(x1)) - 1, c0, w - 1);
    const int64_t i0 = std::clamp<int64_t>(int64_t(std::floor(y0)), 0, h - 1);
    const int64_t i1 = std::clamp<int64_t>(int64_t(std::ceil(y1)) - 1, i0, h - 1);
    ex::ZoomRegion z;
    z.axis = g.axis;
    z.rest = g.rest;
    z.thickness = 1;
    const auto l = o.lo(), len = o.length();
    const double L = o.box ? len[size_t(g.axis)] : double(o.n), l0 = o.box ? l[size_t(g.axis)] : 0.0;
    z.index = std::clamp<int64_t>(int64_t(std::floor((g.center - l0) / L * double(o.n))), 0, o.n - 1);
    // image columns = the plane's rows (rest[0], upward from e0[0]); image rows downward = its columns (rest[1])
    const int64_t k0 = h - 1 - i1, k1 = h - 1 - i0;
    const double s0 = g.e0[1] - g.e0[0], s1 = g.e1[1] - g.e1[0];
    z.a0 = {g.e0[0] + double(c0) / double(w) * s0, g.e0[0] + double(c1 + 1) / double(w) * s0};
    z.a1 = {g.e1[0] + double(k0) / double(h) * s1, g.e1[0] + double(k1 + 1) / double(h) * s1};
    const int side = int(std::min<int64_t>(ex::kHiresMaxSide, std::max(g.n0, g.n1)));
    const std::optional<ZoomColours> colours = colours_of(r);
    const std::shared_ptr<const ex::OutputSet> out = r.req.out;     // ('r' may be replaced as the controls change)
    std::vector<ZoomStep> steps = c_.zoom_->steps();   // the zooms so far, as parts of that slice
    const int at = c_.zoom_->at();
    const auto part = [&](double u, double a, double b, size_t k) {
        const size_t d = size_t(g.rest[k]);
        return std::clamp((a + u * (b - a) - (o.box ? l[d] : 0.0)) / (o.box ? len[d] : double(o.n)), 0.0, 1.0);
    };
    for (ZoomStep& s : steps)
        s.at = {part(s.at[0], g.e0[0], g.e0[1], 0), 1 - part(1 - s.at[1], g.e1[0], g.e1[1], 1), part(s.at[2], g.e0[0], g.e0[1], 0),
                1 - part(1 - s.at[3], g.e1[0], g.e1[1], 1)};
    // the controls on the grid slice holding the plane (the zoom is shown only for the slice it was dragged on)
    c_.stacks_->off();
    if (c_.axis_->currentIndex() != z.axis) c_.axis_->setCurrentIndex(z.axis);
    if (c_.index_->value() != z.index) c_.index_->setValue(int(z.index));
    if (c_.thickness_->isEnabled() && c_.thickness_->value() != 1) c_.thickness_->setValue(1);
    c_.zoom_->set_steps(std::move(steps), at);
    sync_line();
    c_.zoom_->dragged(out, z, colours, side, step);
}

bool ZoomSteps::zoomed_in() const {
    return !c_.v3d_->shown() && (c_.view_->canvas->view_zoomed() || (c_.grid_->shown() ? on_grid_steps() && grid_steps_.at > 0 : c_.zoom_->shown() != nullptr));
}

void ZoomSteps::evaluate_region(double x0, double y0, double x1, double y1, int step) {
    const auto on = c_.previews_->pointed_at();
    if (!on) return;
    if (c_.zoom_->kind() == "exact" && c_.grid_->zoom_exact_running()) {
        c_.zoom_->set_state("A nested zoom is running: cancel it first");
        return;
    }
    c_.stacks_->wait_off();                               // (it does not come up over what is asked for here)
    const MapResult& r = *on;
    const ex::OutputSet& o = *r.req.out;
    if (r.hires) {                                  // the hi-res slice's region evaluated again, at its own side or more
        hires_dragged(r, x0, y0, x1, y1, step);
        return;
    }
    // whole picture pixels: image columns = plane rows, image rows (downward) = plane columns
    int64_t w = r.w, h = r.h;
    if (on != c_.shown_) {                             // (a first look at a zoom: in that one's pixels)
        const auto& all = r.req.zoom->look_at;
        x0 *= double(all[0]) / double(w), x1 *= double(all[0]) / double(w), y0 *= double(all[1]) / double(h), y1 *= double(all[1]) / double(h);
        w = all[0], h = all[1];
    }
    const int64_t c0 = std::clamp<int64_t>(int64_t(std::floor(x0)), 0, w - 1);
    const int64_t c1 = std::clamp<int64_t>(int64_t(std::ceil(x1)) - 1, c0, w - 1);
    const int64_t i0 = std::clamp<int64_t>(int64_t(std::floor(y0)), 0, h - 1);
    const int64_t i1 = std::clamp<int64_t>(int64_t(std::ceil(y1)) - 1, i0, h - 1);
    ex::ZoomRegion z;
    z.axis = o.dim == 2 ? 2 : r.req.axis;
    z.index = r.req.index;
    z.thickness = o.dim != 3 ? 1 : !r.compared ? r.req.thickness : c_.thickness_->isEnabled() ? c_.slab_on(o.n) : 1;     // the map's slab
    double lo[2], hi[2];
    if (r.req.zoom) {
        z.rest = r.req.zoom->region.rest;
        lo[0] = r.req.zoom->region.a0[0], hi[0] = r.req.zoom->region.a0[1];
        lo[1] = r.req.zoom->region.a1[0], hi[1] = r.req.zoom->region.a1[1];
    } else {
        if (o.dim == 3)
            for (int a = 0, k = 0; a < 3; a++)
                if (a != z.axis) z.rest[size_t(k++)] = a;
        const auto l = o.lo(), len = o.length();
        for (int j = 0; j < 2; j++) {
            lo[j] = o.box ? l[size_t(z.rest[size_t(j)])] : 0.0;
            hi[j] = lo[j] + (o.box ? len[size_t(z.rest[size_t(j)])] : double(o.n));
        }
    }
    const int64_t r0 = c0, r1 = c1, k0 = h - 1 - i1, k1 = h - 1 - i0;
    z.a0 = {lo[0] + double(r0) / double(w) * (hi[0] - lo[0]), lo[0] + double(r1 + 1) / double(w) * (hi[0] - lo[0])};
    z.a1 = {lo[1] + double(k0) / double(h) * (hi[1] - lo[1]), lo[1] + double(k1 + 1) / double(h) * (hi[1] - lo[1])};
    z.res = c_.zoom_->res();
    // the colours of the map as it is drawn (a deeper zoom keeps the first one's)
    std::optional<ZoomColours> colours;
    if (r.req.zoom && r.req.zoom->colours) colours = r.req.zoom->colours;
    else if (!r.req.zoom && !r.compared) colours = colours_of(r);
    c_.zoom_->dragged(r.req.out, z, colours, 0, step);
}

void ZoomSteps::whole_slice() {
    if (c_.grid_->shown()) {                        // (the map's own zoom stays behind the figure grid)
        c_.view_->canvas->reset_view();
        go_step(0);
        return;
    }
    drop_kept_zoom();
    if (!c_.zoom_->carrying()) c_.zoom_->cancel();     // (one on its way: it would come back into view)
    if (c_.zoom_->at() > 0) go_step(0);
    else c_.view_->canvas->reset_view();
}

void ZoomSteps::zoom_drawn_now() { zoom_drawn_ = c_.zoom_->shown(); }

}  // namespace lamina::app
