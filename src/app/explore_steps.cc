// What stands in the map's place in Explore (the map, the nested zoom, the figure grid or 3D) and the steps of the zoom on
// the map: the line over the picture (view_line.h) kept in step with both. A step is a part of the slice, magnified or
// with values of its own (ZoomStep). A rectangle dragged adds one after the step shown; a view zoomed or moved by hand
// changes the last magnified one, or adds one to a picture shown whole.
#include "explore_tab.h"

#include <QTabWidget>
#include <QTimer>

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "../analysis/explore_data.h"
#include "explore_3d_ui.h"
#include "explore_canvas.h"
#include "explore_grid_ui.h"
#include "explore_zoom_ui.h"
#include "widgets.h"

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
Picture ExploreControls::picture() const {
    if (v3d_->shown()) return Picture::d3;
    return !grid_->shown() ? Picture::map : grid_->zoom_on() ? Picture::nested : Picture::grid;
}

std::string ExploreControls::picture_why(Picture p) const {
    if (p == picture()) return "";
    if (!has_outputs()) return "No grids yet";
    return p == Picture::d3 ? View3DPanel::applicable(current_.get()) : "";
}

void ExploreControls::show_picture(Picture p) {
    if (p != picture() && picture_why(p).empty()) {
        if (const auto* its = preset(); its && !preset_applying_) {
            PresetOn& on = *preset_on_;
            on.left = p != its->view;
            if (p == Picture::nested && p != its->view) squares_over(on);
            // (the preset has panels too: those that led are each one's own)
            if (its->view != Picture::map && its->view != on.view) {
                if (picture() == on.view) on.led = grid_->led();
                else if (p == on.view) grid_->set_led(on.led);
            }
        }
        if (p == Picture::d3) v3d_->show(true);
        else if (p == Picture::nested) grid_->open(true, zoomed_squares());
        else if (p == Picture::grid) take_grid_steps(), grid_->open(false);
        else if (v3d_->shown()) v3d_->show(false);
        else grid_->leave();
        if (p == picture() && p != Picture::map && !std::exchange(page_opened_[size_t(p)], true)) {
            const char* page = p == Picture::nested ? "zoom" : p == Picture::grid ? "compare" : "3d";
            for (int i = 0; i < pages_->count(); i++)
                if (pages_->widget(i)->objectName() == page) pages_->setCurrentIndex(i);
        }
        if (preset_on_ && preset_on_->waiting) preset_place();       // (one that waited for its view)
    }
    sync_line();
}

// ---- the steps
std::array<double, 4> ExploreControls::to_slice(const std::array<double, 4>& v) const {
    const auto z = drawn_zoom();
    if (!z) return v;
    const auto w = z->window();
    std::array<double, 4> at{};
    for (size_t j = 0; j < 4; j++) at[j] = w[j % 2] + v[j] * (w[j % 2 + 2] - w[j % 2]);
    return at;
}

std::vector<ex::Square> ExploreControls::zoomed_squares(bool cells) const {
    std::vector<ex::Square> out;
    const auto f = slice_frame();
    if (!f || !current_) return out;
    if (const int axis = panels_axis(); current_->dim == 3 && (f->rest[0] == axis || f->rest[1] == axis)) return out;      // (a slice across the panels')
    const auto lo = current_->lo(), len = current_->length();
    const auto of_box = [&](size_t j, const std::array<double, 2>& e, double frac) {
        const double l = current_->box ? lo[size_t(f->rest[j])] : 0.0, n = current_->box ? len[size_t(f->rest[j])] : double(current_->n);
        return std::clamp((e[0] + frac * (e[1] - e[0]) - l) / n, 0.0, 1.0);
    };
    for (const ZoomStep& s : zoom_->steps()) {
        std::array<double, 4> at = s.at;
        for (size_t j = 0; j < 4 && cells && !s.shot && !s.base; j++)
            if (const double m = double(f->n[j % 2]); m > 0) at[j] = (j < 2 ? std::floor(at[j] * m + 1e-6) : std::ceil(at[j] * m - 1e-6)) / m;
        out.push_back({of_box(0, f->e0, at[0]), of_box(0, f->e0, at[2]), of_box(1, f->e1, 1 - at[3]), of_box(1, f->e1, 1 - at[1])});
    }
    return out;
}

void ExploreControls::take_grid_steps() {
    grid_steps_.clear(), grid_at_ = 0;
    grid_axis_ = panels_axis();
    const auto parts = zoomed_squares(true);
    for (size_t k = 0; k < parts.size(); k++) {
        const ZoomStep& s = zoom_->steps()[k];
        grid_steps_.push_back({parts[k], times_text(s), step_place(s.at)});
    }
    grid_at_ = parts.empty() ? 0 : zoom_->at();
}

bool ExploreControls::on_grid_steps() const {
    return picture() == Picture::grid && current_ && !grid_steps_.empty() && grid_axis_ == panels_axis();
}

std::string ExploreControls::step_place(const std::array<double, 4>& at) const {
    const auto f = slice_frame();
    if (!f || !current_) return "";
    ZoomShot z;
    z.out = current_;
    z.region.rest = f->rest;
    const double w = f->e0[1] - f->e0[0], h = f->e1[1] - f->e1[0];
    z.region.a0 = {f->e0[0] + at[0] * w, f->e0[0] + at[2] * w};
    z.region.a1 = {f->e1[1] - at[3] * h, f->e1[1] - at[1] * h};
    return z.where();
}

void ExploreControls::go_step(int k) {
    if (on_grid_steps() && k >= 0 && k <= int(grid_steps_.size()) && k != grid_at_) {
        grid_at_ = k;
        grid_->refresh();
        sync_line();
    }
    if (picture() != Picture::map || k < 0 || k > int(zoom_->steps().size()) || k == zoom_->at()) return;
    drop_kept_zoom();
    zoom_->set_at(k);
    show_step();
}

bool ExploreControls::can_step_zoom(int delta) const {
    if (picture() == Picture::grid) return on_grid_steps() && grid_at_ + delta >= 0 && grid_at_ + delta <= int(grid_steps_.size());
    const int k = zoom_->at() + delta;
    return picture() == Picture::map && !zoom_->run() && k >= 0 && k <= int(zoom_->steps().size());
}

void ExploreControls::step_zoom(int delta) {
    if (can_step_zoom(delta)) go_step((picture() == Picture::grid ? grid_at_ : zoom_->at()) + delta);
}

void ExploreControls::show_step() {
    const ZoomStep* s = zoom_->step();
    const auto here = [this](const std::shared_ptr<ZoomShot>& z) { return z && hires_data().empty() && zoom_matches(*z); };
    carry_view_.reset();
    if (s && s->shot && !here(s->shot)) {         // evaluated on another slice or output: its window on this one
        const auto z = s->shot;
        keep_zoom(*z, z->out->root == current_->root ? "" : z->out->title.empty() ? z->out->prefix : z->out->title);
        zoom_->show(nullptr);
        carry_zoom();
    } else {
        const auto z = !s ? nullptr : s->shot ? s->shot : here(s->base) ? s->base : nullptr;
        if (s && !s->shot) carry_view_ = s->at;
        zoom_->show(z);
    }
    if (zoom_->shown() == drawn_zoom() && view_->canvas->image_width() > 0) {       // (else once it is drawn)
        stepping_ = true;
        if (carry_view_) magnify_carried();
        else view_->canvas->reset_view();
        stepping_ = false;
    }
    sync_line();
}

void ExploreControls::magnify_carried() {
    const auto f = in_picture(*std::exchange(carry_view_, std::nullopt), drawn_zoom().get());
    if (!(f[2] > f[0]) || !(f[3] > f[1])) return;
    const bool was = std::exchange(stepping_, true);
    view_->canvas->set_view(f);
    stepping_ = was;
}

void ExploreControls::view_moved() {
    if (stepping_ || picture() != Picture::map || view_->canvas->image_width() <= 0) return;
    leave_carried();
    const auto z = drawn_zoom();
    const auto base = z && z == zoom_->shown() ? zoom_->shown_shot() : nullptr;
    const bool whole = !view_->canvas->view_zoomed();
    ZoomStep* s = zoom_->step();
    if (s && !s->shot && !whole) {
        s->at = to_slice(view_->canvas->view());
    } else if (s && !s->shot) {                   // the whole picture again: the step it is of
        zoom_->drop_step();
        int k = base ? zoom_->at() : 0;
        while (k > 0 && zoom_->steps()[size_t(k - 1)].shot != base) k--;
        zoom_->set_at(k);
    } else if (!whole) {
        zoom_->add_step(to_slice(view_->canvas->view()), base);
    } else if (!z) {
        zoom_->set_at(0);
    }
    sync_line();
}

void ExploreControls::evaluate() {
    if (grid_->shown()) {
        grid_->zoom_evaluate();
        return;
    }
    const ZoomStep* s = zoom_->step();
    if (!s || v3d_->shown()) return;
    const auto v = view_->canvas->view();
    const auto px = [](double f, int n) {         // (the picture's cells the view was made of)
        const double x = f * n;
        return std::fabs(x - std::round(x)) < 1e-4 ? std::round(x) : x;
    };
    const int w = view_->canvas->image_width(), h = view_->canvas->image_height();
    evaluate_region(px(v[0], w), px(v[1], h), px(v[2], w), px(v[3], h), s->id);
}

// ---- the line over the picture
void ExploreControls::sync_line() {
    if (!run_wait_) return;                       // (still being built)
    const Picture p = picture();
    ViewLine* line = view_->line;
    line->set_shown(p);
    for (size_t k = 0; k < kPictureKeys.size(); k++) line->set_why(Picture(k), picture_why(Picture(k)));
    std::vector<ViewLine::Step> steps;
    if (p == Picture::map && has_outputs() && !zoom_->steps().empty()) {
        steps.push_back({"Whole slice", ""});
        for (const ZoomStep& s : zoom_->steps()) {
            const bool values = s.shot && hires_data().empty() && zoom_matches(*s.shot);
            steps.push_back({(!values ? "" : s.shot->exact ? "exact " : "points ") + times_text(s), step_place(s.at)});
        }
    } else if (on_grid_steps()) {
        steps.push_back({"Whole slice", ""});
        for (const GridStep& s : grid_steps_) steps.push_back({s.text, s.tip});
    }
    line->set_steps(steps, p == Picture::grid ? grid_at_ : zoom_->at());
    auto run = zoom_->run();
    if (!run) run = grid_->zoom_run();
    if (!run) run_shown_ = false, run_wait_->stop();
    else if (!run_shown_ && !run_wait_->isActive()) run_wait_->start();
    line->set_run(run_shown_ ? run : std::nullopt);
    zoom_->set_nested(p == Picture::nested);
    const ZoomStep* s = zoom_->step();
    const bool made = s && s->shot && hires_data().empty() && zoom_matches(*s->shot) && s->shot->exact == (zoom_->kind() == "exact") &&
                      s->shot->region.res == zoom_->res();
    zoom_->set_evaluate(p == Picture::nested ? grid_->evaluate_why() : p == Picture::grid ? "not in the figure grid"
                        : zoom_->at() == 0 ? "Zoom in first" : made ? "This region is evaluated" : "");
    phase_follow();
}

}  // namespace lamina::app
