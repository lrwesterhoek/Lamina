// The Explore tab's map and the figure grid beside it: what the grid's panels take over from the map.
#include "explore_tab.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <QCheckBox>
#include <QComboBox>
#include <QRadioButton>
#include <QSlider>
#include <QSpinBox>

#include "../analysis/base/cancel.h"
#include "../analysis/explore/coarse_preview.h"
#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_hires.h"
#include "../analysis/explore/explore_nested.h"
#include "../analysis/explore/explore_zoom.h"
#include "explore_3d_ui.h"
#include "explore_answers.h"
#include "explore_canvas.h"
#include "explore_canvas_strokes.h"
#include "explore_layers.h"
#include "explore_colour_bar.h"
#include "explore_colours.h"
#include "explore_grid_ui.h"
#include "explore_map.h"
#include "explore_map_coarse.h"
#include "explore_map_ranges.h"
#include "explore_map_request.h"
#include "explore_map_titles.h"
#include "explore_outputs.h"
#include "explore_presets_ui.h"
#include "explore_previews.h"
#include "explore_saving.h"
#include "explore_stacks.h"
#include "explore_voids_ui.h"
#include "explore_zoom_ui.h"
#include "shown_slice.h"
#include "text.h"

namespace lamina::app {

namespace ex = lamina::explore;

namespace {

// a figure grid panel as the map of its own output
MapRequest panel_map(const GridRequest& q, const GridPanelSpec& p, int64_t index) {
    MapRequest m;
    m.out = p.out, m.field = p.field, m.component = p.component, m.vectors = p.vectors, m.gradient = q.gradient;
    m.axis = p.out->dim == 2 ? 2 : q.axis_of(p), m.index = index, m.thickness = p.thickness;
    if (!ex::is_class_field(p.field)) m.smooth_mpc = q.smoothing(p), m.smooth3d = q.in_3d(p) && p.thickness <= 1;
    m.log = p.log, m.symmetric = p.out->diverging(p.field, p.component);
    m.clip = p.clip, m.range_mode = "cube";
    return m;
}

bool in_grids(const GridPanelSpec& p) {
    const auto names = p.out->field_names();
    return std::find(names.begin(), names.end(), p.field) != names.end();
}

GridColours panel_cube_range(const GridRequest& q, const GridPanelSpec& p, int64_t index, bool with_plane) {
    if (!in_grids(p)) return std::nullopt;
    const MapRequest m = panel_map(q, p, index);
    try {
        return whole_cube_range(m, m.out->smooth_cells(m.smooth_mpc),
                                with_plane ? std::make_optional(std::make_pair(m.axis, index)) : std::nullopt);
    } catch (const lamina::Cancelled&) {
        throw;
    } catch (const std::exception&) {             // (a smoothed cube let go of, a grid that cannot be read)
        return std::nullopt;
    }
}

GridColours panel_kept_range(const GridRequest& q, const GridPanelSpec& p) {
    return in_grids(p) ? kept_cube_range(panel_map(q, p, 0)) : std::nullopt;
}

std::shared_ptr<const ex::OutputSet> panel_coarse(const GridRequest& q, const GridPanelSpec& p, int64_t index) {
    return preview_copies(panel_map(q, p, index)).first;
}

std::optional<int64_t> panel_reads(const GridRequest& q, const GridPanelSpec& p, int64_t index) {
    MapRequest m = panel_map(q, p, index);
    if (!q.cube_range || p.fixed || p.versus) m.range_mode = "slice";       // (no range is looked for: find_panel)
    const ex::MapCost c = whole_cost(m);
    return c.pass ? std::nullopt : std::make_optional(c.read);
}

}  // namespace

bool ExploreControls::grid_on() const { return grid_ && grid_->shown(); }

ShownSlice ExploreControls::shown_slice() const {
    ShownSlice s;
    if (v3d_ && v3d_->shown()) s.why = "Explore is in 3D";
    else if (grid_on()) s.why = "Explore shows several maps";
    else if (!shown_ || !shown_->req.out) s.why = "Explore shows no map";
    else if (shown_->req.out->dim != 3 || !shown_->req.out->box) s.why = "This map has no box in Mpc";
    if (!s.why.empty()) return s;
    const MapResult& r = *shown_;
    const ex::OutputSet& o = *r.req.out;
    const auto lo = o.lo(), len = o.length();
    s.sim = o.sim;
    // the picture's own frame: a hi-res slice's, a zoom's region, else the whole slice
    std::array<int, 2> rest = rest_of(r.req.axis);
    std::array<std::array<double, 2>, 2> frame;
    for (size_t j = 0; j < 2; j++) frame[j] = {lo[size_t(rest[j])], lo[size_t(rest[j])] + len[size_t(rest[j])]};
    if (r.hires) {
        s.axis = r.hires->axis, s.position = r.hires->center;
        s.thickness = r.hires->slab ? r.hires->thickness : 0;
        rest = r.hires->rest, frame = {r.hires->e0, r.hires->e1};
    } else {
        const int64_t m = slab_grid(r), k = slab_cells(r);
        const double cell = o.cell(r.req.axis, m);
        s.axis = r.req.axis;
        s.thickness = k > 1 ? double(k) * cell : 0;
        s.position = k > 1 ? lo[size_t(s.axis)] + (double(o.slab_first(r.req.index, k, m)) + 0.5 * double(k)) * cell : slice_centre(r);
        if (r.req.zoom) rest = r.req.zoom->region.rest, frame = {r.req.zoom->region.a0, r.req.zoom->region.a1};
    }
    const bool wraps = o.wraps();
    const auto box = [&](int axis) { return wraps ? len[size_t(axis)] : ex::simulation_box(o); };
    s.position -= box(s.axis) * std::floor(s.position / box(s.axis));
    const auto v = view_->canvas->view();                  // (fractions from the top left: rest[0] to the right, rest[1] upwards)
    const std::array<std::array<double, 2>, 2> on{{{v[0], v[2]}, {1 - v[3], 1 - v[1]}}};
    for (size_t j = 0; j < 2; j++) {
        auto& part = s.part[size_t(rest[j])];
        const double side = box(rest[j]);
        for (size_t e = 0; e < 2; e++) part[e] = std::clamp(frame[j][0] + on[j][e] * (frame[j][1] - frame[j][0]), 0.0, side);
        s.whole = s.whole && part[0] <= 1e-6 * side && part[1] >= (1 - 1e-6) * side;
    }
    return s;
}

int ExploreControls::panels_axis() const {
    return current_ && current_->dim == 2 ? 2 : plane_at_ ? plane_at_->first : axis_->currentIndex();
}

GridContext ExploreControls::grid_context() const {
    GridContext c;
    c.geom = view_->canvas->geom();
    c.current = current_;
    for (const auto& [t, o] : outputs_->list()) c.outputs.push_back(o);
    c.field = ss(field_->currentData().toString());
    c.component = grid_component();
    c.gradient = gradient();
    c.pref_prefix = outputs_->prefix();
    c.smooth3d = smooth3d_->isEnabled() && smooth3d_->isChecked();
    c.contours = contours_->isEnabled() && contours_->isChecked();
    c.detail = detail_->value();
    c.axis = panels_axis();
    c.index = index_->value();
    if (plane_at_ && current_ && current_->dim == 3)      // (the grid's slice through the hi-res one)
        c.index = lamina::app::grid_index(*current_, c.axis, plane_at_->second, 0.5);
    // a hi-res stack shown: the slice controls step through its cells; the grid's cell holding its plane for
    // the other panels
    if (current_ && current_->dim == 3 && !stacks_->shown().empty() && stacks_->axis() == c.axis) {
        try {
            const int64_t k = index_->value();
            const int64_t g = ex::stack_grid_index(*current_, stacks_->shown(), k, c.axis);
            const double pos = ex::stack_position(stacks_->shown(), k, c.axis);
            c.stack = stacks_->shown(), c.stack_k = k, c.stack_pos = pos;
            c.index = g;
        } catch (const std::exception&) {
        }
    }
    if (const ZoomSteps::GridSteps& s = steps_->grid_steps(); s.at > 0 && s.axis == c.axis) c.part = s.steps[size_t(s.at - 1)].part;
    c.thickness = current_ && c.stack.empty() && thickness_->isEnabled() ? slab_on(current_->n) : 1;
    c.look = [this](GridPanelSpec& p) { colours_->panel_look(p); };
    if (colours_->auto_range() == "cube") c.cube_range = panel_cube_range, c.cube_kept = panel_kept_range;
    c.coarse = panel_coarse, c.reads = panel_reads;
    if (current_) {
        c.smooth_mpc = smoothing();
        if (current_->dim == 3) {
            const double lo = current_->box ? current_->lo()[size_t(c.axis)] : 0.0;
            c.position = at_text(c.axis, c.stack.empty() ? lo + (double(c.index) + 0.5) * current_->cell(c.axis) : c.stack_pos,
                                 current_->box ? "Mpc" : "cells");
            if (c.thickness > 1) c.slab = slab_text(*current_, current_->n, c.axis, c.index, c.thickness);
        }
    }
    return c;
}

ExploreControls::GridFollow ExploreControls::map_now() const {
    return {current_, ss(field_->currentData().toString()), grid_component()};
}

std::string ExploreControls::asked_title() const {
    if (!current_) return "";
    const GridContext c = grid_context();
    const bool plane = !stacks_->chosen().empty() && c.stack.empty();       // (a hi-res slice's own place: its menu says it)
    return "<b>" + current_->field_label(c.field, current_->gradient_family(c.field, c.gradient)) + ex::component_suffix(c.component) +
           "</b>" + (plane || c.position.empty() ? "" : " · " + (c.slab.empty() ? c.position : c.slab));
}

// the figure grid's picture in place of the map: the tiles, each panel's label and contour lines, one colour bar when
// every panel shows one quantity on one range (the map's own overlays are the map's alone)
void ExploreControls::grid_shown(std::shared_ptr<GridResult> r) {
    Axes axes;
    axes.none = true;
    previews_->preview_gone();
    pic_key_.clear();
    answers_->answer_at("grid");
    voids_->set_compared(false);
    if (!r->lines_pending) colours_->range_first();
    colours_->range_boxes();
    saver_->save_tips();
    view_->canvas->set_image(std::shared_ptr<const std::vector<uint8_t>>(r, &r->rgb), r->w, r->h, axes, false);
    view_->canvas->set_contours(r->contours, {});
    view_->canvas->set_prepared(r->prep);
    if (r->lines_pending && !first_look_) first_look_ = std::chrono::steady_clock::now();
    view_->canvas->set_panel_vectors(r->vectors, r->prep);
    view_->canvas->set_overlay_frame(std::nullopt);
    if (r->voids.shapes.empty() && r->voids.marks.empty()) view_->canvas->set_voids(std::nullopt);
    else view_->canvas->set_voids(r->voids);     // each panel's own, clipped to its tile
    view_->canvas->set_critical(std::nullopt);
    view_->canvas->set_flow(nullptr);
    presets_->marks_redraw(std::nullopt);
    if (r->links) view_->canvas->set_links(r->links->rects, r->links->lines, r->links->tiles);
    else view_->canvas->set_links({}, {}, {});
    view_->canvas->set_panel_labels(r->labels);
    answers_->hover_again(true);                          // (the pixel under the mouse is the same one as long as the picture's size is)
    if (r->bar) {
        view_->colorbar->set(r->bar_cmap, r->bar_lo, r->bar_hi, qs(screen_bar_label(r->bar_label, r->bar_log)),
                             r->bar_log, r->bar_nodata, {});
        view_->colorbar->show();
    } else {                                    // several quantities or ranges: a bar in each panel
        view_->colorbar->hide();
    }
    const auto* p = presets_->preset();
    view_->title->setText(p && !r->req.title.empty() ? "<b>" + qs(p->name) + "</b> · " + qs(r->req.title)
                            : qs(fmt_title(r->req.rows, r->req.cols, r->req.position_text, bool(r->req.zoom))));
}

std::string ExploreControls::fmt_title(int rows, int cols, const std::string& pos, bool nested) {
    return (nested ? "<b>Nested zoom</b>" : "<b>Figure grid</b> " + std::to_string(rows) + " × " + std::to_string(cols)) + (pos.empty() ? "" : " · " + pos);
}

}  // namespace lamina::app
