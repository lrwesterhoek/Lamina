#include "explore_map_titles.h"

#include <algorithm>
#include <cstdio>

#include "../analysis/explore/explore_hires.h"
#include "../analysis/explore/explore_zoom.h"
#include "explore_map_request.h"
#include "explore_zoom_ui.h"

namespace lamina::app {

namespace ex = lamina::explore;

std::string screen_bar_label(const std::string& bar, bool log) {
    const std::string head = ex::kLog10;
    if (!log || bar.rfind(head, 0) != 0) return bar;
    return bar.substr(head.size()) + " (log scale)";
}

std::string at_text(int axis, double at, const char* unit) {
    char b[96];
    std::snprintf(b, sizeof b, "%c = %.2f %s", "xyz"[axis], at, unit);
    return b;
}

std::string slab_text(const ex::OutputSet& o, int64_t m, int axis, int64_t index, int64_t k) {
    const double cell = o.cell(axis, m), lo = o.lo()[size_t(axis)];
    const int64_t a0 = o.slab_first(index, k, m);
    char b[160];
    std::snprintf(b, sizeof b, "%c = %.2f–%.2f %s", "xyz"[axis], lo + double(a0) * cell, lo + double(a0 + k) * cell,
                  o.box ? "Mpc" : "cells");
    return b;
}

std::string map_family(const MapResult& r) {
    const ex::OutputSet& o = *r.req.out;
    return r.req.zoom ? (!ex::is_gradient_field(r.shown_field) ? std::string()
                         : r.req.zoom->ps && !(r.req.zoom->exact && ex::zoom_mean_field(o)) ? std::string("stream")
                                                                                            : std::string("mean"))
                      : o.gradient_family(r.req.field, r.req.gradient);
}

namespace {

// what a comparison shows of its field ('' for a map of one output)
std::string compare_words(const MapResult& r) {
    return !r.compared ? "" : r.req.compare_mode == "ratio" ? std::string(ex::kLog10) + "A/B of " : "A − B of ";
}

}  // namespace

std::pair<std::string, std::string> map_labels(const MapResult& r) {
    const ex::OutputSet& o = *r.req.out;
    const std::string label = r.compared && r.req.other
                                  ? ex::compared_label(o, *r.req.other, r.shown_field, r.req.gradient)
                                  : o.field_label(r.shown_field, map_family(r));
    const bool log = r.log_scale;
    const std::string comp = r.shown_field == r.req.field ? shown_as(r.req) : "";
    const bool ratio = r.compared && r.req.compare_mode == "ratio";       // (a ratio has no unit)
    const std::string bar = ratio ? label + ex::component_suffix(comp) : ex::colourbar_label(label, r.shown_field, comp, log);
    return {label, compare_words(r) + bar};
}

namespace {

// how a zoom was evaluated and where (' · point values, 512 × 512 on x 3.00–9.00, y 1.00–7.00 Mpc'; '' without one);
// on screen without where: its step says it
std::string zoom_words(const MapResult& r, bool where) {
    const auto& z = r.req.zoom;
    if (!z) return "";
    return std::string(z->exact ? " · exact cell averages, " : z->other_cells ? " · point values from Delaunay cells, " : " · point values, ") + std::to_string(r.w) + " × " +
           std::to_string(r.h) + (where ? " on " + z->where() : "");
}

}  // namespace

int64_t slab_grid(const MapResult& r) {
    return r.compared && r.req.other ? std::min(r.req.out->n, r.req.other->n) : r.req.out->n;
}

int64_t slab_cells(const MapResult& r) {
    if (r.req.zoom && r.req.zoom->fields && r.req.out->dim == 3) return r.req.zoom->fields->shape[size_t(r.req.axis)];
    return std::clamp<int64_t>(r.req.thickness, 1, slab_grid(r));
}

double slice_centre(const MapResult& r, std::optional<int64_t> index) {
    const ex::OutputSet& o = *r.req.out;
    const size_t a = size_t(r.req.axis);
    const int64_t m = slab_grid(r);
    return o.lo()[a] + (double(index.value_or(r.req.index) * m / o.n) + 0.5) * o.cell(int(a), m);
}

std::string map_where(const MapResult& r) {
    const ex::OutputSet& o = *r.req.out;
    if (o.dim != 3) return "";
    if (r.hires) return at_text(r.hires->axis, r.hires->center, "Mpc");
    const int64_t m = slab_grid(r), k = slab_cells(r);
    if (k > 1) return slab_text(o, m, r.req.axis, r.req.index, k) + " (" + std::to_string(k) + " cells)";
    return at_text(r.req.axis, slice_centre(r), o.box ? "Mpc" : "cells");
}

std::string map_title(const MapResult& r, bool html) {
    const std::string comp = r.shown_field == r.req.field ? shown_as(r.req) : "";
    const std::string what = compare_words(r) + map_labels(r).first + ex::component_suffix(comp);
    std::string t = html ? "<b>" + what + "</b>" : what;
    if (r.compared && r.req.other) t += " (B: " + r.req.other->title + ")";
    const std::string where = r.hires ? ex::hires_where(*r.hires) : map_where(r);
    return t + zoom_words(r, !html) + (where.empty() ? "" : " · " + where);
}

MapExtent box_extent(const MapResult& r) {
    const ex::OutputSet& o = *r.req.out;
    MapExtent e;
    if (o.dim == 3) e.rest = rest_of(r.req.axis);
    const auto lo = o.lo(), len = o.length();
    for (size_t k = 0; k < 2; k++) {
        const size_t a = size_t(e.rest[k]);
        e.corner[k] = o.box ? lo[a] : 0.0, e.length[k] = o.box ? len[a] : double(o.n);
    }
    return e;
}

MapExtent map_extent(const MapResult& r) {
    MapExtent e = box_extent(r);
    auto part = [&](const std::array<int, 2>& rest, const std::array<double, 2>& a0, const std::array<double, 2>& a1) {
        e.rest = rest, e.corner = {a0[0], a1[0]}, e.length = {a0[1] - a0[0], a1[1] - a1[0]};
    };
    if (const auto& z = r.req.zoom) part(z->region.rest, z->region.a0, z->region.a1);
    else if (r.hires && r.req.out->box) part(r.hires->rest, r.hires->e0, r.hires->e1);
    return e;
}

}  // namespace lamina::app
