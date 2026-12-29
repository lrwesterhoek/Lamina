#include "explore_map_request.h"

#include <cstdio>
#include <type_traits>
#include <vector>

#include "../analysis/explore/explore_hires.h"
#include "../analysis/explore/explore_slice.h"
#include "../analysis/explore/field_values.h"
#include "../analysis/explore/grid_reads.h"

namespace lamina::app {

namespace ex = lamina::explore;

std::array<int, 2> rest_of(int axis) {
    std::array<int, 2> rest{0, 1};
    for (int a = 0, k = 0; a < 3 && k < 2; a++)
        if (a != axis) rest[size_t(k++)] = a;
    return rest;
}

bool smoothed_cube(const MapRequest& q) { return q.smooth3d && q.smooth_mpc > 0 && q.out && q.out->dim == 3; }

std::string shown_as(const MapRequest& q) { return q.vectors ? ex::kVectors : q.component; }

namespace {

// the files a map of 'o' is read from (a mean over cells of some is weighted by the mass in them)
std::vector<std::string> map_files(const ex::OutputSet& o, const MapRequest& q) {
    auto files = ex::source_files(o, q.field, q.gradient);
    if ((q.thickness > 1 || q.vectors || (q.other && q.out->n != q.other->n)) && ex::mass_weighted(o, q.field))
        for (const auto& f : ex::source_files(o, ex::weight_of(o, q.field))) files.push_back(f);
    return files;
}

}  // namespace

std::string files_key(const MapRequest& q) {
    std::string s;
    for (const std::string& f : map_files(*q.out, q)) {
        const auto id = ex::file_identity(f);
        if (!id) return "";
        s += ";" + *id;
    }
    return s;
}

ex::MapAsk map_ask(const MapRequest& q) {
    ex::MapAsk a;
    a.name = q.field, a.component = q.component, a.gradient = q.gradient;
    a.axis = q.axis, a.index = q.index, a.thickness = q.thickness;
    a.sigma = q.out->smooth_cells(q.smooth_mpc);
    a.smooth3d = smoothed_cube(q), a.vectors = q.vectors;
    return a;
}

ex::MapAsk light_ask(const MapRequest& q) {
    ex::MapAsk a = map_ask(q);
    a.name = "density", a.component = "value", a.gradient = "stored", a.vectors = false;
    return a;
}

bool same_picture(const MapRequest& a, const MapRequest& b) {
    MapRequest c = b;
    c.contours = a.contours, c.detail = a.detail;
    c.serial = a.serial, c.light_now = a.light_now, c.late = a.late;        // (which asking it is, and how far it has got)
    return a == c;
}

bool same_drawing(const MapRequest& a, const MapRequest& b) {
    return a.contours == b.contours && (!a.contours || a.detail == b.detail) && same_picture(a, b);
}

bool same_map(const MapRequest& a, const MapRequest& b) {
    MapRequest c = b;
    c.view = a.view, c.geom = a.geom, c.target = a.target;
    return same_picture(a, c);
}

bool same_plane(const MapRequest& a, const MapRequest& b) {
    if (!a.hires.empty() && !ex::is_stack(a.hires)) return false;
    MapRequest c = b;
    c.cmap = a.cmap, c.range_mode = a.range_mode, c.clip = a.clip, c.log = a.log, c.symmetric = a.symmetric;
    c.arrows = a.arrows, c.frame = a.frame, c.voids = a.voids, c.light = a.light, c.fixed = a.fixed, c.range_view = a.range_view, c.preview_range = a.preview_range;
    return same_map(a, c);
}

namespace {

// a request as text, for the keys of the maps kept: all its fields
std::string key_text(const std::string& v) { return v; }

std::string key_text(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.17g", v);
    return b;
}

template <class T>
    requires std::is_integral_v<T>
std::string key_text(T v) { return std::to_string(v); }

std::string key_text(const std::shared_ptr<const ex::OutputSet>& v) { return v ? v->root : ""; }     // (read again: the same planes)

std::string key_text(const std::shared_ptr<const ZoomShot>& v) { return key_text(reinterpret_cast<uintptr_t>(v.get())); }

template <size_t N>
std::string key_text(const std::array<double, N>& v) {
    std::string s;
    for (const double x : v) s += key_text(x) + ',';
    return s;
}

std::string key_text(const std::pair<double, double>& v) { return key_text(v.first) + ',' + key_text(v.second); }

std::string key_text(const ex::flow::Frame& v) { return key_text(v.centre) + key_text(v.radius); }

std::string key_text(const ex::flow::Spheres& v) { return v.key(); }

std::string key_text(const CanvasGeom& v) {
    return key_text(v.size.width()) + ',' + key_text(v.size.height()) + ',' + key_text(v.dpr) + ',' + key_text(v.pt) + ',' + key_text(v.view) + key_text(v.bottom);
}

template <class T>
std::string key_text(const std::optional<T>& v) { return v ? key_text(*v) : "-"; }

}  // namespace

std::string request_key(const MapRequest& q) {
    const auto& [serial, out, other, field, component, gradient, cmap, compare_mode, range_mode, axis, index, thickness, smooth_mpc,
                 clip, smooth3d, log, symmetric, arrows, contours, vectors, light, light_now, frame, voids, fixed, detail, target, view,
                 zoom, range_view, hires, stack_index, hires_central, written, geom, preview, max_side, preview_range, late, preview_of,
                 preview_other, preview_index, preview_thickness] = q;          // (one more in the struct: it does not compile)
    std::string s;
    const auto add = [&s](const auto&... v) { ((s += key_text(v), s += '|'), ...); };
    add(serial, out, other, field, component, gradient, cmap, compare_mode, range_mode, axis, index, thickness, smooth_mpc, clip,
        smooth3d, log, symmetric, arrows, contours, vectors, light, light_now, frame, voids, fixed, detail, target, view, zoom, range_view,
        hires, stack_index, hires_central, written, geom, preview, max_side, preview_range, late, preview_of, preview_other,
        preview_index, preview_thickness);
    return s;
}

std::string sources_of(const MapRequest& q) {
    std::string s;
    if (ex::is_stack(q.hires))
        for (const std::string& f : ex::stack_files(q.hires, q.field)) s += ex::file_identity(f).value_or(f + ": gone") + ";";
    if (!q.out || !q.hires.empty() || q.zoom) return s;
    for (const ex::OutputSet* o : {q.out.get(), q.other.get()})
        if (o)
            for (const std::string& f : map_files(*o, q))
                s += ex::file_identity(f).value_or(f + ": gone") + ";";
    return s;
}

std::string light_files(const MapRequest& q) {
    std::string s;
    if (q.hires.empty() && !q.zoom)
        for (const std::string& f : ex::source_files(*q.out, "density")) s += ex::file_identity(f).value_or(f + ": gone") + ";";
    return s;
}

std::string pic_key(const MapRequest& q) {
    char b[64];
    std::snprintf(b, sizeof b, "|%d|%p", q.axis, static_cast<const void*>(q.zoom.get()));
    return (q.out ? q.out->root : std::string()) + '|' + q.hires + b;
}

}  // namespace lamina::app
