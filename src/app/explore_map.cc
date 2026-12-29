#include "explore_map.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <tuple>

#include <QElapsedTimer>

#include "../analysis/base/cancel.h"
#include "../analysis/explore/explore_slice.h"
#include "../analysis/explore/explore_zoom.h"
#include "../analysis/base/grid.h"
#include "../analysis/explore/smoothed_cube.h"
#include "../analysis/explore/work_turns.h"
#include "explore_map_arrows.h"
#include "explore_map_ranges.h"
#include "text.h"
#include "vector_arrows.h"
#include "../env_knobs.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace ct = lamina::explore::contours;

bool quick_lines_first(const MapResult& r, const MapRequest& q) {
    const int64_t n0 = r.plane->n0, n1 = r.plane->n1;
    const int64_t side = std::max(int64_t(std::ceil(q.view[2] * n0)) - int64_t(std::floor(q.view[0] * n0)),
                                  int64_t(std::ceil(q.view[3] * n1)) - int64_t(std::floor(q.view[1] * n1)));
    const int64_t full = std::max<int64_t>(1, side / std::max<int64_t>(1, q.target));
    return !Env::flag("LAMINA_NO_QUICK_LINES") && (side + kQuickSide - 1) / kQuickSide >= 2 * full;
}

bool light_current(const MapResult& o, const MapRequest& q) {
    return !q.light || (o.light && !o.light->for_now && o.light->from == light_files(q));
}

bool redoable(const MapResult& o, const MapRequest& q) { return same_plane(q, o.req) && o.read_from == sources_of(q); }

namespace {

// the picture's shown part shrunk by area to its pixels on the canvas
void shrink_for(MapResult& r, const CanvasGeom& geom) {
    if (geom.size.isEmpty()) return;
    const double aspect = r.cell1 > 0 && r.cell > 0 ? r.cell1 / r.cell : 1.0;
    const CanvasLayout L = canvas_layout(geom, r.w, r.h, aspect);
    r.prep.src = L.src, r.prep.size = L.px;
    r.prep.scaled = shrink_shown(r.rgb->data(), r.w, r.h, L.src, L.px);
}

}  // namespace

std::shared_ptr<MapResult> map_again(const MapResult& o, const MapRequest& q) {
    auto r = std::make_shared<MapResult>();
    static_cast<MapPicture&>(*r) = o;
    r->req = q;
    if (same_picture(o.req, q)) r->prep.scaled = o.prep.scaled, r->prep.src = o.prep.src, r->prep.size = o.prep.size;
    else shrink_for(*r, q.geom);
    take_arrows(*r, q);
    r->contours_pending = q.contours;
    return r;
}

namespace {

bool picture_of(const std::shared_ptr<MapResult>& r, const MapRequest& q, bool with_contours,
                const std::atomic<bool>* halt = nullptr);

// a map in other colours than one made before from the same plane (same_plane), read and smoothed once: the final
// picture of a map first drawn in provisional colours (provisional_first), or a change of its colours
std::shared_ptr<MapResult> map_recoloured(const MapResult& o, const MapRequest& q, bool with_contours,
                                          const std::atomic<bool>* halt = nullptr) {
    auto r = std::make_shared<MapResult>();
    static_cast<MapValues&>(*r) = o;
    r->req = q;
    if (!picture_of(r, q, with_contours, halt)) return nullptr;
    return r;
}

// a hi-res plane's smoothing (its cells c0 x c1 Mpc; none: empty)
std::function<void(ex::Plane&)> hires_smoothing(const MapRequest& q, const ex::HiresGeom& g, double c0, double c1) {
    if (!(q.smooth_mpc > 0 && c0 > 0 && c1 > 0)) return {};    // one length in Mpc on every grid; wraps only a whole box
    const ex::OutputSet& o = *q.out;
    const auto lo = o.lo(), len = o.length();
    auto whole = [&](int a, const std::array<double, 2>& e) {
        const double L = len[size_t(a)];
        return o.box && std::abs(e[0] - lo[size_t(a)]) < 1e-6 * L && std::abs(e[1] - lo[size_t(a)] - L) < 1e-6 * L;
    };
    return [s0 = q.smooth_mpc / c0, s1 = q.smooth_mpc / c1,
            wrap = o.wraps() && whole(g.rest[0], g.e0) && whole(g.rest[1], g.e1)](ex::Plane& p) {
        ex::smooth2_fft(p, s0, s1, wrap, ex::kSmoothFftAbove);
    };
}

// the density of the map 'r' on its own cells: the same slab, smoothing, zoom or hi-res slice; from dark to light the
// whole cube's (of a slab too thick to average at once: of its single planes). Null: there is none
std::shared_ptr<const MapLight> light_of(const MapResult& r, const MapRequest& q) {
    const ex::OutputSet& o = *q.out;
    const double sigma = o.smooth_cells(q.smooth_mpc);
    MapRequest d = light_map(q);
    auto l = std::make_shared<MapLight>();
    l->from = light_files(q);
    if (r.light && r.light->for_now && !q.light_now && r.light->from == l->from) {      // (its range is there now)
        l->rho = r.light->rho;
        if (smoothed_cube(d) && !kept_cube_range(d)) d.smooth3d = false;                // (as light_wanted)
    } else if (r.hires) {
        l->rho = ex::is_stack(q.hires) ? ex::stack_plane(q.hires, q.stack_index, "density", "value", q.axis, q.max_side > 0 ? q.max_side : ex::kHiresMaxSide).plane
                                       : ex::pts_plane(o, q.hires, "density", "value", q.hires_central).plane;
        if (const auto smooth = hires_smoothing(q, *r.hires, r.cell, r.cell1)) smooth(l->rho);
    } else if (q.zoom) {
        auto p = zoom_field_plane(*q.zoom, "density", "");
        if (!p) return nullptr;
        l->rho = std::move(*p);
    } else if (q.thickness > 1) {
        l->rho = ex::slab_plane(o, "density", q.axis, q.index, q.thickness, "value");
        ex::smooth(l->rho, sigma, o.wraps());
    } else {
        try {
            l->rho = ex::map_plane(o, "density", q.axis, q.index, "value", "stored", sigma, q.smooth3d);
        } catch (const ex::Smooth3DRefused&) {    // (no room for a second cube)
            d.smooth3d = false;
            l->rho = ex::map_plane(o, "density", q.axis, q.index, "value", "stored", sigma, false);
        }
    }
    if (l->rho.v.size() != r.plane->v.size()) return nullptr;
    MapRequest whole = d;                         // (a coarse preview: the colours of the map it stands in for)
    if (q.preview_of) {
        MapRequest full = q;
        full.out = q.preview_of, full.index = q.preview_index, full.thickness = q.preview_thickness;
        full.preview_of.reset(), full.preview_other.reset();
        whole = light_map(full);
        if (smoothed_cube(whole) && !kept_cube_range(whole)) whole.smooth3d = false;
    }
    auto range = q.preview_of || q.light_now ? kept_cube_range(whole) : std::nullopt;
    if (!range && q.light_now) {                  // (this slice's own meanwhile)
        range = nearest_cube_range(whole), l->for_now = true;
        if (!range) range = ex::value_range(l->rho.v.data(), int64_t(l->rho.v.size()), true, ex::kLightClip, 100.0 - ex::kLightClip, false, true);
    }
    std::tie(l->lo, l->hi) = range ? *range : whole_cube_range(d, sigma);
    return l;
}

}  // namespace

std::shared_ptr<MapResult> make_map(const MapRequest& q, bool with_contours,
                                    const std::atomic<bool>* halt) {
    static const bool times = Env::flag("LAMINA_MAP_TIMES");     // (timing checks)
    QElapsedTimer clk;
    clk.start();
    auto r = std::make_shared<MapResult>();
    r->req = q;
    r->shown_field = q.field;
    r->read_from = sources_of(q);
    ex::Plane plane;
    const ex::OutputSet& o = *q.out;
    const double sigma = o.smooth_cells(q.smooth_mpc);
    const bool slab = q.thickness > 1 && o.dim == 3 && q.hires.empty();
    auto cells_of = [&](int64_t m) {
        const auto rest = rest_of(o.dim == 2 ? 2 : q.axis);
        r->cell = o.cell(rest[0], m), r->cell1 = o.cell(rest[1], m);
    };
    // a map of vectors: the two components in the slice's plane, its values their length
    const auto along = vector_parts(o.dim, q.axis);
    auto take_vectors = [&](std::optional<ex::VectorField> f) {
        if (!f) throw std::runtime_error("no vectors in this field");
        plane = f->speed();
        r->vectors = std::make_shared<const ex::VectorField>(std::move(*f));
    };
    if (!q.hires.empty()) {             // a hi-res plane or a stack's (explore_hires): its own frame and cells
        if (ex::is_stack(q.hires) && !q.preview) {
            static const long slow = Env::integer("LAMINA_SLOW_STACK_PLANE", 0);   // (tests: a plane takes this long)
            if (slow > 0) std::this_thread::sleep_for(std::chrono::milliseconds(slow));
        }
        auto read = [&](const std::string& field, const std::string& component) {
            return ex::is_stack(q.hires) ? ex::stack_plane(q.hires, q.stack_index, field, component, q.axis,
                                                           q.max_side > 0 ? q.max_side : ex::kHiresMaxSide)
                                         : ex::pts_plane(o, q.hires, field, component, q.hires_central);
        };
        ex::HiresPlane h = read(q.field, q.vectors ? along[0] : q.component);
        plane = std::move(h.plane);
        const ex::HiresGeom& g = h.geom;
        const double c0 = (g.e0[1] - g.e0[0]) / double(std::max<int64_t>(1, plane.n0));
        const double c1 = (g.e1[1] - g.e1[0]) / double(std::max<int64_t>(1, plane.n1));
        const std::function<void(ex::Plane&)> smooth = hires_smoothing(q, g, c0, c1);
        if (q.vectors) {
            std::optional<ex::Plane> density;
            if (ex::mass_weighted(o, q.field)) try {
                    density = read("density", "value").plane;
                } catch (const lamina::Cancelled&) {
                    throw;
                } catch (const std::exception&) {     // (a slice without it: plain means)
                }
            take_vectors(hires_vectors(std::move(plane), read(q.field, along[1]).plane, std::move(density), smooth));
        } else if (smooth) {
            smooth(plane);
        }
        r->cell = c0;
        r->cell1 = c1;
        r->hires = g;
        if (g.stale) r->note = "out of date";
    } else if (q.zoom) {                        // the zoom's region: the comparison shows A alone
        auto p = zoom_field_plane(*q.zoom, q.field, q.vectors ? along[0] : q.component);
        if (p && q.vectors)
            if (const auto second = zoom_field_plane(*q.zoom, q.field, along[1])) {
                const auto rho = ex::mass_weighted(o, q.field) ? zoom_field_plane(*q.zoom, "density", "") : std::nullopt;
                take_vectors(ex::vector_field(*p, *second, rho ? &*rho : nullptr));
                *p = std::move(plane);
            }
        if (!p) {
            p = zoom_field_plane(*q.zoom, "density", "");
            r->shown_field = "density";
            r->note = "this field is not in the zoom: density shown";
        }
        if (!p) throw std::runtime_error("the zoom has no density");
        plane = std::move(*p);
        r->cell = (q.zoom->region.a0[1] - q.zoom->region.a0[0]) / double(std::max<int64_t>(1, plane.n0));
        auto also = [&](const char* text) { r->note += std::string(r->note.empty() ? "" : " · ") + text; };
        if (q.smooth_mpc > 0) also("not smoothed");
        if (q.other) also("comparison not applied to the zoom");
        if (q.zoom->ps && ex::is_gradient_field(q.field) && (!q.zoom->exact || !ex::zoom_mean_field(o)))
            also("velocity derivatives: stream average");
        if (q.zoom->mass_weighted_map) also("zoom velocities weighted by volume, this output's by mass");
    } else if (q.other) {                       // a difference map (across resolutions on the coarser cells)
        const ex::OutputSet& b = *q.other;
        const int64_t m = std::min(o.n, b.n);
        const int64_t ic = q.index * m / o.n;
        const double sm = o.smooth_cells(q.smooth_mpc, m);
        auto both = ex::matched_planes(o, b, m, q.field, q.axis, ic, q.component, q.gradient, slab ? q.thickness : 1, o.wraps());
        ex::smooth(both.first, sm, o.wraps());
        ex::smooth(both.second, sm, o.wraps());
        plane = std::move(both.first);
        const ex::Plane bb = std::move(both.second);
        const bool ratio = q.compare_mode == "ratio";
        double* const a = plane.v.data();
        const double* const y = bb.v.data();
        const int64_t cells = int64_t(plane.v.size());
#pragma omp parallel for schedule(static) if (cells > (1 << 16))
        for (int64_t k = 0; k < cells; k++)
            a[k] = ratio ? (a[k] > 0 && y[k] > 0 ? std::log10(a[k] / y[k]) : std::numeric_limits<double>::quiet_NaN())
                         : a[k] - y[k];
        r->compared = true;
        cells_of(m);
        if (o.n != b.n)
            r->note = "the " + std::to_string(std::max(o.n, b.n)) + "³ grid averaged onto the " + std::to_string(m) +
                      "³ cells";
    } else if (q.vectors) {
        take_vectors(ex::vector_field(o, q.field, q.axis, q.index, sigma, q.gradient, slab ? q.thickness : 1, std::nullopt, q.smooth3d));
        cells_of(o.n);
    } else if (slab) {                   // k cells averaged along the axis
        plane = ex::slab_plane(o, q.field, q.axis, q.index, q.thickness, q.component, q.gradient);
        ex::smooth(plane, sigma, o.wraps());
        cells_of(o.n);
    } else {
        // a mean-field derivative's whole-cube colour range first when it is wanted and not known: its pass over the
        // velocity grid finds the map's plane too (one pass for both, not two)
        if (!q.fixed && !q.preview_range && q.range_mode == "cube" && !q.smooth3d &&
            o.dim == 3 && o.computes_mean_field(q.field, q.gradient))
            whole_cube_range(q, sigma, std::make_pair(q.axis, q.index));
        plane = ex::map_plane(o, q.field, q.axis, q.index, q.component, q.gradient, sigma, q.smooth3d);
        cells_of(o.n);
    }
    const qint64 t_plane = clk.elapsed();
    if (halt && halt->load()) return nullptr;
    r->plane = std::make_shared<const ex::Plane>(std::move(plane));
    if (!picture_of(r, q, with_contours, halt)) return nullptr;
    if (times)
        std::fprintf(stderr, "map %s %c %lld%s: plane %lld ms, picture %lld ms\n", q.field.c_str(), "xyz"[q.axis],
                     (long long)q.index, q.preview_of ? " (coarse)" : "", (long long)t_plane,
                     (long long)(clk.elapsed() - t_plane));
    return r;
}

namespace {

// a zoom without the classes asked for: it shows its density
bool stands_in(const MapResult& r) {
    return r.shown_field != r.req.field && !ex::class_cmap(r.req.field, r.req.component, r.req.out->dim).empty();
}

}  // namespace

bool names_shown(const MapResult& r) {
    return r.shown_field == r.req.field && !r.compared && !ex::class_cmap(r.req.field, r.req.component, r.req.out->dim).empty();
}

std::string map_colours(const MapResult& r) {
    if (r.compared) return "RdBu_r";
    return stands_in(r) ? "magma" : r.req.cmap;
}

bool light_ground(const MapResult& r) {
    const auto& empty = ex::lut(map_colours(r));
    return !r.req.light && *std::min_element(empty.begin(), empty.begin() + 3) > 200;
}

namespace {

constexpr ct::Rgba kLinesOnDark{0.95, 0.95, 0.95, ct::kAlpha};       // contour lines on such a map

// the brightness on a map's colours: each at its fullest (a class keeps its own colour), times the density's; "no value"
// stays grey
void light_up(std::vector<uint8_t>& picture, const MapResult& r, bool log) {
    const int64_t n0 = r.plane->n0, n1 = r.plane->n1;
    const bool full = !ex::named_colours(map_colours(r));
    const double floor = r.light_floor();
    uint8_t* rgb = picture.data();
#pragma omp parallel for schedule(static) if (n0 * n1 > (1 << 16))
    for (int64_t y = 0; y < n1; y++)
        for (int64_t x = 0; x < n0; x++) {
            const size_t k = size_t(x * n1 + (n1 - 1 - y));
            if (const double v = r.plane->v[k]; std::isnan(v) || (log && !(v > 0))) continue;
            uint8_t* c = rgb + 3 * (y * n0 + x);
            if (full) ex::full_bright(c);
            const double b = r.light->at(k, floor);
            for (int q = 0; q < 3; q++) c[q] = uint8_t(c[q] * b + 0.5);
        }
}

// the colour range of a map of vectors: of the arrows drawn
std::pair<double, double> range_of_vectors(MapResult& r, const MapRequest& q) {
    const auto of = [&q](const ex::VectorField& f, const VectorView& v) { return speed_range(f, v, q.log, q.clip); };
    if (q.fixed) return *q.fixed;
    if (q.range_mode == "zoom") return of(*r.vectors, vector_view(r, q.range_view));
    if (q.preview_range) return *q.preview_range;
    const ex::OutputSet& o = *q.out;
    const double sigma = o.smooth_cells(q.smooth_mpc);
    if (q.range_mode == "slice" && q.zoom && !smoothed_cube(q))        // (the map's colours)
        if (const auto f = ex::vector_field(o, q.field, q.axis, q.index, sigma, q.gradient, q.thickness)) return of(*f, {});
    if (q.range_mode == "cube") {
        MapRequest m = q;                         // the output's own map (of a zoom, a hi-res slice)
        m.zoom.reset(), m.other.reset();
        if (!q.hires.empty()) m.hires.clear(), m.thickness = 1;
        try {
            const auto v = whole_cube_range(m, sigma);
            r.cube_range = true;
            return v;
        } catch (const lamina::Cancelled&) {
            throw;
        } catch (const std::exception&) {         // (the field is not among the output's grids: the slice's own)
        }
    }
    if (q.zoom)                                   // (the map's colours as dragged)
        if (const auto& c = q.zoom->colours; c && c->field == q.field && c->component == shown_as(q) && c->log == q.log) return c->range;
    return of(*r.vectors, vector_view(r, {0, 0, 1, 1}));
}

// a map's picture from its plane (made by make_map): colours, the shown part shrunk to the canvas, arrows, contour
// lines (with_contours; false: 'halt' was raised before they were done)
bool picture_of(const std::shared_ptr<MapResult>& r, const MapRequest& q, bool with_contours,
                const std::atomic<bool>* halt) {
    const ex::OutputSet& o = *q.out;
    const double sigma = o.smooth_cells(q.smooth_mpc);
    const int64_t n0 = r->plane->n0, n1 = r->plane->n1;
    const bool vectors = bool(r->vectors);                // arrows on white
    // the picture: x along the plane's rows, y its columns, upward
    std::vector<double> img(vectors ? 0 : size_t(n0 * n1));
    if (!vectors) {
        constexpr int64_t T = 64;                        // in tiles (a column of the plane is a row of the picture)
        const int64_t ty = (n1 + T - 1) / T, tx = (n0 + T - 1) / T;
        const double* pv = r->plane->v.data();
#pragma omp parallel for schedule(static) if (n0 * n1 > (1 << 16))
        for (int64_t t = 0; t < ty * tx; t++) {
            const int64_t y0 = (t / tx) * T, x0 = (t % tx) * T;
            const int64_t y1 = std::min(n1, y0 + T), x1 = std::min(n0, x0 + T);
            for (int64_t x = x0; x < x1; x++)
                for (int64_t y = y0; y < y1; y++) img[size_t(y * n0 + x)] = pv[size_t(x * n1 + (n1 - 1 - y))];
        }
    }
    const bool stand_in = stands_in(*r);
    const bool log = (q.log || stand_in) && !r->compared;
    const bool sym = r->compared || q.symmetric;
    std::optional<std::pair<double, double>> vr = q.fixed && !stand_in ? q.fixed : q.preview_range;
    if (vectors) vr = range_of_vectors(*r, q);
    if (!vr && q.range_mode == "zoom") vr = part_range(*r->plane, q.range_view, log, q.clip, sym);
    if (!vr && q.zoom && q.range_mode != "zoom") {   // the map's colours (the field's, as dragged)
        const auto& c = q.zoom->colours;
        const bool own = r->shown_field == q.field;
        const bool dragged = c && c->field == r->shown_field && c->component == (own ? q.component : "") && c->log == log;
        if (dragged && c->mode == q.range_mode && c->clip == q.clip && c->smooth_mpc == q.smooth_mpc)
            vr = c->range;
        else if (const auto kept = own ? kept_cube_range(q) : std::nullopt)
            vr = kept, r->cube_range = true;
        else if (own && q.range_mode == "cube" && !smoothed_cube(q))
            vr = whole_cube_range(q, sigma), r->cube_range = true;
        else if (own && q.range_mode == "slice" && !smoothed_cube(q))
            vr = slice_range(q, sigma);
        else if (dragged)
            vr = c->range;
    }
    if (!vr && r->hires && q.range_mode == "cube") {
        // the grid map's colours (the whole cube's range of the same field, smoothed by the same length),
        // so the colours hold while stepping and between the grid and the hi-res plane; a field the grid lacks: a
        // stack's range sampled through it, a single plane its own
        const auto names = o.field_names();
        if (std::find(names.begin(), names.end(), q.field) != names.end() && o.dim == 3) {
            try {
                vr = whole_cube_range(q, sigma);
                r->cube_range = true;
            } catch (const lamina::Cancelled&) {
                throw;
            } catch (const std::exception&) {
            }
        }
        if (!vr && ex::is_stack(q.hires)) {
            static std::mutex m;
            static std::map<std::string, std::optional<std::pair<double, double>>> kept;
            char key[640];
            std::snprintf(key, sizeof key, "%s|%s|%s|%d|%.6g|%d|%lld", q.hires.c_str(), q.field.c_str(),
                          q.component.c_str(), int(q.log), q.clip, int(q.symmetric), (long long)q.written);
            std::unique_lock<std::mutex> l(m);
            auto it = kept.find(key);
            if (it == kept.end()) {
                l.unlock();
                const auto v = ex::stack_range(q.hires, q.field, q.component, q.log, q.clip, q.symmetric);
                l.lock();
                if (kept.size() > 64) kept.clear();
                it = kept.emplace(key, v).first;
            }
            vr = it->second;
            if (vr) r->range_note = "the stack's range";
        }
    }
    if (!vr && !q.zoom && q.hires.empty() && q.range_mode == "cube" && !r->compared) {
        try {
            vr = whole_cube_range(q, sigma);
            r->cube_range = true;
        } catch (const ex::Smooth3DRefused&) {         // (the smoothed cube let go of meanwhile: its own colours)
            r->for_now = true;
        }
    }
    // (a comparison's typed range as typed, not made symmetric about 0)
    ex::Colored c;
    if (vectors) c.vmin = vr->first, c.vmax = vr->second, c.rgb.assign(size_t(n0 * n1 * 3), 255);
    else c = ex::colorize(std::move(img), map_colours(*r), log, q.clip, 100.0 - q.clip,
                          sym && !(r->compared && q.fixed), vr, true);
    r->w = int(n0), r->h = int(n1);
    r->lo = c.vmin, r->hi = c.vmax;
    r->nodata = c.nodata;
    r->log_scale = log, r->sym = sym;
    if (q.light && !vectors && !r->compared && r->shown_field != "density") {
        if (!light_current(*r, q)) try {
                r->light = light_of(*r, q);
            } catch (const lamina::Cancelled&) {
                throw;
            } catch (const std::exception&) {          // (a slice without it, a file gone)
                r->light.reset();
            }
        if (r->light) light_up(c.rgb, *r, log);
    }
    r->rgb = std::make_shared<const std::vector<uint8_t>>(std::move(c.rgb));
    take_arrows(*r, q);
    ex::ForegroundRead::reads_done();          // (read all it needs: a background grid load goes on while it computes)
    // what the canvas would do when it draws the map, done here (off the screen's thread): the shown part shrunk by
    // area to its pixels (and add_contours strokes the contour layer)
    shrink_for(*r, q.geom);
    if (q.contours) {
        r->contours_pending = true;
        if (with_contours) {
            auto part = trace_contours(*r, q, halt);
            if (!part) return false;
            part->apply(*r);
        }
    }
    return true;
}

}  // namespace

std::optional<ContourPart> trace_contours(const MapResult& rr, const MapRequest& q, const std::atomic<bool>* cancel,
                                          int64_t max_side) {
    const MapResult* r = &rr;
    const ex::OutputSet& o = *q.out;
    const int64_t n0 = r->plane->n0, n1 = r->plane->n1;
    ct::TraceOptions t;
    // the window shown (traced at the screen's resolution): image fractions -> plane rows / columns
    t.window.r0 = int64_t(std::floor(q.view[0] * n0));
    t.window.r1 = int64_t(std::ceil(q.view[2] * n0));
    t.window.c0 = n1 - int64_t(std::ceil(q.view[3] * n1));
    t.window.c1 = n1 - int64_t(std::floor(q.view[1] * n1));
    t.target = q.target;
    t.periodic = o.wraps() && !r->compared && !q.zoom && q.hires.empty() && n0 == o.n;
    t.diverging = r->sym;
    t.min_px = 6.0;                  // crowded levels thinned below 6 screen pixels apart
    t.cancel = cancel;
    t.max_side = max_side;
    ContourPart out;
    out.coarse = max_side > 0;
    auto& lines = out.lines;
    auto& layers = out.layers;
    auto& labels = out.labels;
    auto& marks = out.marks;
    static const bool times = Env::flag("LAMINA_CONTOUR_TIMES");    // (timing checks)
    QElapsedTimer clk;
    clk.start();
    lines = ct::map_lines(r->plane->v, n0, n1, r->shown_field, r->lo, r->hi, r->log_scale,
                          map_colours(*r), r->compared, q.detail, t);
    const qint64 t_lines = clk.elapsed();
    if (cancel && cancel->load()) return std::nullopt;
    if (lines && r->lit() && !r->vectors) std::fill(lines->colours.begin(), lines->colours.end(), kLinesOnDark);
    if (lines && r->vectors)
        std::fill(lines->colours.begin(), lines->colours.end(), kLinesOnWhite);
    if (lines) {
        const auto& m = *lines;
        const auto image_lines = ct::image_lines(m);
        layers.resize(image_lines.size());
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t k = 0; k < image_lines.size(); k++) {
            const auto& c = m.colours[k];
            ContourLayer& L = layers[k];
            L.colour = QColor::fromRgbF(float(c[0]), float(c[1]), float(c[2]));
            L.width_pt = m.styles[k].width;
            L.dashed = m.styles[k].dashed;
            size_t n = 0;
            for (const auto& ln : image_lines[k]) n += ln.pts.size() + 1;
            L.path.reserve(int(n));
            for (const auto& ln : image_lines[k]) {
                if (ln.pts.empty()) continue;
                L.path.moveTo(ln.pts[0][0], ln.pts[0][1]);
                for (size_t i = 1; i < ln.pts.size(); i++) L.path.lineTo(ln.pts[i][0], ln.pts[i][1]);
                if (ln.closed) L.path.closeSubpath();
            }
        }
        for (size_t k = 0; k < layers.size(); k++) marks.emplace_back(m.levels[k], layers[k].colour);
        for (const auto& l : m.labels) {
            const auto& c = m.colours[l.level];
            labels.push_back({l.i + 0.5, double(m.cols) - l.j - 0.5, l.angle, qs(l.text),
                              QColor::fromRgbF(float(c[0]), float(c[1]), float(c[2])), m.levels[l.level]});
        }
    }
    if (!q.geom.size.isEmpty() && !layers.empty()) {
        const double aspect = r->cell1 > 0 && r->cell > 0 ? r->cell1 / r->cell : 1.0;
        out.key = contour_key(q.geom, r->w, r->h, aspect);
        out.stroked = stroke_contours(layers, out.key);
    }
    if (times) std::fprintf(stderr, "contours: lines %lld ms, paths+stroke %lld ms\n", (long long)t_lines,
                            (long long)(clk.elapsed() - t_lines));
    if (cancel && cancel->load()) return std::nullopt;
    return out;
}

std::shared_ptr<MapResult> map_redone(const MapResult& o, const MapRequest& q, bool with_contours,
                                      const std::atomic<bool>* halt) {
    if (o.provisional || o.for_now || !same_map(q, o.req) || !light_current(o, q)) return map_recoloured(o, q, with_contours, halt);
    auto r = map_again(o, q);
    if (q.contours && with_contours) {
        auto part = trace_contours(*r, q, halt);
        if (!part) return nullptr;
        part->apply(*r);
    }
    return r;
}

int64_t own_bytes(const MapResult& r) {
    int64_t n = int64_t(r.prep.scaled.sizeInBytes() + r.prep.contours.sizeInBytes() + r.prep.arrows.sizeInBytes());
    for (const auto& L : r.layers) n += int64_t(L.path.elementCount()) * 24;
    return n + int64_t(r.vector_arrows.x.size()) * 36;
}

int64_t bytes_of(const MapResult& r) {
    int64_t n = own_bytes(r);
    shared_parts(r, [&](const void*, int64_t bytes) { n += bytes; });
    return n;
}

ZoomColours colours_of(const MapResult& r) {
    const MapRequest& q = r.req;
    return {q.field, shown_as(q), q.log, {r.lo, r.hi}, r.provisional ? "" : q.fixed ? "fixed" : q.range_mode, q.clip, q.smooth_mpc};
}

std::string pic_key(const MapResult& r) {
    return pic_key(r.req);
}

}  // namespace lamina::app
