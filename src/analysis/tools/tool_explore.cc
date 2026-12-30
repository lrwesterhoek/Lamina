// lamina explore: the Explore tab's data side (explore_data.h) without the app, for scripts and for the tests.
//   lamina explore outputs [--root DIR] [--dir DIR]...    every run with grids, and what each run's grids are
//   lamina explore fields                                 the field tables (labels, help, units, components)
//   lamina explore view < requests.json                   colours, ranges, smoothing and ticks of given values
//   lamina explore slice [--root DIR] [--dir DIR]... < requests.json   map planes and arrows of the runs found there
//   lamina explore voids < requests.json                  a void catalogue's outlines on given slices, picks, texts
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <cmath>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "../base/cancel.h"
#include "../explore/coarse_preview.h"
#include "../explore/cube_cache.h"
#include "../base/disk_speed.h"
#include "../explore/explore_contours.h"
#include "../explore/explore_flow.h"
#include "../explore/explore_slice.h"
#include "../explore/explore_zoom.h"
#include "../explore/explore_server.h"
#include "../explore/explore_hires.h"
#include "../explore/explore_nested.h"
#include "../grids/query_client.h"
#include "../explore/smoothed_cube.h"
#include "../grids/tess_cache.h"
#include "../explore/explore_data.h"
#include "../voids/critical.h"
#include "../explore/explore_voids.h"
#include "../explore/explore_view.h"
#include "../explore/void_shapes.h"
#include "../voids/void_tables.h"
#include "tools.h"
#include "../base/util.h"
#include "../explore/vector_field.h"
#include "../explore/whole_loads.h"
#include "../explore/work_turns.h"
#include "../../env_knobs.h"
#include "../explore/running_loads.h"

namespace lamina {

int view3d_tool();      // tool_view3d.cc
int volume_tool(const std::vector<std::pair<std::string, std::shared_ptr<explore::OutputSet>>>& outs);

namespace {

namespace ex = explore;
namespace json = boost::json;

const char* kUsage =
    "usage: lamina explore outputs [--root DIR] [--dir DIR]... | lamina explore fields | lamina explore view\n"
    "       lamina explore slice|flow|zoom|server|hires|volume [--root DIR] [--dir DIR]... < requests.json | lamina explore voids|tess|view3d|nested < requests.json\n"
    "       lamina explore keep-tessellation OUTPUT_ROOT [--root DIR]\n"
    "       lamina explore tables OUTPUT_ROOT... [--make WORDS] [--root DIR]\n\n"
    "'tess': per request {op (cost | sets | state | globals | occupancy | touches), cache, snapshot, lagrangian,\n"
    "periodic, phase_space, ram, path, bits, region, window} the tessellation folder read without the program.\n"
    "'outputs': every run with grids under the data folder's TNG layout (DIR/SIM/snapdir_NNN/ or DIR/GROUP/SIM/\n"
    "snapdir_NNN/) and in each custom-snapshot output folder, as one JSON list: its menu title, files, dimension,\n"
    "cells, precision, box, redshift, the fields a map can show (stored and derived), the estimator, and per field its\n"
    "label, components, family of velocity derivatives and default scale. 'fields': the field tables. 'view': colours,\n"
    "ranges, smoothing and ticks of values on stdin. 'slice': per request {output (a run's root), name, axis, index,\n"
    "component, gradient, smooth, smooth3d, arrows (blocks per side: the arrows instead of the plane), levels (the\n"
    "coarse levels: the plane of the preview copy), why (the 3D smoothing's answers instead)} the map's plane or\n"
    "arrows of a run found as 'outputs' finds them. 'voids': per request {catalogue ('lamina voids --json' output\n"
    "file), slices [{axis, position, lo, hi, n0, n1, half, shape, dashed, radius, rmin, rmax, field, picks}], scale}\n"
    "the drawn ellipsoids, samples, each slice's outlines (pixels and Mpc), extrema, picks and the inspector's texts.\n"
    "'flow': per request {op (compute | series | grid | steps | seeds | mass_seeds), output, mode (stream | path |\n"
    "streak | particles), other (the other end's run), axis, rest, position, lo, hi (the window, Mpc), count, weighting\n"
    "(mass | volume), seeding (how the lines are spread: mass | area; '' the mode's own), half_width (particles: the slab's half width, Mpc), resolution (the flow\n"
    "grid's cells a side at most, default 256), particle_chunk, hold_bytes (path lines: all snapshots held up to this), cache_cap_bytes\n"
    "(the flow grids kept on disk: their size cap, -1 the default)} the\n"
    "flow lines over the slice (particles: the paths of the slab's dark matter particles, matched by ID): lines, arrowheads, per-point flow across the\n"
    "slice (or offset from it), speed and scale factor, opacity bands; or the pieces they are made of. 'server': per request {op (plan\n"
    "| points | zoom | failure | progress), output, repo, snapshot, ics, cache_dir, partition, points, axis, index,\n"
    "thickness, rest, a0, a1, res, sub, fields} the tessellation server's command and line, the fields at points\n"
    "with their click readouts, a point zoom's planes, why a load failed, a build's progress line. 'hires': per request\n"
    "{op (pts_list | pts_plane | stack_list | stack_plane | stack_pos | stack_range), output, sidecar, data (a stack\n"
    "menu entry), roots, k, pos, index, field, component, axis, central, max_side, out (a file for the plane's\n"
    "float64 values)} the Hi-res slice menu's planes and stacks, a plane's values, geometry and title, a stack's places.\n"
    "'nested': per request {op (order | square | region | sample | regions | gap | links | label), rows, cols, rect,\n"
    "parent, rel, shape, plane, n0, n1, region, res, rels, zoom, merged, T, gap, regions, shown, numbered} the figure\n"
    "grid's nested zoom geometry. 'keep-tessellation': the tessellation Explore's zoom and point values load for a\n"
    "run's output, built with its compact copies where Explore looks for it or in '--cache DIR' (lamina run's\n"
    "KEEP_TESSELLATION and TESSELLATION_FOLDER); not when it is there already, or when its disk would be left\n"
    "too full. 'tables': what the presets read besides the grids, made where they look for it (lamina run's\n"
    "EXPLORE_TABLES; 'lamina explore tables --help').";

// ---- 'nested': the figure grid's nested zoom geometry (explore_nested.h)
ex::Square square_of(const json::value& v) {
    const auto& a = v.as_array();
    return {json_num(a.at(0)), json_num(a.at(1)), json_num(a.at(2)), json_num(a.at(3))};
}
json::array square_json(const ex::Square& s) { return json::array{s[0], s[1], s[2], s[3]}; }
std::vector<std::optional<ex::Square>> squares_of(const json::value& v) {
    std::vector<std::optional<ex::Square>> out;
    for (const auto& x : v.as_array()) out.push_back(x.is_null() ? std::nullopt : std::optional<ex::Square>(square_of(x)));
    return out;
}

json::value nested_one(const json::object& r) {
    try {
        const std::string op = json_str(r.at("op"));
        if (op == "order") {
            json::array a;
            for (int k : ex::zoom_order(int(json_int(r.at("rows"))), int(json_int(r.at("cols"))))) a.emplace_back(k);
            return a;
        }
        if (op == "square") {
            const ex::Square q = square_of(r.at("rect"));
            return square_json(ex::zoom_square(q[0], q[1], q[2], q[3]));
        }
        if (op == "region") {
            std::optional<std::array<int64_t, 2>> shape;
            if (const auto* s = r.if_contains("shape"); s && !s->is_null())
                shape = std::array<int64_t, 2>{json_int(s->as_array().at(0)), json_int(s->as_array().at(1))};
            const auto st = ex::zoom_region(square_of(r.at("parent")), square_of(r.at("rel")), shape);
            json::object o{{"region", square_json(st.region)}};
            if (st.cells) o["cells"] = json::array{(*st.cells)[0], (*st.cells)[1], (*st.cells)[2], (*st.cells)[3]};
            else o["cells"] = nullptr;
            return o;
        }
        if (op == "sample") {
            std::vector<double> plane;
            for (const auto& x : r.at("plane").as_array()) plane.push_back(json_num(x));
            const auto v = ex::sample_region(plane, json_int(r.at("n0")), json_int(r.at("n1")), square_of(r.at("region")),
                                             int(json_int(r.at("res"))));
            json::array a;
            for (double x : v) a.emplace_back(x);
            return a;
        }
        if (op == "regions") {
            json::array a;
            for (const auto& s : ex::zoom_regions(squares_of(r.at("rels")))) a.push_back(square_json(s));
            return a;
        }
        if (op == "gap")
            return ex::grid_gap(r.at("zoom").as_bool(), r.at("merged").as_bool(), int(json_int(r.at("T"))));
        if (op == "links") {
            std::vector<int> order;
            for (const auto& x : r.at("order").as_array()) order.push_back(int(json_int(x)));
            const auto L = ex::grid_zoom_links(order, int(json_int(r.at("cols"))), int(json_int(r.at("T"))),
                                               int(json_int(r.at("gap"))), squares_of(r.at("regions")));
            json::array rects, lines, tiles;
            for (const auto& x : L.rects) rects.push_back(json::array{x[0], x[1], x[2], x[3]});
            for (const auto& x : L.lines) lines.push_back(json::array{x[0], x[1], x[2], x[3]});
            for (const auto& x : L.tiles) tiles.push_back(json::array{x[0], x[1], x[2], x[3]});
            return json::object{{"rects", rects}, {"lines", lines}, {"tiles", tiles}, {"T", L.T}, {"gap", L.gap}};
        }
        if (op == "label")
            return json::string(ex::zoom_label_tail(square_of(r.at("region")), json_str(r.at("shown")),
                                                    r.at("numbered").as_bool()));
        return json::object{{"error", "unknown op " + op}};
    } catch (const std::exception& e) {
        return json::object{{"error", e.what()}};
    }
}

json::value opt_num(const std::optional<double>& v) { return v ? json::value(*v) : json::value(nullptr); }

json::value box_json(const std::optional<ex::Box>& b) {
    if (!b) return nullptr;
    json::array lo, hi;
    for (double v : b->first) lo.emplace_back(v);
    for (double v : b->second) hi.emplace_back(v);
    return json::array{lo, hi};
}

json::object output_json(const std::string& title, const ex::OutputSet& o) {
    json::object files;
    for (const auto& f : o.files) files[f.name] = json::array{json::value(f.path), json::value(f.ncomp), json::value(f.averaged)};
    json::object derived;
    for (const auto& [nm, c] : o.derived_fields()) derived[nm] = c;
    json::object per;
    for (const auto& nm : o.field_names()) {
        json::array comps;
        for (const auto& c : ex::components(nm, o.ncomp(nm), o.dim)) comps.emplace_back(c);
        json::object fam, label, from_vel;
        for (const char* g : {"stored", "mean-field"}) {
            const std::string f = o.gradient_family(nm, g);
            fam[g] = f;
            label[g] = o.field_label(nm, f);
            from_vel[g] = o.from_velocity(nm, g);
        }
        json::object div;
        for (const auto& c : comps) div[std::string(c.as_string())] = o.diverging(nm, std::string(c.as_string()));
        per[nm] = json::object{{"ncomp", o.ncomp(nm)},     {"components", comps},
                               {"family", fam},            {"label", label},
                               {"from_velocity", from_vel}, {"diverging", div},
                               {"log", o.log_default(nm)}, {"key", o.field_key(nm)},
                               {"factor", o.velocity_factor(nm)}};
    }
    json::array names;
    for (const auto& nm : o.field_names()) names.emplace_back(nm);
    json::array lo, len;
    for (double v : o.lo()) lo.emplace_back(v);
    for (double v : o.length()) len.emplace_back(v);
    const auto snapf = o.snapshot_file();
    const theory::FoundCosmo cosmo = ex::cosmology(o);
    return json::object{{"title", title},
                        {"root", o.root},
                        {"otitle", o.title},
                        {"sim", o.sim},
                        {"snap", o.snap ? json::value(*o.snap) : json::value(nullptr)},
                        {"dim", o.dim},
                        {"n", o.n},
                        {"dtype", o.bytes == 8 ? "float64" : "float32"},
                        {"files", files},
                        {"box", box_json(o.box)},
                        {"redshift", opt_num(o.redshift)},
                        {"lo", lo},
                        {"length", len},
                        {"fields", names},
                        {"derived", derived},
                        {"estimator", o.estimator_label()},
                        {"type_label", o.type_label()},
                        {"mean_field_reason", o.mean_field_reason()},
                        {"face_gradient", o.face_gradient()},
                        {"scalar_dataset", o.scalar_dataset()},
                        {"scalar_unit", o.scalar_units().second},
                        {"snapshot_file", snapf ? json::value(*snapf) : json::value(nullptr)},
                        {"hubble", opt_num(o.hubble())},
                        {"header_hubble", cosmo.no_h ? json::value(nullptr) : json::value(cosmo.c.h)},
                        {"per_field", per}};
}

// numbers in and out of JSON: NaN and the infinities as the strings 'nan', 'inf', '-inf'
double num_in(const json::value& v) {
    if (v.is_string()) {
        const std::string s(v.as_string());
        if (s == "nan") return std::numeric_limits<double>::quiet_NaN();
        return s == "-inf" ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity();
    }
    return v.to_number<double>();
}
json::value num_out(double v) {
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
    return v;
}
std::vector<double> nums_in(const json::value* v) {
    std::vector<double> out;
    if (v && v->is_array())
        for (const auto& x : v->as_array()) out.push_back(num_in(x));
    return out;
}
json::array nums_out(const std::vector<double>& v) {
    json::array a;
    for (double x : v) a.push_back(num_out(x));
    return a;
}

json::value view_one(const json::object& r) {
    auto get = [&](const char* k, double d) { const json::value* v = r.if_contains(k); return v ? num_in(*v) : d; };
    auto flag = [&](const char* k) { const json::value* v = r.if_contains(k); return v && v->is_bool() && v->as_bool(); };
    auto text = [&](const char* k, const char* d) {
        const json::value* v = r.if_contains(k);
        return v && v->is_string() ? std::string(v->as_string()) : std::string(d);
    };
    const std::string op = text("op", "");
    const auto clip = nums_in(r.if_contains("clip"));
    const double c0 = clip.size() == 2 ? clip[0] : 1.0, c1 = clip.size() == 2 ? clip[1] : 99.0;
    const json::value* ndv = r.if_contains("nodata");      // false: a log map's <= 0 at its floor
    const bool nodata = !ndv || ndv->is_null() || ndv->as_bool();
    if (op == "colorize") {
        std::optional<std::pair<double, double>> vr;
        if (const auto v = nums_in(r.if_contains("vrange")); v.size() == 2) vr = std::pair<double, double>{v[0], v[1]};
        const auto c = ex::colorize(nums_in(r.if_contains("values")), text("cmap", "viridis"), flag("log"), c0, c1,
                                    flag("symmetric"), vr, nodata);
        json::array rgb;
        for (uint8_t b : c.rgb) rgb.emplace_back(int(b));
        return json::object{{"rgb", rgb}, {"vmin", num_out(c.vmin)}, {"vmax", num_out(c.vmax)}, {"nodata", c.nodata}};
    }
    if (op == "value_range") {
        const auto [a, b] = ex::value_range(nums_in(r.if_contains("values")), flag("log"), c0, c1, flag("symmetric"),
                                            nodata);
        return json::array{num_out(a), num_out(b)};
    }
    if (op == "smooth") {
        const auto rows = int64_t(get("rows", 0)), cols = int64_t(get("cols", 0));
        ex::Plane p = ex::make_plane(rows, cols);
        p.v = nums_in(r.if_contains("values"));
        if (flag("fft")) {                   // (a colour range's planes: smooth_periodic_fft; null when it declines)
            std::vector<double> out(p.v.size());
            if (!ex::smooth_periodic_fft(p.v.data(), rows, cols, get("sigma", 0), out.data())) return nullptr;
            return nums_out(out);
        }
        ex::smooth(p, get("sigma", 0), text("edges", "wrap") == "wrap");
        return nums_out(p.v);
    }
    if (op == "downscale") {
        std::vector<uint8_t> rgb;
        for (double v : nums_in(r.if_contains("rgb"))) rgb.push_back(uint8_t(v));
        json::array a;
        for (uint8_t b : ex::area_downscale(rgb, int64_t(get("w", 0)), int64_t(get("h", 0)), int64_t(get("tw", 0)),
                                            int64_t(get("th", 0))))
            a.emplace_back(int(b));
        return a;
    }
    if (op == "ticks") return nums_out(ex::nice_ticks(get("lo", 0), get("hi", 1), int(get("n", 5)), flag("integer")));
    if (op == "tick_text") {
        const auto ticks = nums_in(r.if_contains("ticks"));
        json::array a;
        for (double v : nums_in(r.if_contains("values"))) a.emplace_back(ex::tick_text(v, ticks));
        return a;
    }
    if (op == "colorbar") {
        json::array a;
        for (const auto& [v, t] : ex::colorbar_ticks(get("lo", 0), get("hi", 1), flag("log"), int(get("n", 5))))
            a.push_back(json::array{num_out(v), json::value(t)});
        return a;
    }
    if (op == "nice_length") return num_out(ex::nice_length(get("span", 0), get("frac", 0.2)));
    if (op == "contours" || op == "level_plan") {
        namespace ct = ex::contours;
        const json::value* dv = r.if_contains("detail");
        const int detail = dv && !dv->is_null() ? int(num_in(*dv)) : ct::kDetail;
        auto plan_json = [&](const ct::LevelPlan& p) {
            return json::object{{"levels", nums_out(p.levels)}, {"mean", p.mean ? num_out(*p.mean) : json::value(nullptr)},
                                {"below", num_out(p.below)},    {"above", num_out(p.above)},
                                {"step", num_out(p.step)},      {"factor", num_out(p.factor)}};
        };
        const std::string field = text("field", "density"), cmap = text("cmap", "viridis");
        if (op == "level_plan")
            return json::object{
                {"plan", plan_json(ct::level_plan(field, get("lo", 0), get("hi", 1), flag("log"), flag("compare"), detail))},
                {"factor", num_out(ct::factor(detail, field, flag("compare")))},
                {"from_stop", ct::from_stop(get("stop", 0), field)},
                {"why_not", ct::why_not(field, cmap, flag("compare"))},
                {"nice", num_out(ct::nice_step(get("raw", 1)))}};
        const auto values = nums_in(r.if_contains("values"));
        const int64_t rows = int64_t(get("rows", 0)), cols = int64_t(get("cols", 0));
        ct::TraceOptions o;
        const auto win = nums_in(r.if_contains("window"));
        if (win.size() == 4) o.window = {int64_t(win[0]), int64_t(win[1]), int64_t(win[2]), int64_t(win[3])};
        o.target = int64_t(get("target", double(o.target)));
        o.periodic = flag("periodic");
        o.diverging = flag("diverging");
        o.smooth = int(get("smooth", 0));
        o.min_px = get("min_px", 0.0);
        const json::value* lv = r.if_contains("labels");
        o.labels = !lv || lv->is_null() || lv->as_bool();
        const auto m = ct::map_lines(values, rows, cols, field, get("lo", 0), get("hi", 1), flag("log"), cmap,
                                     flag("compare"), detail, o);
        if (!m) return nullptr;
        auto polys = [](const std::vector<ct::Polyline>& v) {
            json::array a;
            for (const auto& p : v) {
                json::array pts;
                for (const auto& q : p.pts) { pts.push_back(num_out(q[0])); pts.push_back(num_out(q[1])); }
                a.push_back(json::object{{"pts", pts}, {"closed", p.closed}});
            }
            return a;
        };
        json::array lines, image, cols_j, solid, styles, labels;
        for (const auto& s : m->lines) lines.push_back(polys(s));
        for (const auto& s : ct::image_lines(*m, get("scale0", 1), get("scale1", 1))) image.push_back(polys(s));
        for (const auto& c : m->colours) cols_j.push_back(nums_out(std::vector<double>(c.begin(), c.end())));
        for (const auto& c : ct::solid_colours(m->levels, get("lo", 0), get("hi", 1), cmap))
            solid.push_back(nums_out(std::vector<double>(c.begin(), c.end())));
        for (const auto& st : m->styles) styles.push_back(json::object{{"width", num_out(st.width)}, {"dashed", st.dashed}});
        for (const auto& l : m->labels)
            labels.push_back(json::object{{"i", num_out(l.i)}, {"j", num_out(l.j)}, {"angle", num_out(l.angle)},
                                          {"text", l.text}, {"level", int64_t(l.level)}});
        return json::object{{"levels", nums_out(m->levels)}, {"values", nums_out(m->values)}, {"colours", cols_j},
                            {"solid", solid}, {"styles", styles}, {"lines", lines}, {"image", image},
                            {"labels", labels}, {"factor", m->factor}, {"plan", plan_json(m->plan)}};
    }
    if (op == "void_search") {
        const json::value* fv = r.if_contains("free");
        const std::optional<double> free_gb = fv && !fv->is_null() ? std::optional<double>(num_in(*fv)) : std::nullopt;
        const auto t = ex::search_time(int64_t(get("n", 0)), get("sigma", 0));
        return json::array{t ? json::value(times::about(*t)) : json::value(nullptr),
                           ex::lamina_coarsening(int64_t(get("n", 0)), get("sigma", 0), free_gb)};
    }
    if (op == "search_gb") {              // the memory a search for the voids, the critical points and the potential's takes
        const double n = get("n", 0), s = get("sigma", 0);
        return json::array{num_out(ex::void_build_gb(int64_t(n), s).value_or(NAN)),
                           num_out(critical::find_bytes(n, s, false) / gb::kMemory), num_out(critical::find_bytes(n, s, true) / gb::kMemory)};
    }
    if (op == "decade") return json::value(ex::decade_text(int64_t(get("k", 0))));
    if (op == "lut") {
        json::array a;
        for (uint8_t b : ex::lut(text("cmap", "viridis"))) a.emplace_back(int(b));
        return a;
    }
    return nullptr;
}


namespace fl = ex::flow;

json::array lines_out(const std::vector<fl::Line>& lines) {
    json::array a;
    for (const auto& ln : lines) {
        json::array l;
        for (const auto& p : ln) l.push_back(json::array{num_out(p[0]), num_out(p[1])});
        a.push_back(std::move(l));
    }
    return a;
}
json::array heads_out(const std::vector<fl::Head>& hs) {
    json::array a;
    for (const auto& h : hs) a.push_back(json::array{num_out(h[0]), num_out(h[1]), num_out(h[2]), num_out(h[3]), num_out(h[4])});
    return a;
}

// one 'lamina explore flow' request; 'op' says which piece of explore_flow.h it asks for
json::value flow_one(const std::vector<std::pair<std::string, std::shared_ptr<ex::OutputSet>>>& outs,
                     const json::object& r) {
    auto text = [&](const char* k, const char* d) {
        const json::value* v = r.if_contains(k);
        return v && v->is_string() ? std::string(v->as_string()) : std::string(d);
    };
    auto num = [&](const char* k, double d) {
        const json::value* v = r.if_contains(k);
        return v && !v->is_null() ? num_in(*v) : d;
    };
    auto find = [&](const std::string& root) -> std::shared_ptr<const ex::OutputSet> {
        for (const auto& [t, p] : outs)
            if (p->root == root) return p;
        return nullptr;
    };
    fl::Outputs all;
    for (const auto& [t, p] : outs) all.push_back(p);
    auto& st = fl::settings();
    st.flow_n = int64_t(num("flow_n", 256));
    st.slab_bytes = int64_t(num("slab_bytes", double(256 << 20)));
    st.cache_min_bytes = int64_t(num("cache_min_bytes", double(512 << 20)));
    st.cache_dir = text("cache_dir", "");
    st.mass_weighted = text("weighting", "mass") != "volume";
    st.particle_chunk = int64_t(num("particle_chunk", 4e6));
    st.row_cost = int64_t(num("row_cost", 4096));
    st.hold_bytes = int64_t(num("hold_bytes", 0));
    st.cache_cap_bytes = int64_t(num("cache_cap_bytes", -1));
    const std::string op = text("op", "compute");
    auto pt = [&](const char* k) {
        const auto v = nums_in(r.if_contains(k));
        return fl::Pt{v.size() > 0 ? v[0] : 0.0, v.size() > 1 ? v[1] : 0.0};
    };
    try {
        if (op == "seeds") {
            const auto s = fl::seed_points(pt("lo"), pt("hi"), int(num("count", 4)), uint64_t(num("seed", 0)));
            return json::object{{"seeds", lines_out({fl::Line(s.begin(), s.end())})[0]}};
        }
        const auto o = find(text("output", ""));
        if (op == "series") {
            json::array roots;
            for (const auto& b : fl::series(o, all)) roots.emplace_back(b->root);
            return json::object{{"series", roots}, {"gap", fl::series_gap(o, all)},
                                {"why", fl::flow_why(o.get())}, {"why_across", fl::flow_why(o.get(), true)}};
        }
        if (!o) return json::object{{"error", "no such output"}};
        if (op == "grid") {
            fl::drop_flow_grids();
            const auto g = fl::flow_grid(o);
            const auto samples = g->sample(nums_in(r.if_contains("points")));
            const theory::FoundCosmo c = ex::cosmology(*o);
            json::object res{{"m", g->m}, {"d", g->d}, {"vmax", num_out(g->vmax)}, {"a", num_out(g->a)},
                             {"periodic", g->periodic}, {"source", g->source}, {"samples", nums_out(samples)},
                             {"cosmo", json::array{num_out(100.0 * c.c.h), num_out(c.c.omega_m), num_out(c.c.omega_l)}},
                             {"cosmo_from", c.source}, {"hubble", num_out(fl::hubble_rate(g->a, c.c))},
                             {"level", fl::flow_level(o->n)}};
            if (r.contains("values")) {
                const auto vals = g->values();
                res["values"] = nums_out(std::vector<double>(vals.begin(), vals.end()));
            }
            res["mapped"] = g->mapped();
            return res;
        }
        fl::Request q;
        q.mode = text("mode", "stream");
        q.output = o;
        if (const auto other = find(text("other", ""))) q.other = other;
        q.chain = fl::series(o, all);
        q.axis = int(num("axis", 2));
        const auto rest = nums_in(r.if_contains("rest"));
        if (rest.size() == 2) q.rest = {int(rest[0]), int(rest[1])};
        q.position = num("position", 0);
        q.lo = pt("lo");
        q.hi = pt("hi");
        q.count = int(num("count", 12));
        q.seeding = text("seeding", "");
        q.half_width = num("half_width", 0);
        q.resolution = int64_t(num("resolution", 0));
        if (const auto f = nums_in(r.if_contains("frame")); f.size() == 4) q.frame = fl::Frame{{f[0], f[1], f[2]}, f[3]};
        const auto v = nums_in(r.if_contains("voids"));              // (x, y, z, radius of each)
        std::vector<fl::Sphere> of;
        for (size_t i = 0; i + 3 < v.size(); i += 4) of.push_back({{v[i], v[i + 1], v[i + 2]}, v[i + 3]});
        q.voids = fl::Spheres(std::move(of));
        if (op == "mass_seeds") {
            const auto g = fl::flow_grid(o);
            const auto sd = fl::mass_seed_points(*g, q.axis, q.position, q.rest, q.lo, q.hi, q.count,
                                                 uint64_t(num("seed", 0)));
            return json::object{{"seeds", lines_out({fl::Line(sd.begin(), sd.end())})[0]}};
        }
        if (op == "steps") {
            std::vector<std::shared_ptr<const fl::FlowGrid>> grids;
            for (const auto& b : fl::between(q.chain, num("z0", 0), num("z1", 0))) grids.push_back(fl::flow_grid(b));
            const fl::Flow flow(grids, ex::cosmology(*o).c);
            const auto x = nums_in(r.if_contains("points"));
            return json::object{{"steps", nums_out(flow.steps(num("a0", 0), num("a1", 1)))},
                                {"k", nums_out(flow.k)}, {"hmin", num_out(flow.hmin)},
                                {"rate", nums_out(flow.rate(x, num("a_rate", 0.5)))}};
        }
        const fl::Result res = fl::compute(q);
        json::array z;
        for (const auto& v : res.z) z.push_back(v ? num_out(*v) : json::value(nullptr));
        json::array grids;
        for (const auto& g : res.grids) grids.emplace_back(g);
        json::array bands;
        for (const auto& b : fl::bands(res.lines, res.mode, q.lo, q.hi)) {
            json::array segs;
            for (const auto& sg : b.segments)
                segs.push_back(json::array{num_out(sg[0][0]), num_out(sg[0][1]), num_out(sg[1][0]), num_out(sg[1][1])});
            bands.push_back(json::object{{"alpha", num_out(b.alpha)}, {"segments", segs}});
        }
        json::object out{{"mode", res.mode}, {"lines", lines_out(res.lines)}, {"heads", heads_out(res.heads)},
                         {"grids", grids}, {"snapshots", res.snapshots}, {"z", z},
                         {"bands", bands}, {"head_fractions", heads_out(fl::head_fractions(res.heads, q.lo, q.hi))}};
        out["dots"] = res.dots ? json::value(lines_out({fl::Line(res.dots->begin(), res.dots->end())})[0])
                               : json::value(nullptr);
        auto per_point = [](const std::vector<std::vector<double>>& v) {
            json::array a;
            for (const auto& x : v) a.push_back(nums_out(x));
            return a;
        };
        out["across"] = per_point(res.across);
        out["speed"] = per_point(res.speed);
        out["when"] = nums_out(res.when);
        out["seeding"] = res.seeding;
        if (res.z_other) out["z_other"] = num_out(*res.z_other);
        if (res.moved) out["moved"] = num_out(*res.moved);
        if (res.out_of_plane) out["out_of_plane"] = num_out(*res.out_of_plane);
        if (!res.note.empty()) out["note"] = res.note;
        if (res.motion) out["motion"] = nums_out(std::vector<double>(res.motion->begin(), res.motion->end()));
        return out;
    } catch (const std::exception& e) {
        return json::object{{"error", e.what()}};
    }
}


// an exact zoom (explore_zoom.h): {output, axis, index, thickness, rest, a0, a1, res, fields: [[name, component]],
// snapshot, ics, cache_dir, repo, run (false: the plan alone)} -> {cmd, grid, e0, e1, i0, k, note, planes}
// the tessellation cache read without the program (tess_cache.h)
json::value tess_one(const json::object& r) {
    auto text = [&](const char* k) {
        const json::value* v = r.if_contains(k);
        return v && v->is_string() ? std::string(v->as_string()) : std::string();
    };
    std::optional<bool> periodic;
    if (const json::value* v = r.if_contains("periodic"); v && v->is_bool()) periodic = v->as_bool();
    const bool ps = !r.if_contains("phase_space") || r.at("phase_space").as_bool();
    const std::string op = text("op");
    if (op == "cost") {
        const double ram = r.if_contains("ram") ? num_in(r.at("ram")) : 0.0;
        const auto c = server_cost(text("snapshot"), ps, ram);
        if (!c) return nullptr;
        return json::object{{"particles", c->particles}, {"single_gb", c->single_gb}, {"budget_gb", c->budget_gb},
                            {"split", c->split}, {"cache_gb", c->cache_gb}, {"flat_gb", c->flat_gb}};
    }
    if (op == "sets") {
        json::object out;
        const int real = r.if_contains("real") ? int(num_in(r.at("real"))) : 0;
        for (const auto& [split, parts] : cached_partition_sets(text("cache"), text("snapshot"), text("lagrangian"), periodic, real)) {
            std::string key;
            for (int v : split) key += (key.empty() ? "" : ",") + std::to_string(v);
            json::array ps_;
            for (const auto& p : parts) {
                json::array reg;
                for (double v : p.region) reg.emplace_back(v);
                ps_.push_back(json::object{{"tess", p.tess}, {"occ", p.occ.empty() ? json::value(nullptr) : json::value(p.occ)},
                                           {"bytes", p.bytes}, {"region", reg}, {"periodic", p.periodic}});
            }
            out[key] = ps_;
        }
        return out;
    }
    if (op == "state") {
        const auto st = tessellation_state(text("cache"), text("snapshot"), text("lagrangian"), periodic, ps);
        json::array split;
        for (int v : st.split) split.emplace_back(v);
        return json::object{{"split", st.split.empty() ? json::value(nullptr) : json::value(split)},
                            {"parts", st.parts}, {"built", st.built}, {"flat", st.flat}, {"bytes", st.bytes},
                            {"complete", st.complete}, {"ready", st.ready}};
    }
    if (op == "globals") return globals_recorded(text("cache"), text("snapshot"), text("lagrangian"));
    if (op == "occupancy") {
        const auto o = read_occupancy(text("path"));
        if (!o) return nullptr;
        json::array on;
        for (size_t i = 0; i < o->bits.size(); i++)
            if (o->bits[i]) on.emplace_back(int64_t(i));
        return json::object{{"vertices", o->vertices}, {"on", on}};
    }
    if (op == "touches") {
        std::vector<bool> bits(size_t(kOccN) * kOccN * kOccN, false);
        for (const auto& v : r.at("on").as_array()) bits[size_t(num_in(v))] = true;
        std::vector<double> region;
        for (const auto& v : r.at("region").as_array()) region.push_back(num_in(v));
        std::array<std::array<double, 2>, 3> w{};
        const auto& wa = r.at("window").as_array();
        for (size_t d = 0; d < 3; d++) w[d] = {num_in(wa[d].as_array()[0]), num_in(wa[d].as_array()[1])};
        return occupancy_touches(bits, region, periodic.value_or(true), w);
    }
    return json::object{{"error", "no such op: " + op}};
}

json::value zoom_one(const std::vector<std::pair<std::string, std::shared_ptr<ex::OutputSet>>>& outs,
                     const json::object& r) {
    auto text = [&](const char* k) {
        const json::value* v = r.if_contains(k);
        return v && v->is_string() ? std::string(v->as_string()) : std::string();
    };
    auto pair = [&](const char* k) {
        const auto& a = r.at(k).as_array();
        return std::array<double, 2>{num_in(a[0]), num_in(a[1])};
    };
    std::shared_ptr<const ex::OutputSet> o;
    for (const auto& [t, p] : outs)
        if (p->root == text("output")) o = p;
    if (!o) return json::object{{"error", "no such output: " + text("output")}};
    ex::ZoomRegion z;
    z.axis = int(num_in(r.at("axis")));
    z.index = int64_t(num_in(r.at("index")));
    if (const json::value* v = r.if_contains("thickness")) z.thickness = int64_t(num_in(*v));
    if (const json::value* v = r.if_contains("rest")) z.rest = {int(num_in(v->as_array()[0])), int(num_in(v->as_array()[1]))};
    z.a0 = pair("a0"), z.a1 = pair("a1");
    z.res = int(num_in(r.at("res")));
    ex::PlanOptions po;
    po.repo = text("repo");
    po.snapshot = text("snapshot"), po.ics = text("ics"), po.cache_dir = text("cache_dir");
    if (const json::value* v = r.if_contains("server_partitions")) po.server_partitions = int(num_in(*v));
    const bool go = !r.if_contains("run") || r.at("run").as_bool();
    po.make_dir = go;
    const ex::ExactPlan plan = ex::exact_zoom_plan(*o, z, po);
    json::array cmd, grid;
    for (const auto& c : plan.cmd) cmd.emplace_back(c);
    for (auto g : plan.grid) grid.emplace_back(g);
    json::object out{{"cmd", cmd}, {"grid", grid}, {"note", plan.note}, {"e0", json::array{plan.e0[0], plan.e0[1]}},
                     {"e1", json::array{plan.e1[0], plan.e1[1]}}, {"i0", plan.i0}, {"k", plan.k}, {"ps", plan.ps},
                     {"cells", json::array{ex::zoom_cells(z)[0], ex::zoom_cells(z)[1]}}};
    if (plan.partition) out["partition"] = json::array{(*plan.partition)[0], (*plan.partition)[1], (*plan.partition)[2]};
    if (const auto e = ex::exact_zoom_estimate(plan, r.if_contains("ram") ? num_in(r.at("ram")) : 0.0))
        out["estimate"] = json::object{{"seconds", e->time ? json::value(e->time->seconds) : json::value(nullptr)},
                                       {"like", e->work.like}, {"asks", ex::exact_zoom_takes(*e).is_long()}, {"n_total", e->n_total}, {"n_skip", e->n_skip},
                                       {"n_load", e->n_load}, {"n_build", e->n_build}, {"new_gb", e->new_gb},
                                       {"particles", e->particles}, {"cache_dir", e->cache_dir}, {"split", e->split},
                                       {"read_skipped", e->read_skipped}, {"lattice", e->lattice},
                                       {"lattice_cached", e->lattice_cached},
                                       {"text", ex::takes_text(ex::exact_zoom_takes(*e))}};
    if (r.if_contains("memory"))
        if (const auto m = ex::exact_zoom_memory_gb(plan)) out["memory_gb"] = *m;
    if (!go || plan.cmd.empty()) return out;
    json::array planes;
    try {
        ex::ExactRun run;
        json::array said;
        ex::run_exact(plan, run, [&](const ex::ExactStep& s) { said.emplace_back(s.text); });
        out["progress"] = said;
        const ex::ZoomFields f = ex::load_exact_fields(plan.root, plan.grid, o->redshift);
        json::array have;
        for (const auto& [k, v] : f.data) have.emplace_back(k);
        out["fields"] = have;
        if (const json::value* fl = r.if_contains("fields"))
            for (const auto& e : fl->as_array()) {
                const std::string name(e.as_array()[0].as_string()), comp(e.as_array()[1].as_string());
                const auto pl = ex::zoom_plane(f, name, comp, z.axis, z.index - plan.i0);
                if (!pl) {
                    planes.emplace_back(nullptr);
                    continue;
                }
                json::array v;
                for (double x : pl->v) v.push_back(std::isfinite(x) ? json::value(x) : json::value(nullptr));
                planes.push_back(json::object{{"name", name}, {"component", comp}, {"n0", pl->n0}, {"n1", pl->n1}, {"plane", v}});
            }
    } catch (const std::exception& e) {
        out["error"] = e.what();
    }
    std::error_code ec;
    std::filesystem::remove_all(plan.out_dir, ec);
    out["planes"] = planes;
    return out;
}

// 'server': the tessellation server of an output (explore_server.h): op plan | points | zoom | failure | progress
json::value server_one(const std::vector<std::pair<std::string, std::shared_ptr<ex::OutputSet>>>& outs,
                       const json::object& r) {
    auto text = [&](const char* k) {
        const json::value* v = r.if_contains(k);
        return v && v->is_string() ? std::string(v->as_string()) : std::string();
    };
    const std::string op = text("op");
    if (op == "failure") return json::object{{"reason", ex::failure_reason(text("text"))}};
    if (op == "progress")
        return json::object{{"line", ex::build_progress(text("log"), num_in(r.at("elapsed")),
                                                        r.if_contains("ready") && r.at("ready").as_bool())}};
    std::shared_ptr<const ex::OutputSet> o;
    for (const auto& [t, p] : outs)
        if (p->root == text("output")) o = p;
    if (!o) return json::object{{"error", "no such output: " + text("output")}};
    ex::ServerInputs in;
    in.repo = text("repo"), in.snapshot = text("snapshot"), in.ics = text("ics"), in.cache_dir = text("cache_dir");
    if (const json::value* v = r.if_contains("partition")) in.partition = int(num_in(*v));
    if (const json::value* v = r.if_contains("flat_mesh")) in.flat_mesh = v->as_bool();
    const ex::ServerPlan plan = ex::server_plan(*o, in);
    const double ram = r.if_contains("ram") ? num_in(r.at("ram")) : 0.0;
    json::array cmd;
    for (const auto& c : server_command(plan.opts, "WORK")) cmd.emplace_back(c);
    json::object out{{"ok", plan.ok()}, {"problem", plan.problem}, {"cache_dir", plan.cache_dir}, {"cmd", cmd},
                     {"text", ex::tessellation_text(plan, ram)}, {"quick", ex::tess_quick(plan, ram)}};
    if (op == "plan" || !plan.ok()) return out;
    auto arr = [](const auto& v) {
        json::array a;
        for (auto x : v) a.emplace_back(x);
        return a;
    };
    try {
        std::filesystem::create_directories(plan.cache_dir);      // (as the app does before it starts a server)
        QueryServerOptions qo = plan.opts;
        const std::string log = text("log");
        if (!log.empty()) qo.log_path = log;
        QueryServer s(qo);
        out["loaded"] = ex::loaded_text(s);
        out["scale_factor"] = s.scale_factor;
        if (op == "points") {
            std::vector<double> pts;
            for (const auto& p : r.at("points").as_array())
                for (const auto& c : p.as_array()) pts.push_back(num_in(c));
            const PointFields f = s.evaluate(pts);
            out["density"] = arr(f.density), out["velocity"] = arr(f.velocity), out["dispersion"] = arr(f.dispersion);
            out["streams"] = arr(f.streams);
            if (f.has_caustic) out["caustic"] = arr(f.caustic);
            if (f.has_velocity_gradient) out["velocity_gradient"] = arr(f.velocity_gradient);
            if (f.per_stream) {
                out["offsets"] = arr(f.offsets), out["stream_density"] = arr(f.stream_density);
                out["stream_velocity"] = arr(f.stream_velocity);
            }
            if (f.has_lagrangian) out["stream_lagrangian"] = arr(f.stream_lagrangian);
            json::array clicks;
            const size_t d = size_t(s.dim);
            std::vector<uint64_t> picks;          // the click readout of the first 8 points and of 4 more with streams > 1
            for (uint64_t i = 0, multi = 0; i < f.n && (i < 8 || multi < 4); i++)
                if (i < 8 || (f.streams[i] > 1 && multi++ < 4)) picks.push_back(i);
            for (const uint64_t i : picks) {
                PointFields one;
                one.n = 1, one.dim = f.dim;
                one.density = {f.density[i]};
                one.velocity.assign(f.velocity.begin() + long(i * d), f.velocity.begin() + long((i + 1) * d));
                const size_t nd = d * (d + 1) / 2;
                one.dispersion.assign(f.dispersion.begin() + long(i * nd), f.dispersion.begin() + long((i + 1) * nd));
                one.streams = {f.streams[i]};
                one.has_caustic = f.has_caustic;
                if (f.has_caustic) one.caustic = {f.caustic[i]};
                one.per_stream = f.per_stream, one.has_lagrangian = f.has_lagrangian;
                if (f.per_stream) {
                    const uint64_t a = f.offsets[i], b = f.offsets[i + 1];
                    one.offsets = {0, b - a};
                    one.stream_density.assign(f.stream_density.begin() + long(a), f.stream_density.begin() + long(b));
                    one.stream_velocity.assign(f.stream_velocity.begin() + long(a * d), f.stream_velocity.begin() + long(b * d));
                    if (f.has_lagrangian)
                        one.stream_lagrangian.assign(f.stream_lagrangian.begin() + long(a * d),
                                                     f.stream_lagrangian.begin() + long(b * d));
                }
                const std::vector<double> x(pts.begin() + long(i * d), pts.begin() + long((i + 1) * d));
                const ex::ClickAnswer c = ex::click_answer(x, one);
                json::array rows;
                for (const auto& row : c.rows) rows.push_back(arr(row));
                clicks.push_back(json::object{{"index", i}, {"title", c.title}, {"rows", rows}});
            }
            out["clicks"] = clicks;
        } else if (op == "zoom") {
            ex::ZoomRegion z;
            z.axis = int(num_in(r.at("axis")));
            z.index = int64_t(num_in(r.at("index")));
            if (const json::value* v = r.if_contains("thickness")) z.thickness = int64_t(num_in(*v));
            if (const json::value* v = r.if_contains("rest")) z.rest = {int(num_in(v->as_array()[0])), int(num_in(v->as_array()[1]))};
            z.a0 = {num_in(r.at("a0").as_array()[0]), num_in(r.at("a0").as_array()[1])};
            z.a1 = {num_in(r.at("a1").as_array()[0]), num_in(r.at("a1").as_array()[1])};
            z.res = int(num_in(r.at("res")));
            const int sub = r.if_contains("sub") ? int(num_in(r.at("sub"))) : 2;
            const ex::PointZoomPlan zp = ex::point_zoom_plan(*o, z, sub);
            out["n0"] = zp.n0, out["n1"] = zp.n1, out["k"] = zp.k, out["i0"] = zp.i0, out["sub"] = zp.sub;
            out["e0"] = arr(zp.e0), out["e1"] = arr(zp.e1), out["along"] = arr(zp.along);
            out["thinned"] = zp.thinned, out["note"] = zp.note;
            const auto planes_of = [&](const ex::ZoomFields& f) {
                json::array planes;
                if (const json::value* fl = r.if_contains("fields"))
                    for (const auto& e : fl->as_array()) {
                        const std::string name(e.as_array()[0].as_string()), comp(e.as_array()[1].as_string());
                        const auto pl = ex::zoom_plane(f, name, comp, z.axis, z.index - zp.i0);
                        if (!pl) {
                            planes.emplace_back(nullptr);
                            continue;
                        }
                        json::array v;
                        for (double x : pl->v) v.push_back(std::isfinite(x) ? json::value(x) : json::value(nullptr));
                        planes.push_back(json::object{{"name", name}, {"component", comp}, {"n0", pl->n0}, {"n1", pl->n1},
                                                      {"plane", v}});
                    }
                return planes;
            };
            json::array said;
            ex::PointZoomCalls calls;
            calls.progress = [&](uint64_t a, uint64_t b) {
                said.push_back(json::array{a, b});
                return true;
            };
            if (r.if_contains("coarse")) calls.coarse = [&](const ex::ZoomFields& f) { out["coarse"] = planes_of(f); };    // (the first picture too)
            const ex::ZoomFields f = ex::point_zoom_eval(zp, s, calls);
            out["progress"] = said;
            out["planes"] = planes_of(f);
        }
        s.close();
    } catch (const std::exception& e) {
        out["error"] = e.what();
        out["reason"] = ex::failure_reason(e.what());
    }
    return out;
}

json::value slice_one(const std::vector<std::pair<std::string, std::shared_ptr<ex::OutputSet>>>& outs,
                      const json::object& r) {
    auto text = [&](const char* k, const char* d) {
        const json::value* v = r.if_contains(k);
        return v && v->is_string() ? std::string(v->as_string()) : std::string(d);
    };
    auto num = [&](const char* k) -> std::optional<double> {
        const json::value* v = r.if_contains(k);
        if (!v || v->is_null()) return std::nullopt;
        return num_in(*v);
    };
    const std::string root = text("output", "");
    std::shared_ptr<const ex::OutputSet> o;
    for (const auto& [t, p] : outs)
        if (p->root == root) o = p;
    if (!o) return json::object{{"error", "no such output: " + root}};
    const std::string name = text("name", "density"), comp = text("component", "norm"),
                      grad = text("gradient", "stored");
    const int axis = int(num("axis").value_or(2));
    const std::optional<int64_t> index = num("index") ? std::optional<int64_t>(int64_t(*num("index"))) : std::nullopt;
    const double sigma = num("smooth").value_or(0.0);
    const json::value* s3 = r.if_contains("smooth3d");
    const bool smooth3d = s3 && s3->is_bool() && s3->as_bool();
    // 'edges': wrap | mirror (default: wrap on a whole periodic box, mirror elsewhere)
    const std::string edges = text("edges", "");
    const std::optional<bool> wrap = edges.empty() ? std::nullopt : std::optional<bool>(edges == "wrap");
    auto str = [&](const char* k) -> std::optional<std::string> {
        const json::value* v = r.if_contains(k);
        if (!v || !v->is_string()) return std::nullopt;
        return std::string(v->as_string());
    };
    if (const auto ms = num("cancel_ms")) {     // the same request given up after this long (tests)
        json::object rest = r;
        rest.erase("cancel_ms");
        const auto wait = std::chrono::microseconds(int64_t(1000 * std::max(0.0, *ms)));
        if (rest.erase("ahead")) {              // ... by work ahead of the user, and wanted by a map right after that
            std::atomic<bool> stop{false};
            std::thread ahead([&] {
                const ex::BackgroundWork background;
                const CancelScope scope(&stop);
                (void)slice_one(outs, rest);
            });
            std::this_thread::sleep_for(wait);
            stop = true;
            json::value v = slice_one(outs, rest);
            ahead.join();
            return v;
        }
        std::atomic<bool> stop{*ms <= 0};
        std::thread later([&] {
            std::this_thread::sleep_for(wait);
            stop = true;
        });
        json::value v;
        {
            const CancelScope scope(&stop);
            v = slice_one(outs, rest);
        }
        later.join();
        const json::value* why = v.as_object().if_contains("error");
        return json::object{{"cancelled", v.as_object().contains("cancelled")}, {"error", why ? *why : json::value(nullptr)}};
    }
    try {
        if (r.contains("cost")) {        // what the map takes now, the copy drawn before it, its copy read ahead ('warm')
            ex::MapAsk q;
            q.name = name, q.component = comp, q.gradient = grad, q.axis = axis, q.index = index.value_or(o->n / 2);
            q.thickness = int64_t(num("thickness").value_or(1.0)), q.sigma = sigma, q.smooth3d = smooth3d;
            q.vectors = r.contains("vectors");
            std::vector<int> levels;
            for (double v : nums_in(r.if_contains("levels"))) levels.push_back(int(v));
            if (levels.empty()) levels = kCoarseLevels;
            const double within = num("within").value_or(0.1);
            json::object res;
            if (r.contains("warm")) res["warm"] = ex::warm_preview(o, name, comp, grad, levels);
            const auto cost = ex::map_cost(*o, q);
            res["read"] = cost.read, res["pass"] = cost.pass, res["room"] = ex::cube_room();
            const auto level = [](const std::shared_ptr<const ex::OutputSet>& c) { return c ? json::value(c->n) : json::value(nullptr); };
            if (const auto other = str("other")) {
                std::shared_ptr<const ex::OutputSet> b;
                for (const auto& [t, p] : outs)
                    if (p->root == *other) b = p;
                const auto two = ex::quick_outputs(o, b, q, levels, within);
                res["quick"] = json::array{level(two.first), level(two.second)};
            } else {
                res["quick"] = level(ex::quick_output(o, q, levels, within));
            }
            return res;
        }
        if (const json::value* fl = r.if_contains("full_load")) {    // the whole grid in the background (tests)
            const auto plan = ex::full_load_plan(o, name, comp, grad);
            json::object res;
            if (!plan) {
                res["plan"] = nullptr;
                return res;
            }
            json::array names;
            for (const auto& nm : plan->names) names.emplace_back(nm);
            res["plan"] = json::object{{"kind", plan->kind}, {"key", plan->key}, {"bytes", plan->bytes},
                                       {"names", names}, {"label", plan->label}, {"for_derived", plan->for_derived},
                                       {"feeds_derived", plan->feeds_derived}, {"slow_disk", plan->slow_disk}};
            auto prog = std::make_shared<ex::LoadProgress>();
            ex::begin_loading(*plan, prog);
            res["registered"] = ex::loading(plan->key);
            if (fl->is_object() && fl->as_object().contains("cancel")) prog->cancel = true;
            try {
                ex::load_full(*plan, *prog);
                res["ran"] = true;
            } catch (const lamina::Cancelled&) {
                res["cancelled"] = true;
            } catch (const std::exception& e) {
                res["error"] = e.what();
            }
            res["loading"] = ex::loading(plan->key);
            res["done"] = prog->done.load();
            res["total"] = prog->total.load();
            bool kept = true, mapped = true;
            if (plan->kind == "cube") {
                for (const auto& nm : plan->names) {
                    const auto c = ex::kept_cube(o->file(nm)->path);
                    kept = kept && c;
                    mapped = mapped && c && c->mapped();
                }
            } else {
                kept = ex::component_cube(*o, name, comp) != nullptr;
                mapped = false;
            }
            res["kept"] = kept;
            res["mapped"] = mapped;
            res["ready"] = ex::plane_ready(*o, name, 2, o->n / 2, grad, ex::kPreviewMinBytes, comp);
            return res;
        }
        if (r.contains("lost_check")) {   // a grid file cut short under its mapping: zeros and an error, no crash
            const std::string path = text("lost_check", "");
            if (!in_temp_folder(path)) return json::object{{"error", "only a file in the temporary folder"}};
            const int64_t nb = int64_t(std::filesystem::file_size(path));
            const auto c = ex::read_cube(path, nb);
            if (!c) return json::object{{"error", "not kept"}};
            const bool was = c->lost();
            std::filesystem::resize_file(path, uint64_t(nb / 4));
            double sum = 0;
            for (int64_t i = nb / 2; i < nb; i += 512) sum += double(static_cast<unsigned char>(c->data()[i]));
            json::object res{{"mapped", c->mapped()}, {"lost_before", was}, {"lost", c->lost()}, {"tail_sum", sum}};
            try {
                (void)ex::slice(*o, name, 2, 0, comp, grad);
                res["read"] = "ok";
            } catch (const std::exception& e) {
                res["read"] = e.what();
            }
            return res;
        }
        if (r.contains("why")) {        // the 3D smoothing's answers, and how quick the plane is
            std::vector<int> levels;
            for (double v : nums_in(r.if_contains("levels"))) levels.push_back(int(v));
            const auto pv = ex::preview_output(o, name, grad, levels);
            json::object res{
                {"kind", ex::smooth3d_kind(*o, name, grad)},
                {"why", ex::smooth3d_why(*o, name, grad, false, sigma)},
                {"need", o->has(name) ? json::value(ex::smooth3d_need(*o, name, sigma)) : json::value(nullptr)},
                {"kept", ex::smoothed3d_kept(*o, name, comp, sigma)},
                {"ready", ex::plane_ready(*o, name, axis, index.value_or(o->n / 2), grad,
                                          int64_t(num("min_bytes").value_or(double(ex::kPreviewMinBytes))))},
                {"preview", pv ? json::value(pv->root) : json::value(nullptr)},
                {"preview_level", pv ? json::value(pv->level) : json::value(nullptr)}};
            if (r.contains("mapped"))           // whether the copy, once read, is a mapped file (tests)
                if (const auto cube = pv && pv->has(name) ? ex::kept_cube(pv->file(name)->path) : nullptr) res["preview_mapped"] = cube->mapped();
            return res;
        }
        if (r.contains("levels")) {     // the plane of the preview copy
            std::vector<int> levels;
            for (double v : nums_in(r.if_contains("levels"))) levels.push_back(int(v));
            o = ex::preview_output(o, name, grad, levels);
            if (!o) return json::object{{"preview", nullptr}};
        }
        json::array files;
        for (const auto& f : ex::source_files(*o, name, grad)) files.emplace_back(f);
        if (const auto per = num("arrows")) {
            ex::ArrowOptions ao;
            ao.mass = str("weighting").value_or("mass") != "volume";
            ao.p95 = str("scale").value_or("p95") != "max";
            ao.wrap = wrap;
            ao.thickness = int64_t(num("thickness").value_or(1.0));
            const auto a = ex::arrow_field(*o, name, axis, index, int(*per), num("smooth").value_or(0.0), grad, ao);
            if (!a) return json::object{{"arrows", nullptr}, {"files", files}};
            return json::object{{"arrows", json::object{{"x", nums_out(a->x)}, {"y", nums_out(a->y)},
                                                         {"dx", nums_out(a->dx)}, {"dy", nums_out(a->dy)},
                                                         {"u", nums_out(a->u)}, {"v", nums_out(a->v)},
                                                         {"c0", nums_out(a->c0)}, {"c1", nums_out(a->c1)},
                                                         {"rows", a->rows}, {"cols", a->cols},
                                                         {"spacing", num_out(a->spacing)}, {"vmax", num_out(a->vmax)},
                                                         {"axes", json::array{a->axes[0], a->axes[1]}},
                                                         {"weighting", a->weighting}, {"ref", num_out(a->ref)},
                                                         {"key_speed", num_out(a->key_speed)},
                                                         {"key_length", num_out(a->key_length)},
                                                         {"capped", a->capped}}},
                                {"files", files}};
        }
        auto flag = [&](const char* k, bool d) {
            const json::value* v = r.if_contains(k);
            return v && v->is_bool() ? v->as_bool() : d;
        };
        if (const auto other = str("comparable")) {     // can this map be differenced with another output's
            std::shared_ptr<const ex::OutputSet> b;
            for (const auto& [t, q] : outs)
                if (q->root == *other) b = q;
            return json::object{{"comparable", b && ex::comparable_across(*o, *b, name)}};
        }
        if (r.contains("range")) {                       // the colour range over the whole cube
            const auto clip = nums_in(r.if_contains("clip"));
            const int planes = int(num("planes").value_or(16));
            const auto [lo, hi] = ex::cube_range(*o, name, comp, grad, flag("log", false),
                                                 clip.size() == 2 ? clip[0] : 1.0, clip.size() == 2 ? clip[1] : 99.0,
                                                 flag("symmetric", false), flag("nodata", true), planes);
            json::array pl;
            if (o->dim == 3)
                for (int64_t i : ex::range_planes(o->n, planes)) pl.emplace_back(i);
            return json::object{{"range", json::array{num_out(lo), num_out(hi)}}, {"planes", pl}};
        }
        const int64_t thick = int64_t(num("thickness").value_or(1.0));
        if (const auto other = str("other"); other && num("match")) {      // both outputs' planes of a comparison
            std::shared_ptr<const ex::OutputSet> b;
            for (const auto& [t, q] : outs)
                if (q->root == *other) b = q;
            if (!b) return json::object{{"error", "no such output: " + *other}};
            const auto two = ex::matched_planes(*o, *b, int64_t(*num("match")), name, axis, index.value_or(o->n / 2), comp, grad,
                                                thick, wrap);
            return json::object{{"values", nums_out(two.first.v)}, {"other", nums_out(two.second.v)}};
        }
        if (thick > 1 || num("match")) {                // a slab, or a finer output averaged onto coarser cells
            ex::Plane p = num("match") ? ex::matched_plane(*o, int64_t(*num("match")), name, axis,
                                                           index.value_or(o->n / 2), comp, grad, thick, wrap)
                                       : ex::slab_plane(*o, name, axis, index.value_or(o->n / 2), thick, comp, grad,
                                                        wrap);
            ex::smooth(p, sigma, wrap.value_or(o->wraps()));
            return json::object{{"rows", p.n0}, {"cols", p.n1}, {"values", nums_out(p.v)}, {"files", files}};
        }
        const ex::Plane p = ex::map_plane(*o, name, axis, index.value_or(o->n / 2), comp, grad, sigma, smooth3d, wrap);
        json::object res{{"rows", p.n0}, {"cols", p.n1}, {"values", nums_out(p.v)}, {"files", files}};
        if (o->parent) res["preview"] = o->root;
        return res;
    } catch (const ex::Smooth3DRefused& e) {
        return json::object{{"refused", e.what()}};
    } catch (const Cancelled& e) {
        return json::object{{"cancelled", true}, {"error", e.what()}};
    } catch (const std::exception& e) {
        return json::object{{"error", e.what()}};
    }
}

json::array ellipses_json(const std::vector<ex::Ellipse>& v) {
    json::array a;
    for (const auto& e : v)
        a.push_back(json::array{num_out(e.x), num_out(e.y), num_out(e.rx), num_out(e.ry), num_out(e.angle), e.k});
    return a;
}
json::array marks_json(const std::vector<ex::Mark>& v) {
    json::array a;
    for (const auto& m : v) a.push_back(json::array{num_out(m.x), num_out(m.y), m.k, m.own});
    return a;
}

ex::VoidCatalogue catalogue_of(const std::string& path) {
    std::string text = read_text(path);
    const size_t nl = text.find_last_not_of("\n");          // the last line: the JSON
    text = text.substr(0, nl == std::string::npos ? 0 : nl + 1);
    text = text.substr(text.rfind('\n') == std::string::npos ? 0 : text.rfind('\n') + 1);
    return ex::read_catalogue(parse_json(text).as_object());
}

// the voids of a 'lamina void-tree' table in their own shapes (void_shapes.h), those of a catalogue where one is given: what they are,
// and which of them each pixel of these planes is in (-1: none)
json::value shapes_one(const json::object& r, const std::string& table) {
    namespace sh = ex::shapes;
    const auto tree = ex::tables::read_tree(table);
    const json::value* path = r.if_contains("catalogue");
    const auto s = path && path->is_string() ? sh::shapes(catalogue_of(std::string(path->as_string())), tree) : sh::shapes(tree, {0, 0, 0});
    if (!s) return json::object{{"error", "no voids"}};
    json::array of, planes;
    for (const int32_t v : s->of) of.push_back(v);
    if (const json::value* pv = r.if_contains("planes"); pv && pv->is_array())
        for (const auto& one : pv->as_array()) {
            const json::object& q = one.as_object();
            const int axis = int(num_in(q.at("axis")));
            const int64_t n = int64_t(num_in(q.at("n")));
            const bool wall = q.contains("wall") && q.at("wall").as_bool();
            const std::array<double, 2> lo{0, 0}, hi{s->box, s->box};
            std::vector<double> in(size_t(n * n), -1);
            json::array low;
            int64_t twice = 0;
            for (const auto& p : sh::cut(*s, wall ? sh::Edge::wall : sh::Edge::half, std::vector<bool>(s->size(), true), axis, num_in(q.at("position")),
                                         ex::rest_axes(axis), lo, hi, double(n), double(n))) {
                low.push_back(json::array{p.k, num_out(p.low[0]), num_out(p.low[1]), num_out(p.area)});
                for (int64_t y = 0; y < n; y++)
                    for (int64_t x = 0; x < n; x++)
                        if (sh::inside(p, double(x) + 0.5, double(y) + 0.5)) twice += in[size_t(y * n + x)] >= 0, in[size_t(y * n + x)] = double(p.k);
            }
            planes.push_back(json::object{{"in", nums_out(in)}, {"twice", twice}, {"pieces", low}});
        }
    return json::object{{"of", of}, {"level", nums_out(s->level)}, {"radius", nums_out(s->radius)}, {"whole", nums_out(s->whole)},
                        {"wall", nums_out(s->wall)}, {"around", nums_out(s->around)}, {"round", nums_out(s->round)}, {"planes", planes}};
}

json::value voids_one(const json::object& r) {
    try {
        if (const json::value* t = r.if_contains("table"); t && t->is_string()) return shapes_one(r, std::string(t->as_string()));
        const json::value* path = r.if_contains("catalogue");
        if (!path || !path->is_string()) return json::object{{"error", "no catalogue"}};
        ex::VoidCatalogue c = catalogue_of(std::string(path->as_string()));
        const auto times = nums_in(r.if_contains("times"));         // (each ellipsoid that many times as large)
        for (size_t k = 0; k < std::min(times.size(), c.size()); k++)
            for (double& x : c.drawn.M[k]) x *= times[k];
        json::array semi, ok, rr, shown_ell, shown, info_s, info_l, ell;
        for (size_t i = 0; i < c.size(); i++) {
            semi.push_back(nums_out(std::vector<double>(c.drawn.semi[i].begin(), c.drawn.semi[i].end())));
            ok.push_back(bool(c.drawn.ok[i]));
            rr.push_back(num_out(c.drawn.r[i]));
            shown_ell.push_back(bool(c.shown_ell[i]));
            shown.push_back(bool(c.shown[i]));
            info_s.push_back(json::value(ex::void_info(c, int64_t(i), true)));
            info_l.push_back(json::value(ex::void_info(c, int64_t(i), false)));
            ell.push_back(json::value(ex::ellipsoid_text(c, int64_t(i))));
        }
        json::array slices;
        if (const json::value* sl = r.if_contains("slices"); sl && sl->is_array())
            for (const auto& sv : sl->as_array()) {
                const json::object& s = sv.as_object();
                auto get = [&](const char* k, double d) {
                    const json::value* v = s.if_contains(k);
                    return v && !v->is_null() ? num_in(*v) : d;
                };
                const int axis = int(get("axis", 2));
                const auto lo = nums_in(s.if_contains("lo")), hi = nums_in(s.if_contains("hi"));
                const std::array<double, 2> lo2{lo.at(0), lo.at(1)}, hi2{hi.at(0), hi.at(1)};
                const auto rest = ex::rest_axes(axis);
                const double pos = get("position", 0), n0 = get("n0", 100), n1 = get("n1", 100), half = get("half", 0.5);
                const auto rows = ex::void_rows(c.shown_ell, c.drawn.r, get("rmin", 0), get("rmax", 0));
                const ex::Overlay ov = ex::void_overlay(ex::void_set(c, rows), axis, pos, rest, lo2, hi2, n0, n1, half, c.periodic);
                json::array rows_j, picks;
                for (int64_t k : rows) rows_j.push_back(k);
                if (const json::value* pv = s.if_contains("picks"); pv && pv->is_array())
                    for (const auto& p : pv->as_array()) {
                        const auto xy = nums_in(&p);
                        const auto k = ex::outline_pick(xy.at(0), xy.at(1), ov.ellipses, ov.marks, 3.0);
                        picks.push_back(k ? json::value(*k) : json::value(nullptr));
                    }
                json::value extrema = nullptr;
                const json::value* field = s.if_contains("field");
                if (auto e = ex::extrema_items(c, field && field->is_string() ? std::string(field->as_string()) : "", axis, pos, rest, lo2, hi2, n0, n1, half, c.periodic)) {
                    json::array regions;
                    for (const auto& r : e->regions) regions.push_back(json::array{num_out(r.x), num_out(r.y), num_out(r.rx), num_out(r.ry), r.k});
                    extrema = json::object{{"regions", regions}, {"points", marks_json(e->points)}};
                }
                slices.push_back(json::object{{"rows", rows_j}, {"ellipses", ellipses_json(ov.ellipses)}, {"marks", marks_json(ov.marks)},
                                              {"picks", picks}, {"extrema", extrema}});
            }
        json::array scale;
        if (const json::value* sv = r.if_contains("scale"); sv && sv->is_array())
            for (const auto& e : sv->as_array()) {
                const auto a = nums_in(&e);
                const auto out = ex::scale_ellipse(a.at(0), a.at(1), a.at(2), a.at(3), a.at(4));
                scale.push_back(nums_out(std::vector<double>(out.begin(), out.end())));
            }
        return json::object{{"semi", semi},       {"ok", ok},         {"r", rr},       {"shown_ell", shown_ell},
                            {"shown", shown},     {"info_short", info_s}, {"info", info_l}, {"ellipsoid", ell},
                            {"slices", slices},   {"scale", scale}};
    } catch (const std::exception& e) {
        return json::object{{"error", e.what()}};
    }
}

}  // namespace

// 'hires': the hi-res slices and slice stacks (explore_hires.h)
json::value hires_one(const std::vector<std::pair<std::string, std::shared_ptr<ex::OutputSet>>>& outs,
                      const json::object& r) {
    auto text = [&](const char* k) {
        const json::value* v = r.if_contains(k);
        return v && v->is_string() ? std::string(v->as_string()) : std::string();
    };
    auto flag = [&](const char* k) {
        const json::value* v = r.if_contains(k);
        return v && v->is_bool() && v->as_bool();
    };
    auto integer = [&](const char* k, int64_t d) {
        const json::value* v = r.if_contains(k);
        return v && v->is_number() ? int64_t(num_in(*v)) : d;
    };
    const std::string op = text("op");
    std::shared_ptr<const ex::OutputSet> o;
    for (const auto& [t, p] : outs)
        if (p->root == text("output")) o = p;
    auto geom = [](const ex::HiresGeom& g) {
        return json::object{{"axis", g.axis}, {"rest", json::array{g.rest[0], g.rest[1]}},
                            {"e0", json::array{g.e0[0], g.e0[1]}}, {"e1", json::array{g.e1[0], g.e1[1]}},
                            {"n0", g.n0}, {"n1", g.n1}, {"center", g.center}, {"factor", g.factor},
                            {"planes", g.planes}, {"slab", g.slab}, {"stack", g.stack}, {"slice", g.slice},
                            {"slices", g.slices}, {"nu", g.nu}, {"nv", g.nv}, {"cut", g.cut}, {"aspect", g.aspect()},
                            {"where", ex::hires_where(g)}, {"stem", ex::hires_stem(g)}};
    };
    auto plane_out = [&](const ex::HiresPlane& h) {
        json::object out{{"n0", h.plane.n0}, {"n1", h.plane.n1}, {"geom", geom(h.geom)}};
        const std::string path = text("out");
        if (!path.empty()) {
            std::ofstream f(path, std::ios::binary);
            f.write(reinterpret_cast<const char*>(h.plane.v.data()), std::streamsize(h.plane.v.size() * sizeof(double)));
        }
        return out;
    };
    std::vector<std::string> roots;
    if (const json::value* v = r.if_contains("roots"))
        for (const auto& x : v->as_array()) roots.emplace_back(x.as_string());
    try {
        if (op == "pts_list") {
            if (!o) return json::object{{"error", "no such output: " + text("output")}};
            json::array a;
            for (const auto& e : ex::find_pts_planes(*o))
                a.push_back(json::object{{"label", e.label}, {"sidecar", e.sidecar}, {"named", e.named}, {"stale", e.stale}});
            const auto pf = ex::pts_points_file(*o);
            return json::object{{"planes", a}, {"points_file", pf ? json::value(*pf) : json::value(nullptr)}};
        }
        if (op == "pts_plane") {
            if (!o) return json::object{{"error", "no such output: " + text("output")}};
            return plane_out(ex::pts_plane(*o, text("sidecar"), text("field"), text("component"), flag("central"),
                                           integer("max_side", ex::kHiresMaxSide)));
        }
        if (op == "stack_list") {
            if (!o) return json::object{{"error", "no such output: " + text("output")}};
            json::array a;
            for (const auto& [label, data] : ex::stack_entries(*o, roots)) a.push_back(json::array{label, data});
            return json::object{{"stacks", a}};
        }
        const std::string data = text("data");
        if (op == "stack_plane")
            return plane_out(ex::stack_plane(data, integer("k", 0), text("field"), text("component"),
                                             int(integer("axis", ex::stack_axis_of(data))),
                                             integer("max_side", ex::kHiresMaxSide)));
        if (op == "stack_range") {
            const json::value* c = r.if_contains("clip");
            const auto v = ex::stack_range(data, text("field"), text("component"), flag("log"),
                                           c ? num_in(*c) : 1.0, flag("symmetric"));
            return json::object{{"range", v ? json::value(json::array{v->first, v->second}) : json::value(nullptr)}};
        }
        if (op == "stack_pos") {
            const int a = int(integer("axis", ex::stack_axis_of(data)));
            const int64_t k = integer("k", 0);
            json::object out{{"axis_of", ex::stack_axis_of(data)}, {"cells", ex::stack_cells(data, a)},
                             {"position", ex::stack_position(data, k, a)}, {"fraction", ex::stack_fraction(data, k, a)}};
            if (const json::value* p = r.if_contains("pos")) out["index_at"] = ex::stack_index_at(data, num_in(*p), a);
            if (o) {
                out["grid_index"] = ex::stack_grid_index(*o, data, k, a);
                out["stack_index"] = ex::stack_index_for(*o, data, integer("index", 0), a);
            }
            return out;
        }
    } catch (const std::exception& e) {
        return json::object{{"error", e.what()}};
    }
    return json::object{{"error", "unknown op '" + op + "'"}};
}

// ---- 'keep-tessellation': a run's tessellation built ahead for Explore (KEEP_TESSELLATION), with a disk guard. The plan is
// the one the app's tessellation server makes for the output (its cache folder, split and compact copies), so the app's
// server finds it there and starts without building. Never fails the
// run: a reason it is not kept is printed instead. A run of 'lamina run ps' on 250,000 particles or more writes the compact copies itself
// ('--flat-mesh'): this step then finds them. The guard leaves kKeepFreeBytes (util.h) of the disk free
int keep_tessellation_tool(int argc, char** argv) {
    std::string root, data_root, cache;
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--root" && i + 1 < argc) data_root = argv[++i];
        else if (a == "--cache" && i + 1 < argc) cache = argv[++i];
        else if (root.empty()) root = a;
    }
    if (root.empty()) {
        std::cerr << "usage: lamina explore keep-tessellation OUTPUT_ROOT [--root DIR] [--cache DIR]" << std::endl;
        return 2;
    }
    std::shared_ptr<const ex::OutputSet> o;
    const std::string want = canonical_path(root);
    for (const auto& [t, p] : ex::find_outputs(data_root, {std::filesystem::path(root).parent_path().generic_string()}))
        if (canonical_path(p->root) == want) o = p;
    if (!o) o = ex::opened_output(root);
    if (!o) {
        std::cout << "  Tessellation not kept: no grids found at " << root << std::endl;
        return 0;
    }
    if (const std::string cells = ex::lattice_elements(*o); !cells.empty()) {      // (Explore's own is another one)
        std::cout << "  Tessellation not kept: made with " << (cells == "lattice-linear" ? "lattice" : cells == "smooth" ? "smooth" : "curved") << " cells" << std::endl;
        return 0;
    }
    ex::ServerInputs in;
    in.repo = Env::text("LAMINA_REPO", std::filesystem::path(self_exe_path()).parent_path().generic_string());
    in.ic_roots = ex::ic_search_roots(data_root);
    in.folders.chosen = cache;
    in.flat_mesh = Env::flag("LAMINA_FLAT_MESH", true);
    ex::ServerPlan plan = ex::server_plan(*o, in);
    if (const char* scratch = std::getenv("SCRATCH_DIR"); scratch && *scratch && plan.ok() && !ex::tess_state(plan).ready) {
        in.folders.scratch = scratch;            // (one Explore has made there: it finds it)
        if (ex::ServerPlan there = ex::server_plan(*o, in); ex::tess_state(there).ready) plan = std::move(there);
    }
    if (!plan.ok()) {
        std::cout << "  Tessellation not kept: "
                  << (plan.kw ? "initial conditions not found" : "snapshot not found") << std::endl;
        return 0;
    }
    const TessState st = ex::tess_state(plan);
    if (st.ready) {
        std::cout << "  Tessellation kept already: " << gb::disk(double(st.bytes)) << " in " << plan.cache_dir << std::endl;
        return 0;
    }
    // the disk guard: what the cache will hold must leave keep_free_bytes of the disk free
    const auto cost = server_cost(plan.kw->snapshot, plan.kw->phase_space);
    const double need = std::max(0.0, (cost ? ex::cache_need_gb(plan, *cost) * gb::kDisk : 0.0) - double(st.bytes));
    const std::string probe = nearest_folder(plan.cache_dir);
    std::error_code ec;
    const auto sp = std::filesystem::space(probe, ec);
    const double keep_free = keep_free_bytes(probe);
    if (!ec && sp.capacity > 0 && double(sp.available) - need < keep_free) {
        std::cout << "  Tessellation not kept: about " << gb::disk(need) << " in " << plan.cache_dir
                  << " would leave less than " << gb::disk(keep_free) << " free (" << gb::disk(double(sp.available)) << " free)" << std::endl;
        return 0;
    }
    std::cout << "  Building the tessellation for Explore: about " << gb::disk(need) << " in " << plan.cache_dir << std::endl;
    try {
        std::filesystem::create_directories(plan.cache_dir);
        const auto t0 = std::chrono::steady_clock::now();
        QueryServer s(plan.opts);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "  " << ex::loaded_text(s) << std::endl;
        s.close();
        ex::record_build(plan, st, seconds, times::own_peak_gb(true));
    } catch (const std::exception& e) {
        std::cout << "  Tessellation not kept: " << e.what() << std::endl;
        return 0;
    }
    const TessState after = ex::tess_state(plan);
    std::cout << "  Tessellation kept: " << gb::disk(double(after.bytes)) << " in " << plan.cache_dir
              << std::endl;
    return 0;
}

int run_explore(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << kUsage << std::endl;
        return 2;
    }
    const std::string what = argv[1];
    if (what == "-h" || what == "--help") {
        std::cout << kUsage << std::endl;
        return 0;
    }
    if (what == "fields") {
        json::array out;
        for (const auto& entry : ex::field_labels()) {
            const std::string &nm = entry.first, &lab = entry.second;
            const ex::Field* f = ex::field(nm);
            json::object c3, c2;
            out.push_back(json::object{{"name", nm},
                                       {"label", lab},
                                       {"help", ex::field_help(nm)},
                                       {"unit", ex::field_unit(nm)},
                                       {"suffix", f ? f->suffix : ""},
                                       {"ncomp3", ex::ncomp_of(nm, 3)},
                                       {"ncomp2", ex::ncomp_of(nm, 2)},
                                       {"components3", [&] {
                                            json::array a;
                                            for (auto& c : ex::components(nm, ex::ncomp_of(nm, 3), 3)) a.emplace_back(c);
                                            return a;
                                        }()},
                                       {"components2", [&] {
                                            json::array a;
                                            for (auto& c : ex::components(nm, ex::ncomp_of(nm, 2), 2)) a.emplace_back(c);
                                            return a;
                                        }()},
                                       {"diverging", ex::diverging_name(nm)},
                                       {"log", ex::log_default_name(nm)},
                                       {"colourbar", ex::colourbar_label(lab, nm, "x", true)}});
        }
        std::cout << py_json_dumps(out) << std::endl;
        return 0;
    }
    if (what == "view") {
        const std::string text{std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>()};
        const json::value req = parse_json(text);
        json::array out;
        for (const auto& r : req.as_array()) out.push_back(view_one(r.as_object()));
        std::cout << py_json_dumps(out) << std::endl;
        return 0;
    }
    if (what == "tess") {
        const std::string text{std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>()};
        const json::value req = parse_json(text);
        json::array out;
        for (const auto& r : req.as_array()) out.push_back(tess_one(r.as_object()));
        std::cout << py_json_dumps(out) << std::endl;
        return 0;
    }
    if (what == "view3d") return view3d_tool();
    if (what == "keep-tessellation") return keep_tessellation_tool(argc, argv);
    if (what == "tables") return explore_tables_tool(argc, argv);
    if (what == "nested") {
        const std::string text{std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>()};
        const json::value req = parse_json(text);
        json::array out;
        for (const auto& r : req.as_array()) out.push_back(nested_one(r.as_object()));
        std::cout << py_json_dumps(out) << std::endl;
        return 0;
    }
    if (what == "voids") {
        const std::string text{std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>()};
        const json::value req = parse_json(text);
        json::array out;
        for (const auto& r : req.as_array()) out.push_back(voids_one(r.as_object()));
        std::cout << py_json_dumps(out) << std::endl;
        return 0;
    }
    if (what != "outputs" && what != "slice" && what != "flow" && what != "zoom" && what != "server" &&
        what != "hires" && what != "volume") {
        std::cerr << kUsage << std::endl;
        return 2;
    }
    std::string root;
    std::vector<std::string> dirs;
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        if ((a == "--root" || a == "--dir") && i + 1 < argc) {
            (a == "--root" ? root : (dirs.emplace_back(), dirs.back())) = argv[++i];
        } else {
            std::cerr << kUsage << std::endl;
            return 2;
        }
    }
    json::array out;
    const auto outs = ex::find_outputs(root, dirs);
    if (what == "flow") {
        const std::string text{std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>()};
        const json::value req = parse_json(text);
        for (const auto& r : req.as_array()) out.push_back(flow_one(outs, r.as_object()));
        std::cout << py_json_dumps(out) << std::endl;
        return 0;
    }
    if (what == "server") {
        const std::string text{std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>()};
        const json::value req = parse_json(text);
        for (const auto& r : req.as_array()) out.push_back(server_one(outs, r.as_object()));
        std::cout << py_json_dumps(out) << std::endl;
        return 0;
    }
    if (what == "volume") return volume_tool(outs);
    if (what == "hires") {
        const std::string text{std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>()};
        const json::value req = parse_json(text);
        for (const auto& r : req.as_array()) out.push_back(hires_one(outs, r.as_object()));
        std::cout << py_json_dumps(out) << std::endl;
        return 0;
    }
    if (what == "zoom") {
        const std::string text{std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>()};
        const json::value req = parse_json(text);
        for (const auto& r : req.as_array()) out.push_back(zoom_one(outs, r.as_object()));
        std::cout << py_json_dumps(out) << std::endl;
        return 0;
    }
    if (what == "slice") {
        const std::string text{std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>()};
        const json::value req = parse_json(text);
        for (const auto& r : req.as_array()) out.push_back(slice_one(outs, r.as_object()));
        std::cout << py_json_dumps(out) << std::endl;
        return 0;
    }
    for (const auto& [title, o] : outs) out.push_back(output_json(title, *o));
    std::cout << py_json_dumps(out) << std::endl;
    return 0;
}

}  // namespace lamina
