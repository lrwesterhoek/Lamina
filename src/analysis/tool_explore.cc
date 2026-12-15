// lamina explore: the Explore tab's data side (explore_data.h) without the app, for scripts and for the tests that
// hold it to the launcher's python/gui/grids.py (tests/py_lamina_explore_data_test.py).
//   lamina explore outputs [--root DIR] [--dir DIR]...    every run with grids, and what each run's grids are
//   lamina explore fields                                 the field tables (labels, help, units, components)
//   lamina explore view < requests.json                   colours, ranges, smoothing and ticks of given values
//   lamina explore slice [--root DIR] [--dir DIR]... < requests.json   map planes and arrows of the runs found there
//   lamina explore voids < requests.json                  a void catalogue's outlines on given slices, picks, texts
#include <cmath>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "explore_contours.h"
#include "explore_flow.h"
#include "explore_data.h"
#include "explore_slice.h"
#include "explore_voids.h"
#include "explore_view.h"
#include "tools.h"
#include "util.h"

namespace lamina {

namespace {

namespace ex = explore;
namespace json = boost::json;

const char* kUsage =
    "usage: lamina explore outputs [--root DIR] [--dir DIR]... | lamina explore fields | lamina explore view\n"
    "       lamina explore slice|flow [--root DIR] [--dir DIR]... < requests.json | lamina explore voids < requests.json\n\n"
    "'outputs': every run with grids under the data root's TNG layout (DIR/SIM/snapdir_NNN/ or DIR/GROUP/SIM/\n"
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
    "streak), other (the other end's run), axis, rest, position, lo, hi (the window, Mpc), count, weighting (mass |\n"
    "volume), seeding (mass | area)} the flow lines over the slice: lines, arrowheads, per-point flow across the\n"
    "slice and speed (or offset from it), opacity bands; or the pieces they are made of.";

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
                        {"header_hubble", opt_num(o.header_hubble())},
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
    const json::value* ndv = r.if_contains("nodata");      // false: grids.py's rule (a log map's <= 0 at its floor)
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
                            {"labels", labels}, {"factor", m->factor}, {"plan", plan_json(m->plan)},
                            {"describe", ct::describe(&*m)}};
    }
    if (op == "void_search") {
        const json::value* fv = r.if_contains("free");
        const std::optional<double> free_gb = fv && !fv->is_null() ? std::optional<double>(num_in(*fv)) : std::nullopt;
        const double secs = ex::search_seconds(int64_t(get("n", 0)), get("sigma", 0));
        return json::array{num_out(secs), json::value(ex::duration_text(secs)),
                           ex::lamina_coarsening(int64_t(get("n", 0)), get("sigma", 0), free_gb)};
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

// one 'lamina explore flow' request; 'op' says which piece of flow.py it asks for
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
            const auto c = fl::cosmology(*o);
            json::object res{{"m", g->m}, {"d", g->d}, {"vmax", num_out(g->vmax)}, {"a", num_out(g->a)},
                             {"periodic", g->periodic}, {"source", g->source}, {"samples", nums_out(samples)},
                             {"cosmo", json::array{num_out(c.H0), num_out(c.Om), num_out(c.OL)}},
                             {"level", fl::flow_level(o->n)}};
            if (r.contains("values")) res["values"] = nums_out(std::vector<double>(g->v.begin(), g->v.end()));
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
        q.seeding = text("seeding", "mass");
        if (op == "mass_seeds") {
            const auto g = fl::flow_grid(o);
            const auto sd = fl::mass_seed_points(*g, q.axis, q.position, q.rest, q.lo, q.hi, q.count,
                                                 uint64_t(num("seed", 0)));
            return json::object{{"seeds", lines_out({fl::Line(sd.begin(), sd.end())})[0]}};
        }
        if (op == "steps") {
            std::vector<std::shared_ptr<const fl::FlowGrid>> grids;
            for (const auto& b : fl::between(q.chain, num("z0", 0), num("z1", 0))) grids.push_back(fl::flow_grid(b));
            const fl::Flow flow(grids, fl::cosmology(*o));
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
        if (res.z_other) out["z_other"] = num_out(*res.z_other);
        if (res.moved) out["moved"] = num_out(*res.moved);
        if (res.out_of_plane) out["out_of_plane"] = num_out(*res.out_of_plane);
        return out;
    } catch (const std::exception& e) {
        return json::object{{"error", e.what()}};
    }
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
    try {
        if (r.contains("why")) {        // the 3D smoothing's answers, and how quick the plane is
            std::vector<int> levels;
            for (double v : nums_in(r.if_contains("levels"))) levels.push_back(int(v));
            const auto pv = ex::preview_output(o, name, grad, levels);
            return json::object{
                {"kind", ex::smooth3d_kind(*o, name, grad)},
                {"why", ex::smooth3d_why(*o, name, grad)},
                {"need", o->has(name) ? json::value(ex::smooth3d_need(*o, name)) : json::value(nullptr)},
                {"kept", ex::smoothed3d_kept(*o, name, comp, sigma)},
                {"ready", ex::plane_ready(*o, name, axis, index.value_or(o->n / 2), grad,
                                          int64_t(num("min_bytes").value_or(double(ex::kPreviewMinBytes))))},
                {"preview", pv ? json::value(pv->root) : json::value(nullptr)},
                {"preview_level", pv ? json::value(pv->level) : json::value(nullptr)}};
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
        if (thick > 1 || num("match")) {                // a slab, or a finer output averaged onto coarser cells
            ex::Plane p = num("match") ? ex::matched_plane(*o, int64_t(*num("match")), name, axis,
                                                           index.value_or(o->n / 2), comp, grad)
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
    } catch (const std::exception& e) {
        return json::object{{"error", e.what()}};
    }
}

json::array circles_json(const std::vector<ex::Circle>& v, bool mpc = false) {   // mpc: (u, v, r, k)
    json::array a;
    for (const auto& c : v)
        a.push_back(mpc ? json::array{num_out(c.x), num_out(c.y), num_out(c.rx), c.k}
                        : json::array{num_out(c.x), num_out(c.y), num_out(c.rx), num_out(c.ry), c.k});
    return a;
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
json::object overlay_json(const ex::Overlay& o, bool mpc = false) {
    return json::object{{"circles", circles_json(o.circles, mpc)},
                        {"dashed", circles_json(o.dashed, mpc)},
                        {"ellipses", ellipses_json(o.ellipses)},
                        {"marks", marks_json(o.marks)}};
}

json::value voids_one(const json::object& r) {
    try {
        const json::value* path = r.if_contains("catalogue");
        if (!path || !path->is_string()) return json::object{{"error", "no catalogue"}};
        std::string text = read_text(std::string(path->as_string()));
        const size_t nl = text.find_last_not_of("\n");      // the last line: the JSON
        text = text.substr(0, nl == std::string::npos ? 0 : nl + 1);
        text = text.substr(text.rfind('\n') == std::string::npos ? 0 : text.rfind('\n') + 1);
        const ex::VoidCatalogue c = ex::read_catalogue(parse_json(text).as_object());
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
                auto text_of = [&](const char* k, const char* d) {
                    const json::value* v = s.if_contains(k);
                    return v && v->is_string() ? std::string(v->as_string()) : std::string(d);
                };
                const int axis = int(get("axis", 2));
                const auto lo = nums_in(s.if_contains("lo")), hi = nums_in(s.if_contains("hi"));
                const std::array<double, 2> lo2{lo.at(0), lo.at(1)}, hi2{hi.at(0), hi.at(1)};
                const auto rest = ex::rest_axes(axis);
                const double pos = get("position", 0), n0 = get("n0", 100), n1 = get("n1", 100), half = get("half", 0.5);
                const std::string shape = text_of("shape", "ellipsoid");
                const std::string radius = text_of("radius", shape == "ellipsoid" ? "_r_ell" : "_r_v");
                const auto rows = ex::void_rows(c, radius, get("rmin", 0), get("rmax", 0));
                const json::value* dv = s.if_contains("dashed");
                const ex::VoidSet set = ex::void_set(c, rows, shape, dv && dv->is_bool() && dv->as_bool());
                const ex::Overlay ov = ex::void_overlay(&set, axis, pos, rest, lo2, hi2, n0, n1, half, set.periodic);
                const ex::Overlay om = ex::void_overlay_mpc(&set, axis, pos, rest, lo2, hi2, half, set.periodic);
                json::array rows_j, picks;
                for (int64_t k : rows) rows_j.push_back(k);
                if (const json::value* pv = s.if_contains("picks"); pv && pv->is_array())
                    for (const auto& p : pv->as_array()) {
                        const auto xy = nums_in(&p);
                        std::vector<ex::Circle> outl = ov.circles;
                        outl.insert(outl.end(), ov.dashed.begin(), ov.dashed.end());
                        const auto k = ex::outline_pick(xy.at(0), xy.at(1), outl, ov.ellipses, ov.marks, 3.0);
                        const auto k2 = ex::void_at(ov.circles, xy.at(0), xy.at(1));
                        picks.push_back(json::array{k ? json::value(*k) : json::value(nullptr),
                                                    k2 ? json::value(*k2) : json::value(nullptr)});
                    }
                json::value extrema = nullptr;
                if (auto e = ex::extrema_items(c, text_of("field", ""), axis, pos, rest, lo2, hi2, n0, n1, half,
                                               set.periodic))
                    extrema = json::object{{"regions", circles_json(e->regions)}, {"points", marks_json(e->points)}};
                json::array reach;
                for (const auto& v : set.reach) reach.push_back(nums_out(std::vector<double>(v.begin(), v.end())));
                slices.push_back(json::object{{"rows", rows_j}, {"overlay", overlay_json(ov)}, {"mpc", overlay_json(om, true)},
                                              {"picks", picks}, {"extrema", extrema}, {"reach", reach}});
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
        for (const auto& [nm, lab] : ex::field_labels()) {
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
    if (what == "voids") {
        const std::string text{std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>()};
        const json::value req = parse_json(text);
        json::array out;
        for (const auto& r : req.as_array()) out.push_back(voids_one(r.as_object()));
        std::cout << py_json_dumps(out) << std::endl;
        return 0;
    }
    if (what != "outputs" && what != "slice" && what != "flow") {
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
