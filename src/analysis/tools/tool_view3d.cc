// lamina explore view3d < requests.json: the 3D view's camera and outline maths (view3d.h) on given numbers, for
// tests/py_lamina_view3d_test.py.
//   each request {op, cam {target, scale, yaw, pitch, width, height, perspective, bounds [lo, hi]}, ...}
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include <fstream>
#include <memory>

#include "../explore/explore_data.h"
#include "../explore/presets3d.h"
#include "tools.h"
#include "../base/util.h"
#include "../explore/view3d.h"
#include "../explore/volume3d.h"

namespace lamina {

namespace {

namespace json = boost::json;
namespace v3 = view3d;
namespace vol = explore::vol;

double num(const json::value& v) {
    if (v.is_double()) return v.as_double();
    if (v.is_int64()) return double(v.as_int64());
    if (v.is_uint64()) return double(v.as_uint64());
    if (v.is_string()) return std::stod(std::string(v.as_string()));     // "nan", "inf"
    return NAN;
}
json::value out_num(double v) {
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
    return v;
}
v3::V3 vec3(const json::value& v) {
    const auto& a = v.as_array();
    return {num(a[0]), num(a[1]), num(a[2])};
}
v3::V2 vec2(const json::value& v) {
    const auto& a = v.as_array();
    return {num(a[0]), num(a[1])};
}
v3::M3 mat3(const json::value& v) {
    const auto& a = v.as_array();
    return {vec3(a[0]), vec3(a[1]), vec3(a[2])};
}
std::vector<v3::V3> vecs3(const json::value& v) {
    std::vector<v3::V3> out;
    for (const auto& e : v.as_array()) out.push_back(vec3(e));
    return out;
}
std::vector<v3::M3> mats3(const json::value& v) {
    std::vector<v3::M3> out;
    for (const auto& e : v.as_array()) out.push_back(mat3(e));
    return out;
}
template <size_t N>
json::array arr(const std::array<double, N>& a) {
    json::array o;
    for (double v : a) o.push_back(out_num(v));
    return o;
}
json::array arr_m3(const v3::M3& m) {
    json::array o;
    for (const auto& r : m) o.push_back(arr(r));
    return o;
}
json::value ellipse(const v3::Ellipse& e) { return json::object{{"x", arr(e.x)}, {"u", arr(e.u)}, {"v", arr(e.v)}}; }

v3::Camera camera(const json::object& c) {
    v3::Camera cam;
    if (const auto* t = c.if_contains("target")) cam.target = vec3(*t);
    if (const auto* t = c.if_contains("scale")) cam.scale = num(*t);
    if (const auto* t = c.if_contains("yaw")) cam.yaw = num(*t);
    if (const auto* t = c.if_contains("pitch")) cam.pitch = num(*t);
    if (const auto* t = c.if_contains("width")) cam.width = int(num(*t));
    if (const auto* t = c.if_contains("height")) cam.height = int(num(*t));
    if (const auto* t = c.if_contains("perspective")) cam.perspective = t->as_bool();
    if (const auto* t = c.if_contains("bounds"); t && t->is_array())
        cam.bounds = std::pair<v3::V3, v3::V3>{vec3(t->as_array()[0]), vec3(t->as_array()[1])};
    return cam;
}
json::object cam_json(const v3::Camera& c) {
    return {{"target", arr(c.target)}, {"scale", out_num(c.scale)}, {"yaw", out_num(c.yaw)}, {"pitch", out_num(c.pitch)}};
}

json::value one(const json::object& r) {
    const std::string op(r.at("op").as_string());
    v3::Camera cam = r.contains("cam") ? camera(r.at("cam").as_object()) : v3::Camera{};
    auto at = [&](const char* k) -> const json::value& { return r.at(k); };
    if (op == "rotation") return arr_m3(v3::rotation(num(at("yaw")), num(at("pitch"))));
    if (op == "matrix") {
        json::array o;
        for (const auto& row : cam.matrix()) o.push_back(arr(row));
        return o;
    }
    if (op == "project") {
        json::array xy, dep;
        for (const auto& p : vecs3(at("points"))) {
            const auto [s, d] = cam.project(p);
            xy.push_back(arr(s)), dep.push_back(out_num(d));
        }
        return json::object{{"xy", xy}, {"depth", dep}, {"eye", arr(cam.eye())}, {"distance", out_num(cam.distance())}};
    }
    if (op == "facing") return cam.facing(int(num(at("axis"))), num(at("pos")));
    if (op == "unproject") return arr(cam.unproject(num(at("x")), num(at("y"))));
    if (op == "moves") {                     // a list of turn / pan / zoom / fit steps; the camera after each
        json::array o;
        for (const auto& s : at("steps").as_array()) {
            const auto& m = s.as_object();
            const std::string k(m.at("do").as_string());
            if (k == "turn") cam.turn(num(m.at("dx")), num(m.at("dy")));
            else if (k == "pan") cam.pan(num(m.at("dx")), num(m.at("dy")));
            else if (k == "zoom") {
                std::optional<double> x, y;
                if (m.contains("x")) x = num(m.at("x")), y = num(m.at("y"));
                cam.zoom(num(m.at("factor")), x, y);
            } else if (k == "fit") cam.fit(vec3(m.at("lo")), vec3(m.at("hi")));
            o.push_back(cam_json(cam));
        }
        return o;
    }
    if (op == "hidden") {
        json::array o;
        for (int i : v3::hidden_edges(cam, vec3(at("lo")), vec3(at("hi")))) o.push_back(i);
        return o;
    }
    if (op == "segment") {
        const auto s = v3::segment_on_screen(cam, vec3(at("a")), vec3(at("b")));
        if (!s) return nullptr;
        return json::array{arr(s->first), arr(s->second)};
    }
    auto quads = [&] {
        std::array<bool, 3> shown{true, true, true};
        if (r.contains("shown"))
            for (int k = 0; k < 3; k++) shown[size_t(k)] = r.at("shown").as_array()[size_t(k)].as_bool();
        return v3::plane_quads(vec3(at("lo")), vec3(at("hi")), vec3(at("pos")), shown);
    };
    if (op == "quads") {
        json::array o;
        for (const auto& q : quads()) {
            json::array cs;
            for (const auto& c : q.corners) cs.push_back(arr(c));
            o.push_back(json::object{{"axis", q.axis}, {"corners", cs}, {"u", arr(q.u)}, {"v", arr(q.v)}});
        }
        return o;
    }
    if (op == "order") {
        json::array o;
        for (const auto& p : v3::paint_order(quads(), vecs3(at("centres")), cam, vec3(at("pos")), vec3(at("lo")), vec3(at("hi"))))
            o.push_back(json::array{p.sphere ? "sphere" : "quad", p.index});
        return o;
    }
    const int width = r.contains("w") ? int(num(at("w"))) : 0, height = r.contains("h") ? int(num(at("h"))) : 0;
    if (op == "texture_map")
        return arr(v3::texture_map(int(num(at("axis"))), num(at("pos")), vec2(at("lo2")), vec2(at("hi2")), width, height, cam));
    if (op == "texture_transform")
        return arr(v3::texture_transform(int(num(at("axis"))), num(at("pos")), vec2(at("lo2")), vec2(at("hi2")), width,
                                         height, cam));
    if (op == "plane_transform")
        return arr(v3::plane_transform(cam, vec3(at("origin")), vec3(at("ex")), vec3(at("ey"))));
    auto t9 = [&] {
        v3::T9 t{};
        const auto& a = at("T").as_array();
        for (size_t i = 0; i < 9; i++) t[i] = num(a[i]);
        return t;
    };
    if (op == "texture_rect") {
        v3::Quad q;
        q.u = vec2(at("u")), q.v = vec2(at("v"));
        return arr(v3::texture_rect(q, vec2(at("lo2")), vec2(at("hi2")), width, height));
    }
    if (op == "segments") {
        std::vector<std::array<v3::V2, 2>> segs;
        for (const auto& s : at("segs").as_array()) segs.push_back({vec2(s.as_array()[0]), vec2(s.as_array()[1])});
        json::array o;
        for (const auto& s : v3::segments_on_screen(segs, t9(), num(at("w")), num(at("h"))))
            o.push_back(json::array{arr(s[0]), arr(s[1])});
        return o;
    }
    if (op == "polygon") {
        const auto& a = at("rect").as_array();
        json::array o;
        for (const auto& p : v3::screen_polygon(t9(), {num(a[0]), num(a[1]), num(a[2]), num(a[3])}, num(at("w")), num(at("h"))))
            o.push_back(arr(p));
        return o;
    }
    if (op == "matrices") {                  // sphere and ellipsoid matrices
        json::array o;
        if (r.contains("radii"))
            for (const auto& v : at("radii").as_array()) o.push_back(arr_m3(v3::sphere_matrix(num(v))));
        else
            for (size_t i = 0; i < at("semi").as_array().size(); i++)
                o.push_back(arr_m3(v3::ellipsoid_matrix(vec3(at("semi").as_array()[i]), mat3(at("dirs").as_array()[i]))));
        return o;
    }
    if (op == "outlines") {
        const auto cs = vecs3(at("centres"));
        const auto Ms = mats3(at("M"));
        json::array o;
        for (size_t i = 0; i < cs.size(); i++) o.push_back(ellipse(v3::outline_ellipse(cam, cs[i], Ms[i])));
        return o;
    }
    if (op == "section_axes") {
        const auto As = vecs3(at("A")), Bs = vecs3(at("B"));
        json::array o;
        for (size_t i = 0; i < As.size(); i++) {
            const auto [u, v] = v3::section_axes(cam, As[i], Bs[i]);
            o.push_back(json::object{{"u", arr(u)}, {"v", arr(v)}});
        }
        return o;
    }
    if (op == "arcs") {
        const auto cs = vecs3(at("centres")), As = vecs3(at("A")), Bs = vecs3(at("B"));
        json::array o;
        for (size_t i = 0; i < cs.size(); i++) {
            const auto a = v3::section_arc(cam, cs[i], As[i], Bs[i]);
            o.push_back(json::object{{"x", arr(a.e.x)}, {"u", arr(a.e.u)}, {"v", arr(a.e.v)}, {"start", out_num(a.start)},
                                     {"span", out_num(a.span)}});
        }
        return o;
    }
    if (op == "section_points") {
        const auto [near, far] = v3::section_points(cam, vec3(at("centre")), vec3(at("A")), vec3(at("B")),
                                                    r.contains("n") ? int(num(at("n"))) : 48);
        json::array a, b;
        for (const auto& p : near) a.push_back(arr(p));
        for (const auto& p : far) b.push_back(arr(p));
        return json::object{{"near", a}, {"far", b}};
    }
    if (op == "outline_at") {
        std::vector<v3::Outline> os;
        for (const auto& e : at("outlines").as_array()) {
            const auto& a = e.as_array();
            os.push_back({num(a[0]), num(a[1]), vec2(a[2]), vec2(a[3]), int(num(a[4]))});
        }
        const auto k = v3::outline_at(os, num(at("x")), num(at("y")));
        return k ? json::value(*k) : json::value(nullptr);
    }
    auto cuts_json = [](const std::vector<v3::Cut>& cuts) {
        json::array o;
        for (const auto& c : cuts)
            o.push_back(json::array{out_num(c.x), out_num(c.y), json::array{arr(c.L[0]), arr(c.L[1])}, c.row});
        return o;
    };
    if (op == "plane_cuts")
        return cuts_json(v3::plane_cuts(vecs3(at("centres")), mats3(at("M")), num(at("box")), int(num(at("axis"))),
                                        num(at("pos")), vec2(at("lo2")), vec2(at("hi2")), width, height,
                                        !r.contains("periodic") || at("periodic").as_bool()));
    if (op == "cut_images") {
        std::vector<v3::Cut> cuts;
        for (const auto& e : at("cuts").as_array()) {
            const auto& a = e.as_array();
            const auto& L = a[2].as_array();
            cuts.push_back({num(a[0]), num(a[1]), {vec2(L[0]), vec2(L[1])}, int(num(a[3]))});
        }
        json::array o;
        for (const auto& e : v3::cut_images(t9(), cuts)) o.push_back(e ? ellipse(*e) : json::value(nullptr));
        return o;
    }
    if (op == "nearest") {
        json::array o;
        for (const auto& c : v3::nearest_images(vecs3(at("centres")), vec3(at("ref")), num(at("box")))) o.push_back(arr(c));
        return o;
    }
    if (op == "in_window") {
        std::vector<double> radii;
        for (const auto& v : at("radii").as_array()) radii.push_back(num(v));
        json::array o;
        for (bool b : v3::in_window(vecs3(at("centres")), radii, vec3(at("lo")), vec3(at("hi")))) o.push_back(b);
        return o;
    }
    if (op == "close_up") {
        const auto [lo, hi] = v3::close_up_window(vec3(at("centre")), num(at("radius")), num(at("cell")), num(at("box")),
                                                  r.contains("reach") ? num(at("reach")) : 0.0);
        return json::array{arr(lo), arr(hi)};
    }
    if (op == "cell_window") {
        const auto w = v3::cell_window(vec3(at("lo")), vec3(at("hi")), vec3(at("origin")), vec3(at("cell")),
                                       int64_t(num(at("n"))));
        json::array idx;
        for (const auto& a : w.idx) {
            json::array b;
            for (int64_t i : a) b.push_back(i);
            idx.push_back(b);
        }
        return json::object{{"idx", idx}, {"lo", arr(w.lo)}, {"hi", arr(w.hi)}};
    }
    if (op == "plane_position")
        return out_num(v3::plane_position(int64_t(num(at("index"))), num(at("origin")), num(at("cell")), num(at("lo")),
                                          num(at("hi")), num(at("box"))));
    if (op == "stride") return v3::stride_for(int64_t(num(at("n0"))), int64_t(num(at("n1"))));
    throw std::runtime_error("unknown op " + op);
}


// a preset of the 3D view (presets3d.h) as the CPU draws it: {id, output, lo, hi, detail, [smoothing, voids [[x, y, z, r]],
// row, ics], shapes (a path: .corners, .tri, .lines, .balls written there, scene3d.h's records), volume (a path: its levels,
// uint8), cam, width, height, back [r, g, b], fit (the margin: the camera fitted to the window), quick, layers, out}
template <class W>
json::value preset_picture(const json::object& r, const std::shared_ptr<const explore::OutputSet>& o, const W& write) {
    namespace ps = explore::presets;
    const ps::Request q = ps::request_of(r, o);
    if (const std::string why = ps::why_not(q.id, o, q.ics, q.ic_roots); !why.empty()) return json::object{{"why", why}};
    if (r.contains("inside")) {                  // which void it opens, and the window around it
        const auto g = ps::inside(q.table, *o, *q.voids, q.row);
        return json::object{{"row", g.row}, {"lo", arr(g.lo)}, {"hi", arr(g.hi)}};
    }
    const auto b = ps::build(q);
    json::object res{{"field", b->field}, {"head", b->head}, {"note", b->note}, {"smoothing", out_num(b->smoothing)}, {"range", json::array{b->look.lo, b->look.hi}}};
    json::array key;
    for (const auto& m : b->key) key.push_back(json::object{{"rgb", json::array{m.rgb[0], m.rgb[1], m.rgb[2]}}, {"text", m.text}});
    res["key"] = key;
    if (b->bar) {
        json::array ticks, colours;
        for (const auto& [at, text] : b->bar->ticks) ticks.push_back(json::array{at, text});
        for (const auto& c : b->bar->colours) colours.push_back(json::array{c[0], c[1], c[2]});
        res["bar"] = json::object{{"label", b->bar->label}, {"lo", b->bar->lo}, {"hi", b->bar->hi}, {"log", b->bar->log}, {"ticks", ticks}, {"colours", colours}};
    }
    if (b->cluster >= 0) res["clusters"] = json::value_from(b->clusters), res["cluster"] = b->cluster, res["subject"] = b->subject;
    if (b->scene)
        res["scene"] = json::object{{"triangles", b->scene->mesh.triangles()}, {"quick", b->scene->quick.triangles()},
                                    {"lines", b->scene->lines.size()}, {"balls", b->scene->balls.size()}};
    if (r.contains("shapes") && b->scene) {
        const std::string to(r.at("shapes").as_string());
        const auto& s = *b->scene;
        write(to + ".corners", s.mesh.corners.data(), s.mesh.corners.size() * sizeof(s.mesh.corners[0]));
        write(to + ".tri", s.mesh.tri.data(), s.mesh.tri.size() * 4);
        write(to + ".lines", s.lines.data(), s.lines.size() * sizeof(s.lines[0]));
        write(to + ".balls", s.balls.data(), s.balls.size() * sizeof(s.balls[0]));
        res["window"] = json::array{json::array{s.lo[0], s.lo[1], s.lo[2]}, json::array{s.hi[0], s.hi[1], s.hi[2]}};
    }
    if (r.contains("volume")) {
        write(std::string(r.at("volume").as_string()), b->volume->q->data(), b->volume->q->size());
        json::array levels;
        for (double v : b->volume->levels) levels.push_back(out_num(v));
        res["levels"] = levels, res["shape"] = json::array{b->volume->shape[0], b->volume->shape[1], b->volume->shape[2]};
    }
    if (!r.contains("cam")) return res;
    v3::Camera cam = camera(r.at("cam").as_object());
    const bool finds = ps::find(q.id)->of == ps::Of::cluster;       // (its own window)
    if (r.contains("fit")) cam.fit(finds ? b->volume->lo : q.lo, finds ? b->volume->hi : q.hi, num(r.at("fit")));
    const int w = int(num(r.at("width"))), h = int(num(r.at("height")));
    std::array<float, 3> back{0, 0, 0};
    if (const auto* v = r.if_contains("back")) back = {float(num(v->as_array()[0])), float(num(v->as_array()[1])), float(num(v->as_array()[2]))};
    const vol::Prepared& p = *b->volume;
    const auto table = vol::march_table(p.levels, b->look.lo, b->look.hi, b->look.opacity, b->look.colours, false, b->look.gamma);
    std::array<int64_t, 3> nb{};
    const auto occ = vol::occupancy(p.q->data(), p.shape, nb);
    const bool masked = std::find(p.q->begin(), p.q->end(), uint8_t(0)) != p.q->end();
    const auto mp = vol::march_params(cam, p.lo, p.hi, p.shape, w, h, table, masked, b->look.shade);
    const explore::scene::Volume volume{p.q->data(), &occ, &table};
    const auto view = explore::scene::view_of(cam, *b->scene, w, h, back);
    const auto img = explore::scene::draw_cpu(*b->scene, volume, mp, view, w, h, r.contains("quick") && r.at("quick").as_bool(),
                                              r.contains("layers") ? int(num(r.at("layers"))) : 0);
    write(std::string(r.at("out").as_string()), img.data(), img.size() * 4);
    return res;
}

json::value volume_one(const std::vector<std::pair<std::string, std::shared_ptr<explore::OutputSet>>>& outs,
                       const json::object& r) {
    const std::string op(r.at("op").as_string());
    auto at = [&](const char* k) -> const json::value& { return r.at(k); };
    auto text = [&](const char* k, const std::string& d = "") {
        const json::value* v = r.if_contains(k);
        return v && v->is_string() ? std::string(v->as_string()) : d;
    };
    auto flag = [&](const char* k) {
        const json::value* v = r.if_contains(k);
        return v && v->is_bool() && v->as_bool();
    };
    auto write = [&](const std::string& path, const void* data, size_t bytes) {
        std::ofstream f(path, std::ios::binary);
        f.write(static_cast<const char*>(data), std::streamsize(bytes));
        if (!f) throw std::runtime_error("cannot write " + path);
    };
    if (op == "edges") {
        json::array o;
        for (int64_t e : vol::block_edges(int64_t(num(at("count"))), int64_t(num(at("m"))))) o.push_back(e);
        return o;
    }
    if (op == "transfer") {
        std::vector<double> levels;
        for (const auto& v : at("levels").as_array()) levels.push_back(num(v));
        std::vector<std::array<uint8_t, 3>> cols;
        for (const auto& c : at("colours").as_array())
            cols.push_back({uint8_t(num(c.as_array()[0])), uint8_t(num(c.as_array()[1])), uint8_t(num(c.as_array()[2]))});
        std::vector<vol::Shell> shells;
        if (const auto* sh = r.if_contains("shells"); sh && sh->is_array())
            for (const auto& e : sh->as_array()) {
                const auto& a = e.as_array();
                shells.push_back({num(a[0]), int(num(a[1])), int(num(a[2])), int(num(a[3])), num(a[4]), num(a[5])});
            }
        const auto lut = vol::transfer(levels, num(at("lo")), num(at("hi")), num(at("opacity")), num(at("exponent")), cols,
                                       flag("symmetric"), r.contains("gamma") ? num(at("gamma")) : vol::kDefaultGamma, shells);
        json::array o;
        for (const auto& e : lut) o.push_back(json::array{e[0], e[1], e[2], e[3]});
        const auto [c0, c1] = vol::clear_levels(lut);
        return json::object{{"lut", o}, {"clear", json::array{c0, c1}}};
    }
    if (op == "plan") {
        const v3::Camera cam = camera(at("cam").as_object());
        std::array<int64_t, 3> shape{};
        for (int k = 0; k < 3; k++) shape[size_t(k)] = int64_t(num(at("shape").as_array()[size_t(k)]));
        const auto plan = vol::slice_plan(cam, vec3(at("lo")), vec3(at("hi")), shape);
        json::array parts;
        for (const auto& p : plan.parts) {
            json::array order, T;
            for (int64_t i : p.order) order.push_back(i);
            for (const auto& t : p.transforms) T.push_back(arr(t));
            json::object po{{"axis", p.axis}, {"sign", p.sign}, {"order", order}, {"transforms", T},
                            {"size", json::array{p.size[0], p.size[1]}}};
            if (p.first) po["first"] = json::array{p.first->first, out_num(p.first->second)};
            else po["first"] = nullptr;
            parts.push_back(po);
        }
        json::array ids;
        if (r.contains("ids"))
            for (int8_t v : vol::part_ids(plan, int(num(at("ids").as_array()[0])), int(num(at("ids").as_array()[1])))) ids.push_back(v);
        const auto g = vol::geometry(cam, vec3(at("lo")), vec3(at("hi")), shape);
        return json::object{{"axis", plan.axis}, {"exponent", out_num(plan.exponent)}, {"parts", parts}, {"ids", ids},
                            {"geometry", json::object{{"q0", arr(g.q0)}, {"qx", arr(g.qx)}, {"qy", arr(g.qy)},
                                                      {"eye", arr(g.eye)}, {"dir", arr(g.dir)}}}};
    }
    if (op == "march") {                     // the CPU's ray-march (raymarch_cpu) of a level cube in a file
        std::array<int64_t, 3> shape{};
        for (int k = 0; k < 3; k++) shape[size_t(k)] = int64_t(num(at("shape").as_array()[size_t(k)]));
        const size_t n = size_t(shape[0] * shape[1] * shape[2]);
        std::vector<uint8_t> q(n);
        {
            std::ifstream f(text("q"), std::ios::binary);
            f.read(reinterpret_cast<char*>(q.data()), std::streamsize(n));
            if (!f) throw std::runtime_error("cannot read " + text("q"));
        }
        std::vector<double> levels;
        for (const auto& v : at("levels").as_array()) levels.push_back(num(v));
        std::vector<std::array<uint8_t, 3>> cols;
        for (const auto& c : at("colours").as_array())
            cols.push_back({uint8_t(num(c.as_array()[0])), uint8_t(num(c.as_array()[1])), uint8_t(num(c.as_array()[2]))});
        const auto table = vol::march_table(levels, num(at("range").as_array()[0]), num(at("range").as_array()[1]),
                                            num(at("opacity")), cols, flag("symmetric"));
        std::array<int64_t, 3> nb{};
        const auto occ = vol::occupancy(q.data(), shape, nb);
        const bool masked = std::find(q.begin(), q.end(), uint8_t(0)) != q.end();
        const v3::Camera cam = camera(at("cam").as_object());
        const int w = int(num(at("width"))), h = int(num(at("height")));
        vol::Surfaces sf;                    // {surfaces: [{level, rgb, alpha}], region: {blocks, nb, f}}
        sf.full_shape = shape;
        if (const auto* sv = r.if_contains("surfaces"))
            for (const auto& e : sv->as_array()) {
                const auto& o = e.as_object();
                vol::Surface S;
                S.level = float(num(o.at("level")));
                for (int k = 0; k < 3; k++) S.rgb[k] = float(num(o.at("rgb").as_array()[size_t(k)]));
                S.alpha = float(num(o.at("alpha")));
                sf.list.push_back(S);
            }
        if (const auto* rv = r.if_contains("region")) {
            const auto& o = rv->as_object();
            for (const auto& b : o.at("blocks").as_array()) sf.region.push_back(uint8_t(num(b) != 0));
            for (int k = 0; k < 3; k++) sf.region_nb[size_t(k)] = int64_t(num(o.at("nb").as_array()[size_t(k)]));
            sf.region_f = num(o.at("f"));
        }
        const auto mp = vol::march_params(cam, vec3(at("lo")), vec3(at("hi")), shape, w, h, table, masked, flag("shade"),
                                          flag("jitter"), &sf);
        const auto img = vol::raymarch_cpu(q.data(), occ, table, mp, w, h, nullptr, &sf.region);
        write(text("out"), img.data(), img.size() * 4);
        return json::object{{"step", out_num(mp.step)}, {"k", out_num(mp.k)}, {"masked", masked},
                            {"clear", json::array{table.c0, table.c1}}, {"cell", arr(mp.cell)}};
    }
    std::shared_ptr<const explore::OutputSet> o;
    for (const auto& [t, p] : outs)
        if (p->root == text("output")) o = p;
    if (!o) throw std::runtime_error("no output " + text("output"));
    const std::string name = text("name", "density"), comp = text("component");
    const auto lo = vec3(at("lo")), hi = vec3(at("hi"));
    const int detail = int(num(at("detail")));
    const std::string grad = text("gradient", "stored");
    if (op == "average") {
        const auto c = vol::coarse_for_volume(o, name, lo, hi, detail);
        const auto a = vol::average_window(o, name, comp, lo, hi, detail, nullptr, grad);
        write(text("out"), a.values, size_t(a.size()) * 4);
        return json::object{{"shape", json::array{a.shape[0], a.shape[1], a.shape[2]}}, {"lo", arr(a.lo)}, {"hi", arr(a.hi)},
                            {"cells", json::array{a.cells[0], a.cells[1], a.cells[2]}}, {"keyed", !a.key.empty()},
                            {"coarse", c ? json::value(c->n) : json::value(nullptr)},
                            {"window", json::array{a.shape[0], a.shape[1], a.shape[2]}}};
    }
    if (op == "preset") return preset_picture(r, o, write);
    const bool log = flag("log");
    const auto avg = vol::average_window(o, name, comp, lo, hi, detail, nullptr, grad);
    const auto p = vol::prepare(avg, log);
    if (op == "prepare") {
        write(text("out"), p->q->data(), p->q->size());
        if (p->coarse) write(text("out") + ".coarse", p->coarse->data(), p->coarse->size());
        json::array counts, levels, slopes;
        for (int64_t c : p->counts) counts.push_back(c);
        for (double v : p->levels) levels.push_back(out_num(v));
        for (double v : vol::level_slopes(*p)) slopes.push_back(out_num(v));
        const bool sym = flag("symmetric");
        const auto dr = vol::default_range(*p, name, sym);
        json::array pct;
        for (double q : {0.0, 10.0, 50.0, 70.0, 99.9, 100.0}) pct.push_back(out_num(vol::percentile_level(p->counts, p->levels, q)));
        return json::object{{"qrange", json::array{out_num(p->qrange.first), out_num(p->qrange.second)}},
                            {"counts", counts}, {"levels", levels}, {"slopes", slopes},
                            {"coarse_shape", p->coarse ? json::value(json::array{p->coarse_shape[0], p->coarse_shape[1], p->coarse_shape[2]}) : json::value(nullptr)},
                            {"default_range", json::array{out_num(dr.first), out_num(dr.second)}},
                            {"visible", out_num(vol::visible_fraction(*p, dr.first, sym))}, {"percentiles", pct},
                            {"lo", arr(p->lo)}, {"hi", arr(p->hi)}};
    }
    if (op == "basin") {
        const auto b = vol::basin(*p, vec3(at("centre")), num(at("top")));
        if (!b) return nullptr;
        write(text("out"), b->data(), b->size());
        int64_t n = 0;
        for (uint8_t v : *b) n += v;
        return n;
    }
    if (op == "occupancy") {
        std::array<int64_t, 3> nb{};
        const auto occ = vol::occupancy(p->q->data(), p->shape, nb);
        write(text("out"), occ.data(), occ.size());
        return json::array{nb[0], nb[1], nb[2]};
    }
    if (op == "mip") {
        const auto h = vol::mip_levels(*p);
        write(text("out"), h.data(), h.size());
        const auto s = vol::mip_shape(p->shape);
        return json::array{s[0], s[1], s[2]};
    }
    throw std::runtime_error("unknown op " + op);
}
}  // namespace

int volume_tool(const std::vector<std::pair<std::string, std::shared_ptr<explore::OutputSet>>>& outs) {
    const std::string text{std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>()};
    const json::value req = parse_json(text);
    json::array out;
    for (const auto& r : req.as_array()) {
        try {
            out.push_back(volume_one(outs, r.as_object()));
        } catch (const std::exception& e) {
            out.push_back(json::object{{"error", e.what()}});
        }
    }
    std::cout << py_json_dumps(out) << std::endl;
    return 0;
}

int view3d_tool() {
    const std::string text{std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>()};
    const json::value req = parse_json(text);
    json::array out;
    for (const auto& r : req.as_array()) {
        try {
            out.push_back(one(r.as_object()));
        } catch (const std::exception& e) {
            out.push_back(json::object{{"error", e.what()}});
        }
    }
    std::cout << py_json_dumps(out) << std::endl;
    return 0;
}

}  // namespace lamina
