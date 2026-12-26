#include "presets3d.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <limits>
#include <cstring>
#include <filesystem>
#include <list>
#include <mutex>
#include <numeric>

#include "../posix_compat.h"
#include "explore_flow.h"
#include "explore_slice.h"
#include "grid.h"
#include "groupcat.h"
#include "halocat.h"
#include "ndfilter.h"
#include "smooth3d.h"
#include "util.h"

namespace lamina::explore::presets {

namespace fs = std::filesystem;
using vol::Progress;

namespace {
constexpr int kLargestVoids = 24;                // of which the folds and the outflow are shown
constexpr size_t kMostHalos = 2500;
constexpr double kVoidLevel = 0.2;               // the voids' surfaces: this share of the mean density
constexpr std::array<int, 3> kWall{237, 61, 51}, kFilament{92, 158, 255}, kUmbilic{77, 237, 120}, kNode{255, 214, 77};

void stage(Progress* p, const char* what, int64_t total = 0) {
    if (!p) return;
    p->set_stage(what);
    p->done = 0, p->total = total;
}
void check(Progress* p) {
    if (p && p->cancel.load()) throw vol::Cancelled();
}
std::pair<V3, V3> whole(const OutputSet& o) {
    const auto l = o.lo(), n = o.length();
    return {{l[0], l[1], l[2]}, {l[0] + n[0], l[1] + n[1], l[2] + n[2]}};
}
scene::Periodic periodic_of(const OutputSet& o) {
    const auto l = o.lo(), n = o.length();
    if (!o.wraps()) return {{l[0], l[1], l[2]}, {0, 0, 0}};
    return {{l[0], l[1], l[2]}, {n[0], n[1], n[2]}};
}
fs::path sim_root(const OutputSet& o) {
    const auto f = o.snapshot_file();
    return f ? fs::path(*f).parent_path().parent_path() : fs::path();
}
bool has_catalogue(const OutputSet& o) {
    const fs::path root = sim_root(o);
    return !root.empty() && o.snap && !groupcat_files(root, *o.snap).empty();
}
// the smoothing for a box: 3 Mpc in one of 110 Mpc, with its square root (caustic_skeleton.h default_smoothing)
double smoothing_for(double box) { return std::max(0.5, std::round(2 * 3.0 * std::sqrt(box / 110.0)) / 2); }

std::vector<std::array<uint8_t, 3>> one_colour(const std::array<double, 3>& c) {
    std::array<uint8_t, 3> b;
    for (size_t k = 0; k < 3; k++) b[k] = uint8_t(std::lround(255 * c[k]));
    return std::vector<std::array<uint8_t, 3>>(256, b);
}
// the faint density behind the shapes
Look web(double opacity, const std::array<double, 3>& colour, double lo, double hi) {
    Look l;
    l.lo = std::log10(lo), l.hi = std::log10(hi), l.opacity = opacity, l.gamma = 0.8;
    l.colours = one_colour(colour);
    return l;
}
}  // namespace

std::vector<std::array<uint8_t, 3>> ramp(const std::vector<std::pair<double, std::array<int, 3>>>& stops) {
    std::vector<std::array<uint8_t, 3>> out(256);
    for (int i = 0; i < 256; i++) {
        const double x = i / 255.0;
        size_t j = 0;
        while (j + 2 < stops.size() && x > stops[j + 1].first) j++;
        const auto &a = stops[j], &b = stops[std::min(j + 1, stops.size() - 1)];
        const double w = b.first > a.first ? std::clamp((x - a.first) / (b.first - a.first), 0.0, 1.0) : 0.0;
        for (size_t k = 0; k < 3; k++) out[size_t(i)][k] = uint8_t(std::lround(a.second[k] + w * (b.second[k] - a.second[k])));
    }
    return out;
}

const std::vector<Preset>& all() {
    static const std::vector<Preset> v{
        {"skeleton", "Caustic skeleton", false, true, false},
        {"classes", "Walls, filaments, nodes", false, false, false},
        {"streams", "Multi-stream web", false, false, false},
        {"voids", "Voids", false, false, false},
        {"folds", "Folds in voids", true, false, false},
        {"halos", "Halos", false, false, false},
        {"flow", "Flow out of voids", true, false, false},
        {"one_void", "Inside one void", true, true, true},
    };
    return v;
}
const Preset* find(const std::string& id) {
    for (const Preset& p : all())
        if (id == p.id) return &p;
    return nullptr;
}

std::string why_not(const std::string& id, const std::shared_ptr<const OutputSet>& out, const std::string& ics,
                    const std::vector<std::string>& ic_roots) {
    const Preset* p = find(id);
    if (!p) return "is not a preset";
    if (!out) return "needs an output";
    const OutputSet& o = *out;
    if (o.dim != 3) return "needs a 3D output";
    if (!o.box) return "needs the box's size";
    if ((id == "streams" || id == "folds") && !o.has("streams")) return "needs PS-DTFE's streams";
    if (id == "streams") return "";
    if (!o.has("density")) return "needs the density";
    if (p->voids)
        if (const std::string why = voids_applicable(&o); !why.empty()) return why;
    if (id == "classes") return o.has("caustic_class") ? "" : "needs PS-DTFE's caustic classes";
    if (id == "halos") return has_catalogue(o) ? "" : "needs a group catalogue";
    if (id == "flow" || id == "one_void") return o.has("velocity") ? "" : "needs the velocity";
    if (id == "skeleton") {
        std::string why;
        return skel::inputs(o, ics, ic_roots, &why) ? "" : why;
    }
    return "";
}

std::optional<Smoothing> smoothing_of(const Request& q) {
    const Preset* p = find(q.id);
    if (!p || !q.out) return std::nullopt;
    if (p->skeleton) {
        const auto in = skel::inputs(*q.out, q.ics, q.ic_roots);
        if (!in) return std::nullopt;
        return Smoothing{skel::default_smoothing(*in), std::ceil(10 * skel::least_smoothing(*in)) / 10};
    }
    if (q.id != "voids") return std::nullopt;
    const double L = q.out->length()[0];
    return Smoothing{smoothing_for(L), std::ceil(10 * 1.5 * L / 256) / 10};
}

std::string smoothing_name(const std::string& id) {
    const Preset* p = find(id);
    return p && p->skeleton ? "skeleton" : id;
}

Request request_of(const boost::json::object& j, const std::shared_ptr<const OutputSet>& out) {
    auto num = [](const boost::json::value& v) { return v.to_number<double>(); };
    auto place = [&](const char* k) {
        const auto& a = j.at(k).as_array();
        return V3{num(a.at(0)), num(a.at(1)), num(a.at(2))};
    };
    Request q;
    q.id = std::string(j.at("id").as_string()), q.out = out, q.lo = place("lo"), q.hi = place("hi"), q.detail = int(num(j.at("detail")));
    if (const auto* v = j.if_contains("smoothing")) q.smoothing = num(*v);
    if (const auto* v = j.if_contains("ics")) q.ics = std::string(v->as_string());
    if (const auto* v = j.if_contains("row")) q.row = int64_t(num(*v));
    if (const auto* v = j.if_contains("voids")) {
        auto c = std::make_shared<VoidCatalogue>();
        boost::json::array raw08;
        for (const auto& e : v->as_array()) {
            const auto& a = e.as_array();
            c->centres.push_back({num(a.at(0)), num(a.at(1)), num(a.at(2))}), c->r_v.push_back(num(a.at(3)));
            if (a.size() > 4) raw08.push_back(a.at(4));                 // (null: none)
        }
        if (!raw08.empty()) c->raw["raw08_mpc"] = raw08;
        const auto lo = out->lo();
        c->shown.assign(c->size(), true), c->box = out->length()[0], c->lo.assign(lo.begin(), lo.end());
        q.voids = c;
    }
    return q;
}

std::vector<double> void_radii(const VoidCatalogue& c) {
    const size_t n = c.size();
    const double none = std::numeric_limits<double>::quiet_NaN();
    auto good = [](const std::vector<double>& v) { return std::count_if(v.begin(), v.end(), [](double x) { return std::isfinite(x) && x > 0; }); };
    std::vector<double> r(n, none);
    if (const auto* a = c.raw.if_contains("raw08_mpc"); a && a->is_array() && a->as_array().size() == n)
        for (size_t k = 0; k < n; k++)
            if (const auto& v = a->as_array()[k]; v.is_number()) r[k] = v.to_number<double>();
    return good(r) >= 3 ? r : good(c.drawn.r) ? c.drawn.r : c.r_v;
}

double void_radius(const VoidCatalogue& c, int64_t k) {
    const size_t i = size_t(k);
    for (const auto& r : {void_radii(c), c.drawn.r, c.r_v})
        if (i < r.size() && std::isfinite(r[i]) && r[i] > 0) return r[i];
    return std::numeric_limits<double>::quiet_NaN();
}

namespace {
// the radii the largest are picked by, and the asked void's own where it has none of that kind
std::vector<double> radii_with(const VoidCatalogue& c, int64_t first) {
    auto r = void_radii(c);
    if (first >= 0 && size_t(first) < r.size()) r[size_t(first)] = void_radius(c, first);
    return r;
}
}  // namespace

std::vector<int64_t> largest_voids(const VoidCatalogue& c, int most, int64_t first) {
    const auto r = radii_with(c, first);
    std::vector<int64_t> rows, out;
    auto good = [&](size_t k) { return k < r.size() && std::isfinite(r[k]) && r[k] > 0; };
    // those the map and the lists show: the distinct ones
    for (const bool shown : {true, false}) {
        for (size_t k = 0; k < r.size(); k++)
            if (good(k) && (!shown || (k < c.shown.size() && c.shown[k]))) rows.push_back(int64_t(k));
        if (!rows.empty()) break;
    }
    std::stable_sort(rows.begin(), rows.end(), [&](int64_t a, int64_t b) { return r[size_t(a)] > r[size_t(b)]; });
    if (first >= 0 && good(size_t(first))) out.push_back(first);
    for (int64_t k : rows) {
        if (int(out.size()) >= most) break;
        const auto apart = [&](int64_t j) {
            double d2 = 0;
            for (size_t a = 0; a < 3; a++) {
                double d = std::abs(c.centres[size_t(k)][a] - c.centres[size_t(j)][a]);
                if (c.periodic && c.box > 0) d = std::min(d, c.box - d);
                d2 += d * d;
            }
            return std::sqrt(d2) >= 0.8 * (r[size_t(k)] + r[size_t(j)]);
        };
        if (std::all_of(out.begin(), out.end(), apart)) out.push_back(k);
    }
    return out;
}

std::string key_of(const Request& q) {
    std::string k = q.id + "|" + (q.out ? q.out->root : "") + "|" + std::to_string(q.detail) + "|" + fmt_g(q.smoothing, 6);
    for (double v : {q.lo[0], q.lo[1], q.lo[2], q.hi[0], q.hi[1], q.hi[2]}) k += "|" + fmt_g(v, 9);
    const Preset* p = find(q.id);
    if (!p || !q.out) return k;
    if (p->voids && q.voids) k += "|" + std::to_string(q.voids->size()) + "|" + fmt_g(q.voids->sigma, 9) + "|" + std::to_string(q.row);
    // the files it is made from: written again, they are another picture
    auto file = [&](const std::string& path) { k += "|" + file_identity(path).value_or("-"); };
    for (const char* field : {"density", "velocity", "streams", "caustic_class"})
        if (const FieldFile* f = q.out->file(field)) file(f->path);
    if (q.id == "halos" || p->close_up)
        if (has_catalogue(*q.out))
            for (const auto& f : groupcat_files(sim_root(*q.out), *q.out->snap)) file(f);
    if (p->skeleton && q.walls) {
        const auto in = skel::inputs(*q.out, q.ics, q.ic_roots);
        k += in ? "|" + skel::kept_file(*in, q.smoothing) : "|-";
    }
    return k;
}

double need_bytes(const Request& q) {
    const Preset* p = find(q.id);
    if (!p || !p->skeleton || !q.walls || !q.out) return 0;
    const auto in = skel::inputs(*q.out, q.ics, q.ic_roots);
    if (!in) return 0;
    const auto range = smoothing_of(q);                  // (build's rule)
    const double s = !range ? skel::default_smoothing(*in) : q.smoothing > 0 ? std::max(q.smoothing, range->least) : range->value;
    return skel::kept(*in, s) ? 0 : skel::need_bytes(*in, s);
}

// ----------------------------------------------------------------------------------------------- the volumes
vol::Average collapse_window(const OutputSet& o, const V3& lo, const V3& hi, int detail, Progress* progress) {
    const FieldFile* f = o.file("caustic_class");
    if (!f) throw std::runtime_error("this output has no caustic classes");
    const int64_t n = o.n, nn = n * n;
    const auto L = o.lo(), len = o.length();
    const auto w = view3d::cell_window(lo, hi, {L[0], L[1], L[2]}, {len[0] / double(n), len[1] / double(n), len[2] / double(n)}, n);
    vol::Average r;
    std::array<std::vector<int64_t>, 3> edges;
    std::array<std::vector<int32_t>, 2> block;
    for (size_t a = 0; a < 3; a++) {
        edges[a] = vol::block_edges(int64_t(w.idx[a].size()), detail);
        r.shape[a] = int64_t(edges[a].size()) - 1, r.cells[a] = int64_t(w.idx[a].size());
        if (a == 0) continue;
        block[a - 1].resize(w.idx[a].size());
        for (int64_t b = 0; b < r.shape[a]; b++)
            for (int64_t i = edges[a][size_t(b)]; i < edges[a][size_t(b) + 1]; i++) block[a - 1][size_t(i)] = int32_t(b);
    }
    r.lo = w.lo, r.hi = w.hi;
    // the class's bits 2 to 5: collapsed along 0, 1, 2, 3 directions (docs/output-files.md); the most of those set
    float most[16];
    for (int b = 0; b < 16; b++) most[b] = b & 8 ? 3.f : b & 4 ? 2.f : b & 2 ? 1.f : 0.f;
    auto out = std::make_shared<std::vector<float>>(size_t(r.size()));
    const int64_t b1 = r.shape[1], b2 = r.shape[2];
    stage(progress, "averaging", r.shape[0]);
    vol::parallel_for(r.shape[0], [&](int64_t j) {
        const int fd = ::open(f->path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error(fs::path(f->path).filename().generic_string() + " cannot be read");
        struct Close {
            int fd;
            ~Close() { ::close(fd); }
        } close{fd};
        const size_t bytes = size_t(nn * o.bytes);
        std::vector<char> plane(bytes);
        std::vector<double> sum(size_t(b1 * b2), 0.0);
        std::vector<float> row(size_t(n), 0.f);
        const int64_t r0 = edges[0][size_t(j)], r1 = edges[0][size_t(j) + 1];
        for (int64_t i = r0; i < r1; i++) {
            for (size_t got = 0; got < bytes;) {
                const auto k = ::pread(fd, plane.data() + got, bytes - got, off_t(w.idx[0][size_t(i)] * nn * o.bytes) + off_t(got));
                if (k <= 0) throw std::runtime_error(fs::path(f->path).filename().generic_string() + " cannot be read");
                got += size_t(k);
            }
            for (size_t a = 0; a < w.idx[1].size(); a++) {
                const char* line = plane.data() + w.idx[1][a] * n * o.bytes;
                double* s = &sum[size_t(int64_t(block[0][a]) * b2)];
                for (size_t c = 0; c < w.idx[2].size(); c++) {
                    double v;
                    if (o.bytes == 4) {
                        float x;
                        std::memcpy(&x, line + w.idx[2][c] * 4, 4);
                        v = x;
                    } else {
                        std::memcpy(&v, line + w.idx[2][c] * 8, 8);
                    }
                    const int64_t bits = std::isfinite(v) ? int64_t(std::llround(v)) : 0;
                    s[block[1][c]] += most[bits >> 2 & 15];
                }
            }
        }
        for (int64_t a = 0; a < b1; a++)
            for (int64_t c = 0; c < b2; c++)
                (*out)[size_t((j * b1 + a) * b2 + c)] =
                    float(sum[size_t(a * b2 + c)] / double((r1 - r0) * (edges[1][size_t(a) + 1] - edges[1][size_t(a)]) *
                                                           (edges[2][size_t(c) + 1] - edges[2][size_t(c)])));
    }, progress, true);
    r.values = out->data(), r.owner = out;
    return r;
}

namespace {
bool whole_window(const OutputSet& o, const vol::Average& a) { return o.wraps() && a.cells == std::array<int64_t, 3>{o.n, o.n, o.n}; }

// a volume made here, under a name of its own: the graphics card tells volumes apart by it
std::shared_ptr<const vol::Prepared> named(const std::shared_ptr<const vol::Prepared>& p) {
    static std::atomic<int> made{0};
    auto out = std::make_shared<vol::Prepared>(*p);
    out->key = "preset|" + std::to_string(++made);
    return out;
}

std::shared_ptr<const vol::Prepared> field_volume(const Request& q, const std::string& field, Progress* progress) {
    if (auto p = vol::prepared_hit(*q.out, field, "", q.lo, q.hi, q.detail, true)) return p;
    stage(progress, "averaging");
    const auto avg = vol::average_window(q.out, field, "", q.lo, q.hi, q.detail, progress);
    stage(progress, "colouring");
    const auto p = vol::prepare(avg, true, progress);
    return p->key.empty() ? named(p) : p;
}

std::shared_ptr<const vol::Prepared> collapse_volume(const Request& q, Progress* progress) {
    vol::Average a = collapse_window(*q.out, q.lo, q.hi, q.detail, progress);
    Grid<float> g;
    g.dim = 3, g.n0 = a.shape[0], g.n1 = a.shape[1], g.n2 = a.shape[2];
    g.v.assign(a.values, a.values + a.size());
    // (a cell of a 256^3 volume: single cells' classes flicker between neighbours)
    const double side = double(*std::max_element(a.shape.begin(), a.shape.end()));
    gaussian_smooth(g, std::clamp(side / 256, 0.8, 4.0), whole_window(*q.out, a) ? Edge::wrap : Edge::reflect);
    auto v = std::make_shared<std::vector<float>>(std::move(g.v));
    a.values = v->data(), a.owner = v, a.key.clear();
    stage(progress, "colouring");
    return named(vol::prepare(a, false, progress));
}

struct Sphere {
    V3 c;
    double r;
};
// the void closed up on, if any, and the largest of the catalogue; what the view says of them
std::vector<Sphere> spheres_of(const Request& q, int most, std::string* note) {
    if (!q.voids) throw std::runtime_error("the voids are not there yet");
    if (const std::string why = frame_mismatch(*q.voids, *q.out); !why.empty()) throw std::runtime_error(why);
    const auto r = radii_with(*q.voids, q.row);
    const auto rows = largest_voids(*q.voids, most, q.row);
    std::vector<Sphere> out;
    for (int64_t k : rows) out.push_back({q.voids->centres[size_t(k)], r[size_t(k)]});
    if (out.empty()) throw std::runtime_error("no voids here");
    const bool own = q.row >= 0 && rows[0] == q.row;
    const size_t n = out.size() - (own ? 1 : 0);
    const std::string rest = "the " + (n > 1 ? std::to_string(n) + " " : "") + "largest " + (n > 1 ? own ? "others" : "voids" : own ? "other" : "void");
    *note = own ? "void " + std::to_string(q.row) + (n ? " and " + rest : "") : rest;
    return out;
}

// the streams inside the spheres, one stream outside
std::shared_ptr<const vol::Prepared> folds_volume(const Request& q, const std::vector<Sphere>& spheres, Progress* progress) {
    stage(progress, "averaging");
    vol::Average a = vol::average_window(q.out, "streams", "", q.lo, q.hi, q.detail, progress);
    const auto box = periodic_of(*q.out);
    V3 h;
    for (size_t k = 0; k < 3; k++) h[k] = (a.hi[k] - a.lo[k]) / double(a.shape[k]);
    const double soft = 0.6 * std::min({h[0], h[1], h[2]});
    // (four grids side by side would be 17 bytes a cell: the share inside a sphere in one byte, the rest in place)
    std::vector<uint8_t> in(size_t(a.size()), 0);
    for (const Sphere& s : spheres) {                // each image of it that reaches the window
        int from[3], to[3];
        const double r = s.r + soft;
        for (size_t k = 0; k < 3; k++) {
            const double L = box.side[k];
            from[k] = L > 0 ? int(std::ceil((a.lo[k] - s.c[k] - r) / L)) : 0;
            to[k] = L > 0 ? int(std::floor((a.hi[k] - s.c[k] + r) / L)) : 0;
        }
        for (int i = from[0]; i <= to[0]; i++)
            for (int j = from[1]; j <= to[1]; j++)
                for (int k = from[2]; k <= to[2]; k++) {
                    const V3 c{s.c[0] + i * box.side[0], s.c[1] + j * box.side[1], s.c[2] + k * box.side[2]};
                    int64_t u[3], v[3];
                    for (size_t d = 0; d < 3; d++) {
                        u[d] = std::max<int64_t>(0, int64_t(std::floor((c[d] - r - a.lo[d]) / h[d])));
                        v[d] = std::min<int64_t>(a.shape[d], int64_t(std::ceil((c[d] + r - a.lo[d]) / h[d])) + 1);
                    }
                    if (u[0] >= v[0]) continue;
                    vol::parallel_for(v[0] - u[0], [&](int64_t x0) {
                        const int64_t x = x0 + u[0];
                        for (int64_t y = u[1]; y < v[1]; y++)
                            for (int64_t z = u[2]; z < v[2]; z++) {
                                const double p = a.lo[0] + (double(x) + 0.5) * h[0] - c[0], e = a.lo[1] + (double(y) + 0.5) * h[1] - c[1],
                                             f = a.lo[2] + (double(z) + 0.5) * h[2] - c[2];
                                const double t = std::clamp((s.r - std::sqrt(p * p + e * e + f * f)) / soft + 0.5, 0.0, 1.0);
                                uint8_t& to_cell = in[size_t((x * a.shape[1] + y) * a.shape[2] + z)];
                                to_cell = std::max(to_cell, uint8_t(std::lround(255 * t)));
                            }
                    }, progress);
                }
    }
    // (sheets a cell thick show the cells' steps: less than a cell of smoothing takes them away)
    Grid<float> g;
    g.dim = 3, g.n0 = a.shape[0], g.n1 = a.shape[1], g.n2 = a.shape[2];
    g.v.assign(a.values, a.values + a.size());
    a.values = nullptr, a.owner.reset();
    check(progress);
    gaussian_smooth(g, 0.7, whole_window(*q.out, a) ? Edge::wrap : Edge::reflect);
    vol::parallel_for(a.shape[0], [&](int64_t x) {
        const int64_t m = a.shape[1] * a.shape[2];
        for (int64_t i = x * m; i < (x + 1) * m; i++) {
            float& v = g.v[size_t(i)];
            v = v > 1.f && in[size_t(i)] > 0 ? std::pow(v, float(in[size_t(i)]) / 255.f) : 1.f;
        }
    }, progress);
    std::vector<uint8_t>().swap(in);
    auto out = std::make_shared<std::vector<float>>(std::move(g.v));
    a.values = out->data(), a.owner = out, a.key.clear();
    stage(progress, "colouring");
    return named(vol::prepare(a, true, progress));
}

// ----------------------------------------------------------------------------------------------- the shapes
void add_skeleton(scene::Builder& b, const skel::Skeleton& s, const OutputSet& o, double opacity, Progress* progress) {
    check(progress);
    const auto L = o.lo(), len = o.length();
    std::vector<double> x(s.x.size());
    for (size_t i = 0; i < x.size(); i++) x[i] = L[i % 3] + s.x[i] * len[i % 3];
    std::vector<float> n(s.normal.size());
    for (size_t i = 0; i < n.size(); i++) n[i] = float(s.normal[i]) / 127.f;
    b.surface(x, n, s.tri, scene::rgba(kWall[0], kWall[1], kWall[2], opacity));
    for (const auto& [from, c, width] : {std::tuple{&s.swallowtail, kFilament, 1.4}, {&s.umbilic, kUmbilic, 1.75}}) {
        const auto colour = scene::rgba(c[0], c[1], c[2], 1);
        for (size_t i = 0; i + 5 < from->size(); i += 6) {
            V3 p, q;
            for (size_t k = 0; k < 3; k++) p[k] = L[k] + (*from)[i + k] * len[k], q[k] = L[k] + (*from)[i + 3 + k] * len[k];
            b.line(p, q, colour, colour, width);
        }
    }
}

std::vector<std::array<uint8_t, 3>> halo_colours() {
    return ramp({{0, {176, 76, 255}}, {0.3, {255, 79, 134}}, {0.6, {255, 154, 53}}, {1, {255, 227, 77}}});
}
// the heaviest halos of the window as balls of their R200c; their masses' range (log10 Msun)
std::optional<std::pair<double, double>> add_halos(scene::Builder& b, const Request& q, const std::vector<std::array<uint8_t, 3>>& colours,
                                                   double glow, std::string* note, Progress* progress) {
    stage(progress, "reading the halos");
    HaloRequest r;
    r.kind = "groups", r.mass = "m200c", r.source = "catalogue", r.want_radius = true;
    const HaloSet h = read_halos(sim_root(*q.out), *q.out->snap, r);
    check(progress);
    const auto box = periodic_of(*q.out);            // (the halos' places are the simulation box's own)
    if (box.side[0] > 0 && h.box_mpc > 0 && std::abs(h.box_mpc - box.side[0]) > 1e-3 * box.side[0])
        throw std::runtime_error("the group catalogue is of another box (" + fmt_g(h.box_mpc, 4) + " Mpc)");
    std::vector<size_t> in;
    for (size_t i = 0; i < h.size(); i++) {
        if (!(h.mass_msun[i] > 0) || !(h.r_mpc[i] > 0)) continue;
        bool inside = true;
        for (size_t k = 0; k < 3; k++) {             // (an image of it in the window)
            const double L = box.side[k], c = h.pos_mpc[i][k];
            const double at = L > 0 ? c + L * std::ceil((q.lo[k] - c) / L) : c;
            inside = inside && at >= q.lo[k] && at <= q.hi[k];
        }
        if (inside) in.push_back(i);
    }
    if (in.empty()) return std::nullopt;
    const size_t found = in.size();
    std::sort(in.begin(), in.end(), [&](size_t a, size_t c) { return h.mass_msun[a] != h.mass_msun[c] ? h.mass_msun[a] > h.mass_msun[c] : a < c; });
    if (in.size() > kMostHalos) in.resize(kMostHalos);
    // the colours from the lightest to the heaviest shown, to the half dex
    const double lo = std::floor(2 * std::log10(h.mass_msun[in.back()])) / 2,
                 hi = std::max(lo + 1, std::ceil(2 * std::log10(h.mass_msun[in.front()])) / 2);
    for (size_t i : in) {
        const double t = std::clamp((std::log10(h.mass_msun[i]) - lo) / (hi - lo), 0.0, 1.0);
        const auto& c = colours[size_t(std::lround(255 * t))];
        b.ball(h.pos_mpc[i], h.r_mpc[i],
               scene::rgba(c[0], c[1], c[2], glow));
    }
    if (note && found > in.size()) *note = "the " + std::to_string(in.size()) + " heaviest halos";
    return std::pair{lo, hi};
}

// the matter's motion around voids: from a small sphere in each, lines along the flow relative to the void's middle; the
// colours' top speed (km/s)
double add_outflow(scene::Builder& b, const Request& q, const std::vector<Sphere>& voids, double smooth_mpc, double most_lines,
                   double reach, const std::vector<std::array<uint8_t, 3>>& colours, double pixels, Progress* progress) {
    stage(progress, "reading the velocity");
    const OutputSet& o = *q.out;
    // (the map's flow lines' own grid at their default resolution: read once for both)
    flow::Progress stop;
    if (progress) stop.cancel_too = &progress->cancel;
    std::shared_ptr<const flow::FlowGrid> g;
    try {
        g = flow::flow_grid(q.out, &stop, 256);
    } catch (const flow::Cancelled&) {
        throw vol::Cancelled();
    }
    check(progress);
    stage(progress, "following the flow", int64_t(voids.size()));
    scene::Values f[3], rho;
    for (int c = 0; c < 3; c++) {
        f[c].shape = {g->m, g->m, g->m}, f[c].periodic = o.wraps();
        std::tie(f[c].lo, f[c].hi) = whole(o);
        f[c].v.resize(size_t(g->m * g->m * g->m));
        const float* v = g->vel();
        for (size_t i = 0; i < f[c].v.size(); i++) f[c].v[i] = v[3 * i + size_t(c)] * g->scale();
        scene::smooth(f[c], smooth_mpc);
        check(progress);
    }
    double mean = 0;
    if (g->has_rho()) {
        rho = f[0];
        rho.v.assign(g->dens(), g->dens() + g->m * g->m * g->m);
        for (float v : rho.v) mean += v;
        mean /= double(rho.v.size());
    }
    double top = 0;
    for (const Sphere& s : voids) top = std::max(top, s.r);
    struct Path {
        std::vector<V3> x;
        std::vector<double> speed;
    };
    std::vector<std::vector<Path>> paths(voids.size());
    const V3 h = f[0].cell();
    vol::parallel_for(int64_t(voids.size()), [&](int64_t j) {
        const Sphere& s = voids[size_t(j)];
        // the void's own motion: the mean velocity of the cells within half its radius
        double bulk[3] = {0, 0, 0};
        int64_t cells = 0;
        const int reach_cells = int(std::ceil(0.5 * s.r / h[0]));
        for (int a = -reach_cells; a <= reach_cells; a++)
            for (int d = -reach_cells; d <= reach_cells; d++)
                for (int e = -reach_cells; e <= reach_cells; e++) {
                    const V3 p{s.c[0] + a * h[0], s.c[1] + d * h[1], s.c[2] + e * h[2]};
                    if ((a * a * h[0] * h[0] + d * d * h[1] * h[1] + e * e * h[2] * h[2]) > 0.25 * s.r * s.r) continue;
                    for (int c = 0; c < 3; c++) bulk[c] += f[c].at(p);
                    cells++;
                }
        for (double& v : bulk) v /= double(std::max<int64_t>(1, cells));
        auto velocity = [&](const V3& p, double v[3]) {
            for (int c = 0; c < 3; c++) v[c] = f[c].at(p) - bulk[c];
            return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        };
        const int n = 16 + int(most_lines * (s.r / top) * (s.r / top));
        const double step = 0.04 * s.r;
        for (int i = 0; i < n; i++) {                // seeds spread evenly over a sphere (a golden spiral)
            const double z = 1 - 2 * (i + 0.5) / n, w = std::sqrt(1 - z * z), t = M_PI * (1 + std::sqrt(5.0)) * (i + 0.5) + double(j);
            V3 p{s.c[0] + 0.2 * s.r * w * std::cos(t), s.c[1] + 0.2 * s.r * w * std::sin(t), s.c[2] + 0.2 * s.r * z};
            Path path;
            for (int k = 0; k < 60; k++) {
                double v[3], u[3];
                const double speed = velocity(p, v);
                path.x.push_back(p), path.speed.push_back(speed);
                if (!(speed > 0)) break;
                V3 mid = p, next = p;
                for (size_t c = 0; c < 3; c++) mid[c] += 0.5 * step * v[c] / speed;
                const double half = velocity(mid, u);
                if (!(half > 0)) break;
                double far = 0;
                for (size_t c = 0; c < 3; c++) next[c] += step * u[c] / half, far += (next[c] - s.c[c]) * (next[c] - s.c[c]);
                if (far > reach * reach * s.r * s.r || (mean > 0 && rho.at(next) > 8 * mean)) break;
                p = next;
            }
            if (path.x.size() > 2) paths[size_t(j)].push_back(std::move(path));
        }
    }, progress, true);
    // the colours' top: what nine tenths of the lines' points stay below, a round number
    std::vector<double> all;
    for (const auto& v : paths)
        for (const Path& p : v) all.insert(all.end(), p.speed.begin(), p.speed.end());
    if (all.empty()) throw std::runtime_error("no flow out of the voids here");
    std::nth_element(all.begin(), all.begin() + std::ptrdiff_t(all.size() * 9 / 10), all.end());
    const double p90 = std::max(1e-3, all[all.size() * 9 / 10]), ten = std::pow(10.0, std::floor(std::log10(p90)));
    const double fast = ten * (p90 / ten <= 1.5 ? 1.5 : p90 / ten <= 2 ? 2 : p90 / ten <= 3 ? 3 : p90 / ten <= 4 ? 4 : p90 / ten <= 5 ? 5 : p90 / ten <= 7 ? 7 : 10);
    auto colour = [&](double v) {
        const auto& c = colours[size_t(std::lround(255 * std::clamp(v / fast, 0.0, 1.0)))];
        return scene::rgba(c[0], c[1], c[2], 1);
    };
    for (const auto& v : paths)
        for (const Path& p : v)
            for (size_t i = 0; i + 1 < p.x.size(); i++) b.line(p.x[i], p.x[i + 1], colour(p.speed[i]), colour(p.speed[i + 1]), pixels);
    return fast;
}

std::mutex& g_lock = *new std::mutex;                // (never destroyed: worker threads may outlive main)
std::list<std::pair<std::string, std::shared_ptr<const Built>>>& g_built = *new std::list<std::pair<std::string, std::shared_ptr<const Built>>>;
}  // namespace

std::shared_ptr<const Built> build(const Request& q0, Progress* progress) {
    Request q = q0;
    const Preset* p = find(q.id);
    if (!p || !q.out) throw std::invalid_argument("no such preset");
    if (const std::string why = why_not(q.id, q.out, q.ics, q.ic_roots); !why.empty()) throw std::runtime_error(why);
    {                                            // the window in whole cells, as the volume's
        const auto l = q.out->lo(), n = q.out->length();
        const double c = double(q.out->n);
        const auto w = view3d::cell_window(q.lo, q.hi, {l[0], l[1], l[2]}, {n[0] / c, n[1] / c, n[2] / c}, q.out->n);
        q.lo = w.lo, q.hi = w.hi;
    }
    const auto range = smoothing_of(q);
    if (range) q.smoothing = q.smoothing > 0 ? std::max(q.smoothing, range->least) : range->value;
    const std::string key = key_of(q);
    {
        std::lock_guard<std::mutex> l(g_lock);
        for (auto it = g_built.begin(); it != g_built.end(); ++it)
            if (it->first == key) {
                g_built.splice(g_built.end(), g_built, it);
                return g_built.back().second;
            }
    }
    const OutputSet& o = *q.out;
    auto r = std::make_shared<Built>();
    r->smoothing = q.smoothing;
    auto say = [&](const std::string& what) { r->note += (r->note.empty() ? "" : " · ") + what; };
    // a part the picture can do without: left out with the reason, and tried again next time
    bool whole_picture = true;
    auto unless = [&](const char* what, const std::function<void()>& part) {
        try {
            part();
        } catch (const vol::Cancelled&) {
            throw;
        } catch (const std::exception& e) {
            say(what + std::string(": ") + e.what());
            whole_picture = false;
        }
    };
    scene::Builder b(q.lo, q.hi, periodic_of(o));
    b.scene.key = key;
    b.scene.fog = 0.45;
    auto skeleton = [&](double opacity) {
        std::string why;
        const auto in = skel::inputs(o, q.ics, q.ic_roots, &why);
        if (!in) throw std::runtime_error(why);
        const auto s = skel::skeleton(*in, q.smoothing, progress);
        add_skeleton(b, *s, o, opacity, progress);
        for (const auto& [there, c, text] : {std::tuple{!s->tri.empty(), kWall, "Walls"}, {!s->swallowtail.empty(), kFilament, "Filaments (swallowtail)"},
                                             {!s->umbilic.empty(), kUmbilic, "Filaments (umbilic)"}})
            if (there) r->key.push_back({{uint8_t(c[0]), uint8_t(c[1]), uint8_t(c[2])}, text});
        if (r->key.empty()) say("nothing has folded yet at " + fmt_g(q.smoothing, 3) + " Mpc");
    };
    if (q.id == "skeleton") {
        r->field = "density", r->look = web(0.05, {0.55, 0.60, 0.70}, 1.5, 60);
        r->volume = field_volume(q, "density", progress);
        skeleton(0.25);
    } else if (q.id == "classes") {
        r->field = "collapsed directions";
        r->volume = collapse_volume(q, progress);
        r->look.lo = 0, r->look.hi = 3, r->look.opacity = 0.95, r->look.gamma = 3.6, r->look.shade = true;
        r->look.colours = ramp({{0, kWall}, {0.40, kWall}, {0.56, kFilament}, {0.72, kFilament}, {0.86, kNode}, {1, kNode}});
        for (const auto& [c, text] : {std::pair{kWall, "Walls"}, {kFilament, "Filaments"}, {kNode, "Nodes"}})
            r->key.push_back({{uint8_t(c[0]), uint8_t(c[1]), uint8_t(c[2])}, text});
    } else if (q.id == "streams") {
        r->field = "streams", r->volume_bar = true;
        r->volume = field_volume(q, "streams", progress);
        r->look.lo = std::log10(1.74), r->look.hi = 2, r->look.opacity = 0.55, r->look.gamma = 1.3, r->look.shade = true;
        r->look.colours = ramp({{0, {47, 100, 200}}, {0.26, {53, 192, 192}}, {0.49, {242, 212, 74}}, {0.77, {255, 122, 48}}, {1, {255, 255, 255}}});
    } else if (q.id == "voids") {
        r->field = "density", r->look = web(0.075, {0.88, 0.80, 0.70}, 2.5, 60);
        r->volume = field_volume(q, "density", progress);
        const auto [lo, hi] = whole(o);
        stage(progress, "averaging");
        const auto avg = vol::average_window(q.out, "density", "", lo, hi, (hi[0] - lo[0]) / 128 <= q.smoothing / 3 ? 128 : 256, progress);
        scene::Values f;
        f.v.assign(avg.values, avg.values + avg.size()), f.shape = avg.shape, f.lo = avg.lo, f.hi = avg.hi, f.periodic = o.wraps();
        stage(progress, "finding the surfaces");
        scene::smooth(f, q.smoothing);
        check(progress);
        std::vector<double> x;
        std::vector<float> n;
        std::vector<uint32_t> tri;
        scene::level_surface(f, kVoidLevel, x, n, tri);
        b.surface(x, n, tri, scene::rgba(77, 158, 255, 0.42));
        if (tri.empty()) say("nowhere below a fifth of the mean density at " + fmt_g(q.smoothing, 3) + " Mpc");
        else r->key.push_back({{77, 158, 255}, "A fifth of the mean density"});
    } else if (q.id == "folds") {
        const auto voids = spheres_of(q, kLargestVoids, &r->note);
        r->field = "streams", r->volume_bar = true;
        r->volume = folds_volume(q, voids, progress);
        r->look.lo = std::log10(1.15), r->look.hi = std::log10(5.0), r->look.opacity = 0.95, r->look.gamma = 0.7, r->look.shade = true;
        r->look.colours = ramp({{0, {255, 122, 42}}, {0.45, {255, 174, 60}}, {0.85, {255, 229, 138}}, {1, {255, 244, 205}}});
        for (const Sphere& s : voids) b.sphere(s.c, s.r, scene::rgba(128, 199, 255, 0.32));
    } else if (q.id == "halos") {
        r->field = "density", r->look = web(0.10, {0.42, 0.50, 0.72}, 1.5, 60);
        r->volume = field_volume(q, "density", progress);
        const auto colours = halo_colours();
        b.scene.fog = 0.25, b.scene.least_ball = 1.6;
        if (const auto m = add_halos(b, q, colours, 0.38, &r->note, progress)) r->bar = Bar{std::string(kLog10) + "M₂₀₀c [M☉]", m->first, m->second, true, colours};
        else say("no halos here");
    } else if (q.id == "flow") {
        const auto voids = spheres_of(q, kLargestVoids, &r->note);
        r->field = "density", r->look = web(0.06, {0.75, 0.75, 0.78}, 3, 80);
        r->volume = field_volume(q, "density", progress);
        const auto colours = ramp({{0, {42, 85, 255}}, {0.4, {57, 198, 255}}, {0.75, {255, 224, 112}}, {1, {255, 90, 48}}});
        const double fast = add_outflow(b, q, voids, 0.75 * smoothing_for(o.length()[0]), 184, 1.15, colours, 0.75, progress);
        r->bar = Bar{"speed in the void's frame [km/s]", 0, fast, false, colours};
    } else {                                         // inside one void
        if (!q.voids || q.row < 0 || size_t(q.row) >= q.voids->size()) throw std::runtime_error("no void chosen");
        const Sphere s{q.voids->centres[size_t(q.row)], void_radius(*q.voids, q.row)};
        r->field = "density", r->look = web(0.10, {0.70, 0.68, 0.72}, 2, 100);
        r->volume = field_volume(q, "density", progress);
        b.scene.least_ball = 1.5;
        if (skel::inputs(o, q.ics, q.ic_roots)) {
            if (q.walls) unless("no walls", [&] { skeleton(0.40); });
            else say("no walls: not made beside the run");
        }
        if (has_catalogue(o))
            unless("no halos", [&] {
                const auto colours = ramp({{0, {255, 154, 90}}, {0.5, {255, 217, 90}}, {1, {255, 251, 230}}});
                if (add_halos(b, q, colours, 0.2, nullptr, progress)) r->key.push_back({{255, 217, 90}, "Halos"});
            });
        const auto colours = ramp({{0, {42, 85, 255}}, {0.4, {57, 198, 255}}, {0.75, {184, 240, 255}}, {1, {255, 255, 255}}});
        if (std::isfinite(s.r) && s.r > 0) {
            const double fast = add_outflow(b, q, {s}, 0.5 * smoothing_for(o.length()[0]), 244, 1.7, colours, 0.8, progress);
            r->bar = Bar{"speed in the void's frame [km/s]", 0, fast, false, colours};
        }
    }
    check(progress);
    stage(progress, "colouring");
    r->scene = std::make_shared<const scene::Scene>(b.done());
    std::lock_guard<std::mutex> l(g_lock);
    if (vol::volumes_capped() || !whole_picture) return r;       // (a job runs; a part to try again)
    g_built.emplace_back(key, r);
    while (g_built.size() > 2) g_built.pop_front();
    return r;
}

int64_t drop() {
    int64_t n = skel::drop();
    std::lock_guard<std::mutex> l(g_lock);
    for (const auto& [k, b] : g_built) n += b->volume->bytes() + (b->scene ? b->scene->bytes() : 0);
    g_built.clear();
    return n;
}

}  // namespace lamina::explore::presets
