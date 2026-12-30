#include "presets3d.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <cstring>
#include <filesystem>
#include <list>
#include <map>
#include <mutex>
#include <numeric>

#include "../../posix_compat.h"
#include "explore_flow.h"
#include "../base/free_later.h"
#include "explore_view.h"
#include "../base/grid.h"
#include "grid_reads.h"
#include "../halos/groupcat.h"
#include "../halos/halocat.h"
#include "../base/ndfilter.h"
#include "../grids/smooth3d.h"
#include "../base/util.h"
#include "void_scene.h"

namespace lamina::explore::presets {

namespace fs = std::filesystem;
using vol::Progress;

namespace {
constexpr int kLargestVoids = 24;                // of which the folds and the outflow are shown
constexpr size_t kMostHalos = 2500;
constexpr int kMostFates = 400, kMostInside = 20;       // voids drawn: with their fates, inside another
constexpr double kVoidLevel = 0.2;               // the voids' surfaces: this share of the mean density
constexpr double kClusterMass = 1e14;            // Msun: the halos to choose from, but the heaviest 20 where fewer are, and at most 300
constexpr size_t kLeastClusters = 20, kMostClusters = 300, kMostPeaks = 40;
constexpr double kClusterReach = 4.5;            // the window's half side, in the cluster's radii
constexpr double kInfallReach = 10;              // where the lines start in the whole box's picture, in the same
constexpr size_t kMostNeighbours = 150;
constexpr double kLeastNeighbour = 1e-3;         // of the cluster's mass
constexpr std::array<int, 3> kRim{255, 116, 92}, kThread{232, 236, 242}, kGlass{140, 209, 255}, kNeighbour{255, 214, 110};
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
    if (!o.snap) return false;
    return last_answer<bool>("catalogue|" + o.root + "|" + std::to_string(*o.snap), [&] {
        const fs::path root = sim_root(o);
        return !root.empty() && !groupcat_files(root, *o.snap).empty();
    }, true);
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
        {"skeleton", "Caustic skeleton", false, true},
        {"classes", "Walls, filaments, nodes", false, false},
        {"streams", "Multi-stream web", false, false},
        {"voids", "Voids", false, false},
        {"bodies", "Separate voids", true, false, Of::one_void, "tree"},
        {"depths", "Depth of voids", true, false, Of::one_void, "tree"},
        {"around", "Surroundings of voids", true, false, Of::one_void, "tree"},
        {"stretch", "Expansion of voids", true, false, Of::one_void, "tree"},
        {"folds", "Folds in voids", true, false, Of::one_void, "tree"},
        {"halos", "Halos", false, false},
        {"flow", "Flow out of voids", true, true, Of::one_void},
        {"cluster", "Flow into clusters", false, false, Of::cluster},
        {"ages", "Formation time of walls", false, true},
        {"fates", "Fate of voids", false, false, Of::box, "fates"},
        {"inside", "Voids inside a void", true, false, Of::inside, "tree"},
    };
    return v;
}
const Preset* find(const std::string& id) {
    for (const Preset& p : all())
        if (id == p.id) return &p;
    return nullptr;
}

namespace {
bool of_catalogue(const Preset& p) { return std::string(p.table) == "tree" && p.of != Of::inside; }      // (the table of its own voids)
}  // namespace

bool own_window(const Request& q) {
    const Preset* p = find(q.id);
    return p && (p->of == Of::inside || (p->of == Of::one_void && q.row >= 0));
}
bool with_skeleton(const Request& q) {
    const Preset* p = find(q.id);
    return p && p->skeleton && (p->of != Of::one_void || q.row >= 0);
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
    if (*p->table && !o.wraps()) return "needs a whole periodic box";
    if (id == "fates") return tables::no_particles(o.file("density")->path).empty() ? "" : "needs the snapshot's particles";
    if (id == "classes") return o.has("caustic_class") ? "" : "needs PS-DTFE's caustic classes";
    if (id == "halos") return has_catalogue(o) ? "" : "needs a group catalogue";
    if (id == "flow" || id == "cluster" || id == "stretch") return o.has("velocity") ? "" : "needs the velocity";
    if (id == "skeleton" || id == "ages") {
        std::string why;
        return skel::inputs(o, ics, ic_roots, &why) ? "" : why;
    }
    return "";
}

std::string look(const OutputSet& o, const std::string& ics, const std::vector<std::string>& ic_roots) {
    std::string why;
    const auto in = skel::inputs(o, ics, ic_roots, &why);
    const FieldFile* density = o.file("density");
    return (in ? in->snapshot + "|" + in->ics + "|" + std::to_string(in->particles) + "|" + fmt_g(in->growth, 9) : why) + "|" +
           (has_catalogue(o) ? "halos" : "") + "|" + (density ? tables::particles_file(density->path) : "");
}

std::vector<std::string> needs(const std::string& id) {
    static const std::map<std::string, std::vector<std::string>>& of = *new std::map<std::string, std::vector<std::string>>{
        {"skeleton", {"density"}},
        {"classes", {"density", "caustics"}},
        {"streams", {"streams"}},
        {"voids", {"density"}},
        {"bodies", {"density"}},
        {"depths", {"density"}},
        {"around", {"density"}},
        {"stretch", {"density", "velocity"}},
        {"folds", {"density", "streams"}},
        {"halos", {"density"}},
        {"flow", {"density", "velocity"}},
        {"ages", {"density"}},
        {"fates", {"density"}},
        {"inside", {"density"}},
        {"cluster", {"density", "velocity"}},
    };
    const auto it = of.find(id);
    return it == of.end() ? std::vector<std::string>{} : it->second;
}

std::optional<Smoothing> smoothing_of(const Request& q) {
    const Preset* p = find(q.id);
    if (!p || !q.out) return std::nullopt;
    if (with_skeleton(q)) {
        const auto in = skel::inputs(*q.out, q.ics, q.ic_roots);
        if (!in) return std::nullopt;
        return Smoothing{skel::default_smoothing(*in), std::ceil(10 * skel::least_smoothing(*in)) / 10};
    }
    if (of_catalogue(*p)) return std::nullopt;
    const double L = q.out->length()[0];
    if (*p->table && q.out->box) {                       // (the table made ahead, also on a coarse grid)
        const double own = q.id == "fates" ? tables::fates_smoothing(L) : tables::inside_smoothing(L);
        return Smoothing{own, std::min(own, std::ceil(10 * 1.5 * L / double(std::min<int64_t>(tables::kCells, q.out->n))) / 10)};
    }
    if (q.id != "voids") return std::nullopt;
    return Smoothing{smoothing_for(L), std::ceil(10 * 1.5 * L / 256) / 10};
}

double table_smoothing(const Request& q) {
    const Preset* p = find(q.id);
    if (p && of_catalogue(*p)) return q.voids && q.voids->sigma > 0 ? q.voids->sigma : q.out ? standard_sigma(*q.out) : 0;
    const auto range = p && *p->table ? smoothing_of(q) : std::nullopt;
    return !range ? 0 : q.smoothing > 0 ? std::max(q.smoothing, range->least) : range->value;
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
    if (const auto* v = j.if_contains("cluster")) q.cluster = int(num(*v));
    if (const auto* v = j.if_contains("table")) q.table = std::string(v->as_string());
    if (const auto* v = j.if_contains("later")) q.later = int(num(*v));
    if (const auto* v = j.if_contains("voids")) {
        auto c = std::make_shared<VoidCatalogue>();
        boost::json::array raw08;
        std::vector<bool> shown;
        for (const auto& e : v->as_array()) {
            const auto& a = e.as_array();
            c->centres.push_back({num(a.at(0)), num(a.at(1)), num(a.at(2))}), c->r_v.push_back(num(a.at(3)));
            if (a.size() > 4 && !a.at(4).is_bool()) raw08.push_back(a.at(4));                 // (null: none)
            shown.push_back(!a.back().is_bool() || a.back().as_bool());
        }
        if (!raw08.empty()) c->raw["raw08_mpc"] = raw08;
        const auto lo = out->lo();
        c->shown = shown, c->box = out->length()[0], c->lo.assign(lo.begin(), lo.end());
        c->cell = out->cell(0), c->delta.assign(c->size(), -1.0);
        if (const auto* d = j.if_contains("deltas"))
            for (size_t k = 0; k < c->size(); k++) c->delta[k] = num(d->as_array().at(k));
        q.voids = c;
    }
    return q;
}

namespace {
// out to where the matter inside is a fifth of the mean density (NaN: none is)
std::vector<double> fifth_radii(const VoidCatalogue& c) {
    const size_t n = c.size();
    std::vector<double> r(n, std::numeric_limits<double>::quiet_NaN());
    if (const auto* a = c.raw.if_contains("raw08_mpc"); a && a->is_array() && a->as_array().size() == n)
        for (size_t k = 0; k < n; k++)
            if (const auto& v = a->as_array()[k]; v.is_number()) r[k] = v.to_number<double>();
    return r;
}
// hardly any of the voids shown has one: early on they are not that empty yet
bool still_full(const VoidCatalogue& c, const std::vector<double>& fifth) {
    size_t shown = 0, empty = 0;
    for (size_t k = 0; k < c.shown.size(); k++) shown += c.shown[k], empty += c.shown[k] && std::isfinite(fifth[k]);
    return 2 * empty < shown;
}
// (add_largest has been there: they are not read again)
bool measured(const VoidCatalogue& c) { return c.size() > 0 && c.r_largest.size() == c.size(); }
}  // namespace

std::vector<double> void_radii(const VoidCatalogue& c) {
    auto r = measured(c) ? c.r_largest : fifth_radii(c);
    if (measured(c) ? !c.early : !still_full(c, r)) return r;
    return std::any_of(c.drawn.r.begin(), c.drawn.r.end(), [](double x) { return std::isfinite(x) && x > 0; }) ? c.drawn.r : c.r_v;
}

double void_radius(const VoidCatalogue& c, int64_t k) {
    const size_t i = size_t(k);
    const auto first = measured(c) ? std::vector<double>() : void_radii(c);
    for (const auto* r : {measured(c) ? &c.r_largest : &first, &c.drawn.r, &c.r_v})
        if (i < r->size() && std::isfinite((*r)[i]) && (*r)[i] > 0) return (*r)[i];
    return std::numeric_limits<double>::quiet_NaN();
}

std::string radius_name(const VoidCatalogue& c, int64_t k) {
    const double r = void_radius(c, k);
    return (measured(c) ? !c.early && r == c.r_largest[size_t(k)] : r == fifth_radii(c)[size_t(k)]) ? "δ = −0.8 radius" : r == c.drawn.r[size_t(k)] ? "R_ell" : "R_v";
}

namespace {
// the radii the largest are picked by, and the asked void's own where it has none of that kind
std::vector<double> radii_with(const VoidCatalogue& c, int64_t first) {
    auto r = void_radii(c);
    if (first >= 0 && size_t(first) < r.size()) r[size_t(first)] = void_radius(c, first);
    return r;
}
}  // namespace

std::vector<int64_t> largest_voids(const VoidCatalogue& c, int most, int64_t first, const std::vector<double>* radii) {
    const auto r = radii ? *radii : radii_with(c, first);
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

double least_radius(const VoidCatalogue& c, double cut) {
    std::vector<double> r;
    for (const int64_t k : void_rows(c.shown_largest, c.r_largest, 0, 0)) r.push_back(c.r_largest[size_t(k)]);
    std::sort(r.begin(), r.end(), std::greater<>());
    double slices = 0, least = std::numeric_limits<double>::infinity();
    for (const double x : r) {
        if (slices >= cut) break;
        slices += 2 * x / c.box, least = std::floor(2 * x) / 2;
    }
    return least;
}

std::optional<int64_t> void_at(const VoidCatalogue& c, const std::array<double, 3>& at, double box) {
    if (std::abs(box - c.box) > 1e-3 * c.box) return std::nullopt;
    auto r = void_radii(c);
    for (size_t k = 0; k < r.size(); k++)
        if (!std::isfinite(r[k])) r[k] = k < c.drawn.r.size() && std::isfinite(c.drawn.r[k]) ? c.drawn.r[k] : c.r_v[k];
    std::optional<int64_t> row;
    double least = std::numeric_limits<double>::infinity();
    for (size_t k = 0; k < c.size(); k++) {
        double d2 = 0;
        for (size_t a = 0; a < 3; a++) {
            const double d = std::abs(at[a] - c.centres[k][a]);
            d2 += std::pow(c.periodic ? std::min(d, c.box - d) : d, 2);
        }
        if (d2 < least && std::sqrt(d2) < 0.5 * r[k]) least = d2, row = int64_t(k);
    }
    return row;
}

void add_largest(VoidCatalogue& c) {
    c.r_largest = fifth_radii(c);
    c.early = still_full(c, c.r_largest);
    if (c.early) c.r_largest = c.drawn.r;
    c.shown_largest.assign(c.size(), false);
    for (const int64_t k : largest_voids(c, std::numeric_limits<int>::max(), -1, &c.r_largest)) c.shown_largest[size_t(k)] = c.shown[size_t(k)];
}

std::string key_of(const Request& q) {
    std::string k = q.id + "|" + (q.out ? q.out->root : "") + "|" + std::to_string(q.detail) + "|" + fmt_g(q.smoothing, 6);
    for (double v : {q.lo[0], q.lo[1], q.lo[2], q.hi[0], q.hi[1], q.hi[2]}) k += "|" + fmt_g(v, 9);
    const Preset* p = find(q.id);
    if (!p || !q.out) return k;
    if (p->of == Of::cluster) k += "|" + std::to_string(q.cluster);
    if (p->voids && q.voids) k += "|" + std::to_string(q.voids->size()) + "|" + fmt_g(q.voids->sigma, 9) + "|" + std::to_string(q.row);
    // the files it is made from: written again, they are another picture
    auto file = [&](const std::string& path) { k += "|" + file_identity(path).value_or("-"); };
    for (const char* field : {"density", "velocity", "streams", "caustic_class"})
        if (const FieldFile* f = q.out->file(field)) file(f->path);
    if (q.id == "halos" || p->of == Of::cluster || (p->of == Of::one_void && q.row >= 0))
        if (has_catalogue(*q.out))
            for (const auto& f : groupcat_files(sim_root(*q.out), *q.out->snap)) file(f);
    if (*p->table) file(q.table), k += "|" + std::to_string(q.later);
    if (with_skeleton(q) && q.walls) {
        const auto in = skel::inputs(*q.out, q.ics, q.ic_roots);
        k += in ? "|" + skel::kept_file(*in, q.smoothing) : "|-";
    }
    return k;
}

double need_bytes(const Request& q) {
    if (!with_skeleton(q) || !q.walls || !q.out) return 0;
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
    const int64_t n = o.n;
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
        const auto& lines = w.idx[1];
        const size_t bytes = size_t(n * o.bytes);
        std::vector<char> plane(lines.size() * bytes);
        std::vector<double> sum(size_t(b1 * b2), 0.0);
        std::vector<float> row(size_t(n), 0.f);
        const int64_t r0 = edges[0][size_t(j)], r1 = edges[0][size_t(j) + 1];
        for (int64_t i = r0; i < r1; i++) {
            for (size_t a = 0, e = 0; a < lines.size(); a = e) {        // (the window's own lines, a run of neighbours at a time)
                for (e = a + 1; e < lines.size() && lines[e] == lines[e - 1] + 1;) e++;
                for (size_t got = 0, all = (e - a) * bytes; got < all;) {
                    const auto k = ::pread(fd, plane.data() + a * bytes + got, all - got, off_t(w.idx[0][size_t(i)] * n + lines[a]) * off_t(bytes) + off_t(got));
                    if (k <= 0) throw std::runtime_error(fs::path(f->path).filename().generic_string() + " cannot be read");
                    got += size_t(k);
                }
            }
            for (size_t a = 0; a < w.idx[1].size(); a++) {
                const char* line = plane.data() + a * bytes;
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
    if (auto p = vol::prepared_hit(q.out, field, "", q.lo, q.hi, q.detail, true)) return p;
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
std::vector<Sphere> spheres_of(const Request& q, int most, Built& b) {
    if (!q.voids) throw std::runtime_error("the voids are not there yet");
    if (const std::string why = frame_mismatch(*q.voids, *q.out); !why.empty()) throw std::runtime_error(why);
    const auto r = radii_with(*q.voids, q.row);
    const auto rows = largest_voids(*q.voids, most, q.row);
    std::vector<Sphere> out;
    for (int64_t k : rows) {
        const Sphere s{q.voids->centres[size_t(k)], r[size_t(k)]};
        out.push_back(s), b.places.push_back({k, s.c, s.r});
    }
    if (out.empty()) throw std::runtime_error("no voids here");
    const bool own = q.row >= 0 && rows[0] == q.row;
    const size_t n = out.size() - (own ? 1 : 0);
    const std::string rest = "the " + (n > 1 ? std::to_string(n) + " " : "") + "largest " + (n > 1 ? own ? "others" : "voids" : own ? "other" : "void");
    b.note = own ? "void " + std::to_string(q.row) + (n ? " and " + rest : "") : rest;
    return out;
}

// the streams inside these voids' own shapes, one stream outside
std::shared_ptr<const vol::Prepared> folds_volume(const Request& q, const shapes::Shapes& voids, const std::vector<int64_t>& rows, Progress* progress) {
    stage(progress, "averaging");
    vol::Average a = vol::average_window(q.out, "streams", "", q.lo, q.hi, q.detail, progress);
    std::vector<uint8_t> drawn(voids.size(), 0);
    for (const int64_t k : rows) drawn[size_t(k)] = 1;
    scene::Values delta;                             // the contrast they were found in, between the cells
    const int64_t m = voids.cells->m;
    delta.v = voids.cells->delta, delta.shape = {m, m, m}, delta.lo = voids.lo;
    for (size_t k = 0; k < 3; k++) delta.hi[k] = voids.lo[k] + voids.box;
    // (four grids side by side would be 17 bytes a cell: the share inside a void in one byte, the rest in place)
    std::vector<uint8_t> in(size_t(a.size()), 0);
    vol::parallel_for(a.shape[0], [&](int64_t x) {
        size_t to = size_t(x * a.shape[1] * a.shape[2]);
        for (int64_t y = 0; y < a.shape[1]; y++)
            for (int64_t z = 0; z < a.shape[2]; z++, to++) {
                const int64_t at[3] = {x, y, z};
                V3 p;
                for (size_t k = 0; k < 3; k++) p[k] = a.lo[k] + (double(at[k]) + 0.5) * (a.hi[k] - a.lo[k]) / double(a.shape[k]);
                const int64_t v = shapes::at(voids, p);
                if (v < 0 || !drawn[size_t(v)]) continue;
                const double level = voids.level[size_t(v)];
                in[to] = uint8_t(std::lround(255 * std::clamp((level - delta.at(p)) / (0.1 * std::fabs(level)), 0.0, 1.0)));
            }
    }, progress);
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
// (the skeleton's places are fractions of the box from 0, as its snapshot's, not from the grids' corner)
std::pair<std::vector<double>, std::vector<float>> walls_of(const skel::Skeleton& s, const OutputSet& o) {   // places (Mpc), normals
    const auto len = o.length();
    std::vector<double> x(s.x.size());
    for (size_t i = 0; i < x.size(); i++) x[i] = s.x[i] * len[i % 3];
    std::vector<float> n(s.normal.size());
    for (size_t i = 0; i < n.size(); i++) n[i] = float(s.normal[i]) / 127.f;
    return {std::move(x), std::move(n)};
}
void add_filaments(scene::Builder& b, const std::vector<float>& from, const OutputSet& o, const std::array<int, 3>& c, double width) {
    const auto len = o.length();
    const auto colour = scene::rgba(c[0], c[1], c[2], 1);
    for (size_t i = 0; i + 5 < from.size(); i += 6) {
        V3 p, q;
        for (size_t k = 0; k < 3; k++) p[k] = from[i + k] * len[k], q[k] = from[i + 3 + k] * len[k];
        b.line(p, q, colour, colour, width);
    }
}
void add_skeleton(scene::Builder& b, const skel::Skeleton& s, const OutputSet& o, double opacity, Progress* progress) {
    check(progress);
    const auto [x, n] = walls_of(s, o);
    b.surface(x, n, s.tri, scene::rgba(kWall[0], kWall[1], kWall[2], opacity));
    add_filaments(b, s.swallowtail, o, kFilament, 1.4), add_filaments(b, s.umbilic, o, kUmbilic, 1.75);
}

// round numbers from 'from' to 'to' on a scale whose place of a value is 'at' (0..1): the two ends, then the roundest that are
// not too close to one another, the finest only in a wide gap
std::vector<std::pair<double, std::string>> round_ticks(double from, double to, const std::function<double(double)>& at) {
    std::vector<std::pair<double, std::string>> out;
    auto put = [&](double v, double gap) {
        const double t = at(v);
        double below = -1, above = 2;
        for (const auto& e : out) (e.first <= t ? below : above) = e.first <= t ? std::max(below, e.first) : std::min(above, e.first);
        if (t - below < 0.09 || above - t < 0.09 || above - below < gap) return;
        out.emplace_back(t, fmt_g(std::abs(v) < 5e-4 ? 0 : v, 3));
    };
    put(from, 0), put(to, 0);
    for (const double step : {5.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01})
        for (double k = std::ceil(from / step + 1e-9); k * step < to - 1e-9; k++) put(k * step, step < 0.1 ? 0.3 : 0);
    std::sort(out.begin(), out.end());
    return out;
}

// the walls coloured by when their matter folded (linear theory), the edge where matter folds now as a line; the colours' bar
std::optional<Bar> add_ages(scene::Builder& b, const skel::Skeleton& s, const skel::Inputs& in, const OutputSet& o, Progress* progress) {
    if (s.tri.empty()) return std::nullopt;
    stage(progress, "dating the walls");
    const skel::FoldTimes times(in);
    auto [x, n] = walls_of(s, o);
    // the pale end: a round redshift by which a fiftieth of the walls' area had folded
    const auto len = o.length();
    std::vector<std::pair<float, float>> area(s.tri.size() / 3);     // l1, Mpc²
    double sum = 0;
    for (size_t t = 0; t < area.size(); t++) {
        double e[2][3];
        for (size_t j = 0; j < 2; j++)
            for (size_t k = 0; k < 3; k++) {
                const double d = x[3 * size_t(s.tri[3 * t + j + 1]) + k] - x[3 * size_t(s.tri[3 * t]) + k];
                e[j][k] = d - len[k] * std::round(d / len[k]);
            }
        const double u = e[0][1] * e[1][2] - e[0][2] * e[1][1], v = e[0][2] * e[1][0] - e[0][0] * e[1][2], w = e[0][0] * e[1][1] - e[0][1] * e[1][0];
        area[t] = {(s.l1[s.tri[3 * t]] + s.l1[s.tri[3 * t + 1]] + s.l1[s.tri[3 * t + 2]]) / 3, float(0.5 * std::sqrt(u * u + v * v + w * w))};
        sum += area[t].second;
    }
    std::sort(area.begin(), area.end(), std::greater<>());
    double old = 0, l1 = 1;
    for (const auto& [l, a] : area)
        if (l1 = l, old += a; old >= 0.02 * sum) break;
    const double now = 1 / in.a - 1, range = std::max(1e-3, times.redshift(l1) - now);
    double step = std::pow(10.0, std::floor(std::log10(range) + 1e-9));
    if (range < 5 * step) step /= 5;
    const double top = std::ceil((now + range) / step - 1e-6) * step;
    // the colours go with the root of 1 - D(folded) / D(now): the walls' area spreads evenly over them
    const double most = 1 - 1 / times.l1(top);
    auto at = [&](double l) { return std::sqrt(std::clamp((1 - 1 / std::max(1.0, l)) / most, 0.0, 1.0)); };
    Bar bar{"folded at z", 0, 1, false, ramp({{0, {178, 14, 40}}, {0.3, {226, 40, 40}}, {0.55, {250, 116, 38}}, {0.78, {255, 196, 74}}, {1, {255, 250, 205}}}), {}};
    bar.ticks = round_ticks(now, top, [&](double z) { return at(times.l1(z)); });
    std::vector<scene::Rgba> colours(s.l1.size());
    for (size_t i = 0; i < colours.size(); i++) {
        const double t = at(s.l1[i]);
        const auto& c = bar.colours[size_t(std::lround(255 * t))];
        colours[i] = scene::rgba(c[0], c[1], c[2], 0.42 + 0.20 * t);
        // (the normals point to either side: to one side, or their mean within a triangle is none here and there, a dark speck)
        if (0.36f * n[3 * i] + 0.48f * n[3 * i + 1] + 0.80f * n[3 * i + 2] < 0)
            for (size_t k = 0; k < 3; k++) n[3 * i + k] = -n[3 * i + k];
    }
    b.surface(x, n, s.tri, colours);
    // the walls are cut where l1 is 1: the edges there of one triangle only
    std::vector<uint64_t> edges;
    for (size_t t = 0; t < s.tri.size(); t += 3)
        for (size_t j = 0; j < 3; j++) {
            const uint32_t p = s.tri[t + j], q = s.tri[t + (j + 1) % 3];
            if (s.l1[p] <= 1 && s.l1[q] <= 1) edges.push_back(uint64_t(std::min(p, q)) << 32 | std::max(p, q));
        }
    std::sort(edges.begin(), edges.end());
    const auto rim = scene::rgba(kRim[0], kRim[1], kRim[2], 1);
    for (size_t i = 0, j; i < edges.size(); i = j) {
        for (j = i + 1; j < edges.size() && edges[j] == edges[i]; j++) {}
        if (j > i + 1) continue;
        const size_t p = 3 * size_t(edges[i] >> 32), q = 3 * size_t(edges[i] & UINT32_MAX);
        b.line({x[p], x[p + 1], x[p + 2]}, {x[q], x[q + 1], x[q + 2]}, rim, rim, 0.7);
    }
    add_filaments(b, s.swallowtail, o, kThread, 0.8), add_filaments(b, s.umbilic, o, kThread, 0.8);
    return bar;
}

std::vector<std::array<uint8_t, 3>> halo_colours() {
    return ramp({{0, {176, 76, 255}}, {0.3, {255, 79, 134}}, {0.6, {255, 154, 53}}, {1, {255, 227, 77}}});
}
// the group catalogue's halos
HaloSet halos_of(const Request& q, Progress* progress) {
    stage(progress, "reading the halos");
    HaloRequest r;
    r.kind = "groups", r.mass = "m200c", r.source = "catalogue", r.want_radius = true;
    HaloSet h = read_halos(sim_root(*q.out), *q.out->snap, r);
    check(progress);
    const auto box = periodic_of(*q.out);            // (the halos' places are the simulation box's own)
    if (box.side[0] > 0 && h.box_mpc > 0 && std::abs(h.box_mpc - box.side[0]) > 1e-3 * box.side[0])
        throw std::runtime_error("the group catalogue is of another box (" + fmt_g(h.box_mpc, 4) + " Mpc)");
    return h;
}
// the heaviest of those in the window (also an image), the heaviest first; 'found': how many there are
std::vector<size_t> halos_in(const HaloSet& h, const Request& q, size_t most, size_t* found = nullptr) {
    const auto box = periodic_of(*q.out);
    std::vector<size_t> in;
    for (size_t i = 0; i < h.size(); i++) {
        if (!(h.mass_msun[i] > 0) || !(h.r_mpc[i] > 0)) continue;
        bool inside = true;
        for (size_t k = 0; k < 3; k++) {
            const double L = box.side[k], c = h.pos_mpc[i][k];
            const double at = L > 0 ? c + L * std::ceil((q.lo[k] - c) / L) : c;
            inside = inside && at >= q.lo[k] && at <= q.hi[k];
        }
        if (inside) in.push_back(i);
    }
    if (found) *found = in.size();
    most = std::min(most, in.size());
    std::partial_sort(in.begin(), in.begin() + std::ptrdiff_t(most), in.end(),
                      [&](size_t a, size_t c) { return h.mass_msun[a] != h.mass_msun[c] ? h.mass_msun[a] > h.mass_msun[c] : a < c; });
    in.resize(most);
    return in;
}
// the heaviest halos of the window as balls of their R200c; their masses' range (log10 Msun)
std::optional<std::pair<double, double>> add_halos(scene::Builder& b, const Request& q, const std::vector<std::array<uint8_t, 3>>& colours,
                                                   double glow, std::string* note, Progress* progress) {
    const HaloSet h = halos_of(q, progress);
    size_t found = 0;
    const std::vector<size_t> in = halos_in(h, q, kMostHalos, &found);
    if (in.empty()) return std::nullopt;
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

// the colours' top: what nine tenths of the lines' points stay below, a round number
double top_speed(std::vector<double>& all) {
    std::nth_element(all.begin(), all.begin() + std::ptrdiff_t(all.size() * 9 / 10), all.end());
    const double p90 = std::max(1e-3, all[all.size() * 9 / 10]), ten = std::pow(10.0, std::floor(std::log10(p90)));
    return ten * (p90 / ten <= 1.5 ? 1.5 : p90 / ten <= 2 ? 2 : p90 / ten <= 3 ? 3 : p90 / ten <= 4 ? 4 : p90 / ten <= 5 ? 5 : p90 / ten <= 7 ? 7 : 10);
}

// the velocity in the whole box (km/s), smoothed, and the density where there is one: the grid of the map's flow lines at
// their default resolution, read once for both
struct BoxFlow {
    scene::Values v[3], rho;
    double mean = 0;                             // of the density; 0: none there
};
BoxFlow box_flow(const Request& q, double smooth_mpc, Progress* progress) {
    stage(progress, "reading the velocity");
    flow::Progress stop;
    if (progress) stop.cancel_too = &progress->cancel;
    const std::shared_ptr<const flow::FlowGrid> g = flow::flow_grid(q.out, &stop, 256);
    check(progress);
    BoxFlow f;
    const size_t n = size_t(g->m * g->m * g->m);
    for (size_t c = 0; c < 3; c++) {
        scene::Values& u = f.v[c];
        u.shape = {g->m, g->m, g->m}, u.periodic = q.out->wraps();
        std::tie(u.lo, u.hi) = whole(*q.out);
        u.v.resize(n);
        const float* v = g->vel();
        for (size_t i = 0; i < n; i++) u.v[i] = v[3 * i + c] * g->scale();
        scene::smooth(u, smooth_mpc);
        check(progress);
    }
    if (g->has_rho()) {
        f.rho.shape = f.v[0].shape, f.rho.lo = f.v[0].lo, f.rho.hi = f.v[0].hi, f.rho.periodic = f.v[0].periodic;
        f.rho.v.assign(g->dens(), g->dens() + n);
        for (const float v : f.rho.v) f.mean += v;
        f.mean /= double(n);
    }
    return f;
}

// the matter's motion around voids: from a small sphere in each, lines along the flow relative to the void's middle; the
// colours' top speed (km/s)
double add_outflow(scene::Builder& b, const Request& q, const std::vector<Sphere>& voids, double smooth_mpc, double most_lines,
                   double reach, const std::vector<std::array<uint8_t, 3>>& colours, double pixels, Progress* progress) {
    const BoxFlow box = box_flow(q, smooth_mpc, progress);
    const auto& f = box.v;
    const scene::Values& rho = box.rho;
    const double mean = box.mean;
    stage(progress, "following the flow", int64_t(voids.size()));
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
    std::vector<double> all;
    for (const auto& v : paths)
        for (const Path& p : v) all.insert(all.end(), p.speed.begin(), p.speed.end());
    if (all.empty()) throw std::runtime_error("no flow out of the voids here");
    const double fast = top_speed(all);
    auto colour = [&](double v) {
        const auto& c = colours[size_t(std::lround(255 * std::clamp(v / fast, 0.0, 1.0)))];
        return scene::rgba(c[0], c[1], c[2], 1);
    };
    for (const auto& v : paths)
        for (const Path& p : v)
            for (size_t i = 0; i + 1 < p.x.size(); i++) b.line(p.x[i], p.x[i + 1], colour(p.speed[i]), colour(p.speed[i + 1]), pixels);
    return fast;
}

// ----------------------------------------------------------------------------------------------- the flow into clusters
// the clusters to choose from, the heaviest first; 'halos': the group catalogue's heavy enough to be drawn near one of them
struct Clusters {
    std::vector<Cluster> list;
    HaloSet halos;
    bool peaks = false;                          // (no halos: peaks of the density)
    bool complete = true;                        // false: the catalogue could not be read, tried again next time
    std::string note;
};
scene::Values values_of(const vol::Average& a, bool periodic) {
    scene::Values f;
    f.v.assign(a.values, a.values + a.size()), f.shape = a.shape, f.lo = a.lo, f.hi = a.hi, f.periodic = periodic;
    return f;
}
double apart(const V3& a, const V3& b, const scene::Periodic& box) {
    double s = 0;
    for (size_t k = 0; k < 3; k++) {
        double d = a[k] - b[k];
        if (box.side[k] > 0) d -= box.side[k] * std::round(d / box.side[k]);
        s += d * d;
    }
    return std::sqrt(s);
}
void cut_at_box(Request& q) {                    // (nothing lies beyond the faces of a box that is not periodic)
    if (q.out->wraps()) return;
    const auto [lo, hi] = whole(*q.out);
    for (size_t k = 0; k < 3; k++) q.lo[k] = std::max(q.lo[k], lo[k]), q.hi[k] = std::min(q.hi[k], hi[k]);
}

// without a group catalogue: the peaks of the density smoothed at 1 Mpc, the densest first
std::vector<Cluster> densest_peaks(const Request& q, Progress* progress) {
    stage(progress, "averaging");
    const auto [lo, hi] = whole(*q.out);
    scene::Values f = values_of(vol::average_window(q.out, "density", "", lo, hi, 256, progress), q.out->wraps());
    stage(progress, "finding the clusters");
    scene::smooth(f, 1.0);
    check(progress);
    const V3 h = f.cell();
    const auto& n = f.shape;
    std::vector<std::vector<std::pair<float, V3>>> found(static_cast<size_t>(n[0]));
    vol::parallel_for(n[0], [&](int64_t a) {
        for (int64_t b = 0; b < n[1]; b++)
            for (int64_t c = 0; c < n[2]; c++) {
                const float v = f.v[size_t((a * n[1] + b) * n[2] + c)];
                bool top = v > 5;
                for (int e = 0; e < 27 && top; e++) {
                    const int64_t i = (a + e / 9 - 1 + n[0]) % n[0], j = (b + e / 3 % 3 - 1 + n[1]) % n[1], k = (c + e % 3 - 1 + n[2]) % n[2];
                    top = f.v[size_t((i * n[1] + j) * n[2] + k)] <= v;
                }
                if (top) found[size_t(a)].push_back({v, V3{f.lo[0] + (double(a) + 0.5) * h[0], f.lo[1] + (double(b) + 0.5) * h[1], f.lo[2] + (double(c) + 0.5) * h[2]}});
            }
    }, progress);
    std::vector<std::pair<float, V3>> all;
    for (const auto& v : found) all.insert(all.end(), v.begin(), v.end());
    std::sort(all.begin(), all.end(), std::greater<>());
    const auto box = periodic_of(*q.out);
    std::vector<Cluster> out;
    for (const auto& peak : all) {
        const V3& x = peak.second;
        if (out.size() >= kMostPeaks) break;
        if (std::all_of(out.begin(), out.end(), [&](const Cluster& c) { return apart(c.centre, x, box) > 2; })) out.push_back({x});
    }
    return out;
}

// its centre (the middle of the mass in a shrinking sphere) and R200c, within which the mean density is 200 times the
// critical; false: it is nowhere that dense on this grid
bool measure(Cluster& c, const Request& q0) {
    Request q = q0;
    const auto side = q.out->length();
    const double half = std::min(4.0, 0.5 * std::min({side[0], side[1], side[2]}));
    for (size_t k = 0; k < 3; k++) q.lo[k] = c.centre[k] - half, q.hi[k] = c.centre[k] + half;
    cut_at_box(q);
    const vol::Average f = vol::average_window(q.out, "density", "", q.lo, q.hi, 256);
    V3 h;
    for (size_t k = 0; k < 3; k++) h[k] = (f.hi[k] - f.lo[k]) / double(f.shape[k]);
    const auto cells = [&](const auto& fn) {     // fn(its middle, its density)
        for (int64_t i = 0; i < f.shape[0]; i++)
            for (int64_t j = 0; j < f.shape[1]; j++)
                for (int64_t k = 0; k < f.shape[2]; k++)
                    fn(V3{f.lo[0] + (double(i) + 0.5) * h[0], f.lo[1] + (double(j) + 0.5) * h[1], f.lo[2] + (double(k) + 0.5) * h[2]},
                       std::max(0.0, double(f.values[size_t((i * f.shape[1] + j) * f.shape[2] + k)])));
    };
    const double cell = std::max({h[0], h[1], h[2]});
    for (double r = 1.5; r > std::max(0.25, 1.5 * cell); r *= 0.85) {
        double sum = 0, at[3] = {0, 0, 0};
        cells([&](const V3& x, double rho) {
            double d2 = 0;
            for (size_t k = 0; k < 3; k++) d2 += (x[k] - c.centre[k]) * (x[k] - c.centre[k]);
            if (d2 > r * r) return;
            sum += rho;
            for (size_t k = 0; k < 3; k++) at[k] += rho * x[k];
        });
        if (sum > 0)
            for (size_t k = 0; k < 3; k++) c.centre[k] = at[k] / sum;
    }
    // the mass by distance: each cell in parts of at most 0.1 Mpc
    constexpr double kBin = 0.01;
    const int parts = std::clamp(int(std::ceil(cell / 0.1)), 1, 8);
    std::vector<double> mass(size_t(std::ceil(half / kBin)), 0.0);
    const double part = h[0] * h[1] * h[2] / (parts * parts * parts);
    cells([&](const V3& x, double rho) {
        for (int e = 0; e < parts * parts * parts; e++) {
            const int at[3] = {e / parts / parts, e / parts % parts, e % parts};
            double d2 = 0;
            for (size_t k = 0; k < 3; k++) {
                const double d = x[k] + ((at[k] + 0.5) / parts - 0.5) * h[k] - c.centre[k];
                d2 += d * d;
            }
            if (const size_t j = size_t(std::sqrt(d2) / kBin); j < mass.size()) mass[j] += rho * part;
        }
    });
    const theory::Cosmo cosmo = cosmology(*q.out).c;
    const double a = 1 / (1 + q.out->redshift.value_or(0)), e = flow::hubble_rate(a, cosmo) / (100 * cosmo.h);
    const double over = 200 * e * e * a * a * a / cosmo.omega_m;      // times the mean density of matter
    double in = 0;
    for (size_t j = 0; j < mass.size(); j++) {
        in += mass[j];
        const double r = double(j + 1) * kBin, v = 4.0 / 3 * M_PI * r * r * r;
        if (r < cell) continue;
        if (in < over * v) {
            if (r < cell + kBin) break;          // (not that dense in its own middle)
            c.radius = r - 0.5 * kBin;
            break;
        }
    }
    c.mass = 4.0 / 3 * M_PI * std::pow(c.radius, 3) * over * cosmo.omega_m * kRhoCrit * std::pow(cosmo.h, 2);
    return c.radius > 0;
}

// lines along the velocity 'v' less 'bulk', from 'n' places spread evenly over a sphere around the cluster to its R200c
// (those that go to a neighbour or out are left out), with the speed toward it along them
struct Path {
    std::vector<V3> x;
    std::vector<double> infall;
};
std::vector<Path> lines_into(const Cluster& c, const scene::Values (&v)[3], const V3& bulk, int n, double from,
                             const std::function<bool(const V3&)>& in_window, Progress* progress, bool alone) {
    const auto velocity = [&](const V3& p, double u[3]) {
        for (size_t k = 0; k < 3; k++) u[k] = v[k].at(p) - bulk[k];
        return std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    };
    std::vector<Path> paths(static_cast<size_t>(n));
    const double step = 0.04 * c.radius, far = from * c.radius;
    const auto follow = [&](int64_t i) {         // (a golden spiral)
        const double z = 1 - 2 * (double(i) + 0.5) / n, w = std::sqrt(1 - z * z), t = M_PI * (1 + std::sqrt(5.0)) * (double(i) + 0.5);
        V3 p{c.centre[0] + far * w * std::cos(t), c.centre[1] + far * w * std::sin(t), c.centre[2] + far * z};
        Path path;
        bool in = false;
        for (int k = 0; k < 1000; k++) {
            double u[3], m[3], r = 0, out = 0;
            const double speed = velocity(p, u);
            for (size_t d = 0; d < 3; d++) r += (p[d] - c.centre[d]) * (p[d] - c.centre[d]), out += u[d] * (p[d] - c.centre[d]);
            r = std::sqrt(r);
            path.x.push_back(p), path.infall.push_back(-out / std::max(r, 1e-9));
            in = r <= c.radius;
            if (!(speed > 0) || in) break;
            V3 mid = p;
            for (size_t d = 0; d < 3; d++) mid[d] += 0.5 * step * u[d] / speed;
            const double half = velocity(mid, m);
            if (!(half > 0)) break;
            for (size_t d = 0; d < 3; d++) p[d] += step * m[d] / half;
            if (!in_window(p)) break;
        }
        if (in) paths[size_t(i)] = std::move(path);
    };
    if (alone)
        for (int64_t i = 0; i < n; i++) follow(i);
    else vol::parallel_for(n, follow, progress);
    return paths;
}

// ... drawn; the colours' top speed (km/s)
double add_lines(scene::Builder& b, const std::vector<Path>& paths, const std::vector<std::array<uint8_t, 3>>& colours) {
    std::vector<double> all;
    for (const Path& p : paths) all.insert(all.end(), p.infall.begin(), p.infall.end());
    if (all.empty()) throw std::runtime_error("nothing falls in here");
    const double fast = top_speed(all);
    auto colour = [&](double v) {
        const auto& k = colours[size_t(std::lround(255 * std::clamp(v / fast, 0.0, 1.0)))];
        return scene::rgba(k[0], k[1], k[2], 1);
    };
    for (const Path& p : paths)                  // (three steps a piece: shorter ones show their joints)
        for (size_t i = 0, j; i + 1 < p.x.size(); i = j) {
            j = std::min(i + 3, p.x.size() - 1);
            b.line(p.x[i], p.x[j], colour(p.infall[i]), colour(p.infall[j]), 0.75);
        }
    return fast;
}

// the flow into one cluster, in its own rest frame: that of the mass within R200c
double add_infall(scene::Builder& b, const Request& q, const Cluster& c, const std::vector<std::array<uint8_t, 3>>& colours, Progress* progress) {
    stage(progress, "reading the velocity");
    const vol::Average rho = vol::average_window(q.out, "density", "", q.lo, q.hi, 256, progress);
    scene::Values f[3];
    V3 bulk{0, 0, 0};
    for (size_t k = 0; k < 3; k++) {
        f[k] = values_of(vol::average_window(q.out, "velocity", std::string(1, "xyz"[k]), q.lo, q.hi, 256, progress), false);
        const V3 h = f[k].cell();
        double sum = 0;
        for (int64_t i = 0; i < rho.size(); i++) {
            const int64_t at[3] = {i / (rho.shape[1] * rho.shape[2]), i / rho.shape[2] % rho.shape[1], i % rho.shape[2]};
            double d2 = 0;
            for (size_t j = 0; j < 3; j++) d2 += std::pow(f[k].lo[j] + (double(at[j]) + 0.5) * h[j] - c.centre[j], 2);
            if (d2 > c.radius * c.radius || !(rho.values[i] > 0)) continue;
            sum += rho.values[i], bulk[k] += double(rho.values[i]) * f[k].v[size_t(i)];
        }
        bulk[k] /= std::max(sum, 1e-30);
        scene::smooth(f[k], std::max(h[0], 0.2 * c.radius));
        check(progress);
    }
    stage(progress, "following the flow");
    const auto in_window = [&](const V3& p) {
        for (size_t d = 0; d < 3; d++)
            if (p[d] < q.lo[d] || p[d] > q.hi[d]) return false;
        return true;
    };
    return add_lines(b, lines_into(c, f, bulk, 360, 0.94 * kClusterReach, in_window, progress, false), colours);
}

// ... into each of these, on the whole box's own flow
double add_infalls(scene::Builder& b, const Request& q, const std::vector<Cluster>& clusters, const std::vector<std::array<uint8_t, 3>>& colours,
                   Progress* progress) {
    const BoxFlow box = box_flow(q, 0, progress);
    stage(progress, "following the flow", int64_t(clusters.size()));
    const V3 h = box.v[0].cell();
    const double most = clusters.empty() ? 0 : std::max_element(clusters.begin(), clusters.end(), [](const Cluster& x, const Cluster& y) { return x.radius < y.radius; })->radius;
    const auto [lo, hi] = whole(*q.out);
    const double side = std::min({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
    const bool wraps = q.out->wraps();
    const auto in_window = [&, lo = lo, hi = hi](const V3& p) {
        for (size_t d = 0; d < 3 && !wraps; d++)
            if (p[d] < lo[d] || p[d] > hi[d]) return false;
        return true;
    };
    std::vector<std::vector<Path>> of(clusters.size());
    vol::parallel_for(int64_t(clusters.size()), [&](int64_t j) {
        const Cluster& c = clusters[size_t(j)];
        V3 bulk{0, 0, 0};
        double sum = 0;
        const int reach = int(std::ceil(c.radius / h[0]));
        for (int e = -reach; e <= reach; e++)
            for (int f = -reach; f <= reach; f++)
                for (int g = -reach; g <= reach; g++) {
                    const V3 p{c.centre[0] + e * h[0], c.centre[1] + f * h[1], c.centre[2] + g * h[2]};
                    if (apart(p, c.centre, {}) > c.radius) continue;
                    const double rho = box.mean > 0 ? std::max(0.0, box.rho.at(p)) : 1;
                    sum += rho;
                    for (size_t k = 0; k < 3; k++) bulk[k] += rho * box.v[k].at(p);
                }
        for (double& v : bulk) v /= std::max(sum, 1e-30);
        const double size = c.radius / most;
        of[size_t(j)] = lines_into(c, box.v, bulk, 40 + int(260 * size * size), std::min(kInfallReach, 0.15 * side / c.radius), in_window, nullptr, true);
    }, progress, true);
    std::vector<Path> all;
    for (auto& v : of) all.insert(all.end(), std::make_move_iterator(v.begin()), std::make_move_iterator(v.end()));
    return add_lines(b, all, colours);
}

// its R200c, and the halos around it; false: there are none
bool add_cluster(scene::Builder& b, const Request& q, const Cluster& c, const HaloSet& halos) {
    b.sphere(c.centre, c.radius, scene::rgba(kGlass[0], kGlass[1], kGlass[2], 0.16), false);
    b.sphere(c.centre, c.radius, scene::rgba(kGlass[0], kGlass[1], kGlass[2], 1));
    for (size_t k = 0; k < 3; k++)               // (three great circles: seen through anything in front)
        for (int i = 0; i < 60; i++) {
            V3 u = c.centre, v = c.centre;
            u[k] += c.radius * std::cos(i * M_PI / 30), u[(k + 1) % 3] += c.radius * std::sin(i * M_PI / 30);
            v[k] += c.radius * std::cos((i + 1) * M_PI / 30), v[(k + 1) % 3] += c.radius * std::sin((i + 1) * M_PI / 30);
            b.line(u, v, scene::rgba(230, 245, 255, 1), scene::rgba(230, 245, 255, 1), 1.8);
        }
    bool near = false;
    const auto box = periodic_of(*q.out);
    for (size_t i : halos_in(halos, q, kMostNeighbours + 1)) {
        if (halos.mass_msun[i] < c.mass * kLeastNeighbour || apart(halos.pos_mpc[i], c.centre, box) < 1e-6 * c.radius) continue;
        b.ball(halos.pos_mpc[i], halos.r_mpc[i], scene::rgba(kNeighbour[0], kNeighbour[1], kNeighbour[2], 0.12)), near = true;
    }
    return near;
}

std::string fixed(double v, int digits) {
    char b[32];
    std::snprintf(b, sizeof b, "%.*f", digits, v);
    return b;
}
std::string mass_text(double m) {                // 1.3×10¹⁴ M☉
    const double k = std::floor(std::log10(m)), x = std::round(10 * m / std::pow(10.0, k)) / 10;
    return fixed(x >= 10 ? 1 : x, 1) + "×" + decade_text(int64_t(k) + (x >= 10)) + " M☉";
}

// a round top for a scale from 1: what nine tenths of the values stay below
double round_top(std::vector<double> v) {
    if (v.empty()) return 2;
    std::sort(v.begin(), v.end());
    const double x = v[(v.size() - 1) * 9 / 10];
    return std::max(1.5, x < 3 ? std::ceil(2 * x) / 2 : std::ceil(x));
}

// every void as the deep part of its basin, coloured by what it is in a later output
void add_fates(scene::Builder& b, const Request& q, const tables::Fates& f, Built& r, Progress* progress) {
    if (q.later < 1 || size_t(q.later) >= f.at.size()) throw std::runtime_error("needs a later snapshot");
    const auto& then = f.at[size_t(q.later)];
    r.smoothing = f.sigma;
    std::vector<double> level = bodies::levels(f);
    std::vector<size_t> rows;
    for (size_t v = 0; v < f.size(); v++) {
        if (then.fate[v] == tables::Fate::unknown) level[v] = std::numeric_limits<double>::quiet_NaN();
        if (std::isfinite(level[v])) rows.push_back(v);
    }
    if (rows.size() > size_t(kMostFates)) {
        std::stable_sort(rows.begin(), rows.end(), [&](size_t a, size_t c) { return f.radius[a] > f.radius[c]; });
        for (size_t i = size_t(kMostFates); i < rows.size(); i++) level[rows[i]] = std::numeric_limits<double>::quiet_NaN();
        r.note = "the " + std::to_string(kMostFates) + " largest voids";
    }
    const auto l = q.out->lo();
    stage(progress, "finding the surfaces");
    const auto all = bodies::alone(f, {l[0], l[1], l[2]}, level, f.sigma / (rows.size() > 150 ? 2 : 3), progress);
    if (all.empty()) r.note = "no voids at " + fmt_g(f.sigma, 3) + " Mpc";
    // (many bodies are small ones, and more of them lie behind each other: then the blue ones are fainter, as much light passes)
    const double lives = 1 - std::pow(1 - 0.24, std::cbrt(150.0 / double(std::max<size_t>(all.size(), 150))));
    constexpr std::array<int, 3> kLives{72, 150, 255}, kMerged{255, 193, 56}, kCollapsed{240, 50, 48};
    for (const auto& v : all) {
        const auto was = then.fate[size_t(v.row)];
        const auto& [c, opacity] = was == tables::Fate::merged ? std::pair{kMerged, 0.46} : was == tables::Fate::collapsed ? std::pair{kCollapsed, 0.80} : std::pair{kLives, lives};
        b.surface(v.x, v.normal, v.tri, scene::rgba(c[0], c[1], c[2], opacity));
    }
    r.head = "At " + at_redshift(then.redshift), r.later = then.redshift;
    for (const auto& [c, text] : {std::pair{kLives, "Lives on"}, {kMerged, "Merged"}, {kCollapsed, "Collapsed"}})
        r.key.push_back({{uint8_t(c[0]), uint8_t(c[1]), uint8_t(c[2])}, text});
}

// the void of this row (-1: of those the map and the lists show, the one with the most voids inside it) with those inside it
std::pair<int64_t, bodies::Group> group_of(const tables::Tree& t, const V3& corner, const VoidCatalogue& voids, int64_t row) {
    if (row >= 0 && size_t(row) < voids.size()) return {row, bodies::group_at(t, corner, voids.centres[size_t(row)], kMostInside)};
    std::vector<int64_t> rows;
    std::vector<V3> places;
    for (const bool shown : {true, false}) {
        for (size_t k = 0; k < voids.size(); k++)
            if (!shown || (k < voids.shown.size() && voids.shown[k])) rows.push_back(int64_t(k)), places.push_back(voids.centres[k]);
        if (!rows.empty()) break;
    }
    auto [i, g] = bodies::fullest_group(t, corner, places, kMostInside);
    return {i < 0 ? i : rows[size_t(i)], std::move(g)};
}

// a void opened up: around it glass, the voids inside it, and on the lowest point of the wall between two a ball
void add_inside(scene::Builder& b, const Request& q, Built& r, Progress* progress) {
    const auto t = tables::read_tree(q.table);
    r.smoothing = t->sigma;
    const auto l = q.out->lo();
    const V3 corner{l[0], l[1], l[2]};
    if (!q.voids || !q.voids->size()) throw std::runtime_error("no voids here");
    const auto g = group_of(*t, corner, *q.voids, q.row).second;
    stage(progress, "finding the surfaces");
    const auto o = bodies::open(*t, corner, g, progress);
    static const std::array<std::array<int, 3>, bodies::kColours> kColour{{{70, 150, 235}, {60, 200, 190}, {150, 120, 235}, {80, 200, 110}, {225, 95, 170}, {190, 210, 60}}};
    b.surface(o.outer.x, o.outer.normal, o.outer.tri, scene::rgba(200, 222, 255, 0.55), true);
    for (size_t v = 0; v < o.voids.size(); v++) {
        const auto& c = kColour[size_t(o.colour[v])];
        b.surface(o.voids[v].x, o.voids[v].normal, o.voids[v].tri, scene::rgba(c[0], c[1], c[2], 0.55));
    }
    if (o.walls.empty()) {
        r.note = "no voids inside that stand out from the noise";
        return;
    }
    std::vector<double> ratios;
    for (const auto& w : o.walls) ratios.push_back(w.ratio);
    const double top = round_top(ratios);
    const auto colours = ramp({{0, {255, 255, 255}}, {0.35, {255, 214, 120}}, {0.7, {255, 90, 50}}, {1, {190, 10, 40}}});
    for (const auto& w : o.walls) {
        const auto& c = colours[size_t(std::lround(255 * std::clamp((w.ratio - 1) / (top - 1), 0.0, 1.0)))];
        b.ball(w.at, 0.015 * (q.hi[0] - q.lo[0]), scene::rgba(c[0], c[1], c[2], 0));
    }
    r.bar = Bar{"wall / void centre density", 1, top, false, colours};
    r.key.push_back({{255, 214, 120}, "Lowest point of a wall"});
    r.note = std::to_string(o.walls.size()) + (o.walls.size() == 1 ? " void inside" : " voids inside");
}

std::mutex& g_lock = *new std::mutex;                // (never destroyed: worker threads may outlive main)
std::list<std::pair<std::string, std::shared_ptr<const Built>>>& g_built = *new std::list<std::pair<std::string, std::shared_ptr<const Built>>>;
constexpr double kBuiltBytes = 1.5e9;                // kept at most, the last one whatever its size
constexpr size_t kBuiltMost = 8;

int64_t bytes_of(const Built& b) { return b.volume->bytes() + (b.scene ? b.scene->bytes() : 0); }
int64_t held_locked() {
    int64_t n = 0;
    for (const auto& [k, b] : g_built) n += bytes_of(*b);
    return n;
}

// the request as it is built: the window in whole cells, as the volume's, and the smoothing it takes
Request settled(Request q) {
    if (const Preset* p = find(q.id); p && p->of == Of::cluster) std::tie(q.lo, q.hi) = whole(*q.out);
    const auto l = q.out->lo(), n = q.out->length();
    const double c = double(q.out->n);
    const auto w = view3d::cell_window(q.lo, q.hi, {l[0], l[1], l[2]}, {n[0] / c, n[1] / c, n[2] / c}, q.out->n);
    q.lo = w.lo, q.hi = w.hi;
    const auto range = smoothing_of(q);
    q.smoothing = !range ? 0 : q.smoothing > 0 ? std::max(q.smoothing, range->least) : range->value;
    return q;
}

std::shared_ptr<const Built> kept_as(const std::string& key) {
    std::lock_guard<std::mutex> l(g_lock);
    for (auto it = g_built.begin(); it != g_built.end(); ++it)
        if (it->first == key) {
            g_built.splice(g_built.end(), g_built, it);
            return g_built.back().second;
        }
    return nullptr;
}

std::pair<std::string, std::shared_ptr<const Clusters>>& g_clusters = *new std::pair<std::string, std::shared_ptr<const Clusters>>;

// (kept for the output shown: the next cluster needs only its own surroundings)
std::shared_ptr<const Clusters> clusters_of(const Request& q, Progress* progress) {
    std::string key = q.out->root;
    if (const FieldFile* f = q.out->file("density")) key += "|" + file_identity(f->path).value_or("-");
    if (has_catalogue(*q.out))
        for (const auto& f : groupcat_files(sim_root(*q.out), *q.out->snap)) key += "|" + file_identity(f).value_or("-");
    {
        std::lock_guard<std::mutex> l(g_lock);
        if (g_clusters.second && g_clusters.first == key) return g_clusters.second;
    }
    auto r = std::make_shared<Clusters>();
    if (has_catalogue(*q.out)) {
        try {
            const HaloSet h = halos_of(q, progress);
            for (size_t i : halos_in(h, q, kMostClusters))
                if (r->list.size() < kLeastClusters || h.mass_msun[i] >= kClusterMass) r->list.push_back({h.pos_mpc[i], h.r_mpc[i], h.mass_msun[i]});
            for (size_t i = 0; i < h.size() && !r->list.empty(); i++)
                if (h.mass_msun[i] >= r->list.back().mass * kLeastNeighbour) {
                    r->halos.id.push_back(h.id[i]), r->halos.pos_mpc.push_back(h.pos_mpc[i]);
                    r->halos.mass_msun.push_back(h.mass_msun[i]), r->halos.r_mpc.push_back(h.r_mpc[i]);
                }
        } catch (const lamina::Cancelled&) {
            throw;
        } catch (const std::exception& e) {
            r->note = std::string("no halos: ") + e.what(), r->complete = false;
        }
    }
    if (r->list.empty()) {
        auto peaks = densest_peaks(q, progress);
        stage(progress, "measuring the clusters", int64_t(peaks.size()));
        for (Cluster& c : peaks) {
            check(progress);
            if (measure(c, q)) r->list.push_back(c);
            if (progress) progress->done++;
        }
        std::stable_sort(r->list.begin(), r->list.end(), [](const Cluster& x, const Cluster& y) { return x.mass > y.mass; });
        // (two peaks of one cluster)
        const auto box = periodic_of(*q.out);
        std::vector<Cluster> own;
        for (const Cluster& c : r->list)
            if (own.size() < kLeastClusters && std::all_of(own.begin(), own.end(), [&](const Cluster& o) { return apart(o.centre, c.centre, box) > o.radius; })) own.push_back(c);
        r->list = std::move(own), r->peaks = true;
        if (r->list.empty() && !peaks.empty()) throw std::runtime_error("no cluster here as dense as 200 times the critical density on this grid");
        if (r->note.empty()) r->note = has_catalogue(*q.out) ? "no halos with an M₂₀₀c: the densest peaks" : "no group catalogue: the densest peaks";
    }
    std::lock_guard<std::mutex> l(g_lock);
    if (r->complete) g_clusters = {key, r};
    return r;
}
}  // namespace

std::vector<Cluster> clusters(const std::shared_ptr<const OutputSet>& o, vol::Progress* progress) {
    Request q;
    q.id = "cluster", q.out = o;
    std::tie(q.lo, q.hi) = whole(*o);
    return clusters_of(q, progress)->list;
}

std::string cluster_line(const std::vector<Cluster>& all, size_t k) {
    return std::to_string(k + 1) + " · " + mass_text(all[k].mass) + " · R₂₀₀c " + fixed(all[k].radius, 2) + " Mpc";
}

std::shared_ptr<const Built> kept(const Request& q) {
    return find(q.id) && q.out ? kept_as(key_of(settled(q))) : nullptr;
}

std::shared_ptr<const Built> build(const Request& q0, Progress* progress, const std::function<void(std::shared_ptr<const Built>)>& first) {
    const Preset* p = find(q0.id);
    if (!p || !q0.out) throw std::invalid_argument("no such preset");
    if (const std::string why = why_not(q0.id, q0.out, q0.ics, q0.ic_roots); !why.empty()) throw std::runtime_error(why);
    Request q = settled(q0);
    const std::string key = key_of(q);
    if (auto b = kept_as(key)) return b;
    const OutputSet& o = *q.out;
    auto r = std::make_shared<Built>();
    r->smoothing = q.smoothing;
    auto say = [&](const std::string& what) { r->note += (r->note.empty() || what.empty() ? "" : " · ") + what; };
    // a part the picture can do without: left out with the reason, and tried again next time
    bool whole_picture = true;
    auto unless = [&](const char* what, const std::function<void()>& part) {
        try {
            part();
        } catch (const lamina::Cancelled&) {
            throw;
        } catch (const std::exception& e) {
            say(what + std::string(": ") + e.what());
            whole_picture = false;
        }
    };
    // the volume is there, its shapes come: shown meanwhile without them
    auto volume_there = [&] {
        check(progress);
        if (!first) return;
        auto b = std::make_shared<Built>(*r);
        b->note.clear();
        first(b);
    };
    scene::Builder b(q.lo, q.hi, periodic_of(o));
    b.scene.key = key;
    b.scene.fog = 0.45;
    auto skeleton = [&](double opacity) {
        std::string why;
        const auto in = skel::inputs(o, q.ics, q.ic_roots, &why);
        if (!in) throw std::runtime_error(why);
        if (in->cosmo.no_omega) say(cosmology_note(in->cosmo));
        const auto s = skel::skeleton(*in, q.smoothing, progress);
        add_skeleton(b, *s, o, opacity, progress);
        for (const auto& [there, c, text] : {std::tuple{!s->tri.empty(), kWall, "Walls"}, {!s->swallowtail.empty(), kFilament, "Filaments (swallowtail)"},
                                             {!s->umbilic.empty(), kUmbilic, "Filaments (umbilic)"}})
            if (there) r->key.push_back({{uint8_t(c[0]), uint8_t(c[1]), uint8_t(c[2])}, text});
        if (r->key.empty()) say("nothing has folded yet at " + fmt_g(q.smoothing, 3) + " Mpc");
    };
    if (q.id == "ages") {
        r->field = "density", r->look = web(0.03, {0.55, 0.60, 0.70}, 1.5, 60);
        r->volume = field_volume(q, "density", progress);
        volume_there();
        const auto in = skel::inputs(o, q.ics, q.ic_roots);
        if (!in) throw std::runtime_error("needs the initial conditions");
        if (in->cosmo.no_omega) say(cosmology_note(in->cosmo));
        const auto s = skel::skeleton(*in, q.smoothing, progress);
        r->bar = add_ages(b, *s, *in, o, progress);
        if (!r->bar) say("nothing has folded yet at " + fmt_g(q.smoothing, 3) + " Mpc");
        else r->key.push_back({{uint8_t(kRim[0]), uint8_t(kRim[1]), uint8_t(kRim[2])}, "Folding now"});
        if (!s->swallowtail.empty() || !s->umbilic.empty()) r->key.push_back({{uint8_t(kThread[0]), uint8_t(kThread[1]), uint8_t(kThread[2])}, "Filaments"});
    } else if (q.id == "cluster") {
        const auto known = clusters_of(q, progress);
        const auto& list = known->list;
        if (!known->note.empty()) say(known->note);
        whole_picture = known->complete;
        if (list.empty()) throw std::runtime_error("no clusters here");
        if (known->peaks) say(cosmology_note(cosmology(o)));
        for (size_t i = 0; i < list.size(); i++)
            r->clusters.push_back(cluster_line(list, i));
        r->cluster = std::clamp(q.cluster, 0, int(list.size()));
        r->field = "density";
        const auto colours = ramp({{0, {42, 85, 255}}, {0.4, {57, 198, 255}}, {0.75, {255, 224, 112}}, {1, {255, 90, 48}}});
        const auto infall = [&](double top) { r->bar = Bar{"infall speed [km/s]", 0, top, false, colours, {}}; };
        r->key.push_back({{uint8_t(kGlass[0]), uint8_t(kGlass[1]), uint8_t(kGlass[2])}, "R₂₀₀c"});
        if (r->cluster == 0) {                       // the whole box
            r->look = web(0.06, {0.75, 0.75, 0.78}, 3, 80);
            r->volume = field_volume(q, "density", progress);
            volume_there();
            infall(add_infalls(b, q, list, colours, progress));
            b.scene.least_ball = 1.6;
            for (size_t i = 0; i < list.size(); i++) {
                b.ball(list[i].centre, list[i].radius, scene::rgba(kGlass[0], kGlass[1], kGlass[2], 0.3));
                r->places.push_back({int64_t(i) + 1, list[i].centre, list[i].radius});
            }
            say("the " + (list.size() > 1 ? std::to_string(list.size()) + " " : "") + "heaviest");
        } else {
            const Cluster& c = list[size_t(r->cluster - 1)];
            r->subject = "M₂₀₀c = " + mass_text(c.mass);
            const auto side = o.length();
            const double half = std::min(kClusterReach * c.radius, 0.5 * std::min({side[0], side[1], side[2]})), cell = side[0] / double(o.n);
            for (size_t k = 0; k < 3; k++) q.lo[k] = c.centre[k] - half, q.hi[k] = c.centre[k] + half;
            cut_at_box(q);
            r->look = web(0.08, {1, 1, 1}, 4, 400), r->look.gamma = 1.1;
            const auto& magma = lut("magma");    // (without its darkest part, which would hide what is behind)
            for (size_t i = 0; i < 256; i++)
                for (size_t k = 0; k < 3; k++) r->look.colours[i][k] = magma[3 * (80 + i * 175 / 255) + k];
            r->volume = field_volume(q, "density", progress);
            q.lo = r->volume->lo, q.hi = r->volume->hi;
            b = scene::Builder(q.lo, q.hi, periodic_of(o));
            b.scene.key = key, b.scene.fog = 0.45, b.scene.least_ball = 1.5;
            if (c.radius < 4 * cell) say("coarse grid: R₂₀₀c is " + fixed(c.radius / cell, 1) + " cells");
            infall(add_infall(b, q, c, colours, progress));
            if (add_cluster(b, q, c, known->halos)) r->key.push_back({{uint8_t(kNeighbour[0]), uint8_t(kNeighbour[1]), uint8_t(kNeighbour[2])}, "Halos"});
        }
    } else if (q.id == "skeleton") {
        r->field = "density", r->look = web(0.05, {0.55, 0.60, 0.70}, 1.5, 60);
        r->volume = field_volume(q, "density", progress);
        volume_there();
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
        volume_there();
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
        const auto voids = own_shapes(q);
        r->smoothing = voids->sigma;
        const auto rows = q.row >= 0 ? std::vector<int64_t>{q.row} : largest_shapes(q, *voids, kLargestVoids);
        if (q.row < 0) name_voids(q, *voids, rows, *r);
        r->field = "streams", r->volume_bar = true;
        r->volume = folds_volume(q, *voids, rows, progress);
        r->look.lo = std::log10(1.15), r->look.hi = std::log10(5.0), r->look.opacity = 0.95, r->look.gamma = 0.7, r->look.shade = true;
        r->look.colours = ramp({{0, {255, 122, 42}}, {0.45, {255, 174, 60}}, {0.85, {255, 229, 138}}, {1, {255, 244, 205}}});
        volume_there();
        add_glass(b, q, *voids, rows, {150, 205, 255}, q.row >= 0 ? 0.6 : 0.4, progress);
    } else if (of_catalogue(*p)) {
        r->field = "density", r->look = web(0.05, {0.75, 0.75, 0.78}, 3, 80);
        r->volume = field_volume(q, "density", progress);
        volume_there();
        add_voids(b, q, *r, progress);
    } else if (q.id == "halos") {
        r->field = "density", r->look = web(0.10, {0.42, 0.50, 0.72}, 1.5, 60);
        r->volume = field_volume(q, "density", progress);
        volume_there();
        const auto colours = halo_colours();
        b.scene.fog = 0.25, b.scene.least_ball = 1.6;
        if (const auto m = add_halos(b, q, colours, 0.38, &r->note, progress)) r->bar = Bar{std::string(kLog10) + "M₂₀₀c [M☉]", m->first, m->second, true, colours};
        else say("no halos here");
    } else if (q.id == "flow" && q.row < 0) {
        const auto voids = spheres_of(q, kLargestVoids, *r);
        r->field = "density", r->look = web(0.06, {0.75, 0.75, 0.78}, 3, 80);
        r->volume = field_volume(q, "density", progress);
        volume_there();
        const auto colours = ramp({{0, {42, 85, 255}}, {0.4, {57, 198, 255}}, {0.75, {255, 224, 112}}, {1, {255, 90, 48}}});
        const double fast = add_outflow(b, q, voids, 0.75 * smoothing_for(o.length()[0]), 184, 1.15, colours, 0.75, progress);
        r->bar = Bar{"speed in each void's frame [km/s]", 0, fast, false, colours};
    } else if (q.id == "fates") {
        stage(progress, "reading the voids");
        const auto f = tables::read_fates(q.table);
        r->field = "density", r->look = web(0.09, {0.62, 0.64, 0.70}, 2, 60);
        r->volume = field_volume(q, "density", progress);
        volume_there();
        add_fates(b, q, *f, *r, progress);
    } else if (q.id == "inside") {
        stage(progress, "reading the voids");
        r->field = "density", r->look = web(0.10, {0.70, 0.68, 0.72}, 2, 100);
        r->volume = field_volume(q, "density", progress);
        volume_there();
        add_inside(b, q, *r, progress);
    } else {                                         // the flow out of one void, with the walls and halos around it
        if (!q.voids || size_t(q.row) >= q.voids->size()) throw std::runtime_error("no void chosen");
        const Sphere s{q.voids->centres[size_t(q.row)], void_radius(*q.voids, q.row)};
        r->field = "density", r->look = web(0.10, {0.70, 0.68, 0.72}, 2, 100);
        r->volume = field_volume(q, "density", progress);
        volume_there();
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
    while (g_built.size() > 1 && (g_built.size() > kBuiltMost || double(held_locked()) > kBuiltBytes)) g_built.pop_front();
    return r;
}

Inside inside(const std::string& table, const OutputSet& o, const VoidCatalogue& voids, int64_t row) {
    const auto t = tables::read_tree(table);
    const auto l = o.lo();
    const auto [k, g] = group_of(*t, {l[0], l[1], l[2]}, voids, row);
    return {k, g.lo, g.hi};
}

int64_t held() {
    std::lock_guard<std::mutex> l(g_lock);
    return skel::held() + held_locked();
}

int64_t drop() {
    std::lock_guard<std::mutex> l(g_lock);
    const int64_t n = skel::drop() + held_locked();
    free_later(g_built);
    g_clusters = {};
    return n;
}

}  // namespace lamina::explore::presets
