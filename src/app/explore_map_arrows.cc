#include "explore_map_arrows.h"

#include <cstdio>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

#include "../analysis/explore/coarse_preview.h"
#include "../analysis/explore/explore_flow.h"
#include "../analysis/explore/explore_slice.h"
#include "../analysis/explore/grid_reads.h"
#include "explore_map_coarse.h"
#include "text.h"

namespace lamina::app {

namespace ex = lamina::explore;

std::string arrows_of(const ex::OutputSet& o, const std::string& field) {
    if (ex::is_vector_field(field) && o.ncomp(field) == o.dim) return field;
    const ex::FieldFile* v = o.file("velocity");
    return v && v->ncomp == o.dim ? "velocity" : "";
}

namespace {

class KeptArrows {
public:
    MadeArrows get(const std::string& key) {
        std::lock_guard<std::mutex> l(m_);
        const auto it = map_.find(key);
        return it == map_.end() ? nullptr : it->second;
    }
    void put(const std::string& key, MadeArrows a) {
        std::lock_guard<std::mutex> l(m_);
        if (map_.size() > 256) map_.clear();
        map_[key] = std::move(a);
    }

private:
    std::mutex m_;
    std::map<std::string, MadeArrows> map_;
};

KeptArrows& g_arrows = *new KeptArrows;

}  // namespace

std::string arrow_sources(const MapRequest& q) {
    const std::string of = q.arrows && q.out && !q.other && !q.zoom && q.hires.empty() ? arrows_of(*q.out, q.field) : "";
    if (of.empty()) return "";
    std::vector<std::string> files = ex::source_files(*q.out, of, of == q.field ? q.gradient : "stored");
    for (const std::string& f : ex::source_files(*q.out, "density")) files.push_back(f);
    std::string s;
    for (const std::string& f : files) s += ex::file_identity(f).value_or(f + ": gone") + ";";
    return s;
}

std::optional<MadeArrows> arrows_for(const MapRequest& q, bool wait) {
    const ex::OutputSet& o = *q.out;
    const std::string of = arrows_of(o, q.field);
    if (of.empty()) return nullptr;
    const double sigma = o.smooth_cells(q.smooth_mpc);
    const std::string gradient = of == q.field ? q.gradient : "stored";
    std::string key = arrow_sources(q);
    char b[160];
    std::snprintf(b, sizeof b, "|%d|%lld|%lld|%.9g|", q.axis, (long long)q.index, (long long)q.thickness, sigma);
    key += o.root + b + of + "|" + gradient;
    if (q.frame) {
        std::snprintf(b, sizeof b, "|%.9g,%.9g,%.9g,%.9g", q.frame->centre[0], q.frame->centre[1], q.frame->centre[2], q.frame->radius);
        key += b;
    }
    if (!q.voids.empty()) key += "|" + q.voids.key();
    if (auto kept = g_arrows.get(key)) return kept;
    if (!wait && (of == q.field ? o.computes_mean_field(of, gradient)
                                : !ex::plane_ready(o, of, q.axis, q.index, gradient, preview_min_bytes(), "")))
        return std::nullopt;
    ex::ArrowOptions ao;
    ao.thickness = q.thickness;
    if (q.frame) ao.motion = ex::flow::frame_motion(q.out, *q.frame);
    std::optional<ex::flow::SliceVoids> in;
    std::vector<std::array<double, 3>> motions;
    if (!q.voids.empty()) {
        const auto rest = rest_of(q.axis);
        const auto lo = o.lo(), len = o.length();
        const size_t a = size_t(rest[0]), b1 = size_t(rest[1]);
        const std::array<double, 2> from{lo[a], lo[b1]}, cell{len[a] / double(o.n), len[b1] / double(o.n)};
        in.emplace(q.voids, o, q.axis, lo[size_t(q.axis)] + (double(q.index) + 0.5) * o.cell(q.axis), rest, from, std::array<double, 2>{from[0] + len[a], from[1] + len[b1]});
        motions = ex::flow::frame_motions(q.out, in->frames());
        ao.motion_at = [&in, &motions, from, cell](double row, double column) {
            const int k = in->at({from[0] + row * cell[0], from[1] + column * cell[1]});
            return k < 0 ? std::nullopt : std::optional(motions[size_t(k)]);
        };
    }
    auto made = std::make_shared<const std::optional<ex::Arrows>>(ex::arrow_field(o, of, q.axis, q.index, 32, sigma, gradient, ao));
    g_arrows.put(key, made);
    return made;
}

ArrowLayer arrow_layer(const ex::Arrows& s, const MapRequest& q) {
    ArrowLayer a;
    a.x = s.x, a.y = s.y, a.dx = s.dx, a.dy = s.dy;
    a.spacing = s.spacing;
    a.key_speed = s.key_speed;
    a.key_length = s.key_length;
    a.unit = qs(ex::field_unit(arrows_of(*q.out, q.field)) + (q.frame ? " in the void's frame" : !q.voids.empty() ? " in each void's frame" : ""));
    return a;
}

CanvasPrep arrows_drawn(const ex::Arrows& a, const MapResult& r, const MapRequest& q) {
    CanvasPrep p;
    if (q.geom.size.isEmpty() || a.x.empty()) return p;
    p.arrows_key = contour_key(q.geom, r.w, r.h, r.cell1 > 0 && r.cell > 0 ? r.cell1 / r.cell : 1.0);
    p.arrows = stroke_arrows(arrow_layer(a, q), p.arrows_key);
    return p;
}

VectorView vector_view(const MapResult& r, const std::array<double, 4>& view) {
    return {r.cell1 > 0 && r.cell > 0 ? r.cell1 / r.cell : 1.0, view};
}

std::function<ArrowLayer(const std::array<double, 4>&)> vectors_of(const MapResult& r) {
    const VectorLook look{r.req.cmap, r.lo, r.hi, r.log_scale, ex::kVectorsPerSide};
    return [f = r.vectors, at = vector_view(r, {}), look](const std::array<double, 4>& view) {
        VectorView v = at;
        v.view = view;
        return vector_layer(*f, v, look);
    };
}

void take_arrows(MapResult& r, const MapRequest& q) {
    if (r.vectors) {
        r.vector_arrows = vectors_of(r)(q.view);
        if (q.geom.size.isEmpty()) return;
        r.prep.arrows_key = contour_key(q.geom, r.w, r.h, vector_view(r, q.view).aspect);
        r.prep.arrows = stroke_arrows(r.vector_arrows, r.prep.arrows_key);
        return;
    }
    if (!q.arrows || r.compared || q.zoom || !q.hires.empty()) return;
    r.arrows_from = arrow_sources(q);
    const auto a = arrows_for(q, false);
    if (!a) r.arrows_pending = true;
    if (!a || !*a || !**a) return;
    r.arrows = **a;
    const CanvasPrep p = arrows_drawn(*r.arrows, r, q);
    r.prep.arrows = p.arrows, r.prep.arrows_key = p.arrows_key;
}

}  // namespace lamina::app
