#include "explore_map_coarse.h"

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <sstream>
#include <string>

#include "../analysis/base/cancel.h"
#include "../analysis/explore/coarse_preview.h"
#include "../analysis/explore/explore_slice.h"
#include "../analysis/grids/fieldset.h"
#include "explore_map_ranges.h"
#include "../env_knobs.h"

namespace lamina::app {

namespace ex = lamina::explore;

std::pair<std::shared_ptr<const ex::OutputSet>, std::shared_ptr<const ex::OutputSet>> preview_copies(const MapRequest& q) {
    const int64_t min_bytes = preview_min_bytes();
    const double within = q.late || min_bytes < ex::kPreviewMinBytes ? 0 : 0.1;       // seconds (0: tests, grids that are read at once)
    try {
        if (auto c = ex::quick_outputs(q.out, q.other, map_ask(q), preview_levels(), within); c.first) return c;
        if (q.light && !q.other)            // (its brightness: the density's plane, where only that one is a long read)
            if (ex::quick_outputs(q.out, nullptr, light_ask(q), preview_levels(), within).first)
                return {ex::preview_output(q.out, q.field, q.gradient, preview_levels()), nullptr};
        if (q.other || smoothed_cube(q)) return {};
        // (a plane of large files, also where the copy takes more than half of the map's own read)
        const auto ready = [&](const std::string& field, const std::string& gradient, const std::string& component) {
            return ex::plane_ready(*q.out, field, q.axis, q.index, gradient, min_bytes, component);
        };
        if (q.vectors ? ready(q.field, q.gradient, "") && (!ex::mass_weighted(*q.out, q.field) || ready("density", "stored", ""))
                      : ready(q.field, q.gradient, q.component) && (!q.light || ready("density", "stored", "")))
            return {};
        auto c = ex::preview_output(q.out, q.field, q.gradient, preview_levels());
        if (!c || !(min_bytes < ex::kPreviewMinBytes || ex::preview_sooner(*q.out, *c, q.field, q.gradient))) return {};
        return {c, nullptr};
    } catch (const lamina::Cancelled&) {
        throw;
    } catch (const std::exception&) {
        return {};
    }
}

std::optional<MapRequest> coarse_map(const MapRequest& q) {
    const auto c = preview_copies(q);
    if (!c.first || c.first->n <= 0 || q.out->n <= 0) return std::nullopt;
    const int64_t n = q.out->n, m = c.first->n;
    MapRequest p = q;
    p.out = c.first, p.other = c.second;
    p.preview_of = q.out, p.preview_other = q.other;
    p.preview_index = q.index, p.preview_thickness = q.thickness;
    p.index = std::min(m - 1, q.index * m / n);
    p.thickness = q.thickness > 1 ? std::max<int64_t>(1, (q.thickness * m + n / 2) / n) : 1;
    p.arrows = p.contours = false;
    if (!q.other)
        if (auto v = kept_cube_range(q)) p.preview_range = v;
    if (q.late) {                               // (the map itself is being read: no more than an eighth of that beside it)
        MapRequest plane = q, copy = p;
        plane.range_mode = "slice";
        if (p.preview_range) copy.range_mode = "slice";         // (in the map's own colours: no range is looked for)
        if (whole_cost(copy).read > whole_cost(plane).read / 8) return std::nullopt;
    }
    return p;
}

int64_t preview_min_bytes() {                       // (LAMINA_PREVIEW_MIN_BYTES: tests, small grids previewed)
    static const int64_t v = std::max<int64_t>(0, Env::integer("LAMINA_PREVIEW_MIN_BYTES", ex::kPreviewMinBytes));
    return v;
}

const std::vector<int>& preview_levels() {
    static const std::vector<int>* v = [] {
        auto* out = new std::vector<int>();
        if (const char* e = Env::value("LAMINA_PREVIEW_LEVELS")) {
            std::stringstream ss(e);
            for (std::string t; std::getline(ss, t, ',');)
                if (!t.empty()) out->push_back(std::atoi(t.c_str()));
        }
        if (out->empty()) *out = kCoarseLevels;
        return out;
    }();
    return *v;
}

}  // namespace lamina::app
