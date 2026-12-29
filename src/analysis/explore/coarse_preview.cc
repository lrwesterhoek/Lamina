// Previews from the coarse copies: see coarse_preview.h.
#include "coarse_preview.h"

#include <algorithm>
#include <filesystem>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>

#include "cube_cache.h"
#include "derivative_planes.h"
#include "../base/disk_speed.h"
#include "field_values.h"
#include "../grids/fieldset.h"
#include "grid_planes.h"
#include "smoothed_cube.h"
#include "../base/util.h"
#include "whole_loads.h"

namespace lamina::explore {

namespace fs = std::filesystem;
using namespace grids;

namespace {

struct CoarseMemo {
    std::string stamp;                              // the stamp file's mtime and size, and the files vouched for
    std::shared_ptr<const OutputSet> out;
};
struct Copies {
    std::mutex lock;
    std::map<std::pair<std::string, int>, CoarseMemo> known;     // (output root, level)
};
Copies& copies() {               // (never destroyed, as the caches)
    static Copies& c = *new Copies;
    return c;
}

}  // namespace

std::shared_ptr<const OutputSet> coarse_output(const std::shared_ptr<const OutputSet>& o, int level) {
    if (!o || o->dim != 3 || o->parent || !o->n || level >= o->n) return nullptr;
    const FileStamp st = file_stamp(coarse_stamp_path(o->root, level));
    if (!st.ok()) return nullptr;
    const auto vouched = coarse_files(o->root, level);
    std::string stamp = std::to_string(st.size) + ":" + std::to_string(st.mtime_ns);
    for (const auto& [k, v] : vouched) stamp += "|" + k + "=" + v;
    const auto mk = std::make_pair(o->root, level);
    {
        std::lock_guard<std::mutex> l(copies().lock);
        auto it = copies().known.find(mk);
        if (it != copies().known.end() && it->second.stamp == stamp) return it->second.out;
    }
    std::shared_ptr<const OutputSet> made;
    if (!vouched.empty()) {
        const std::string root = (fs::path(vouched.begin()->second).parent_path() / o->prefix).generic_string();
        auto c = std::make_shared<OutputSet>(root, o->box, o->redshift, o->title, 3, o->sim, o->snap);
        c->group = o->group, c->run = o->run, c->implied = o->implied;
        std::set<std::string> keep;
        for (const auto& [k, v] : vouched) keep.insert(fs::path(v).lexically_normal().generic_string());
        std::vector<FieldFile> files;
        if (c->n == level)
            for (const auto& f : c->files)
                if (keep.count(fs::path(f.path).lexically_normal().generic_string())) files.push_back(f);
        c->files = files;
        c->parent = o;
        c->level = level;
        c->learn();
        if (*c) made = c;
    }
    std::lock_guard<std::mutex> l(copies().lock);
    copies().known[mk] = CoarseMemo{stamp, made};
    return made;
}

namespace {
// a grid file's cells are in memory: the cube cache's, or all of its pages the file cache's
bool cells_here(const OutputSet& o, const FieldFile& f) {
    return cube_kept(f.path) || cached_map(f.path, file_bytes(o, f));
}
bool cells_here(const OutputSet& o, const std::string& name) {
    const FieldFile* f = o.file(name);
    return f && cells_here(o, *f);
}
// the output's files a map is drawn from, by their names: the velocity for a derivative found from it (none for one read off
// the grid written of it), and the density beside a field whose slabs and arrows are weighted by mass
std::vector<std::string> map_names(const OutputSet& o, const MapAsk& q) {
    const bool written = o.dim == 3 && o.from_velocity(q.name, q.gradient) && !o.computes_mean_field(q.name, q.gradient);
    auto names = written ? std::vector<std::string>{}
                 : o.computes_mean_field(q.name, q.gradient) ? std::vector<std::string>{"velocity"} : preview_names(o, q.name);
    if (q.vectors || q.thickness > 1)
        if (const auto by = weight_of(o, q.name); !by.empty() && std::find(names.begin(), names.end(), by) == names.end())
            names.push_back(by);
    return names;
}
// ... and those files themselves; first the grid written of a mean-field derivative
std::vector<FieldFile> map_files(const OutputSet& o, const MapAsk& q) {
    std::vector<FieldFile> files;
    if (o.dim == 3 && o.from_velocity(q.name, q.gradient))
        if (const auto f = written_mean_field(o, q.name)) files.push_back(*f);
    for (const auto& nm : map_names(o, q))
        if (const FieldFile* f = o.file(nm)) files.push_back(*f);
    return files;
}
// what a map takes now: bytes off its disk, and bytes of the grids it goes over in memory
struct Work {
    int64_t read = 0, over = 0, whole = 0;                  // (whole: the files it reads from, all of them)
};
Work work_of(const OutputSet& o, const MapAsk& q) {
    Work w;
    const bool derived = o.computes_mean_field(q.name, q.gradient);
    if (derived) {
        const int64_t first = q.index - (std::max<int64_t>(1, q.thickness) - 1) / 2;
        bool kept = derived_kept(o, q.name, q.component, q.gradient);
        if (!kept) {
            kept = true;
            for (int64_t t = 0; t < std::max<int64_t>(1, q.thickness) && kept; t++)
                kept = gradient_kept(o, q.axis, ((first + t) % o.n + o.n) % o.n);
        }
        if (kept) return w;
    }
    if (derived && (q.vectors || !within_planes(q.name, q.component, q.axis))) {
        const int64_t all = file_bytes(o, "velocity");
        w.over = all * std::max<int64_t>(1, (q.thickness + 15) / 16);
        w.read = w.whole = cells_here(o, "velocity") ? 0 : all;
        return w;
    }
    if (q.smooth3d && q.sigma > 0) {
        if (smoothed3d_kept(o, q.name, q.component, q.sigma)) return w;
        const int64_t all = file_bytes(o, q.name);
        w.over = 3 * all;
        w.read = w.whole = cells_here(o, q.name) ? 0 : all;
        return w;
    }
    if (o.dim == 3 && !q.component.empty() && !o.from_velocity(q.name, q.gradient) && component_cube(o, q.name, q.component)) return w;
    const int64_t planes = o.dim == 3 ? std::clamp<int64_t>(q.thickness, 1, o.n) : 1;
    for (const FieldFile& f : map_files(o, q)) {
        const int64_t all = file_bytes(o, f), layer = all / o.n;
        if (planes == 1 && !q.component.empty() && !derived)
            if (const auto key = recent_key(o, f.name, q.index, q.gradient);
                key && recent_plane(*key, f.name, q.component, q.axis, q.index)) continue;
        if (o.dim == 3 && q.axis == 2)
            if (const auto key = cube_key(f.path); key && planes == 1 && kept_window(*key, q.index)) continue;
        if (cells_here(o, f)) continue;
        const int64_t some = q.axis < 2 ? planes * layer : has_bricks(o, f) ? (planes + 31) / 32 * 32 * layer : all;
        w.read += o.dim != 3 || all <= kEagerBytes ? all : std::min(all, some);
        w.whole += all;
    }
    return w;
}
// ... in seconds, about: its disk's rate (1 GB/s until one is measured), some 10 GB/s over a grid in memory
double seconds_of(const OutputSet& o, const MapAsk& q) {
    const Work w = work_of(o, q);
    double s = double(w.over) / 10e9;
    if (w.read > 0)
        if (const auto files = map_files(o, q); !files.empty()) {
            const double rate = disk_rate_of(files[0].path);
            s += double(w.read) / (rate > 0 ? rate : 1e9);
        }
    return s;
}
// the same map of a copy (or another output of the same box) with m cells a side
MapAsk on_cells(MapAsk q, int64_t n, int64_t m) {
    q.index = std::min(m - 1, q.index * m / n);
    q.thickness = q.thickness > 1 ? std::max<int64_t>(1, (q.thickness * m + n / 2) / n) : 1;
    q.sigma = q.sigma * double(m) / double(n);
    return q;
}
// a coarse copy of 'o' that the map can be made from, 'level' cells a side
std::shared_ptr<const OutputSet> copy_for(const std::shared_ptr<const OutputSet>& o, const MapAsk& q, int level) {
    if (!o || o->dim != 3 || is_class_field(q.name)) return nullptr;    // (the copies are means over blocks)
    // (a mean-field derivative: found from the coarse velocity, also where the full grid's was written)
    const bool derived = o->from_velocity(q.name, q.gradient);
    auto names = map_names(*o, q);
    if (derived && !o->computes_mean_field(q.name, q.gradient)) names.insert(names.begin(), "velocity");
    const auto c = names.empty() ? nullptr : coarse_output(o, level);
    if (!c || std::any_of(names.begin(), names.end(), [&](const std::string& nm) { return !c->has(nm); })) return nullptr;
    int64_t total = 0;
    for (const auto& nm : names) total += file_bytes(*c, nm);
    return total <= kPreviewBytes && (!derived || c->computes_mean_field(q.name, q.gradient)) ? c : nullptr;
}
// of 'levels' the finest whose map takes at most 'within' seconds, else the one that takes the fewest: 'make' the copies
// (or pairs of them) of a level, 'seconds' what their maps take
template <class Make, class Seconds>
auto soonest(std::vector<int> levels, double within, const Make& make, const Seconds& seconds) {
    std::sort(levels.rbegin(), levels.rend());
    decltype(make(0)) best{};
    double least = std::numeric_limits<double>::infinity();
    for (const int level : levels) {
        auto c = make(level);
        const double s = seconds(c);                    // (infinite: none)
        if (s <= within) return c;
        if (s < least) best = std::move(c), least = s;
    }
    return best;
}
}  // namespace

std::shared_ptr<const OutputSet> preview_output(const std::shared_ptr<const OutputSet>& o, const std::string& name,
                                                const std::string& gradient, const std::vector<int>& levels, double within) {
    MapAsk q;
    q.name = name, q.gradient = gradient, q.component = "", q.index = o ? o->n / 2 : 0;
    return soonest(levels, within, [&](int level) { return copy_for(o, q, level); },
                   [&](const std::shared_ptr<const OutputSet>& c) {
                       return c ? seconds_of(*c, on_cells(q, o->n, c->n)) : std::numeric_limits<double>::infinity();
                   });
}

std::shared_ptr<const OutputSet> quick_output(const std::shared_ptr<const OutputSet>& o, const MapAsk& q,
                                              const std::vector<int>& levels, double within) {
    return quick_outputs(o, nullptr, q, levels, within).first;
}

std::pair<std::shared_ptr<const OutputSet>, std::shared_ptr<const OutputSet>>
quick_outputs(const std::shared_ptr<const OutputSet>& a, const std::shared_ptr<const OutputSet>& b, const MapAsk& q,
              const std::vector<int>& levels, double within) {
    using Pair = std::pair<std::shared_ptr<const OutputSet>, std::shared_ptr<const OutputSet>>;
    if (!a || a->dim != 3 || a->parent || (b && (b->dim != 3 || b->parent))) return {};
    // (two outputs are read at the same time, matched_planes)
    auto both = [&](const std::shared_ptr<const OutputSet>& x, const std::shared_ptr<const OutputSet>& y) {
        const double s = seconds_of(*x, on_cells(q, a->n, x->n));
        return y ? std::max(s, seconds_of(*y, on_cells(q, a->n, y->n))) : s;
    };
    const double full = both(a, b);
    if (full <= within) return {};
    const Pair c = soonest(levels, within,
                           [&](int level) -> Pair {
                               Pair p{copy_for(a, q, level), nullptr};
                               if (b) p.second = b->n == level ? b : copy_for(b, on_cells(q, a->n, b->n), level);
                               return p.first && (!b || p.second) ? p : Pair{};
                           },
                           [&](const Pair& p) { return p.first ? both(p.first, p.second) : std::numeric_limits<double>::infinity(); });
    return c.first && both(c.first, c.second) < full / 2 ? c : Pair{};
}

bool preview_sooner(const OutputSet& o, const OutputSet& coarse, const std::string& name, const std::string& gradient) {
    if (o.from_velocity(name, gradient)) return true;
    int64_t full = 0, small = 0;
    for (const auto& nm : preview_names(o, name)) {
        const FieldFile *f = o.file(nm), *c = coarse.file(nm);
        if (!f || !c) return true;
        const int64_t all = file_bytes(o, nm), copy = file_bytes(coarse, nm);
        if (!cube_kept(f->path) && !cached_map(f->path, all))
            full += has_bricks(o, *f) ? std::min(all, o.n * o.n * 32 * f->ncomp * o.bytes) : all;
        if (!cube_kept(c->path) && !cached_map(c->path, copy)) small += copy;
    }
    return small < full;
}

void prefetch_z_planes(const OutputSet& o, const std::string& name, const std::string& component,
                       const std::string& gradient, int64_t index) {
    if (o.dim != 3 || index < 0 || index >= o.n || o.computes_mean_field(name, gradient)) return;
    if (!o.from_velocity(name, gradient) && component_cube(o, name, component)) return;
    MapAsk q;
    q.name = name, q.gradient = gradient;
    for (const FieldFile& f : map_files(o, q))
        if (!cube_kept(f.path)) quick_window(o, f, o.n * o.n * o.n * f.ncomp * o.bytes, index);
}

bool plane_ready(const OutputSet& o, const std::string& name, int axis, int64_t index, const std::string& gradient,
                 int64_t min_bytes, const std::string& component) {
    if (o.dim != 3) return true;
    if (o.computes_mean_field(name, gradient)) {        // (along any axis: it takes the whole velocity grid)
        if (derived_kept(o, name, component, gradient)) return true;
        if (gradient_kept(o, axis, index) || file_bytes(o, "velocity") < min_bytes) return true;
        if (!within_planes(name, component, axis)) return false;
    }
    if (axis != 2) return true;
    if (!component.empty() && !o.from_velocity(name, gradient) && component_cube(o, name, component)) return true;
    int64_t total = 0;
    MapAsk q;
    q.name = name, q.gradient = gradient;
    for (const FieldFile& f : map_files(o, q)) {
        const auto key = cube_key(f.path);
        bool quick = false;
        if (key) {
            const CachesLock l;
            quick = cube_at_locked(*key) != caches().cubes.end() || window_kept_locked(*key, index);
        }
        if (!quick) total += file_bytes(o, f);
    }
    return total < min_bytes;
}

MapCost map_cost(const OutputSet& o, const MapAsk& q) {
    const Work w = work_of(o, q);
    return {w.read, w.whole, w.over > 0};
}

bool warm_preview(const std::shared_ptr<const OutputSet>& o, const std::string& name, const std::string& component,
                  const std::string& gradient, const std::vector<int>& levels_in) {
    MapAsk q;
    q.name = name, q.component = component, q.gradient = gradient;
    std::vector<int> levels = levels_in;
    std::sort(levels.begin(), levels.end());
    for (const int level : levels) {
        const auto c = copy_for(o, q, level);
        if (!c) continue;
        for (const auto& nm : map_names(*c, q)) {
            const FieldFile* f = c->file(nm);
            const int64_t bytes = file_bytes(*c, nm);
            if (!cube_kept(f->path) && (bytes > cube_room() || !cached_cube(f->path, bytes, std::nullopt))) return false;
        }
        return true;
    }
    return false;
}

}  // namespace lamina::explore
