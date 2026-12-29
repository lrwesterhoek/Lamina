// Planes read off the stored grids: see grid_planes.h.
#include "grid_planes.h"

#include "../../posix_compat.h"

#include <algorithm>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <list>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "../grids/bricks.h"
#include "../base/free_later.h"
#include "../runs/manifest.h"
#include "../base/side_by_side.h"
#include "../base/util.h"
#include "../../env_knobs.h"
#include "running_loads.h"

namespace lamina::explore {

using namespace grids;

namespace {

struct RecentPlane {
    CubeKey key;
    std::string name, component;
    int axis = 0;
    int64_t index = 0;
    Doubles v;
};
// (under caches().lock, but for the two of the whole reads; never destroyed, as the caches)
struct KeptPlanes {
    std::list<Window> windows;                     // the last ones used at the end
    // (those being read, and how many threads with what the user waits for wait for each)
    std::map<std::pair<std::string, int64_t>, std::shared_ptr<std::atomic<int>>> making;
    std::condition_variable cv;                    // (one of those being read is done)
    std::list<RecentPlane> recent;                 // least recently used first
    std::mutex whole_lock;
    std::set<std::string> whole_reads;             // outputs whose z-planes read a whole grid file (no fast-read copy)
};
KeptPlanes& kept() {
    static KeptPlanes& k = *new KeptPlanes;
    return k;
}
int64_t recent_budget() { return std::max<int64_t>(int64_t(256) << 20, budget_now() / 16); }
int64_t whole_read_tip_bytes() {
    static const int64_t bytes = Env::integer("LAMINA_WHOLE_READ_BYTES", int64_t(1) << 30);      // (tests: a lower limit)
    return bytes;
}
void note_whole_read(const std::string& root) {
    std::lock_guard<std::mutex> l(kept().whole_lock);
    kept().whole_reads.insert(root);
}

// the fast-read copy of a grid, open as long as the caller holds it
std::optional<BrickedGrid> bricks_of(const OutputSet& o, const FieldFile& ff) {
    static const bool off = Env::flag("LAMINA_NO_BRICKS");
    if (off || ff.path.size() <= o.root.size() + 1 || ff.path.compare(0, o.root.size() + 1, o.root + ".") != 0)
        return std::nullopt;
    try {
        auto copy = bricked_grid(o.root, ff.path.substr(o.root.size() + 1));
        if (copy && copy->n == o.n && copy->ncomp == ff.ncomp && copy->itemsize == o.bytes) return copy;
    } catch (const std::exception&) {
    }
    return std::nullopt;
}

std::optional<Window> kept_window_locked(const CubeKey& key, int64_t index) {
    for (auto it = kept().windows.begin(); it != kept().windows.end(); ++it)
        if (it->key == key && it->w0 <= index && index < it->w0 + it->w) {
            kept().windows.splice(kept().windows.end(), kept().windows, it);
            return kept().windows.back();
        }
    return std::nullopt;
}
// kept with the others: as many as an eighth of the memory for grids holds, two within a third of it, the last always
void keep_window(Window w) {
    const CachesLock l;
    kept().windows.remove_if([&](const Window& x) { return x.key.path == w.key.path && !(x.key == w.key) && (caches().let_go.push_back(x.v), true); });
    kept().windows.push_back(std::move(w));
    int64_t used = 0;
    for (const auto& x : kept().windows) used += int64_t(x.v->size());
    while (kept().windows.size() > 1 && used > budget_now() / (kept().windows.size() > 2 ? 8 : 3)) {
        used -= int64_t(kept().windows.front().v->size());
        caches().let_go.push_back(kept().windows.front().v);
        kept().windows.pop_front();
    }
}

PlaneCells cells_of_cube(const Bytes& cube, int64_t n, int64_t cell, int axis, int64_t index) {
    PlaneCells c;
    c.cube = cube;
    c.at = cube->data() + index * (axis == 0 ? n * n : axis == 1 ? n : 1) * cell;
    c.row = (axis == 0 ? n : n * n) * cell;
    c.step = (axis == 2 ? n : 1) * cell;
    return c;
}
PlaneCells cells_of_window(const Window& w, int64_t n, int64_t cell, int64_t index) {
    return {w.v, nullptr, w.v->data() + (index - w.w0) * cell, n * w.w * cell, w.w * cell};
}

// a z-plane of a grid that is neither in memory nor quick to have (quick_window): a pass over the file in slabs of whole
// x-layers, keeping a window of planes centred on this one (the arrow keys go either way)
Window window_of_pass(const OutputSet& o, const FieldFile& ff, const CubeKey& key, int64_t index) {
    if (const auto w = kept_window(key, index)) return *w;
    const int64_t n = o.n, cell = int64_t(ff.ncomp) * o.bytes, layer = n * n * cell;
    const int64_t w = std::max<int64_t>(1, std::min<int64_t>(n, (budget_now() / 16) / layer));
    const int64_t w0 = std::min(std::max<int64_t>(0, index - w / 2), n - w);
    auto win = std::make_shared<RawChars>(size_t(w * layer));
    const int64_t span = w * cell;                  // one (i, j) row's bytes of the window
    const ReadFd in(ff.path);
    // whole slabs of x-layers, read side by side (reading only the window's bytes of each row makes random reads,
    // which lose to one sequential pass on a disk whose pages are not cached)
    const int64_t step = std::max<int64_t>(1, int64_t(32e6) / layer);
    parallel_for((n + step - 1) / step, 1, [&](int64_t s) {
        const int64_t i0 = s * step, k = std::min(step, n - i0);
        RawChars b(static_cast<size_t>(k * layer));
        in.read(b.data(), k * layer, i0 * layer);
        for (int64_t i = 0; i < k; i++)
            for (int64_t j = 0; j < n; j++)
                std::memcpy(win->data() + ((i0 + i) * n + j) * span, b.data() + i * layer + (j * n + w0) * cell, size_t(span));
    });
    const Window wd{key, w0, w, win};
    keep_window(wd);
    return wd;
}

}  // namespace

std::set<std::string> take_whole_reads() {
    std::lock_guard<std::mutex> l(kept().whole_lock);
    return std::exchange(kept().whole_reads, {});
}

// (remembered while the grid, the records that vouch for the copy (the manifest, the run's own)
// and the copy are as they were)
bool grids::has_bricks(const OutputSet& o, const FieldFile& ff) {
    struct Seen {
        FileStamp grid, record, own, copy;
        bool there = false;
    };
    static std::mutex& lock = *new std::mutex;                       // (never destroyed: workers may ask at exit)
    static auto& seen = *new std::map<std::string, Seen>;
    if (ff.path.size() <= o.root.size() + 1) return false;
    Seen s{file_stamp(ff.path), file_stamp(manifest_path(o.root)), file_stamp(bricks_stamp_path(o.root)), {}, false};
    if (!s.grid.ok() || (!s.record.ok() && !s.own.ok())) return false;
    const std::string copy = bricks_path(o.root, ff.path.substr(o.root.size() + 1));
    {
        std::unique_lock<std::mutex> l(lock);
        const auto it = seen.find(ff.path);
        if (it != seen.end() && it->second.grid == s.grid && it->second.record == s.record && it->second.own == s.own) {
            const Seen was = it->second;
            l.unlock();
            if (file_stamp(copy) == was.copy) return was.there;
        }
    }
    s.copy = file_stamp(copy);
    s.there = s.copy.ok() && bricks_of(o, ff).has_value();
    std::lock_guard<std::mutex> l(lock);
    seen[ff.path] = s;
    return s.there;
}

std::optional<Window> grids::kept_window(const CubeKey& key, int64_t index) {
    const CachesLock l;
    return kept_window_locked(key, index);
}
bool grids::window_kept_locked(const CubeKey& key, int64_t index) {
    return std::any_of(kept().windows.begin(), kept().windows.end(), [&](const Window& w) {
        return w.key == key && w.w0 <= index && index < w.w0 + w.w;
    });
}

constexpr int64_t kGatherBytes = int64_t(64e6);
std::optional<Window> grids::quick_window(const OutputSet& o, const FieldFile& ff, int64_t nbytes, int64_t index, bool more) {
    const auto key = cube_key(ff.path);
    if (!key) return std::nullopt;
    check_size(ff.path, *key, nbytes);
    const int64_t n = o.n, cell = int64_t(ff.ncomp) * o.bytes;
    int64_t w = 32;               // (of planes asked for together a wider one: its bricks are read once)
    while (w > 1 && n * n * cell * w > budget_now() / (more ? 4 : 16)) w /= 2;
    const int64_t w0 = index / w * w;
    w = std::min(w, n - w0);
    const auto mark = std::make_pair(ff.path, w0);
    const auto wanted = std::make_shared<std::atomic<int>>(0);
    bool alone = false;           // a jump to a plane far from the last one: that plane only (the planes ahead ask next)
    {
        static auto& last = *new std::map<std::string, int64_t>;       // (under caches().lock) the last plane taken of a grid
        std::unique_lock<std::mutex> l(caches().lock);
        const auto was = last.find(ff.path);
        alone = !more && !background_thread() && (was == last.end() || std::llabs(was->second - index) > 16);
        last[ff.path] = index;
        for (;;) {
            if (auto k = kept_window_locked(*key, index)) return k;
            const auto at = kept().making.find(mark);
            if (at == kept().making.end()) break;
            struct Wanted {                         // (work ahead of the user that reads it does not wait for this map)
                std::shared_ptr<std::atomic<int>> n;
                explicit Wanted(std::shared_ptr<std::atomic<int>> n_) : n(std::move(n_)) { n->fetch_add(1); }
                ~Wanted() { n->fetch_sub(1); }
            };
            std::optional<Wanted> waits;
            if (marks().background == 0 || marks().urgent > 0) waits.emplace(at->second);
            const ForegroundRead::Pause pause;      // (the read this map waits for goes on)
            wait_here(kept().cv, l, [&] { return !kept().making.count(mark); });
        }
        kept().making.emplace(mark, wanted);
    }
    struct Making {
        const std::pair<std::string, int64_t>& mark;
        ~Making() {
            {
                const CachesLock l;
                kept().making.erase(mark);
            }
            kept().cv.notify_all();
        }
    } const making{mark};
    if (nbytes > std::min(cube_eager_bytes(), kGatherBytes) && !Env::flag("LAMINA_NO_PLANE_GATHER"))
        if (const auto m = CachedGrid::of(ff.path, nbytes)) {
            const int64_t g = alone ? 1 : std::min<int64_t>(w, 16), g0 = index / g * g, gw = std::min(g, n - g0);
            auto v = std::make_shared<RawChars>(size_t(n * n * gw * cell));
            char* to = v->data();
            const int64_t rows = std::max<int64_t>(1, (int64_t(256) << 10) / (n * cell)), parts = (n + rows - 1) / rows;
            parallel_for(n * parts, 4, [&](int64_t p) {
                const int64_t i = p / parts, j0 = p % parts * rows, m1 = std::min(n, j0 + rows) - j0;
                thread_local std::vector<char> buf;
                const char* from = m->at(((i * n + j0) * n) * cell, m1 * n * cell, buf);
                for (int64_t j = 0; j < m1; j++)
                    std::memcpy(to + (i * n + j0 + j) * gw * cell, from + (j * n + g0) * cell, size_t(gw * cell));
            });
            m->check();
            Window r{*key, g0, gw, std::move(v)};
            if (!alone) keep_window(r);
            return r;
        }
    if (const auto copy = has_bricks(o, ff) ? bricks_of(o, ff) : std::nullopt) {
        try {
            auto v = std::make_shared<RawChars>(size_t(n * n * w * cell));
            // some bricks at a time, about a megabyte, whose cells go to their places in the window
            const ReadTurn turn(wanted.get());
            const int64_t B = copy->brick, nb = (n + B - 1) / B;
            const int64_t some = std::max<int64_t>(1, (int64_t(1) << 20) / (B * B * B * cell)), groups = (nb + some - 1) / some;
            side_by_side(nb * groups, kReaders, [&](int64_t q) {
                turn();
                thread_local std::vector<unsigned char> box;
                const int64_t lo[3] = {q / groups * B, q % groups * some * B, w0};
                const int64_t hi[3] = {std::min(n, lo[0] + B), std::min(n, lo[1] + some * B), w0 + w};
                const int64_t part = (hi[1] - lo[1]) * w * cell;
                box.resize(size_t((hi[0] - lo[0]) * part));
                copy->read_box(lo, hi, box.data(), 1);
                for (int64_t i = lo[0]; i < hi[0]; i++)
                    std::memcpy(v->data() + (i * n + lo[1]) * w * cell, box.data() + (i - lo[0]) * part, size_t(part));
            });
            Window r{*key, w0, w, std::move(v)};
            keep_window(r);
            return r;
        } catch (const Cancelled&) {
            throw;
        } catch (const std::exception&) {   // (a short read: the copy changed under us; the grid file then)
        }
    }
    return std::nullopt;
}

std::vector<PlaneCells> grids::plane_cells(const OutputSet& o, const FieldFile& ff, int axis, const std::vector<int64_t>& indices) {
    const int64_t n = o.n, cell = int64_t(ff.ncomp) * o.bytes, layer = n * n * cell, nbytes = n * layer;
    for (const int64_t i : indices)
        if (i < 0 || i >= n) throw std::runtime_error("plane " + std::to_string(i) + " outside 0.." + std::to_string(n - 1));
    const PreviewRead preview(o);
    std::vector<PlaneCells> out;
    auto off_cube = [&](const Bytes& cube) {
        for (size_t k = out.size(); k < indices.size(); k++) out.push_back(cells_of_cube(cube, n, cell, axis, indices[k]));
    };
    if (axis == 2) {
        // a z-plane is a pass over the file: the load running in the background serves it (full_load_plan), unless its
        // window of planes can be had for less (quick_window) or the grid itself is in memory
        if (!cube_kept(ff.path)) {
            std::optional<Window> w;
            for (const int64_t i : indices) {
                if (!w || i < w->w0 || i >= w->w0 + w->w) w = quick_window(o, ff, nbytes, i, indices.size() > 1);
                if (!w) break;
                out.push_back(cells_of_window(*w, n, cell, i));
            }
        }
        if (out.size() == indices.size()) return out;
        if (!cube_kept(ff.path) && nbytes >= whole_read_tip_bytes()) note_whole_read(o.root);
        if (const auto id = file_identity(ff.path)) await_loading("cube|" + *id);
    }
    if (const Bytes cube = cached_cube(ff.path, nbytes, axis)) {
        off_cube(cube);
        return out;
    }
    const auto key = cube_key(ff.path);
    if (!key) throw std::runtime_error(unread(ff.path));
    check_size(ff.path, *key, nbytes);
    if (axis == 2) {
        for (size_t k = out.size(); k < indices.size(); k++)
            out.push_back(cells_of_window(window_of_pass(o, ff, *key, indices[k]), n, cell, indices[k]));
        return out;
    }
    // neighbouring planes as one block: an x-plane is one stretch of the file, a y-plane a row of every x-layer
    std::vector<size_t> by(indices.size());
    for (size_t k = 0; k < by.size(); k++) by[k] = k;
    std::sort(by.begin(), by.end(), [&](size_t a, size_t b) { return indices[a] < indices[b]; });
    out.resize(indices.size());
    std::vector<FilePart> parts;
    const ReadFd in(ff.path);
    const int64_t row = n * cell;
    for (size_t a = 0, b; a < by.size(); a = b) {
        for (b = a + 1; b < by.size() && indices[by[b]] <= indices[by[b - 1]] + 1;) b++;
        const int64_t first = indices[by[a]], many = indices[by[b - 1]] - first + 1;
        const auto block = std::make_shared<RawChars>(size_t(many * layer));
        if (axis == 0) parts.push_back({first * layer, many * layer, block->data()});
        else
            for (int64_t i = 0; i < n; i++) parts.push_back({i * layer + first * row, many * row, block->data() + i * many * row});
        for (size_t k = a; k < b; k++) {
            const int64_t j = indices[by[k]] - first;
            out[by[k]] = {block, nullptr, block->data() + j * (axis == 0 ? layer : row), axis == 0 ? row : many * row, cell};
        }
    }
    read_parts(in, parts);
    return out;
}

std::vector<double> grids::plane_values(const PlaneCells& c, int64_t n, int ncomp, int bytes) {
    std::vector<double> out(static_cast<size_t>(n * n * ncomp));
    const GivenUp given_up;
#pragma omp parallel for schedule(static) if (n * n * ncomp >= 65536)
    for (int64_t r = 0; r < n; r++) {
        if (given_up()) continue;                   // (a z-plane of a mapped grid touches every page of it)
        double* to = out.data() + r * n * ncomp;
        for (int64_t i = 0; i < n; i++)
            for (int q = 0; q < ncomp; q++) *to++ = value_at(c.at + r * c.row + i * c.step, q, bytes);
    }
    given_up.check();
    return out;
}

std::vector<double> raw_plane(const OutputSet& o, const FieldFile& ff, int axis, int64_t index) {
    if (o.dim == 2) {
        const int64_t values = o.n * o.n * ff.ncomp, nbytes = values * o.bytes;
        Bytes cube = cached_cube(ff.path, nbytes, std::nullopt);
        if (!cube) cube = std::make_shared<const CubeBytes>(read_bytes(ff.path, 0, nbytes));
        std::vector<double> out(static_cast<size_t>(values));
        for (int64_t i = 0; i < values; i++) out[size_t(i)] = value_at(cube->data(), i, o.bytes);
        check_lost(ff.path, cube);
        return out;
    }
    const PlaneCells c = plane_cells(o, ff, axis, {index})[0];
    auto out = plane_values(c, o.n, ff.ncomp, o.bytes);
    check_lost(ff.path, c.cube);
    return out;
}

std::optional<std::vector<double>> quick_plane(const OutputSet& o, const FieldFile& ff, int axis, int64_t index) {
    if (o.dim != 3 || axis != 2 || index < 0 || index >= o.n || cube_kept(ff.path)) return raw_plane(o, ff, axis, index);
    const int64_t cell = int64_t(ff.ncomp) * o.bytes;
    if (const auto w = quick_window(o, ff, o.n * o.n * o.n * cell, index))
        return plane_values(cells_of_window(*w, o.n, cell, index), o.n, ff.ncomp, o.bytes);
    return std::nullopt;
}

std::optional<CubeKey> grids::recent_key(const OutputSet& o, const std::string& name, int64_t index, const std::string& gradient) {
    const FieldFile* f = o.dim == 3 && name != "caustic" && !o.from_velocity(name, gradient) ? o.file(name) : nullptr;
    const auto key = f ? cube_key(f->path) : std::nullopt;
    const int64_t listed = f ? o.n * o.n * o.n * f->ncomp * o.bytes : 0;
    if (key) as_listed(f->path, key->size, listed);
    return key && key->size == listed && index >= 0 && index < o.n ? key : std::nullopt;
}
Doubles grids::recent_plane(const CubeKey& key, const std::string& name, const std::string& component, int axis, int64_t index) {
    const CachesLock l;
    for (auto it = kept().recent.begin(); it != kept().recent.end(); ++it)
        if (it->axis == axis && it->index == index && it->name == name && it->component == component && it->key == key) {
            kept().recent.splice(kept().recent.end(), kept().recent, it);
            return kept().recent.back().v;
        }
    return nullptr;
}
void grids::keep_recent(const CubeKey& key, const std::string& name, const std::string& component, int axis, int64_t index,
                 const std::vector<double>& plane) {
    if (marks().passing) return;
    auto v = std::make_shared<const std::vector<double>>(plane);
    const CachesLock l;
    kept().recent.remove_if([&](const RecentPlane& r) {
        return r.key.path == key.path && (!(r.key == key) || (r.axis == axis && r.index == index && r.name == name && r.component == component));
    });
    kept().recent.push_back(RecentPlane{key, name, component, axis, index, std::move(v)});
    int64_t used = 0;
    for (const auto& r : kept().recent) used += int64_t(r.v->size() * sizeof(double));
    while (kept().recent.size() > 1 && used > recent_budget()) {
        used -= int64_t(kept().recent.front().v->size() * sizeof(double));
        kept().recent.pop_front();
    }
}

int64_t grids::plane_bytes_locked() {
    int64_t own = 0;
    for (const auto& w : kept().windows) own += int64_t(w.v->size());
    for (const auto& r : kept().recent) own += int64_t(r.v->size() * sizeof(double));
    return own;
}
void grids::drop_planes_locked() { free_later(kept().windows, kept().recent); }
void grids::trim_windows_locked(std::vector<std::shared_ptr<const void>>& gone) {        // (128-400 MB each at 1024^3)
    while (kept().windows.size() > 1) {
        gone.push_back(kept().windows.front().v);
        kept().windows.pop_front();
    }
}

PlanesPassing::PlanesPassing() : before_(marks().passing) { marks().passing = true; }
PlanesPassing::~PlanesPassing() { marks().passing = before_; }

}  // namespace lamina::explore
