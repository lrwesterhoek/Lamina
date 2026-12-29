// Whole grids loaded in the background: see whole_loads.h.
#include "whole_loads.h"

#include "../../posix_compat.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "../base/disk_speed.h"
#include "../grids/fieldset.h"
#include "grid_planes.h"
#include "../../env_knobs.h"
#include "field_values.h"
#include "running_loads.h"

namespace lamina::explore {

using namespace grids;

namespace {

// the component cube's key: the grid file's identity, the field, the component and its factor to the map's units
std::optional<std::string> comp_key(const OutputSet& o, const std::string& name, const std::string& component) {
    const FieldFile* f = o.file(name);
    if (!f || o.dim != 3) return std::nullopt;
    const auto id = file_identity(f->path);
    if (!id) return std::nullopt;
    char fac[40];
    std::snprintf(fac, sizeof fac, "%.12g", o.velocity_factor(name));
    return "component|" + *id + "|" + name + "|" + component + "|" + fac;
}

// the velocity grid is read whole by the fields computed from it (divergence, shear, ... where no mean-field grid is
// written: an n-long spectral kernel along the plane's normal takes every plane of the cube)
bool velocity_feeds_derived(const OutputSet& o) {
    if (!o.file("velocity")) return false;
    for (const auto& [nm, _] : o.derived_fields())
        if (o.mean_field_file(nm).empty()) return true;
    return false;
}
// the velocity grid whole in the cube cache for a field computed from it: its map's first pass then reads nothing, and
// the load shows its progress (the Mac's T7: 15 s of a 12.9 GB read before the first divergence map, no bar before)
std::optional<FullLoadPlan> velocity_load_plan(const std::shared_ptr<const OutputSet>& o, const std::string& name) {
    const FieldFile* vf = o->file("velocity");
    if (!vf) return std::nullopt;
    const int64_t read = file_bytes(*o, "velocity");
    if (read <= kEagerBytes || read > budget_now() * 3 / 4 || cube_kept(vf->path)) return std::nullopt;
    as_listed(*o, "velocity");
    const auto id = file_identity(vf->path);
    if (!id) return std::nullopt;
    FullLoadPlan p;
    p.names = {"velocity"};
    p.bytes = read;
    p.label = o->field_label(name);
    p.output = o;
    p.field = name;
    p.component = "";
    p.kind = "cube";
    p.key = "cube|" + *id;
    p.keys = {p.key};
    p.for_derived = true;
    p.feeds_derived = true;
    p.slow_disk = slow_disk(vf->path);
    return p;
}
// component_values for a whole chunk of a grid file, straight from its bytes, for a field that is not a curl: a scalar,
// a vector's norm, one component, a tensor's trace or magnitude (the same numbers, in the same order of operations);
// mode -1: another case (component_values itself)
struct DirectValues {
    int mode = -1;                       // 0 the value, 1 the norm, 2 component idx, 3 the trace of a d x d tensor, 4 its magnitude
    int idx = 0, d = 0;
    double factor = 1.0;
    DirectValues(const OutputSet& o, const std::string& name, const std::string& component_in) {
        if (is_curl_field(name)) return;
        const int nc = o.ncomp(name);
        factor = o.velocity_factor(name);
        if (nc <= 1) {
            mode = 0;
            return;
        }
        const ComponentRule rule = component_rule(name, nc, o.dim, component_in);
        switch (rule.kind) {
            case ComponentRule::Kind::norm: mode = 1; break;
            case ComponentRule::Kind::trace: mode = 3, d = rule.at; break;
            case ComponentRule::Kind::magnitude: mode = 4; break;
            case ComponentRule::Kind::one: mode = 2, idx = rule.at; break;
        }
    }
    template <class T>
    void run(const char* bytes, int64_t c0, int64_t c1, int64_t nc, float* dst) const {
        auto at = [&](int64_t i) {
            T x;
            std::memcpy(&x, bytes + i * int64_t(sizeof(T)), sizeof(T));
            return double(x);
        };
        for (int64_t t = c0; t < c1; t++) {
            const int64_t b = t * nc;
            double v;
            if (mode == 0) {
                v = at(b);
            } else if (mode == 1) {
                double acc = 0.0;
                for (int64_t c = 0; c < nc; c++) {
                    const double x = at(b + c);
                    acc += x * x;
                }
                v = std::sqrt(acc);
            } else if (mode == 2) {
                v = at(b + idx);
            } else if (mode == 4) {
                T own[9];
                std::memcpy(own, bytes + b * int64_t(sizeof(T)), size_t(std::min<int64_t>(nc, 9)) * sizeof(T));
                v = shear_magnitude(own, int(std::min<int64_t>(nc, 9)));
            } else {
                double s = 0.0;
                for (int c = 0; c < d; c++) s += at(b + c * d + c);
                v = s;
            }
            dst[t - c0] = float(v * factor);
        }
    }
};

}  // namespace

void learn_grids(const OutputSet& o) {
    for (const FieldFile& f : o.files) {
        stop_if_cancelled();
        (void)has_bricks(o, f);
        (void)slow_disk(f.path);
    }
}

std::optional<FullLoadPlan> full_load_plan(const std::shared_ptr<const OutputSet>& o, const std::string& name,
                                           const std::string& component, const std::string& gradient) {
    if (!o || o->dim != 3 || o->parent) return std::nullopt;
    if (o->from_velocity(name, gradient))
        return o->computes_mean_field(name, gradient) && !Env::flag("LAMINA_NO_DERIVED_LOAD")
                   ? velocity_load_plan(o, name)
                   : std::nullopt;
    const auto names = preview_names(*o, name);
    if (names.empty()) return std::nullopt;
    const int64_t budget = budget_now();
    int64_t read = 0;
    for (const auto& nm : names) read += file_bytes(*o, nm);
    if (read <= kEagerBytes) return std::nullopt;       // any plane reads it whole anyway
    for (const auto& nm : names) as_listed(*o, nm);
    FullLoadPlan p;
    p.names = names;
    p.bytes = read;
    p.label = o->field_label(name);
    p.output = o;
    p.field = name;
    p.component = component;
    p.feeds_derived = names.size() == 1 && names[0] == "velocity" && velocity_feeds_derived(*o);
    p.slow_disk = slow_disk(o->file(names[0])->path);
    // grids with fast-read copies (bricks) read any plane of any axis off them in a fraction of a second: no whole
    // load for their planes (on the Mac's T7 the density's 4.3 GB load, queued after a z map the copy had served
    // already, held up the velocity the first divergence map waited for) -- unless the fields computed from the
    // velocity grid need it whole anyway
    if (!p.feeds_derived) {                            // (has_bricks: none under LAMINA_NO_BRICKS)
        bool all = true;
        for (const auto& nm : names) {
            const FieldFile* f = o->file(nm);
            all = all && f && has_bricks(*o, *f);
        }
        if (all) return std::nullopt;
    }
    if (read <= budget * 3 / 4) {
        bool all = true;
        for (const auto& nm : names) {
            const auto id = file_identity(o->file(nm)->path);
            if (!id) return std::nullopt;
            p.keys.push_back("cube|" + *id);
            all = all && cube_kept(o->file(nm)->path);
        }
        if (all) return std::nullopt;
        p.kind = "cube";
        p.key = p.keys.front();
        return p;
    }
    const int64_t n = o->n;
    if (names.size() != 1 || names[0] != name || o->file(name)->ncomp == 1 || n * n * n * 4 > budget * 3 / 4)
        return std::nullopt;
    const auto key = comp_key(*o, name, component);
    if (!key || component_cube(*o, name, component)) return std::nullopt;
    p.kind = "component";
    p.key = *key;
    p.keys = {*key};
    return p;
}

void begin_loading(const FullLoadPlan& plan, const std::shared_ptr<LoadProgress>& progress) { begin_loads(plan.keys, progress); }
void end_loading(const FullLoadPlan& plan) { end_loads(plan.keys); }

void load_full(const FullLoadPlan& plan, LoadProgress& progress) {
    struct End {
        const FullLoadPlan& p;
        ~End() { end_loading(p); }
    } end{plan};
    const OutputSet& o = *plan.output;
    progress.total.store(plan.bytes);
    for (const auto& nm : plan.names) as_listed(o, nm);
    if (plan.kind == "cube") {
        for (const auto& nm : plan.names) {
            const FieldFile* f = o.file(nm);
            const int64_t nb = file_bytes(o, nm);
            const auto key = cube_key(f->path);
            if (!key) throw std::runtime_error(unread(f->path));
            check_size(f->path, *key, nb);
            (void)read_once(*key, f->path, nb, &progress);
        }
        return;
    }
    // the map's component for every cell, float32, from one pass over the file
    const std::string& name = plan.field;
    const FieldFile* f = o.file(name);
    if (!f) throw std::runtime_error("this output has no " + name + " grid");
    const int64_t n = o.n, nc = f->ncomp, item = o.bytes, cells = n * n * n;
    const int64_t out_bytes = cells * int64_t(sizeof(float));
    if (const auto key = cube_key(f->path)) check_size(f->path, *key, cells * nc * item);
    uint64_t gen;
    {
        const CachesLock l;      // room first: the cache and this cube never over the budget together
        gen = caches().drop_gen;
        make_room_locked(out_bytes);
    }
    auto out = std::make_shared<CompCube>(static_cast<size_t>(cells));      // (every value written below)
    const int64_t layer = n * n * nc * item;
    const int64_t step = std::max<int64_t>(1, kReadChunk / layer);
    const int fd = ::open(f->path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error(unread(f->path));
    struct Close {
        int fd;
        ~Close() { ::close(fd); }
    } closer{fd};
#ifdef POSIX_FADV_SEQUENTIAL
    (void)::posix_fadvise(fd, 0, off_t(n * layer), POSIX_FADV_SEQUENTIAL);
#endif
    // the next chunk read (by the disk's readers side by side, warm()'s choice) while this one's values are made on
    // every core; maps being made go first between chunks (at most 30 s in all), as warm() lets them
    const int readers = std::max(1, known_readers(fd));
    const bool yields = marks().foreground == 0;
    std::chrono::steady_clock::duration pause_left = std::chrono::seconds(30);
    std::atomic<bool> waited{false};
    const GivenUp given_up;
    std::mutex pause_lock;
    auto between = [&] {
        given_up.check();
        if (progress.cancel.load()) throw LoadCancelled();
        if (!yields || !maps_may_wait()) return;
        std::lock_guard<std::mutex> l(pause_lock);
        if (!yield_to_maps(&progress, pause_left, waited)) throw LoadCancelled();
    };
    auto read_chunk = [&](std::vector<char>& buf, int64_t i0) {
        const int64_t want = std::min(step, n - i0) * layer, part = (want + readers - 1) / readers;
        buf.resize(size_t(want));
        std::exception_ptr err;
        std::mutex m;
        auto piece = [&](int64_t p0) {
            try {
                read_pieces(fd, f->path, buf.data() + p0, std::min(part, want - p0), i0 * layer + p0, between);
            } catch (...) {
                std::lock_guard<std::mutex> l(m);
                if (!err) err = std::current_exception();
            }
        };
        std::vector<std::thread> ts;
        for (int64_t p0 = part; p0 < want; p0 += part) ts.emplace_back(piece, p0);
        piece(0);
        for (auto& t : ts) t.join();
        if (err) std::rethrow_exception(err);
    };
    const DirectValues direct(o, name, plan.component);
    std::vector<char> cur, next;
    read_chunk(cur, 0);
    for (int64_t i0 = 0; i0 < n; i0 += step) {
        const int64_t k = std::min(step, n - i0);
        std::exception_ptr ahead_err;
        std::thread ahead;
        if (i0 + step < n)
            ahead = std::thread([&] {
                try {
                    read_chunk(next, i0 + step);
                } catch (...) {
                    ahead_err = std::current_exception();
                }
            });
        // the layers' values in parts, one per thread, each as component_values makes them for its cells (cell by
        // cell, so the parts give the numbers one call for the chunk would); the usual cases straight from the bytes
        const int64_t per = n * n, parts = std::min<int64_t>(k * n, 64);
        std::exception_ptr err;
        std::mutex m;
#pragma omp parallel for schedule(dynamic)
        for (int64_t q = 0; q < parts; q++) {
            try {
                const int64_t c0 = k * per * q / parts, c1 = k * per * (q + 1) / parts;
                if (direct.mode >= 0) {
                    float* dst = out->data() + i0 * per + c0;
                    if (item == 4) direct.run<float>(cur.data(), c0, c1, nc, dst);
                    else direct.run<double>(cur.data(), c0, c1, nc, dst);
                    continue;
                }
                std::vector<double> arr(static_cast<size_t>((c1 - c0) * nc));
                for (size_t t = 0; t < arr.size(); t++) arr[t] = value_at(cur.data(), c0 * nc + int64_t(t), int(item));
                const auto vals = component_values(o, name, arr, c1 - c0, plan.component);
                float* dst = out->data() + i0 * per + c0;
                for (size_t t = 0; t < vals.size(); t++) dst[t] = float(vals[t]);
            } catch (...) {
                std::lock_guard<std::mutex> l(m);
                if (!err) err = std::current_exception();
            }
        }
        if (ahead.joinable()) ahead.join();
        if (err) std::rethrow_exception(err);
        if (ahead_err) std::rethrow_exception(ahead_err);
        progress.done.fetch_add(k * layer);
        std::swap(cur, next);
    }
    const auto key = comp_key(o, name, plan.component);
    const CachesLock l;
    if (gen != caches().drop_gen || out_bytes > budget_now() || !key || *key != plan.key) return;   // dropped, or rewritten
    make_room_locked(out_bytes);
    caches().comp.emplace_back(*key, out);
}

std::shared_ptr<const CompCube> component_cube(const OutputSet& o, const std::string& name,
                                               const std::string& component, bool wait) {
    const auto key = comp_key(o, name, component);
    if (!key) return nullptr;
    if (wait) await_loading(*key);
    const CachesLock l;
    for (auto it = caches().comp.begin(); it != caches().comp.end(); ++it)
        if (it->first == *key) {
            caches().comp.splice(caches().comp.end(), caches().comp, it);
            return caches().comp.back().second;
        }
    return nullptr;
}

}  // namespace lamina::explore
