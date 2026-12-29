// The cube cache: see cube_cache.h.
#include "cube_cache.h"

#include "../../posix_compat.h"
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <thread>

#include "../../env_knobs.h"
#include "../base/disk_speed.h"
#include "../grids/fieldset.h"
#include "../base/free_later.h"
#include "running_loads.h"
#include "../base/util.h"

namespace lamina::explore {

using namespace grids;

namespace {

// grid files mapped read-only (CubeBytes::map: a page its disk cannot give any more reads as zeros, marked lost), with
// their identity (cached_map)
struct FileMap {
    CubeKey key;
    std::shared_ptr<const CubeBytes> bytes;
};
struct Files {
    std::mutex maps_lock;
    std::list<FileMap> maps;                       // least recently made first
    std::mutex reading_lock;
    std::map<std::string, std::shared_ptr<LoadJob>> reading;        // read_once's, by the grid's identity
    std::atomic<int> warming{0};                   // the whole-file reads going on
};
Files& files() {
    static Files& f = *new Files;
    return f;
}

int64_t cache_bytes() {
    if (const char* e = ::Env::value("LAMINA_GUI_CUBE_GB"); e && *e) {
        char* end = nullptr;
        const double gb = std::strtod(e, &end);
        if (end && end != e) return int64_t(gb * gb::kMemory);
    }
    const long page = ::sysconf(_SC_PAGESIZE), pages = ::sysconf(_SC_PHYS_PAGES);
    const double ram = page > 0 && pages > 0 ? physical_memory_bytes() : 8e9;
    return int64_t(std::max(0.5 * ram, 1.5e9));     // half the memory (memory for speed)
}
const int64_t kCacheBytes = cache_bytes();
int64_t eager_bytes() {         // (LAMINA_CUBE_EAGER_BYTES: tests, small grids loaded in the background)
    if (const char* e = Env::value("LAMINA_CUBE_EAGER_BYTES")) {
        char* end = nullptr;
        const double b = std::strtod(e, &end);
        if (end && end != e) return std::min<int64_t>(int64_t(b), kCacheBytes);
    }
    return std::min<int64_t>(int64_t(128) << 20, kCacheBytes);
}
constexpr int64_t kRunCubeBytes = int64_t(1e9);
constexpr int64_t kSmallCube = int64_t(256) << 20;       // (a 256^3 velocity of three single-precision values is 192 MB)

}  // namespace

const int64_t grids::kEagerBytes = eager_bytes();
int64_t grids::budget_now() { return caches().capped ? std::min(kCacheBytes, kRunCubeBytes) : kCacheBytes; }
GridCaches& grids::caches() {
    static GridCaches& c = *new GridCaches;
    return c;
}

namespace {

int64_t used_locked() {
    int64_t used = 0;
    for (const auto& e : caches().cubes) used += int64_t(e.second->size());
    for (const auto& e : caches().comp) used += int64_t(e.second->size() * sizeof(float));
    for (const auto& e : caches().smooth) used += int64_t(e.second->size() * sizeof(float));
    return used;
}
// (a mapped cube's pages are the file's: the system drops them itself)
int64_t mapped_locked() {
    int64_t mapped = 0;
    for (const auto& e : caches().cubes) mapped += e.second->mapped() ? int64_t(e.second->size()) : 0;
    return mapped;
}

}  // namespace

int64_t grids::cube_bytes_locked() { return used_locked() - mapped_locked(); }

void grids::make_room_locked(int64_t nbytes, int64_t budget, std::vector<std::shared_ptr<const void>>* gone) {
    int64_t used = used_locked();
    // (small ones, the coarse copies previews come from among them, last while they take little of it: the whole of them
    // costs no more than a corner of a full grid, and a picture is there at once as long as they are kept)
    auto small = [](const auto& e) { return int64_t(e.second->size()) <= kSmallCube; };
    int64_t in_small = 0;
    for (const auto& e : caches().cubes) in_small += small(e) ? int64_t(e.second->size()) : 0;
    while (!caches().cubes.empty() && used + nbytes > budget) {
        auto it = in_small > budget / 8 ? caches().cubes.begin() : std::find_if_not(caches().cubes.begin(), caches().cubes.end(), small);
        if (it == caches().cubes.end()) it = caches().cubes.begin();
        in_small -= small(*it) ? int64_t(it->second->size()) : 0;
        used -= int64_t(it->second->size());
        gone->push_back(it->second);
        caches().cubes.erase(it);
    }
    while (!caches().comp.empty() && used + nbytes > budget) {
        used -= int64_t(caches().comp.front().second->size() * sizeof(float));
        gone->push_back(caches().comp.front().second);
        caches().comp.pop_front();
    }
    while (!caches().smooth.empty() && used + nbytes > budget) {
        used -= int64_t(caches().smooth.front().second->size() * sizeof(float));
        gone->push_back(caches().smooth.front().second);
        caches().smooth.pop_front();
    }
}

namespace {

// ---- reading a mapped file through: the file cache filled by large reads (the disk's speed), then the mapping's pages
// touched so that the first plane cut from it finds them mapped; 'progress' counts and cancels (LoadCancelled)
void warm(const std::string& path, const CubeBytes& c, LoadProgress* progress, const std::atomic<int>* wanted = nullptr) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error(unread(path));
#ifdef POSIX_FADV_SEQUENTIAL
    (void)::posix_fadvise(fd, 0, off_t(c.size()), POSIX_FADV_SEQUENTIAL);
#endif
    // chunks taken in file order by readers side by side, each chunk's pages then touched through the mapping. A
    // background load (load_full's: 'progress', on a thread making no map) lets maps being made go first
    // (yield_to_maps between its reads, at most 30 s in all). A file the file cache holds has only its pages touched.
    // How many readers: the disk's (known_readers), else the first 2 chunks read by 1, the next 4 by 2 and the next 6 by
    // 4 decide it (below; pauses for maps left out); the choice is kept for the disk only when it measured the disk:
    // those chunks not in the file cache before (mincore), no pause for a map between its chunks (the map that started
    // the load is waited for before) and no other whole-file read meanwhile
    const int64_t size = int64_t(c.size()), chunk = std::min<int64_t>(kReadChunk, size);
    const long page = ::sysconf(_SC_PAGESIZE) > 0 ? ::sysconf(_SC_PAGESIZE) : 4096;
    std::atomic<int64_t> next{0};
    std::atomic<bool> stop{false}, waited{false};
    std::exception_ptr err;
    std::mutex err_lock;
    // who yields: a background load (progress), and a whole-file read made by work ahead of the user with none (the
    // colour ranges' and planes' passes over a velocity grid: cached_cube on a BackgroundWork thread -- it read all
    // 12.9 GB of a_vel beside the shown z map's own load on the Mac's T7, 18 s for that map instead of 4.9 s). The
    // reader threads below have no marks of their own: the caller's, taken here
    AheadOf me = ahead_here();
    me.wanted = wanted;
    const bool ahead_read = !progress && me.background && !me.urgent && !me.boosted && marks().foreground == 0;
    const bool yields = (progress && marks().foreground == 0) || ahead_read;
    const GivenUp given_up;
    std::chrono::steady_clock::duration pause_left = std::chrono::seconds(30);
    std::mutex pause_lock;
    const ReadTurn turn;
    auto between = [&] {
        turn.previews_first();
        given_up.check();
        if (progress && (progress->cancel.load() || (progress->cancel_too && progress->cancel_too->load())))
            throw LoadCancelled();
        if (yields && maps_may_wait() && !(ahead_read && me.pass && me.pass->boost.load())) {
            std::lock_guard<std::mutex> l(pause_lock);         // (one reader waits, the others behind it)
            if (!yield_to_maps(progress, pause_left, waited, me, given_up)) throw LoadCancelled();
        }
    };
    const bool here = c.mapped() && resident_share(c.data(), 0, size) >= 0.99;
    auto reader = [&](int64_t limit) {
        std::vector<char, UninitAlloc<char>> buf;
        volatile char sink = 0;
        try {
            for (;;) {
                if (stop.load()) return;
                between();
                const int64_t at = next.fetch_add(chunk);
                if (at >= limit) {
                    next.fetch_sub(chunk);                  // (not taken: the next phase starts here)
                    return;
                }
                const int64_t want = std::min(chunk, size - at);
                if (!here || resident_part(c.data(), at, want) < 1.0) {
                    buf.resize(size_t(std::min(chunk, kReadPiece)));
                    for (int64_t got = 0; got < want; got += kReadPiece)
                        read_pieces(fd, path, buf.data(), std::min(kReadPiece, want - got), at + got, between);
                }
                if (c.mapped())
                    for (int64_t q = at; q < at + want; q += page) sink = sink + c.data()[q];
                if (progress) progress->done.fetch_add(want);
            }
        } catch (...) {
            std::lock_guard<std::mutex> l(err_lock);
            if (!err) err = std::current_exception();
            stop.store(true);
        }
    };
    auto run = [&](int k, int64_t limit) {         // chunks up to 'limit' by k readers; the seconds, pauses left out
        const auto t0 = std::chrono::steady_clock::now();
        const auto left0 = pause_left;          // (pauses one at a time: under pause_lock)
        std::vector<std::thread> ts;
        for (int t = 1; t < k; t++) ts.emplace_back(reader, limit);
        reader(limit);
        for (auto& t : ts) t.join();
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0 - (left0 - pause_left)).count();
    };
    // (the file's first chunks in the file cache before: a read measured off the disk when hardly any, note_rate)
    const double cached0 = c.mapped() ? resident_share(c.data(), 0, std::min<int64_t>(size, 8 * chunk)) : -1.0;
    struct Running {
        Running() { files().warming.fetch_add(1); }
        ~Running() { files().warming.fetch_sub(1); }
    } running;
    int k = here ? std::clamp(omp_get_max_threads(), 2, 8) : known_readers(fd);
    if (k == 0 && size >= 12 * chunk) {
        if (yields) {                           // (the map that started this load reads first: no probe pause)
            std::atomic<bool> before{false};
            if (!yield_to_maps(progress, pause_left, before, me, given_up)) {
                ::close(fd);
                throw LoadCancelled();
            }
        }
        // the first 2 chunks by 1 reader, the next 4 by 2, the next 6 by 4: 4 only when clearly faster than both, else
        // 2 unless clearly slower than 1. (The Mac's T7: its short probe reads put 2 readers 2-3% behind 1, yet a whole
        // 12.9 GB read went ~1 s faster with 2 -- 14.7 s instead of 15.7 -- so only a 2 a tenth slower loses; 4 gained
        // <= 1.28x there, an internal SSD >= 1.47x)
        const double cached = c.mapped() ? resident_share(c.data(), 0, 12 * chunk) : -1.0;
        const bool alone = files().warming.load() == 1;
        const double t1 = run(1, 2 * chunk);
        const double t2 = err ? 0.0 : run(2, 6 * chunk);
        const double t4 = err ? 0.0 : run(4, 12 * chunk);
        if (!err) {
            const double r1 = 2.0 * double(chunk) / std::max(t1, 1e-6), r2 = 4.0 * double(chunk) / std::max(t2, 1e-6),
                         r4 = 6.0 * double(chunk) / std::max(t4, 1e-6);
            // (a pause between its chunks flatters the later phases a little: then 4 only when clearer still)
            const double m4 = waited.load() ? 1.4 : 1.25;
            k = r4 > m4 * r1 && r4 > 1.1 * r2 ? 4 : r2 >= 0.9 * r1 ? 2 : 1;
            if (waited.load())
                if (const int kk = known_readers(fd); kk > 0) k = kk;   // (the disk's choice if one came meanwhile)
            const bool keep = cached >= 0 && cached < 0.05 && alone && files().warming.load() == 1 && !waited.load();
            if (keep) note_readers(fd, k);
        }
    }
    if (!err) {
        const int64_t from = next.load();
        const bool alone0 = files().warming.load() == 1;
        const double t = run(k > 0 ? k : 4, size);
        if (!err && cached0 >= 0 && cached0 < 0.05 && alone0 && files().warming.load() == 1 && size - from >= 4 * chunk &&
            t > 0)
            note_rate(fd, double(size - from) / t);
    }
    ::close(fd);
    if (err) std::rethrow_exception(err);
}

// the whole file in memory: mapped and read through, else (no mapping) read into memory
Bytes load_cube(const std::string& path, int64_t nbytes, LoadProgress* progress, const std::atomic<int>* wanted = nullptr) {
    std::shared_ptr<CubeBytes> m = CubeBytes::map(path, nbytes);
    if (!m) {
        if (progress && progress->cancel.load()) throw LoadCancelled();
        auto b = std::make_shared<const CubeBytes>(read_bytes(path, 0, nbytes, wanted));
        if (progress) progress->done.fetch_add(nbytes);
        return b;
    }
    warm(path, *m, progress, wanted);
    // a coarse copy gets memory of its own: the system lets go of a file's pages while a large grid is read past them, and
    // the picture that is to be there at once would wait for the disk again
    if (nbytes <= kSmallCube && is_coarse_file(path)) {
        auto own = CubeBytes::copy_of(*m);
        if (m->lost()) throw std::runtime_error(disk_gone(path));
        return own;
    }
    m->watch();
    return m;
}

// under caches().lock: a cube kept (one copy: another thread's read of the same version wins); the cube to use
Bytes keep_cube_locked(const CubeKey& key, Bytes cube, int64_t nbytes) {
    if (const auto it = cube_at_locked(key); it != caches().cubes.end()) {    // another thread read it meanwhile: one copy, theirs
        caches().cubes.splice(caches().cubes.end(), caches().cubes, it);
        return caches().cubes.back().second;
    }
    caches().cubes.remove_if([&](const auto& e) { return e.first.path == key.path && (caches().let_go.push_back(e.second), true); });
    if (nbytes > budget_now()) return cube;        // the cap came on while this was read: use it, keep none
    make_room_locked(nbytes);
    caches().cubes.emplace_back(key, cube);
    return cube;
}

}  // namespace

std::list<std::pair<CubeKey, Bytes>>::iterator grids::cube_at_locked(const CubeKey& key) {
    const auto it = std::find_if(caches().cubes.begin(), caches().cubes.end(), [&](const auto& e) { return e.first == key; });
    if (it == caches().cubes.end() || it->second->in_memory()) return it;
    caches().let_go.push_back(it->second);
    caches().cubes.erase(it);
    return caches().cubes.end();
}

Bytes grids::find_cube_locked(const CubeKey& key) {
    const auto it = cube_at_locked(key);
    if (it == caches().cubes.end()) return nullptr;
    caches().cubes.splice(caches().cubes.end(), caches().cubes, it);
    return caches().cubes.back().second;
}

Bytes grids::read_once(const CubeKey& key, const std::string& path, int64_t nbytes, LoadProgress* progress) {
    const std::string id = key.path + "|" + std::to_string(key.mtime_ns) + "|" + std::to_string(key.size);
    auto kept = [&]() -> Bytes {
        const CachesLock l;
        Bytes b = find_cube_locked(key);
        if (b && progress) progress->done.fetch_add(nbytes);
        return b;
    };
    for (;;) {
        std::shared_ptr<LoadJob> job;
        bool mine = false;
        {
            std::lock_guard<std::mutex> l(files().reading_lock);
            auto& at = files().reading[id];
            if (!at) at = std::make_shared<LoadJob>(), mine = true;
            job = at;
        }
        if (mine) {
            struct End {
                const std::string& id;
                LoadJob& job;
                ~End() {
                    {
                        std::lock_guard<std::mutex> l(files().reading_lock);
                        files().reading.erase(id);
                    }
                    {
                        std::lock_guard<std::mutex> l(job.m);
                        job.done = true;
                    }
                    job.cv.notify_all();
                }
            } const end{id, *job};
            if (Bytes b = kept()) return b;
            Bytes cube = load_cube(path, nbytes, progress, &job->wanted);
            const CachesLock l;
            return keep_cube_locked(key, cube, nbytes);
        }
        {
            const ForegroundRead::Pause pause;      // (the read this map waits for goes on)
            struct Wanted {                         // (... and work ahead of the user waits)
                LoadJob& job;
                bool on = false;
                void take() {
                    if (!on) on = true, job.wanted.fetch_add(1), counts().awaited.fetch_add(1);
                }
                ~Wanted() {
                    if (on) job.wanted.fetch_sub(1), counts().awaited.fetch_sub(1);
                }
            } wanted{*job};
            const bool ahead = marks().background > 0 && marks().urgent == 0 && !marks().boosted;
            std::unique_lock<std::mutex> l(job->m);
            do {
                GivenUp().check();
                if (progress && progress->cancel.load()) throw LoadCancelled();
                if (!ahead || (marks().pass && marks().pass->boost.load())) wanted.take();
            } while (!job->cv.wait_for(l, std::chrono::milliseconds(10), [&] { return job->done; }));
        }
        if (Bytes b = kept()) return b;
    }
}

void grids::check_lost(const std::string& path, const Bytes& cube) {
    if (!cube || !cube->lost()) return;
    {
        const CachesLock l;
        caches().cubes.remove_if([&](const auto& e) { return e.second == cube; });
    }
    throw std::runtime_error(disk_gone(path));
}

Bytes grids::cached_cube(const std::string& path, int64_t nbytes, std::optional<int> axis) {
    const int64_t budget = cube_budget();
    if (nbytes > budget) return nullptr;
    const auto key = cube_key(path);
    if (!key) return nullptr;
    check_size(path, *key, nbytes);
    {
        const CachesLock l;
        if (Bytes b = find_cube_locked(*key)) return b;
    }
    if (nbytes > std::min(kEagerBytes, budget) && axis && *axis < 2) return nullptr;
    await_cube_load(path);                          // (a load of this grid running: its cube, not a second read)
    return read_once(*key, path, nbytes);
}

void grids::read_copy(const OutputSet& o, const FieldFile& f) {
    if (!o.parent) return;
    const PreviewRead preview(o);
    (void)cached_cube(f.path, o.n * o.n * o.n * f.ncomp * o.bytes, std::nullopt);
}

bool grids::cube_kept(const std::string& path) {
    const auto key = cube_key(path);
    if (!key) return false;
    const CachesLock l;
    return cube_at_locked(*key) != caches().cubes.end();
}

int64_t cube_budget() { return budget_now(); }
int64_t cube_room() {
    const CachesLock l;
    return std::max<int64_t>(0, budget_now() - used_locked());
}
void cap_cubes(bool on) { caches().capped = on; }
bool cubes_capped() { return caches().capped; }
int64_t cube_eager_bytes() { return std::min(kEagerBytes, budget_now()); }
std::shared_ptr<const CubeBytes> kept_cube(const std::string& path) {
    const auto key = cube_key(path);
    if (!key) return nullptr;
    const CachesLock l;
    return find_cube_locked(*key);
}
std::shared_ptr<const CubeBytes> read_cube(const std::string& path, int64_t nbytes) {
    return cached_cube(path, nbytes, std::nullopt);
}
std::shared_ptr<const CubeBytes> mapped_grid(const std::string& path, int64_t nbytes, LoadProgress* progress) {
    if (auto c = kept_cube(path); c && int64_t(c->size()) >= nbytes && !c->lost()) return c;
    std::shared_ptr<CubeBytes> m = CubeBytes::map(path, nbytes);
    if (!m) return nullptr;
    {
        ForegroundRead fg;          // (what the user waits for: never paused for maps; loads ahead pause for it)
        warm(path, *m, progress);
    }
    if (m->lost()) throw std::runtime_error(disk_gone(path));
    return m;
}

std::shared_ptr<const CubeBytes> unread_grid(const std::string& path, int64_t nbytes) {
    if (auto c = kept_cube(path); c && int64_t(c->size()) >= nbytes && !c->lost()) return c;
    std::shared_ptr<CubeBytes> m = CubeBytes::map(path, nbytes);
#ifndef _WIN32
    if (m) ::madvise(const_cast<char*>(m->data()), m->size(), MADV_RANDOM);
#endif
    return m;
}

int64_t grids::drop_cubes_locked() {
    const int64_t mapped = mapped_locked();
    caches().drop_gen++;
    free_later(caches().cubes, caches().comp, caches().smooth);
    return mapped;
}
void grids::trim_cubes_locked(std::vector<std::shared_ptr<const void>>& gone) {
    make_room_locked(0, std::min(budget_now(), kRunCubeBytes), &gone);
}
void grids::drop_maps() {
    std::lock_guard<std::mutex> l(files().maps_lock);
    free_later(files().maps);
}

std::shared_ptr<const CubeBytes> grids::cached_map(const std::string& path, int64_t nbytes) {
#ifdef _WIN32
    // (it cannot say what its file cache holds, and a mapped file there can be neither replaced nor deleted)
    (void)path, (void)nbytes;
    return nullptr;
#else
    const auto key = cube_key(path);
    if (!key || nbytes <= 0) return nullptr;
    std::shared_ptr<const CubeBytes> f;
    {
        std::lock_guard<std::mutex> l(files().maps_lock);
        for (const auto& e : files().maps)
            if (e.key == *key && int64_t(e.bytes->size()) >= nbytes && !e.bytes->lost()) f = e.bytes;
    }
    const bool listed = bool(f);
    if (!f) {
        std::shared_ptr<CubeBytes> c;
        try {
            c = CubeBytes::map(path, nbytes);
        } catch (const std::exception&) {
            return nullptr;                         // (the usual read says why)
        }
        if (!c) return nullptr;
        ::madvise(const_cast<char*>(c->data()), c->size(), MADV_RANDOM);   // (a plane's pages one by one)
        f = c;
    }
    // (its pages may have left the file cache since: checked each time)
    const bool all = resident_share(f->data(), 0, nbytes) >= 0.99;
    if (all && listed) return f;
    std::lock_guard<std::mutex> l(files().maps_lock);
    files().maps.remove_if([&](const FileMap& x) { return x.key.path == key->path; });
    if (!all) return nullptr;
    files().maps.push_back(FileMap{*key, f});
    while (files().maps.size() > 6) files().maps.pop_front();
    return f;
#endif
}

std::shared_ptr<const CachedGrid> CachedGrid::of(const std::string& path, int64_t nbytes) {
    std::shared_ptr<CachedGrid> g(new CachedGrid);
    g->path_ = path;
    g->map_ = kept_cube(path);
    if (g->map_ && int64_t(g->map_->size()) >= nbytes) return g;
    g->map_ = cached_map(path, nbytes);
    if (!g->map_) return nullptr;
#ifdef __APPLE__
    bool copies = true;
#else
    bool copies = false;
#endif
    copies = Env::flag("LAMINA_CACHED_READ", copies);
    if (copies) g->fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);       // (not to be had: off the mapping)
    return g;
}
CachedGrid::~CachedGrid() {
    if (fd_ >= 0) ::close(fd_);
}
const char* CachedGrid::at(int64_t offset, int64_t count, std::vector<char>& buf) const {
    if (fd_ < 0) return map_->data() + offset;
    if (int64_t(buf.size()) < count) buf.resize(size_t(count));
    for (int64_t done = 0; done < count;) {
        const ssize_t r = ::pread(fd_, buf.data() + done, size_t(count - done), off_t(offset + done));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) throw std::runtime_error(r == 0 ? cut_short(path_) : unread(path_));
        done += r;
    }
    return buf.data();
}
void CachedGrid::check() const { check_lost(path_, map_); }

}  // namespace lamina::explore
