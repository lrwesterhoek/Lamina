// The cube cache: whole grid files kept in memory within a budget, least recently used dropped first,
// and with them the cubes made from them (a map's component, a field smoothed in 3D).
#pragma once
#include <array>
#include <atomic>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "cube_bytes.h"
#include "grid_reads.h"
#include "half_smooth.h"
#include "work_turns.h"

namespace lamina::explore {

int64_t cube_budget();                    // LAMINA_GUI_CUBE_GB, else half the RAM (at least 1.5 GB)
int64_t cube_room();                      // the budget not taken by the grids, components and smoothed cubes kept
int64_t cube_eager_bytes();               // any plane of a file up to this size reads it whole (128 MB, at most the budget)
bool cubes_capped();                      // ... now
void cap_cubes(bool on);                  // a job runs: at most 1 GB kept from now on
// the cube cache's copy of a grid file (raw bytes as stored), without reading it; null when not kept
std::shared_ptr<const CubeBytes> kept_cube(const std::string& path);
// tests: the cube cache's grid of a file read whole now (null: larger than the budget)
std::shared_ptr<const CubeBytes> read_cube(const std::string& path, int64_t nbytes);
// a whole grid file for a reader outside the cube cache (flow lines at the grid's own cells), without a private copy:
// the cube cache's when it holds the file, else the file mapped and read through (its pages are the system's file
// cache, which gives them back under memory pressure). Null when it cannot be mapped (LAMINA_NO_MMAP, too many
// mapped): the caller reads it into memory. 'progress' cancels (LoadCancelled); the read never pauses for maps.
std::shared_ptr<const CubeBytes> mapped_grid(const std::string& path, int64_t nbytes, LoadProgress* progress = nullptr);
// ... the same without reading it: its pages come when they are touched, one at a time (flow lines that pass through a
// small part of a grid; block_reader.h reads that part ahead of them)
std::shared_ptr<const CubeBytes> unread_grid(const std::string& path, int64_t nbytes);
// a grid file whose bytes are all in memory: the cube cache's grid, or the file's pages in the system's file cache.
// Those are copied out in pieces where a pass over a new mapping costs more (macOS takes the page faults of a mapping
// one at a time for all threads together, some microseconds each; LAMINA_CACHED_READ=0 or 1: never or always)
class CachedGrid {
public:
    static std::shared_ptr<const CachedGrid> of(const std::string& path, int64_t nbytes);     // null: not all in memory
    ~CachedGrid();
    CachedGrid(const CachedGrid&) = delete;
    CachedGrid& operator=(const CachedGrid&) = delete;
    // 'count' bytes from 'offset': where they lie, or in 'buf' (a buffer of the calling thread's own)
    const char* at(int64_t offset, int64_t count, std::vector<char>& buf) const;
    void check() const;                   // throws when the file's disk stopped answering meanwhile

private:
    CachedGrid() = default;
    std::string path_;
    std::shared_ptr<const CubeBytes> map_;
    int fd_ = -1;
};
// a vector whose elements start unset (a whole-grid array every element of which is written next: setting it to zero
// first is a single-threaded pass over gigabytes)
template <class T>
struct UninitAlloc : std::allocator<T> {
    template <class U>
    struct rebind {
        using other = UninitAlloc<U>;
    };
    UninitAlloc() = default;
    template <class U>
    UninitAlloc(const UninitAlloc<U>&) noexcept {}
    template <class U>
    void construct(U* p) noexcept {
        ::new (static_cast<void*>(p)) U;
    }
    template <class U, class... A>
    void construct(U* p, A&&... a) {
        ::new (static_cast<void*>(p)) U(std::forward<A>(a)...);
    }
};
using CompCube = std::vector<float, UninitAlloc<float>>;

// ---- for the parts that read grids
namespace grids {

using Bytes = std::shared_ptr<const CubeBytes>;
// the cube smoothed in 3D of one field's component: the grid file's identity, the field, component,
// sigma and factor to the map's units (a scalar's depends on its run log, not on the file alone)
struct SmoothKey {
    CubeKey file;
    std::string name, component;
    double sigma = 0, factor = 1;
    bool operator==(const SmoothKey& o) const {
        return file == o.file && name == o.name && component == o.component && sigma == o.sigma && factor == o.factor;
    }
};
struct Smooth3d {
    std::vector<float> full;                       // every cell, or
    std::shared_ptr<const HalfSmoothed> half;      // ... the way there from half of them a side (half_smooth.h), or
    bool none = false;                             // ... no cell a number, as one of the grid's is none
    int64_t n = 0;
    size_t size() const { return none ? 0 : half ? size_t(HalfSmoothed::kept_bytes(n)) / sizeof(float) : full.size(); }
};
using Smooth = std::shared_ptr<const Smooth3d>;
// The caches, their locks and what is known of the files are made once and never destroyed: at exit a cached cube's
// ~CubeBytes (and a background load still running) may use them after a global destructor would have run, and libc++
// aborts on a destroyed mutex ("mutex lock failed", the Mac's r5ag check). The operating system frees them.
struct GridCaches {
    std::mutex lock;                                 // guards every cache here, and those of grid_planes and derivative_planes
    // What they let go of under it (gigabytes: tenths of a second to give back) is freed by the same thread, once the lock is
    // open again: the window's thread asks for it too
    std::vector<std::shared_ptr<const void>> let_go;
    std::list<std::pair<CubeKey, Bytes>> cubes;      // least recently used first
    // the map's component for every cell, loaded whole in the background (component_cube): key 'file identity|field|
    // component|factor'; the same budget, dropped after the grids' cubes (a pass over a large file) and before the
    // smoothed ones
    std::list<std::pair<std::string, std::shared_ptr<const CompCube>>> comp;
    std::list<std::pair<SmoothKey, Smooth>> smooth;  // the same budget as the cubes, dropped after them
    uint64_t drop_gen = 0;                           // bumped by drop_cubes
    std::atomic<bool> capped{false};
};
GridCaches& caches();
struct CachesLock {
    CachesLock() { caches().lock.lock(); }
    ~CachesLock() {
        const auto gone = std::exchange(caches().let_go, {});
        caches().lock.unlock();
    }
    CachesLock(const CachesLock&) = delete;
    CachesLock& operator=(const CachesLock&) = delete;
};
extern const int64_t kEagerBytes;           // any plane of a file up to this size reads it whole
int64_t budget_now();
// under caches().lock: the least recently used cubes dropped, the grids' own before the smoothed ones (a re-read is cheap, a
// smoothing is not), until 'nbytes' more fit in the budget both share
// (freed when the lock is let go of, before what is read next needs their memory; 'gone': takes them, to be freed later)
void make_room_locked(int64_t nbytes, int64_t budget = budget_now(), std::vector<std::shared_ptr<const void>>* gone = &caches().let_go);
// under caches().lock, for cache_memory.h: the app's own bytes here (not mapped files' pages); everything let go of (the
// bytes of the mapped files closed); down to the run-time cap (1 GB), oldest first ('gone': what is to be freed later)
int64_t cube_bytes_locked();
int64_t drop_cubes_locked();
void trim_cubes_locked(std::vector<std::shared_ptr<const void>>& gone);
void drop_maps();                                    // cached_map's: a file replaced or deleted gives its disk space back
// under caches().lock: the place of a cube kept. One whose pages have left the file cache since (another program's memory, the
// system's own choice) is let go of: a plane cut from it would read the disk a page at a time
std::list<std::pair<CubeKey, Bytes>>::iterator cube_at_locked(const CubeKey& key);
Bytes find_cube_locked(const CubeKey& key);          // ... as the one used last (null: not kept)
// the whole file into the cube cache, by one thread at a time: the others wait for it, and when its work was given up
// one of them reads on (what it had read is in the file cache)
Bytes read_once(const CubeKey& key, const std::string& path, int64_t nbytes, LoadProgress* progress = nullptr);
// a cube whose disk stopped answering: out of the cache, and the read fails as an unreadable file would
void check_lost(const std::string& path, const Bytes& cube);
// the whole file, cached; null when the caller should read planes instead
Bytes cached_cube(const std::string& path, int64_t nbytes, std::optional<int> axis);
// a coarse copy's grid into memory whole, before the map's own reads (nothing to do for another output)
void read_copy(const OutputSet& o, const FieldFile& f);
bool cube_kept(const std::string& path);
// the mapping of a grid file whose first 'nbytes' bytes are all in the file cache now (mincore), null when they are
// not (or it cannot be mapped). The last six used are kept: the next planes find their pages mapped already
std::shared_ptr<const CubeBytes> cached_map(const std::string& path, int64_t nbytes);

}  // namespace grids

}  // namespace lamina::explore
