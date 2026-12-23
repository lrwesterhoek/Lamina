// One plane of a run's grids as the Explore map shows it: see explore_slice.h.
#include "explore_slice.h"

#include "../posix_compat.h"
#ifdef __APPLE__
#include <sys/mount.h>
#include <sys/param.h>
#endif
#include <fftw3.h>
#include <omp.h>
#include <signal.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <set>
#include <thread>
#include <stdexcept>

#include "bricks.h"
#include "fieldset.h"
#include "npstats.h"
#include "numpy_ops.h"
#include "util.h"
#include "../env_knobs.h"

namespace lamina::explore {

namespace fs = std::filesystem;

namespace {

// ------------------------------------------------------------------------------------------------ the cube cache
struct CubeKey {
    std::string path;
    int64_t mtime_ns = 0, size = 0;
    bool operator==(const CubeKey& o) const { return path == o.path && mtime_ns == o.mtime_ns && size == o.size; }
};
using Bytes = std::shared_ptr<const CubeBytes>;
using Floats = std::shared_ptr<const std::vector<float>>;
using Doubles = std::shared_ptr<const std::vector<double>>;
// the cube smoothed in 3D of one field's component (grids._SMOOTH3D): the grid file's identity, the field, component,
// sigma and factor to the map's units (a scalar's depends on its run log, not on the file alone)
struct SmoothKey {
    CubeKey file;
    std::string name, component;
    double sigma = 0, factor = 1;
    bool operator==(const SmoothKey& o) const {
        return file == o.file && name == o.name && component == o.component && sigma == o.sigma && factor == o.factor;
    }
};
// a window of neighbouring z-planes of a grid not kept whole (grids._PLANE_WIN): raw bytes (n, n, w, ncomp)
struct Window {
    CubeKey key;
    int64_t w0 = 0, w = 0;
    std::shared_ptr<const std::vector<char>> v;
};
// a plane normal to 'axis' at 'index'; 'range' a colour range's (kept apart from a map's planes)
struct PlaneAt {
    int axis = 0;
    int64_t index = 0;
    bool range = false;
    bool operator==(const PlaneAt& o) const { return axis == o.axis && index == o.index; }
};
// the mean-field velocity gradient of a plane shown lately (grids._MF_PLANES)
struct MfKey {
    CubeKey key;
    int axis = 0;
    int64_t index = 0;
    double box = 0;
    bool operator==(const MfKey& o) const { return key == o.key && axis == o.axis && index == o.index && box == o.box; }
};
// The caches, their locks and the mapped-slot table are made once and never destroyed: at exit a cached cube's
// ~CubeBytes (and a background load still running) may use them after a global destructor would have run, and libc++
// aborts on a destroyed mutex ("mutex lock failed", the Mac's r5ag check). The operating system frees them.
std::mutex& g_lock = *new std::mutex;               // guards every cache below
std::list<std::pair<CubeKey, Bytes>>& g_cubes = *new std::list<std::pair<CubeKey, Bytes>>;   // least recently used first
// the map's component for every cell, loaded whole in the background (grids.component_cube): key 'file identity|field|
// component|factor'; the same budget, dropped after the grids' cubes (a pass over a large file) and before the
// smoothed ones
std::list<std::pair<std::string, std::shared_ptr<const CompCube>>>& g_comp =
    *new std::list<std::pair<std::string, std::shared_ptr<const CompCube>>>;
std::list<std::pair<SmoothKey, Floats>>& g_smooth = *new std::list<std::pair<SmoothKey, Floats>>;   // the same budget as g_cubes, dropped after them
uint64_t g_drop_gen = 0;                            // bumped by drop_cubes (grids._DROP_GEN)
std::list<Window>& g_windows = *new std::list<Window>;                        // the last two
// the maps' planes of stored grids made lately: going back to a field or a slice shown a moment ago reads nothing
// again, also when its grid has left the cube cache for another field's (a z-plane is a pass over the file)
struct RecentPlane {
    CubeKey key;
    std::string name, component;
    int axis = 0;
    int64_t index = 0;
    Doubles v;
};
std::list<RecentPlane>& g_recent = *new std::list<RecentPlane>;        // (under g_lock) least recently used first
std::list<std::pair<MfKey, Doubles>>& g_mf = *new std::list<std::pair<MfKey, Doubles>>;
// ... and of the whole cube's colour-range planes (cube_range's x-planes), apart: a range's 16 planes never push the
// map's own out, and another derivative of the same velocity takes its range from them without a pass over the grid
std::list<std::pair<MfKey, Doubles>>& g_mf_range = *new std::list<std::pair<MfKey, Doubles>>;
// the passes over the velocity grid under way: a plane one of them finds is waited for, never found again by another
struct MfPass {
    std::vector<MfKey> keys;
    std::vector<Doubles> got;
    bool done = false, failed = false;
    bool background = false;              // made by work ahead of the user (a BackgroundWork thread, not urgent)
    std::atomic<bool> boost{false};       // a map (or the shown view's range) now waits for it: full speed
};
std::list<std::shared_ptr<MfPass>>& g_mf_passes = *new std::list<std::shared_ptr<MfPass>>;
std::condition_variable& g_mf_cv = *new std::condition_variable;
bool g_capped = false;
constexpr int64_t kMfPlaneBytes = int64_t(256e6);

// ---- the loads running in the background (grids._LOADING): key -> its end and its progress
struct LoadJob {
    std::mutex m;
    std::condition_variable cv;
    bool done = false;
    std::shared_ptr<LoadProgress> progress;
};
std::mutex& g_load_lock = *new std::mutex;
std::map<std::string, std::shared_ptr<LoadJob>>& g_loading = *new std::map<std::string, std::shared_ptr<LoadJob>>;

// ---- maps first: a map being made (ForegroundRead) holds the background whole-grid loads back between their chunks,
// so its own few reads are not queued behind theirs on a slow disk
std::atomic<int>& foreground_count() {
    static std::atomic<int>* n = new std::atomic<int>(0);      // (never destroyed: read by loads at exit)
    return *n;
}
thread_local int t_foreground = 0;                              // this thread's ForegroundReads holding
thread_local int t_released = 0;                                // ... and those let go (reads_done)
thread_local int t_background = 0;                              // this thread's BackgroundWorks holding
thread_local int t_compute = 0;                                 // this thread's ForegroundComputes holding
std::atomic<int>& compute_count() {
    static std::atomic<int>* n = new std::atomic<int>(0);
    return *n;
}
thread_local int t_qos_before = -1;                             // its QoS class before the first (lower_thread_qos)
thread_local int t_urgent = 0;                                  // this thread's UrgentWorks holding
thread_local MfPass* t_pass = nullptr;                          // the mean-field pass this thread makes
thread_local bool t_boosted = false;                            // ... sped up for one waiting on it (boost_pass)
std::mutex& g_sums_lock = *new std::mutex;                       // (never destroyed: workers may ask at exit)
std::shared_ptr<GradientSums>& g_sums = *new std::shared_ptr<GradientSums>;
std::shared_ptr<GradientSums> gradient_sums() {
    static const bool off = [] {
        const char* e = std::getenv("LAMINA_NO_GPU_SUMS");
        return e && *e && std::string(e) != "0";
    }();
    if (off) return nullptr;
    std::lock_guard<std::mutex> l(g_sums_lock);
    return g_sums;
}
// a background load's pause for maps being made: until none is, at most 'left' in all (taken off it: a load that
// is somehow waited for by a map still ends); false once the load is cancelled; 'waited' set when it paused
// maps waiting for a background load (await_loading): work ahead of the user pauses for them too, so the load they wait
// for has the disk to itself
std::atomic<int>& awaited_count() {
    static std::atomic<int>* n = new std::atomic<int>(0);
    return *n;
}
// the colour ranges the user waits for (UrgentWork: the map shown in colours for now): work ahead pauses for them too,
// so the shown map's whole-cube pass has the disk (the Mac's cold T7 output: 19.4 s to its colours beside the velocity's
// pass ahead, 4.9 s without it)
std::atomic<int>& urgent_count() {
    static std::atomic<int>* n = new std::atomic<int>(0);
    return *n;
}
// the thread-local marks of the thread whose work this is (taken where the work started: readers it spawns have none)
struct AheadOf {
    bool background = false, urgent = false, boosted = false;
    MfPass* pass = nullptr;
};
AheadOf ahead_here() { return AheadOf{t_background > 0, t_urgent > 0, t_boosted, t_pass}; }
// some map or the shown view's range may be waiting (cheap: three counters; yield_to_maps says whether to pause)
bool maps_may_wait() { return foreground_count().load() > 0 || awaited_count().load() > 0 || urgent_count().load() > 0; }
bool yield_to_maps(LoadProgress* progress, std::chrono::steady_clock::duration& left, std::atomic<bool>& waited,
                   const AheadOf& me = ahead_here()) {
    // read afresh at every check: a map that comes to wait for this load promotes it (await_loading), and a load
    // that maps wait for must never pause for them (it did, read once: the map and its load each waited for the
    // other until the 30 s ran out -- the Mac's intermittent 31 s first velocity map)
    auto held = [&] {
        if (foreground_count().load() > 0) return true;
        if (progress && progress->awaited.load() > 0) return false;
        const bool ahead = me.background || (progress && progress->background.load());
        if (!ahead) return false;
        if (awaited_count().load() > 0) return true;
        // (not a pass the urgent work waits on: boost asked, read afresh -- it goes on at once)
        return !me.urgent && !me.boosted && !(me.pass && me.pass->boost.load()) && urgent_count().load() > 0;
    };
    if (left <= std::chrono::steady_clock::duration::zero() || !held()) return true;
    waited.store(true);
    const auto t0 = std::chrono::steady_clock::now();
    while (held() && std::chrono::steady_clock::now() - t0 < left) {
        if (progress && progress->cancel.load()) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const auto dt = std::chrono::steady_clock::now() - t0;
    left -= dt;
    static const bool times = std::getenv("LAMINA_RANGE_TIMES") != nullptr;
    if (times && dt > std::chrono::milliseconds(20))
        std::fprintf(stderr, "range: %s ahead paused %.2f s for the user's reads or the shown map's range\n",
                     progress ? "a grid load" : "a pass", std::chrono::duration<double>(dt).count());
    return true;
}

// the share of [off, off + len) of a mapping in memory now (the file cache's), -1 when unknown
double resident_share(const char* base, int64_t off, int64_t len) {
    const long page = ::sysconf(_SC_PAGESIZE) > 0 ? ::sysconf(_SC_PAGESIZE) : 4096;
    const int64_t a = off / page * page, b = off + len;
    if (!base || b <= a) return -1.0;
    const size_t pages = size_t((b - a + page - 1) / page);
#ifdef __APPLE__
    std::vector<char> v(pages);
#else
    std::vector<unsigned char> v(pages);
#endif
    if (::mincore(const_cast<char*>(base) + a, size_t(b - a), v.data()) != 0) return -1.0;
    size_t in = 0;
    for (const auto x : v) in += (x & 1) ? 1 : 0;
    return double(in) / double(pages);
}
std::atomic<int>& warms_running() {
    static std::atomic<int>* n = new std::atomic<int>(0);
    return *n;
}

// ---- how many reads side by side pay on the disk a file is on: worked out by the first whole-file read there (an
// internal SSD gains from 4, a USB disk may lose), LAMINA_DISK_READERS overriding
std::mutex& disk_lock() {
    static std::mutex* m = new std::mutex();
    return *m;
}
std::map<uint64_t, int>& disk_readers_map() {
    static auto* m = new std::map<uint64_t, int>();
    return *m;
}
int forced_readers() {
    const char* e = std::getenv("LAMINA_DISK_READERS");
    return e && *e ? std::clamp(std::atoi(e), 1, 16) : 0;
}
std::optional<uint64_t> disk_of(int fd) {
    struct stat st {};
    if (::fstat(fd, &st) != 0) return std::nullopt;
    return uint64_t(st.st_dev);
}
// ---- what was learnt of each disk, kept between sessions ('<lamina cache>/explore/disks-v2.tsv': the disk -- its
// mount point on macOS, else its device number -- the readers its probe chose and its last measured read rate), so a
// new session neither probes a known disk again nor preloads more than a slow one wants before it has measured it
// (the Mac: reopened with the velocity in the file cache, the T7 gave no rate and one more 4.3 GB grid was preloaded).
// LAMINA_NO_DISK_MEMORY=1: neither read nor kept
struct DiskMemo {
    int readers = 0;
    double rate = 0;
};
std::string disk_name(int fd) {
#ifdef __APPLE__
    struct statfs sf {};
    if (::fstatfs(fd, &sf) == 0 && sf.f_mntonname[0]) return std::string("mount:") + sf.f_mntonname;
#endif
    const auto d = disk_of(fd);
    return d ? "dev:" + std::to_string(*d) : std::string();
}
std::string disk_memo_path() {
    if (const char* e = std::getenv("LAMINA_NO_DISK_MEMORY"); e && *e && std::string(e) != "0") return "";
    return cache_root() + "/explore/disks-v2.tsv";     // (v1: chosen by the probe's earlier rule, 1 for the T7)
}
std::map<std::string, DiskMemo>& disk_memo_locked() {     // (read once, under disk_lock)
    static auto* m = [] {
        auto* r = new std::map<std::string, DiskMemo>();
        const std::string p = disk_memo_path();
        if (p.empty()) return r;
        std::ifstream in(p);
        std::string line;
        while (std::getline(in, line)) {
            const auto a = line.find('\t'), b = a == std::string::npos ? a : line.find('\t', a + 1);
            if (b == std::string::npos) continue;
            DiskMemo d;
            d.readers = std::clamp(std::atoi(line.substr(a + 1, b - a - 1).c_str()), 0, 16);
            d.rate = std::atof(line.substr(b + 1).c_str());
            (*r)[line.substr(0, a)] = d;
        }
        return r;
    }();
    return *m;
}
void save_disk_memo_locked() {
    const std::string p = disk_memo_path();
    if (p.empty()) return;
    std::error_code ec;
    fs::create_directories(fs::path(p).parent_path(), ec);
    const std::string tmp = p + ".tmp" + std::to_string(::getpid());
    {
        std::ofstream out(tmp, std::ios::trunc);
        if (!out) return;
        char b[64];
        for (const auto& [name, d] : disk_memo_locked()) {
            std::snprintf(b, sizeof b, "\t%d\t%.6g\n", d.readers, d.rate);
            out << name << b;
        }
    }
    fs::rename(tmp, p, ec);
    if (ec) fs::remove(tmp, ec);
}
int known_readers(int fd) {
    if (const int f = forced_readers()) return f;
    const auto d = disk_of(fd);
    if (!d) return 0;
    const std::string name = disk_name(fd);
    std::lock_guard<std::mutex> l(disk_lock());
    const auto it = disk_readers_map().find(*d);
    if (it != disk_readers_map().end()) return it->second;
    const auto m = disk_memo_locked().find(name);
    if (name.empty() || m == disk_memo_locked().end() || m->second.readers <= 0) return 0;
    disk_readers_map()[*d] = m->second.readers;
    return m->second.readers;
}
void note_readers(int fd, int k) {
    if (const auto d = disk_of(fd)) {
        const std::string name = disk_name(fd);
        std::lock_guard<std::mutex> l(disk_lock());
        disk_readers_map()[*d] = k;
        if (!name.empty()) {
            disk_memo_locked()[name].readers = k;
            save_disk_memo_locked();
        }
    }
}
// ---- how fast a whole-file read went on the disk (bytes/s; the last one measured: not in the file cache before, no
// other whole-file read beside it, pauses for maps left out). A slow disk (under 1.5 GB/s: a USB disk such as the T7,
// ~0.9 GB/s; an internal SSD reads 5+) gets no preload of grids nothing needs whole (preload_next); LAMINA_SLOW_DISK=1
// calls every disk slow, =0 none
std::map<uint64_t, double>& disk_rate_map() {
    static auto* m = new std::map<uint64_t, double>();
    return *m;
}
void note_rate(int fd, double bps) {
    if (const auto d = disk_of(fd)) {
        const std::string name = disk_name(fd);
        std::lock_guard<std::mutex> l(disk_lock());
        disk_rate_map()[*d] = bps;
        if (!name.empty()) {
            disk_memo_locked()[name].rate = bps;
            save_disk_memo_locked();
        }
    }
}
bool slow_disk_of(const std::string& path) {
    if (const char* e = std::getenv("LAMINA_SLOW_DISK"); e && *e) return std::string(e) != "0";
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    const auto d = disk_of(fd);
    const std::string name = disk_name(fd);
    ::close(fd);
    if (!d) return false;
    std::lock_guard<std::mutex> l(disk_lock());
    if (const auto it = disk_rate_map().find(*d); it != disk_rate_map().end()) return it->second < 1.5e9;
    const auto m = disk_memo_locked().find(name);         // (a rate measured in an earlier session)
    if (name.empty() || m == disk_memo_locked().end() || !(m->second.rate > 0)) return false;
    disk_rate_map()[*d] = m->second.rate;
    return m->second.rate < 1.5e9;
}

// wait for the background load 'key' when one runs (grids._await_loading)
void await_loading(const std::string& key) {
    std::shared_ptr<LoadJob> job;
    {
        std::lock_guard<std::mutex> l(g_load_lock);
        auto it = g_loading.find(key);
        if (it == g_loading.end()) return;
        job = it->second;
    }
    const ForegroundRead::Pause pause;      // (the load this map waits for goes on)
    struct Awaited {                        // (... and work ahead of the user waits; this load is the user's now)
        std::shared_ptr<LoadProgress> p;
        explicit Awaited(std::shared_ptr<LoadProgress> p_) : p(std::move(p_)) {
            if (p) {
                p->awaited.fetch_add(1);
                p->background.store(false);
            }
            awaited_count().fetch_add(1);
        }
        ~Awaited() {
            awaited_count().fetch_sub(1);
            if (p) p->awaited.fetch_sub(1);
        }
    } awaited(job->progress);
    std::unique_lock<std::mutex> l(job->m);
    job->cv.wait(l, [&] { return job->done; });
}

// a whole grid file about to be read into the cube cache: when a background load of it runs (a map's own load or a
// preload, FullLoader), wait for it rather than read the file a second time beside it. A map waits as for a z-plane
// (await_loading: the load is the user's now); work ahead of the user waits quietly (the load keeps its place)
void await_cube_load(const std::string& path) {
    const auto id = file_identity(path);
    if (!id) return;
    const std::string key = "cube|" + *id;
    if (!(t_background > 0 && t_urgent == 0 && !t_boosted)) {
        await_loading(key);
        return;
    }
    std::shared_ptr<LoadJob> job;
    {
        std::lock_guard<std::mutex> l(g_load_lock);
        auto it = g_loading.find(key);
        if (it == g_loading.end()) return;
        job = it->second;
    }
    // (a map that comes to wait on this pass meanwhile -- boost -- makes the load the user's: await_loading's rules)
    std::unique_lock<std::mutex> l(job->m);
    while (!job->cv.wait_for(l, std::chrono::milliseconds(50), [&] { return job->done; }))
        if (t_pass && t_pass->boost.load()) {
            l.unlock();
            await_loading(key);
            return;
        }
}

// ---- the mapped files' address ranges, for the SIGBUS handler: a page that cannot be read (its disk unplugged, the
// file cut short under the mapping) becomes a page of zeros and its mapping is marked lost, in place of a crash
constexpr int kSlots = 64;
struct MapSlot {
    std::atomic<uintptr_t> lo{0}, hi{0};
    std::atomic<bool> lost{false};
};
MapSlot g_slots[kSlots];                            // (atomics: nothing to destroy)
std::mutex& g_slot_lock = *new std::mutex;
#ifndef _WIN32
struct sigaction g_prev_bus {};
long g_page = 0;
#endif

#ifndef _WIN32
void on_bus(int sig, siginfo_t* si, void* ctx) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(si ? si->si_addr : nullptr);
    for (auto& sl : g_slots) {
        const uintptr_t lo = sl.lo.load(std::memory_order_acquire), hi = sl.hi.load(std::memory_order_acquire);
        if (lo && lo <= a && a < hi) {
            const uintptr_t pg = a & ~uintptr_t(g_page - 1);
            void* r = ::mmap(reinterpret_cast<void*>(pg), size_t(g_page), PROT_READ, MAP_FIXED | MAP_PRIVATE | MAP_ANON,
                             -1, 0);
            if (r != MAP_FAILED) {
                sl.lost.store(true, std::memory_order_release);
                return;                             // the read is tried again: zeros
            }
        }
    }
    // not a mapped grid's page: what would have happened without this handler
    if (g_prev_bus.sa_flags & SA_SIGINFO) {
        if (g_prev_bus.sa_sigaction) {
            g_prev_bus.sa_sigaction(sig, si, ctx);
            return;
        }
    } else if (g_prev_bus.sa_handler != SIG_DFL && g_prev_bus.sa_handler != SIG_IGN && g_prev_bus.sa_handler) {
        g_prev_bus.sa_handler(sig);
        return;
    }
    ::signal(sig, SIG_DFL);                         // the fault repeats and ends the program as it would have
}

#endif

// (Windows: no SIGBUS; a page that cannot be read raises an exception the program does not catch)
void install_bus_handler() {
#ifndef _WIN32
    static std::once_flag once;
    std::call_once(once, [] {
        g_page = ::sysconf(_SC_PAGESIZE) > 0 ? ::sysconf(_SC_PAGESIZE) : 4096;
        struct sigaction sa {};
        sa.sa_sigaction = on_bus;
        sa.sa_flags = SA_SIGINFO | SA_NODEFER;
        sigemptyset(&sa.sa_mask);
        ::sigaction(SIGBUS, &sa, &g_prev_bus);
    });
#endif
}

std::optional<CubeKey> cube_key(const std::string& path) {
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) return std::nullopt;
    std::error_code ec;
    const fs::path canon = fs::weakly_canonical(fs::absolute(path, ec), ec);
#ifdef __APPLE__
    const int64_t mt = int64_t(st.st_mtimespec.tv_sec) * 1000000000 + st.st_mtimespec.tv_nsec;
#else
    const int64_t mt = int64_t(st.st_mtim.tv_sec) * 1000000000 + st.st_mtim.tv_nsec;
#endif
    return CubeKey{canon.generic_string(), mt, int64_t(st.st_size)};
}

int64_t cache_bytes() {
    if (const char* e = ::Env::value("LAMINA_GUI_CUBE_GB"); e && *e) {
        char* end = nullptr;
        const double gb = std::strtod(e, &end);
        if (end && end != e) return int64_t(gb * 1e9);
    }
    const long page = ::sysconf(_SC_PAGESIZE), pages = ::sysconf(_SC_PHYS_PAGES);
    const double ram = page > 0 && pages > 0 ? physical_memory_bytes() : 8e9;
    return int64_t(std::max(0.5 * ram, 1.5e9));     // half the memory (Luuk, 16 Dec: memory for speed is fine)
}
const int64_t kCacheBytes = cache_bytes();
int64_t eager_bytes() {         // (LAMINA_CUBE_EAGER_BYTES: tests, small grids loaded in the background)
    if (const char* e = std::getenv("LAMINA_CUBE_EAGER_BYTES"); e && *e) {
        char* end = nullptr;
        const double b = std::strtod(e, &end);
        if (end && end != e) return std::min<int64_t>(int64_t(b), kCacheBytes);
    }
    return std::min<int64_t>(int64_t(2e9), kCacheBytes);
}
const int64_t kEagerBytes = eager_bytes();
constexpr int64_t kRunCubeBytes = int64_t(1e9);

int64_t budget_now() { return g_capped ? std::min(kCacheBytes, kRunCubeBytes) : kCacheBytes; }
int64_t recent_budget() { return std::max<int64_t>(int64_t(256) << 20, budget_now() / 16); }

// under g_lock: the least recently used cubes dropped, the grids' own before the smoothed ones (a re-read is cheap, a
// smoothing is not), until 'nbytes' more fit in the budget both share (grids._make_room)
void make_room_locked(int64_t nbytes, int64_t budget = budget_now()) {
    int64_t used = 0;
    for (const auto& e : g_cubes) used += int64_t(e.second->size());
    for (const auto& e : g_comp) used += int64_t(e.second->size() * sizeof(float));
    for (const auto& e : g_smooth) used += int64_t(e.second->size() * sizeof(float));
    while (!g_cubes.empty() && used + nbytes > budget) {
        used -= int64_t(g_cubes.front().second->size());
        g_cubes.pop_front();
    }
    while (!g_comp.empty() && used + nbytes > budget) {
        used -= int64_t(g_comp.front().second->size() * sizeof(float));
        g_comp.pop_front();
    }
    while (!g_smooth.empty() && used + nbytes > budget) {
        used -= int64_t(g_smooth.front().second->size() * sizeof(float));
        g_smooth.pop_front();
    }
}

std::vector<char> read_bytes(const std::string& path, int64_t offset, int64_t count) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error(path + ": cannot be read");
    in.seekg(offset);
    std::vector<char> b(static_cast<size_t>(count));
    in.read(b.data(), std::streamsize(count));
    if (in.gcount() != std::streamsize(count)) throw std::runtime_error(path + ": shorter than its grid");
    return b;
}

// ---- reading a mapped file through: the file cache filled by large reads (the disk's speed), then the mapping's pages
// touched so that the first plane cut from it finds them mapped; 'progress' counts and cancels (LoadCancelled)
constexpr int64_t kReadChunk = int64_t(64) << 20;     // grids.READ_CHUNK
void warm(const std::string& path, const CubeBytes& c, LoadProgress* progress) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error(fs::path(path).filename().generic_string() + " cannot be read");
#ifdef POSIX_FADV_SEQUENTIAL
    (void)::posix_fadvise(fd, 0, off_t(c.size()), POSIX_FADV_SEQUENTIAL);
#endif
    // chunks taken in file order by readers side by side, each chunk's pages then touched through the mapping. A
    // background load (load_full's: 'progress', on a thread making no map) lets maps being made go first
    // (yield_to_maps between chunks, at most 30 s in all). How many readers: the disk's (known_readers), else the
    // first 2 chunks read by 1, the next 4 by 2 and the next 6 by 4 decide it (below; pauses for maps left out); the choice is
    // kept for the disk only when it measured the disk: those chunks not in the file cache before (mincore), no
    // pause for a map between its chunks (the map that started the load is waited for before) and no other
    // whole-file read meanwhile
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
    const AheadOf me = ahead_here();
    const bool ahead_read = !progress && me.background && !me.urgent && !me.boosted && t_foreground == 0;
    const bool yields = (progress && t_foreground == 0) || ahead_read;
    std::chrono::steady_clock::duration pause_left = std::chrono::seconds(30);
    std::mutex pause_lock;
    auto reader = [&](int64_t limit) {
        std::vector<char> buf(static_cast<size_t>(chunk));
        volatile char sink = 0;
        try {
            for (;;) {
                if (stop.load()) return;
                if (progress && (progress->cancel.load() || (progress->cancel_too && progress->cancel_too->load())))
                    throw LoadCancelled("the load was stopped");
                if (yields && maps_may_wait() && !(ahead_read && me.pass && me.pass->boost.load())) {
                    std::lock_guard<std::mutex> l(pause_lock);         // (one reader waits, the others behind it)
                    if (!yield_to_maps(progress, pause_left, waited, me)) throw LoadCancelled("the load was stopped");
                }
                const int64_t at = next.fetch_add(chunk);
                if (at >= limit) {
                    next.fetch_sub(chunk);                  // (not taken: the next phase starts here)
                    return;
                }
                const int64_t want = std::min(chunk, size - at);
                int64_t got = 0;
                while (got < want) {
                    const ssize_t r = ::pread(fd, buf.data() + got, size_t(want - got), off_t(at + got));
                    if (r < 0 && errno == EINTR) continue;
                    if (r <= 0)
                        throw std::runtime_error(fs::path(path).filename().generic_string() +
                                                 (r == 0 ? ": shorter than its grid" : ": cannot be read"));
                    got += r;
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
        Running() { warms_running().fetch_add(1); }
        ~Running() { warms_running().fetch_sub(1); }
    } running;
    int k = known_readers(fd);
    if (k == 0 && size >= 12 * chunk) {
        if (yields) {                           // (the map that started this load reads first: no probe pause)
            std::atomic<bool> before{false};
            if (!yield_to_maps(progress, pause_left, before, me)) {
                ::close(fd);
                throw LoadCancelled("the load was stopped");
            }
        }
        // the first 2 chunks by 1 reader, the next 4 by 2, the next 6 by 4: 4 only when clearly faster than both, else
        // 2 unless clearly slower than 1. (The Mac's T7: its short probe reads put 2 readers 2-3% behind 1, yet a whole
        // 12.9 GB read went ~1 s faster with 2 -- 14.7 s instead of 15.7 -- so only a 2 a tenth slower loses; 4 gained
        // <= 1.28x there, an internal SSD >= 1.47x)
        const double cached = c.mapped() ? resident_share(c.data(), 0, 12 * chunk) : -1.0;
        const bool alone = warms_running().load() == 1;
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
            const bool keep = cached >= 0 && cached < 0.05 && alone && warms_running().load() == 1 && !waited.load();
            if (keep) note_readers(fd, k);
            static const bool say = std::getenv("LAMINA_DISK_READERS_LOG") != nullptr;   // (timing checks)
            if (say)
                std::fprintf(stderr, "lamina readers %s: 1 reader %.2f GB/s, 2 readers %.2f GB/s, 4 readers %.2f GB/s -> %d%s "
                             "(in cache before %.0f%%%s%s)\n", fs::path(path).filename().generic_string().c_str(), r1 / 1e9,
                             r2 / 1e9, r4 / 1e9, k, keep ? ", kept for the disk" : "", 100.0 * cached,
                             alone ? "" : ", another read", waited.load() ? ", paused for a map" : "");
        }
    }
    if (!err) {
        const int64_t from = next.load();
        const bool alone0 = warms_running().load() == 1;
        const double t = run(k > 0 ? k : 4, size);
        if (!err && cached0 >= 0 && cached0 < 0.05 && alone0 && warms_running().load() == 1 && size - from >= 4 * chunk &&
            t > 0)
            note_rate(fd, double(size - from) / t);
    }
    ::close(fd);
    if (err) std::rethrow_exception(err);
}

// the whole file in memory: mapped and read through, else (no mapping) read into memory
Bytes load_cube(const std::string& path, int64_t nbytes, LoadProgress* progress) {
    std::shared_ptr<CubeBytes> m = CubeBytes::map(path, nbytes);
    if (!m) {
        if (progress && progress->cancel.load()) throw LoadCancelled("the load was stopped");
        auto b = std::make_shared<const CubeBytes>(read_bytes(path, 0, nbytes));
        if (progress) progress->done.fetch_add(nbytes);
        return b;
    }
    warm(path, *m, progress);
    return m;
}

// under g_lock: a cube kept (one copy: another thread's read of the same version wins); the cube to use
Bytes keep_cube_locked(const CubeKey& key, Bytes cube, int64_t nbytes) {
    for (auto it = g_cubes.begin(); it != g_cubes.end(); ++it)
        if (it->first == key) {                     // another thread read it meanwhile: one copy, theirs
            g_cubes.splice(g_cubes.end(), g_cubes, it);
            return g_cubes.back().second;
        }
    g_cubes.remove_if([&](const auto& e) { return e.first.path == key.path; });
    if (nbytes > budget_now()) return cube;        // the cap came on while this was read: use it, keep none
    make_room_locked(nbytes);
    g_cubes.emplace_back(key, cube);
    return cube;
}

Bytes find_cube_locked(const CubeKey& key) {
    for (auto it = g_cubes.begin(); it != g_cubes.end(); ++it)
        if (it->first == key) {
            g_cubes.splice(g_cubes.end(), g_cubes, it);
            return g_cubes.back().second;
        }
    return nullptr;
}

// a cube whose disk stopped answering: out of the cache, and the read fails as an unreadable file would
void check_lost(const std::string& path, const Bytes& cube) {
    if (!cube || !cube->lost()) return;
    {
        std::lock_guard<std::mutex> l(g_lock);
        g_cubes.remove_if([&](const auto& e) { return e.second == cube; });
    }
    throw std::runtime_error(fs::path(path).filename().generic_string() +
                             ": its disk stopped answering while it was read (unplugged?)");
}

// the whole file, cached; null when the caller should read planes instead (grids.cached_cube)
Bytes cached_cube(const std::string& path, int64_t nbytes, std::optional<int> axis) {
    const int64_t budget = cube_budget();
    if (nbytes > budget) return nullptr;
    const auto key = cube_key(path);
    if (!key) return nullptr;
    {
        std::lock_guard<std::mutex> l(g_lock);
        if (Bytes b = find_cube_locked(*key)) return b;
    }
    if (nbytes > std::min(kEagerBytes, budget) && axis && *axis < 2) return nullptr;
    Bytes cube = load_cube(path, nbytes, nullptr);
    std::lock_guard<std::mutex> l(g_lock);
    return keep_cube_locked(*key, cube, nbytes);
}

bool cube_kept(const std::string& path) {
    const auto key = cube_key(path);
    if (!key) return false;
    std::lock_guard<std::mutex> l(g_lock);
    return std::any_of(g_cubes.begin(), g_cubes.end(), [&](const auto& e) { return e.first == *key; });
}

double value_at(const char* base, int64_t i, int bytes) {
    if (bytes == 4) {
        float f;
        std::memcpy(&f, base + i * 4, 4);
        return f;
    }
    double d;
    std::memcpy(&d, base + i * 8, 8);
    return d;
}

// a grid file opened for preads (closed with it)
struct ReadFd {
    int fd;
    std::string path;
    explicit ReadFd(const std::string& p) : fd(::open(p.c_str(), O_RDONLY | O_CLOEXEC)), path(p) {
        if (fd < 0) throw std::runtime_error(p + ": cannot be read");
    }
    ~ReadFd() { ::close(fd); }
    ReadFd(const ReadFd&) = delete;
    ReadFd& operator=(const ReadFd&) = delete;
    // 'count' bytes at 'offset' (short reads and interrupts retried); throws past the end of the file
    void read(char* dst, int64_t count, int64_t offset) const {
        while (count > 0) {
            const ssize_t r = ::pread(fd, dst, size_t(std::min<int64_t>(count, int64_t(1) << 30)), off_t(offset));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) throw std::runtime_error(path + ": shorter than its grid");
            dst += r, count -= r, offset += r;
        }
    }
};

// body(i) for i in [0, n) on the OpenMP threads; the first exception thrown is rethrown here
template <class F>
void parallel_for(int64_t n, int64_t chunk, const F& body) {
    std::exception_ptr err;
    std::atomic<bool> failed{false};
#pragma omp parallel for schedule(dynamic, chunk)
    for (int64_t i = 0; i < n; i++) {
        if (failed.load(std::memory_order_relaxed)) continue;
        try {
            body(i);
        } catch (...) {
#pragma omp critical(lamina_slice_parallel_for)
            if (!err) err = std::current_exception();
            failed.store(true);
        }
    }
    if (err) std::rethrow_exception(err);
}

// the plane 'index' along 'axis' of an (n, n, n, ncomp) C-order array of raw values
std::vector<double> cut(const char* base, int bytes, int64_t n, int ncomp, int axis, int64_t index) {
    std::vector<double> out(static_cast<size_t>(n * n * ncomp));
    const int64_t row = n * ncomp, layer = n * row;
#pragma omp parallel for schedule(static) if (n * n * ncomp >= 65536)
    for (int64_t a = 0; a < n; a++)                    // (a z-plane touches every page: its rows on all cores)
        for (int64_t b = 0; b < n; b++) {
            size_t o = size_t((a * n + b) * ncomp);
            const int64_t cell = axis == 0 ? index * layer + a * row + b * ncomp
                                 : axis == 1 ? a * layer + index * row + b * ncomp
                                             : a * layer + b * row + index * ncomp;
            for (int c = 0; c < ncomp; c++) out[o++] = value_at(base, cell + c, bytes);
        }
    return out;
}

// angular wave numbers of one axis (numpy's rfftfreq * 2 pi / box), the Nyquist mode zeroed
std::vector<double> half_wavenumbers(int64_t n, double box) {
    std::vector<double> k(static_cast<size_t>(n / 2 + 1));
    for (int64_t m = 0; m <= n / 2; m++) k[size_t(m)] = (2.0 * M_PI / box) * double(m);
    if (n % 2 == 0) k[size_t(n / 2)] = 0.0;
    return k;
}

constexpr long double kPiL = 3.141592653589793238462643383279502884L;    // (M_PIl is glibc-only)

// irfft(1j * k, n): the derivative's circular kernel, K[m] = -(2/n) sum_k k sin(2 pi k m / n)
std::vector<double> derivative_kernel(int64_t n, double box) {
    const auto k = half_wavenumbers(n, box);
    std::vector<double> K(static_cast<size_t>(n));
    for (int64_t m = 0; m < n; m++) {
        long double s = 0;
        for (int64_t j = 1; j <= (n - 1) / 2; j++)
            s += (long double)k[size_t(j)] * std::sin(2.0L * kPiL * (long double)((j * m) % n) / (long double)n);
        K[size_t(m)] = double(-2.0L * s / (long double)n);
    }
    return K;
}

// the derivative along one axis of a plane (rows x cols x 3), spectral: rfft, times i k, irfft (pocketfft's way). The
// lines are independent: shared across threads (one plan, each thread its own arrays), the output the same
void spectral_derivative(const std::vector<double>& plane, int64_t n, int pa, double box, std::vector<double>& out) {
    const auto k = half_wavenumbers(n, box);
    static std::mutex& plan_lock = *new std::mutex;   // (never destroyed: a worker may plan at exit)
    double* pline = fftw_alloc_real(size_t(n));
    fftw_complex* pspec = fftw_alloc_complex(size_t(n / 2 + 1));
    fftw_plan fwd, inv;
    {
        std::lock_guard<std::mutex> l(plan_lock);
        fwd = fftw_plan_dft_r2c_1d(int(n), pline, pspec, FFTW_ESTIMATE);
        inv = fftw_plan_dft_c2r_1d(int(n), pspec, pline, FFTW_ESTIMATE);
    }
#pragma omp parallel if (n >= 128)
    {
        // (fftw_alloc_*: the alignment the plans were made for, so fftw_execute_dft_* may run on these arrays)
        double* line = fftw_alloc_real(size_t(n));
        fftw_complex* spec = fftw_alloc_complex(size_t(n / 2 + 1));
#pragma omp for schedule(static)
        for (int64_t a = 0; a < n; a++)
            for (int c = 0; c < 3; c++) {
                for (int64_t m = 0; m < n; m++)
                    line[m] = pa == 0 ? plane[size_t((m * n + a) * 3 + c)] : plane[size_t((a * n + m) * 3 + c)];
                fftw_execute_dft_r2c(fwd, line, spec);
                for (int64_t m = 0; m <= n / 2; m++) {
                    const double re = spec[m][0], im = spec[m][1], km = k[size_t(m)];
                    spec[m][0] = -im * km;              // (re + i im) * (i k)
                    spec[m][1] = re * km;
                }
                spec[0][1] = 0.0;
                if (n % 2 == 0) spec[n / 2][1] = 0.0;
                fftw_execute_dft_c2r(inv, spec, line);
                for (int64_t m = 0; m < n; m++) {
                    const size_t at = pa == 0 ? size_t((m * n + a) * 3 + c) : size_t((a * n + m) * 3 + c);
                    out[at] = line[m] / double(n);
                }
            }
        fftw_free(spec);
        fftw_free(line);
    }
    std::lock_guard<std::mutex> l(plan_lock);
    fftw_destroy_plan(fwd);
    fftw_destroy_plan(inv);
    fftw_free(pspec);
    fftw_free(pline);
}

// dtfelib.fields._velgrad_terms: each output component as (a, b, coef) terms of g_ab
using Terms = std::vector<std::vector<std::tuple<int, int, double>>>;
Terms velgrad_terms(const std::string& name) {
    Terms t;
    if (name == "gradient") {
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) t.push_back({{a, b, 1.0}});
    } else if (name == "divergence") {
        t.push_back({{0, 0, 1.0}, {1, 1, 1.0}, {2, 2, 1.0}});
    } else if (name == "shear") {
        for (int i = 0; i < 2; i++)
            for (int j = i; j < 3; j++) {
                if (i == j) {
                    std::vector<std::tuple<int, int, double>> c;
                    for (int d = 0; d < 3; d++) c.emplace_back(d, d, d == i ? 2.0 / 3.0 : -1.0 / 3.0);
                    t.push_back(c);
                } else {
                    t.push_back({{i, j, 0.5}, {j, i, 0.5}});
                }
            }
    } else if (name == "vorticity") {
        for (int i = 0; i < 3; i++)
            for (int j = i + 1; j < 3; j++) t.push_back({{i, j, 0.5}, {j, i, -0.5}});
    } else {
        throw std::invalid_argument("no mean-field derivative '" + name + "'");
    }
    return t;
}

double to_real(double v, int bytes) { return bytes == 4 ? double(float(v)) : v; }


}  // namespace

BackgroundWork::BackgroundWork() {
    if (t_background++ == 0) t_qos_before = lower_thread_qos();
}
bool background_thread() { return t_background > 0; }
UrgentWork::UrgentWork() {
    urgent_count().fetch_add(1);
    if (t_urgent++ == 0 && t_background > 0) restore_thread_qos(t_qos_before);
}
UrgentWork::~UrgentWork() {
    if (--t_urgent == 0 && t_background > 0) (void)lower_thread_qos();
    urgent_count().fetch_sub(1);
}
void set_gradient_sums(std::shared_ptr<GradientSums> g) {
    std::lock_guard<std::mutex> l(g_sums_lock);
    g_sums = std::move(g);
}
std::shared_ptr<GradientSums> gradient_sums_set() {
    std::lock_guard<std::mutex> l(g_sums_lock);
    return g_sums;
}
BackgroundWork::~BackgroundWork() {
    if (--t_background == 0) {
        restore_thread_qos(t_qos_before);
        t_qos_before = -1;
    }
}

ForegroundRead::ForegroundRead() {
    t_foreground++;
    foreground_count().fetch_add(1);
}
ForegroundRead::~ForegroundRead() {
    if (t_foreground > 0) {
        t_foreground--;
        foreground_count().fetch_sub(1);
    } else if (t_released > 0) {
        t_released--;
    }
}
void ForegroundRead::reads_done() {
    if (t_foreground <= 0) return;
    foreground_count().fetch_sub(t_foreground);
    t_released += t_foreground;
    t_foreground = 0;
}
ForegroundRead::Pause::Pause() : n_(t_foreground), c_(t_compute) {
    if (n_ > 0) foreground_count().fetch_sub(n_);
    if (c_ > 0) compute_count().fetch_sub(c_);
    t_foreground = 0;
    t_compute = 0;
}
ForegroundRead::Pause::~Pause() {
    t_foreground += n_;
    if (n_ > 0) foreground_count().fetch_add(n_);
    t_compute += c_;
    if (c_ > 0) compute_count().fetch_add(c_);
}
ForegroundCompute::ForegroundCompute() {
    t_compute++;
    compute_count().fetch_add(1);
}
ForegroundCompute::~ForegroundCompute() {
    if (t_compute > 0) {
        t_compute--;
        compute_count().fetch_sub(1);
    }
}
// a pass ahead of the user that a map now waits for (MfPass::boost): the thread making it back at its own QoS class
// for the rest of it, without pausing (its OpenMP workers are at the default class throughout)
static void boost_pass_if_asked() {
    if (t_boosted || !t_pass || !t_pass->boost.load()) return;
    t_boosted = true;
    restore_thread_qos(t_qos_before);
    static const bool times = std::getenv("LAMINA_RANGE_TIMES") != nullptr;
    if (times) std::fprintf(stderr, "range: a pass ahead boosted (taken)\n");
}

// inside a pass's parallel loops: the team's own thread takes a boost asked meanwhile (the cube's x-plane sums are one
// slab, cstep = n: no check between slabs). The OpenMP workers keep the default QoS class: lowered with the pass
// ahead (gui-speed-18) they stretched it to 5-8 s on the Mac and slowed the smoothing finals made beside it
// (130-180 -> 250-480 ms), with no gain in the finals that wait on a pass
static void follow_pass_qos(const MfPass* p) {
    if (p && omp_get_thread_num() == 0) boost_pass_if_asked();
}

// work ahead of the user (a BackgroundWork thread) waits here between its slabs while a map is computed
// (ForegroundCompute), each time at most 250 ms and in all at most 'left'
static void yield_cpu_to_maps(std::chrono::steady_clock::duration& left) {
    static const bool off = ::Env::flag("LAMINA_NO_CPU_YIELD");
    if (off || t_background <= 0 || t_urgent > 0 || t_boosted || left <= std::chrono::steady_clock::duration::zero())
        return;
    if (compute_count().load() <= 0) return;
    const auto t0 = std::chrono::steady_clock::now();
    const auto most = std::min<std::chrono::steady_clock::duration>(left, std::chrono::milliseconds(250));
    while (compute_count().load() > 0 && std::chrono::steady_clock::now() - t0 < most)
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    left -= std::chrono::steady_clock::now() - t0;
}


// ------------------------------------------------------------------------------------------------ cache
int64_t cube_budget() { return budget_now(); }
int64_t cube_room() {
    std::lock_guard<std::mutex> l(g_lock);
    int64_t used = 0;
    for (const auto& e : g_cubes) used += int64_t(e.second->size());
    for (const auto& e : g_comp) used += int64_t(e.second->size() * sizeof(float));
    for (const auto& e : g_smooth) used += int64_t(e.second->size() * sizeof(float));
    return std::max<int64_t>(0, budget_now() - used);
}
int64_t cap_cubes(bool on) {
    g_capped = on;                       // first: a reader finishing now keeps nothing beyond the job's budget
    return on ? drop_cubes() : 0;
}
int64_t cube_eager_bytes() { return std::min(kEagerBytes, budget_now()); }
std::shared_ptr<const CubeBytes> kept_cube(const std::string& path) {
    const auto key = cube_key(path);
    if (!key) return nullptr;
    std::lock_guard<std::mutex> l(g_lock);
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
    if (m->lost())
        throw std::runtime_error(fs::path(path).filename().generic_string() +
                                 ": its disk stopped answering while it was read (unplugged?)");
    return m;
}

// ------------------------------------------------------------------------------------------------ mapped cubes
CubeBytes::CubeBytes(std::vector<char> v) : own_(std::move(v)) {
    p_ = own_.data();
    n_ = own_.size();
}
CubeBytes::CubeBytes(std::shared_ptr<const std::vector<char>> v) : shared_(std::move(v)) {
    p_ = shared_ ? shared_->data() : nullptr;
    n_ = shared_ ? shared_->size() : 0;
}
CubeBytes::~CubeBytes() {
    if (slot_ < 0) return;
    g_slots[slot_].lo.store(0, std::memory_order_release);
    g_slots[slot_].hi.store(0, std::memory_order_release);
    ::munmap(const_cast<char*>(p_), len_);
    std::lock_guard<std::mutex> l(g_slot_lock);
    g_slots[slot_].lost.store(false);
}
bool CubeBytes::lost() const { return slot_ >= 0 && g_slots[slot_].lost.load(std::memory_order_acquire); }

std::shared_ptr<CubeBytes> CubeBytes::map(const std::string& path, int64_t nbytes) {
    if (const char* e = std::getenv("LAMINA_NO_MMAP"); e && *e && std::string(e) != "0") return nullptr;
    if (nbytes <= 0) return nullptr;
    install_bus_handler();
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error(path + ": cannot be read");
    struct stat st {};
    if (::fstat(fd, &st) != 0 || int64_t(st.st_size) < nbytes) {
        ::close(fd);
        throw std::runtime_error(path + ": shorter than its grid");
    }
    int slot = -1;
    {
        std::lock_guard<std::mutex> l(g_slot_lock);
        for (int i = 0; i < kSlots && slot < 0; i++)
            if (g_slots[i].lo.load() == 0 && g_slots[i].hi.load() != 1) {
                slot = i;
                g_slots[i].hi.store(1);             // taken (no range yet)
            }
    }
    if (slot < 0) {
        ::close(fd);
        return nullptr;                             // (64 mapped at once: read into memory instead)
    }
    void* p = ::mmap(nullptr, size_t(nbytes), PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);                                    // (the mapping keeps the file)
    if (p == MAP_FAILED) {
        g_slots[slot].hi.store(0);
        return nullptr;
    }
    std::shared_ptr<CubeBytes> c(new CubeBytes());
    c->p_ = static_cast<const char*>(p);
    c->n_ = c->len_ = size_t(nbytes);
    c->slot_ = slot;
    g_slots[slot].lost.store(false);
    g_slots[slot].lo.store(reinterpret_cast<uintptr_t>(p), std::memory_order_release);
    g_slots[slot].hi.store(reinterpret_cast<uintptr_t>(p) + size_t(nbytes), std::memory_order_release);
    return c;
}

std::optional<std::string> file_identity(const std::string& path) {
    const auto key = cube_key(path);
    if (!key) return std::nullopt;
    return key->path + "|" + std::to_string(key->mtime_ns) + "|" + std::to_string(key->size);
}

namespace {
std::atomic<int64_t> g_closed_mapped{0};        // the mapped cubes the last drop closed (their bytes)
}
int64_t last_closed_mapped() { return g_closed_mapped.load(); }

int64_t drop_cubes() {
    if (auto g = gradient_sums()) g->drop();
    std::lock_guard<std::mutex> l(g_lock);
    int64_t freed = 0, mapped = 0;
    g_drop_gen++;
    for (const auto& e : g_comp) freed += int64_t(e.second->size() * sizeof(float));
    g_comp.clear();
    for (const auto& e : g_cubes)                     // (a mapped cube's pages are the file's: macOS drops them itself)
        (e.second->mapped() ? mapped : freed) += int64_t(e.second->size());
    g_closed_mapped = mapped;
    for (const auto& e : g_smooth) freed += int64_t(e.second->size() * sizeof(float));
    for (const auto& w : g_windows) freed += int64_t(w.v->size());
    for (const auto& r : g_recent) freed += int64_t(r.v->size() * sizeof(double));
    for (const auto& e : g_mf) freed += int64_t(e.second->size() * sizeof(double));
    for (const auto& e : g_mf_range) freed += int64_t(e.second->size() * sizeof(double));
    g_cubes.clear();
    g_smooth.clear();
    g_windows.clear();
    g_recent.clear();
    g_mf.clear();
    g_mf_range.clear();
    return freed;
}
int64_t trim_cubes() {
    std::lock_guard<std::mutex> l(g_lock);
    auto used = [] {   // (the app's own bytes: a mapped cube's pages are the file's)
        int64_t u = 0;
        for (const auto& e : g_cubes)
            if (!e.second->mapped()) u += int64_t(e.second->size());
        for (const auto& e : g_comp) u += int64_t(e.second->size() * sizeof(float));
        for (const auto& e : g_smooth) u += int64_t(e.second->size() * sizeof(float));
        return u;
    };
    const int64_t before = used();
    make_room_locked(0, std::min(budget_now(), kRunCubeBytes));
    return before - used();
}

int64_t drop_smoothed3d(const OutputSet* keep) {
    std::set<std::string> files;
    if (keep)
        for (const auto& f : keep->files)
            if (auto k = cube_key(f.path)) files.insert(k->path);
    std::lock_guard<std::mutex> l(g_lock);
    int64_t freed = 0;
    for (auto it = g_smooth.begin(); it != g_smooth.end();)
        if (!files.count(it->first.file.path)) {
            freed += int64_t(it->second->size() * sizeof(float));
            it = g_smooth.erase(it);
        } else {
            ++it;
        }
    return freed;
}

// ------------------------------------------------------------------------------------------------ planes

namespace {
// a grid file mapped read-only (CubeBytes::map: a page its disk cannot give any more reads as zeros, marked lost),
// kept with its identity: the next planes find its pages mapped already
struct FileMap {
    std::string path;
    CubeKey key;
    std::shared_ptr<const CubeBytes> bytes;
};
// the mapping of a grid file whose first 'nbytes' bytes are all in the file cache now (mincore), null when they are
// not (or it cannot be mapped); the last two kept
std::shared_ptr<const CubeBytes> cached_map(const std::string& path, int64_t nbytes) {
    static std::mutex m;
    static auto& kept = *new std::list<FileMap>;
    const auto key = cube_key(path);
    if (!key || nbytes <= 0) return nullptr;
    std::shared_ptr<const CubeBytes> f;
    {
        std::lock_guard<std::mutex> l(m);
        for (const auto& e : kept)
            if (e.key == *key && int64_t(e.bytes->size()) >= nbytes && !e.bytes->lost()) f = e.bytes;
    }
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
        std::lock_guard<std::mutex> l(m);
        kept.remove_if([&](const FileMap& x) { return x.path == path; });
        kept.push_back(FileMap{path, *key, f});
        while (kept.size() > 2) kept.pop_front();
    }
    // (its pages may have left the file cache since: checked each time)
    if (resident_share(f->data(), 0, nbytes) < 0.99) return nullptr;
    return f;
}
}  // namespace

// the pipeline's fast-read copy of a grid file ('<dir>/bricks/<prefix>.<suffix>', bricks.h) while its manifest vouches
// for it; checked again whenever the grid file's size or time changes (LAMINA_NO_BRICKS: never used)
namespace {
std::mutex g_whole_lock;
std::set<std::string> g_whole_reads;           // outputs whose z-planes read a whole grid file (no fast-read copy)
constexpr int64_t kWholeReadTipBytes = int64_t(1) << 30;
void note_whole_read(const std::string& root) {
    std::lock_guard<std::mutex> l(g_whole_lock);
    g_whole_reads.insert(root);
}
}  // namespace

std::set<std::string> take_whole_reads() {
    std::lock_guard<std::mutex> l(g_whole_lock);
    return std::exchange(g_whole_reads, {});
}

std::optional<BrickedGrid> bricks_of(const OutputSet& o, const FieldFile& ff) {
    static const bool off = std::getenv("LAMINA_NO_BRICKS") != nullptr;
    if (off || ff.path.size() <= o.root.size() + 1 || ff.path.compare(0, o.root.size() + 1, o.root + ".") != 0)
        return std::nullopt;
    struct Seen {
        int64_t size = -1, mtime_ns = 0;
        std::optional<BrickedGrid> copy;
    };
    static std::mutex& lock = *new std::mutex;                       // (never destroyed: workers may ask at exit)
    static auto& seen = *new std::map<std::string, Seen>;
    const FileStamp st = file_stamp(ff.path);
    if (!st.ok()) return std::nullopt;
    {
        std::lock_guard<std::mutex> l(lock);
        auto it = seen.find(ff.path);
        if (it != seen.end() && it->second.size == st.size && it->second.mtime_ns == st.mtime_ns) return it->second.copy;
    }
    std::optional<BrickedGrid> copy;
    try {
        copy = bricked_grid(o.root, ff.path.substr(o.root.size() + 1));
        if (copy && (copy->n != o.n || copy->ncomp != ff.ncomp || copy->itemsize != o.bytes)) copy.reset();
    } catch (const std::exception&) {
        copy.reset();
    }
    std::lock_guard<std::mutex> l(lock);
    seen[ff.path] = Seen{st.size, st.mtime_ns, copy};
    return copy;
}

std::vector<double> raw_plane(const OutputSet& o, const FieldFile& ff, int axis, int64_t index) {
    const int64_t n = o.n;
    const int bytes = o.bytes;
    const int64_t cells = o.dim == 3 ? n * n * n : n * n;
    const int64_t nbytes = cells * ff.ncomp * bytes;
    if (o.dim == 2) {
        Bytes cube = cached_cube(ff.path, nbytes, std::nullopt);
        if (!cube) cube = std::make_shared<const CubeBytes>(read_bytes(ff.path, 0, nbytes));
        std::vector<double> out(static_cast<size_t>(cells * ff.ncomp));
        for (size_t i = 0; i < out.size(); i++) out[i] = value_at(cube->data(), int64_t(i), bytes);
        check_lost(ff.path, cube);
        return out;
    }
    if (index < 0 || index >= n)
        throw std::runtime_error("plane " + std::to_string(index) + " outside 0.." + std::to_string(n - 1));
    // a z-plane is a pass over the file: the load running in the background serves it (full_load_plan) -- unless the
    // file, larger than a grid read whole at once (cube_eager_bytes), is all in the file cache (a grid read lately,
    // the load's own pages), when its values are gathered from a mapping of the file (a page an (x, y) row: a small
    // part of the pass; on a file not cached such random reads lose to one sequential pass on the disk)
    if (axis == 2 && nbytes > cube_eager_bytes() && !std::getenv("LAMINA_NO_PLANE_GATHER") && !cube_kept(ff.path))
        if (const auto m = cached_map(ff.path, nbytes)) {
            const int64_t row = n * ff.ncomp, layer = n * row;
            std::vector<double> out(static_cast<size_t>(n * n * ff.ncomp));
            const char* base = m->data();
            parallel_for(n, 4, [&](int64_t i) {
                for (int64_t j = 0; j < n; j++)
                    for (int c = 0; c < ff.ncomp; c++)
                        out[size_t((i * n + j) * ff.ncomp + c)] =
                            value_at(base, i * layer + j * row + index * ff.ncomp + c, bytes);
            });
            check_lost(ff.path, m);
            return out;
        }
    // a z-plane off the fast-read copy (32^3 bricks: a few MB read instead of a pass over the file), unless the grid
    // itself is in memory
    if (axis == 2 && !cube_kept(ff.path))
        if (const auto copy = bricks_of(o, ff)) {
            try {
                std::vector<unsigned char> b;
                copy->read_plane(2, index, b);
                std::vector<double> out(static_cast<size_t>(n * n * ff.ncomp));
                parallel_for(n, 16, [&](int64_t i) {
                    for (int64_t k = i * n * ff.ncomp; k < (i + 1) * n * ff.ncomp; k++)
                        out[size_t(k)] = value_at(reinterpret_cast<const char*>(b.data()), k, bytes);
                });
                return out;
            } catch (const std::exception&) {   // (a short read: the copy changed under us; the grid file then)
            }
        }
    if (axis == 2 && !cube_kept(ff.path) && nbytes >= kWholeReadTipBytes) note_whole_read(o.root);
    if (axis == 2)
        if (const auto id = file_identity(ff.path)) await_loading("cube|" + *id);
    if (Bytes cube = cached_cube(ff.path, nbytes, axis)) {
        auto out = cut(cube->data(), bytes, n, ff.ncomp, axis, index);
        check_lost(ff.path, cube);
        return out;
    }
    const int64_t row = n * ff.ncomp, layer = n * row;
    if (axis == 0) {
        const auto b = read_bytes(ff.path, index * layer * bytes, layer * bytes);
        std::vector<double> out(static_cast<size_t>(layer));
        for (int64_t i = 0; i < layer; i++) out[size_t(i)] = value_at(b.data(), i, bytes);
        return out;
    }
    std::vector<double> out(static_cast<size_t>(n * n * ff.ncomp));
    const ReadFd in(ff.path);
    if (axis == 1) {                    // a row of every x-layer: read side by side
        parallel_for(n, 8, [&](int64_t i) {
            thread_local std::vector<char> b;
            b.resize(size_t(row * bytes));
            in.read(b.data(), row * bytes, (i * layer + index * row) * bytes);
            for (int64_t j = 0; j < row; j++) out[size_t(i * row + j)] = value_at(b.data(), j, bytes);
        });
        return out;
    }
    // axis 2: a pass over the file in slabs of whole x-layers, keeping a window of planes centred on this one (the
    // arrow keys go either way; grids._read_plane)
    const auto key = cube_key(ff.path);
    auto from_window = [&](const Window& w) {
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++)
                for (int c = 0; c < ff.ncomp; c++)
                    out[size_t((i * n + j) * ff.ncomp + c)] =
                        value_at(w.v->data(), ((i * n + j) * w.w + (index - w.w0)) * ff.ncomp + c, bytes);
    };
    if (key) {
        std::lock_guard<std::mutex> l(g_lock);
        for (auto it = g_windows.begin(); it != g_windows.end(); ++it)
            if (it->key == *key && it->w0 <= index && index < it->w0 + it->w) {
                g_windows.splice(g_windows.end(), g_windows, it);
                from_window(g_windows.back());
                return out;
            }
    }
    const int64_t w = std::max<int64_t>(1, std::min<int64_t>(n, (budget_now() / 16) / (n * row * bytes)));
    const int64_t w0 = std::min(std::max<int64_t>(0, index - w / 2), n - w);
    auto win = std::make_shared<std::vector<char>>(size_t(n * n * w * ff.ncomp * bytes));
    const int64_t span = w * ff.ncomp * bytes;     // one (i, j) row's bytes of the window
    // whole slabs of x-layers, read side by side (reading only the window's bytes of each row makes random reads,
    // which lose to one sequential pass on a disk whose pages are not cached)
    const int64_t step = std::max<int64_t>(1, int64_t(32e6) / (layer * bytes));
    parallel_for((n + step - 1) / step, 1, [&](int64_t s) {
        const int64_t i0 = s * step, k = std::min(step, n - i0);
        std::vector<char> b(static_cast<size_t>(k * layer * bytes));
        in.read(b.data(), k * layer * bytes, i0 * layer * bytes);
        for (int64_t i = 0; i < k; i++)
            for (int64_t j = 0; j < n; j++)
                std::memcpy(win->data() + ((i0 + i) * n + j) * span,
                            b.data() + (i * layer + j * row + w0 * ff.ncomp) * bytes, size_t(span));
    });
    Window wd{key.value_or(CubeKey{}), w0, w, win};
    from_window(wd);
    if (key) {
        std::lock_guard<std::mutex> l(g_lock);
        g_windows.remove_if([&](const Window& x) { return x.key.path == key->path && !(x.key == *key); });
        g_windows.push_back(std::move(wd));
        while (g_windows.size() > 2) g_windows.pop_front();
    }
    return out;
}

std::vector<double> component_values(const OutputSet& o, const std::string& name, const std::vector<double>& arr_in,
                                     int64_t cells, const std::string& component_in) {
    const int nc = o.ncomp(name);
    std::vector<double> curl;                // (a copy only where the values change: the curl's)
    const std::vector<double>& arr = is_curl_field(name) ? (curl = arr_in) : arr_in;
    if (is_curl_field(name)) {          // [W_xy, W_xz, W_yz] = [-w_z, w_y, -w_x] / 2 -> the curl w
        std::vector<double>& arr = curl;
        if (nc == 1) {
            for (double& v : arr) v = -2.0 * v;
        } else {
            for (int64_t i = 0; i < cells; i++) {
                double* p = &arr[size_t(i * nc)];
                const double w0 = p[0], w1 = p[1], w2 = p[2];
                p[0] = 2.0 * -w2;
                p[1] = 2.0 * w1;
                p[2] = 2.0 * -w0;
            }
        }
    }
    std::vector<double> out(static_cast<size_t>(cells));
    if (nc > 1) {
        const auto comps = components(name, nc, o.dim);
        const std::string component =
            std::find(comps.begin(), comps.end(), component_in) == comps.end() ? comps[0] : component_in;
        if (component == "norm") {
#pragma omp parallel for schedule(static) if (cells >= 65536)
            for (int64_t i = 0; i < cells; i++) {
                double acc = 0.0;
                for (int c = 0; c < nc; c++) {
                    const double x = arr[size_t(i * nc + c)];
                    acc += x * x;
                }
                out[size_t(i)] = std::sqrt(acc);
            }
        } else if (component.rfind("trace", 0) == 0) {
            const int d = int(std::lround(std::sqrt(double(nc))));
            for (int64_t i = 0; i < cells; i++) {
                double s = 0.0;                 // Python's sum(): 0 + the first, then the rest
                for (int c = 0; c < d; c++) s += arr[size_t(i * nc + c * d + c)];
                out[size_t(i)] = s;
            }
        } else {
            const int shift = comps[0] == "norm" || comps[0].rfind("trace", 0) == 0 ? 1 : 0;
            const int idx = int(std::find(comps.begin(), comps.end(), component) - comps.begin()) - shift;
#pragma omp parallel for schedule(static) if (cells >= 65536)
            for (int64_t i = 0; i < cells; i++) out[size_t(i)] = arr[size_t(i * nc + idx)];
        }
    } else {
        out = arr;
        out.resize(size_t(cells));
    }
    const double f = o.velocity_factor(name);
    for (double& v : out) v *= f;
    return out;
}

bool fold_exact(const OutputSet& o) {
    if (!o.has("streams")) return false;
    const auto s = o.sidecar();
    if (!s) return true;
    const json::value* p = s->if_contains("periodic");
    if (!p) return true;
    if (p->is_bool()) return p->as_bool();
    if (p->is_null()) return false;
    if (p->is_number()) return p->to_number<double>() != 0.0;
    if (p->is_string()) return !p->as_string().empty();
    return true;
}

namespace {
std::vector<double> fold_plane(const OutputSet& o, int axis, int64_t index) {
    auto get = [&](const char* nm) -> std::optional<std::vector<double>> {
        const FieldFile* f = o.file(nm);
        if (!f) return std::nullopt;
        return raw_plane(o, *f, axis, index);
    };
    const auto mask = get("caustic_class"), streams = get("streams"), hidden = get("hidden_streams");
    const size_t cells = size_t(o.dim == 3 ? o.n * o.n : o.n * o.n);
    std::vector<double> out(cells, 0.0);
    const float tol = 1e-3f;                    // dtfelib.io.STREAM_TOL, compared in float32
    for (size_t i = 0; i < cells; i++) {
        bool f = (float((*streams)[i]) - 1.0f) > tol;
        if (hidden) f = f || (int32_t(std::nearbyint(float((*hidden)[i]))) & 1) != 0;
        if (mask) f = f || ((int64_t((*mask)[i]) & 3) == 3);
        out[i] = f ? 1.0 : 0.0;
    }
    return out;
}
}  // namespace

namespace {
// One pass over the velocity grid for the planes 'at' (each normal to its own axis: a map's plane and the colour
// range's x-planes share a pass): each plane's derivative along its axis (the grid's line through each point summed
// with the spectral kernel, 'normal') and its own velocity ('plane', for the two derivatives in it). Every sum runs
// over the line in the same order as a pass for one plane alone, so a plane comes out the same whichever planes share
// its pass. Slabs of x-layers: the cached cube, else read off the file on a thread of its own while the one before is
// summed on all of them.
struct GradPass {
    std::vector<std::vector<double>> normal, plane;
};
template <class T>
GradPass gradient_pass(const OutputSet& o, const FieldFile* vf, const std::vector<PlaneAt>& at,
                       const std::vector<std::vector<double>>& w) {
    const int64_t n = o.n, row = n * 3, layer = n * row, K = int64_t(at.size());
    constexpr int64_t bytes = sizeof(T);
    GradPass gp;
    gp.normal.assign(size_t(K), std::vector<double>(static_cast<size_t>(n * n * 3), 0.0));
    gp.plane.assign(size_t(K), std::vector<double>(static_cast<size_t>(n * n * 3), 0.0));
    std::array<std::vector<int64_t>, 3> by;             // the planes normal to each axis (their places in 'at')
    for (int64_t k = 0; k < K; k++) by[size_t(at[size_t(k)].axis)].push_back(k);
    const MfPass* pass = t_pass;                         // (follow_pass_qos in the loops)
    auto sum_slab = [&](const char* base, int64_t s, int64_t e) {
        auto val = [&](int64_t i, int64_t t) {          // value t of x-layer i (s <= i < e)
            T x;
            std::memcpy(&x, base + ((i - s) * layer + t) * bytes, bytes);
            return double(x);
        };
        if (!by[0].empty()) {                           // normal[t] += w[i] v[i, t], i in order
            // a chunk of the layer at a time, every layer of the slab summed into it (its sums stay in the core's
            // cache), each value made a double once for all the planes
            constexpr int64_t kChunk = 2048;
            const int64_t chunks = (layer + kChunk - 1) / kChunk;
#pragma omp parallel for schedule(static)
            for (int64_t ch = 0; ch < chunks; ch++) {
                follow_pass_qos(pass);
                const int64_t t0 = ch * kChunk, m = std::min(layer, t0 + kChunk) - t0;
                double v[kChunk];
                for (int64_t i = s; i < e; i++) {
                    for (int64_t t = 0; t < m; t++) v[t] = val(i, t0 + t);
                    for (int64_t k : by[0]) {
                        const double wi = w[size_t(k)][size_t(i)];
                        double* nm = gp.normal[size_t(k)].data() + t0;
                        for (int64_t t = 0; t < m; t++) nm[t] += wi * v[t];
                        if (i == at[size_t(k)].index)
                            std::copy(v, v + m, gp.plane[size_t(k)].data() + t0);
                    }
                }
            }
        }
        if (!by[1].empty()) {                           // normal[i, l, c] += v[i, j, l, c] w[j], j in order
            constexpr int64_t kChunk = 768;
            const int64_t chunks = (row + kChunk - 1) / kChunk;
#pragma omp parallel for collapse(2) schedule(static)
            for (int64_t i = s; i < e; i++)
                for (int64_t ch = 0; ch < chunks; ch++) {
                    follow_pass_qos(pass);
                    const int64_t t0 = ch * kChunk, t1 = std::min(row, t0 + kChunk);
                    for (int64_t j = 0; j < n; j++)
                        for (int64_t k : by[1]) {
                            const double wj = w[size_t(k)][size_t(j)];
                            double* nm = gp.normal[size_t(k)].data() + i * row;
                            for (int64_t t = t0; t < t1; t++) nm[t] += val(i, j * row + t) * wj;
                            if (j == at[size_t(k)].index)
                                for (int64_t t = t0; t < t1; t++)
                                    gp.plane[size_t(k)][size_t(i * row + t)] = val(i, j * row + t);
                        }
                }
        }
        if (!by[2].empty()) {                           // normal[i, j, c] = sum over l of v[i, j, l, c] w[l]
            // each line made doubles once, a component at a time (contiguous), for all the planes; each sum in kLanes
            // running sums (l mod kLanes, each in order, added pairwise at the end, then the rest in order): a fixed
            // order the compiler can put in vector registers, the same for a plane whichever planes share the pass
            constexpr int64_t kLanes = 8;
            const int64_t body = n - n % kLanes;
#pragma omp parallel
            {
                std::vector<double> line(static_cast<size_t>(3 * n));
#pragma omp for collapse(2) schedule(static)
                for (int64_t i = s; i < e; i++)
                    for (int64_t j = 0; j < n; j++) {
                        if (j % 64 == 0) follow_pass_qos(pass);
                        double* lc[3] = {line.data(), line.data() + n, line.data() + 2 * n};
                        for (int64_t l = 0; l < n; l++)
                            for (int c = 0; c < 3; c++) lc[c][l] = val(i, j * row + l * 3 + c);
                        for (int64_t k : by[2]) {
                            const double* wk = w[size_t(k)].data();
                            const size_t at_ij = size_t((i * n + j) * 3);
                            for (int c = 0; c < 3; c++) {
                                const double* x = lc[c];
                                double a[kLanes] = {};
                                for (int64_t l = 0; l < body; l += kLanes)
                                    for (int64_t q = 0; q < kLanes; q++) a[q] += x[l + q] * wk[l + q];
                                double sum = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
                                for (int64_t l = body; l < n; l++) sum += x[l] * wk[l];
                                gp.normal[size_t(k)][at_ij + size_t(c)] = sum;
                                gp.plane[size_t(k)][at_ij + size_t(c)] = x[at[size_t(k)].index];
                            }
                        }
                    }
            }
        }
    };
    await_cube_load(vf->path);                      // (a load of this grid running: its cube, not a second read)
    Bytes cube = cached_cube(vf->path, n * layer * bytes, std::nullopt);
    // slabs of 64 MB; planes normal to x sum every layer into a whole layer of their own, so the slabs read off the file
    // are larger for them (each slab is one sweep over those sums, which no cache holds), and the cached cube is one slab
    int64_t step = std::max<int64_t>(1, (int64_t(64) << 20) / (layer * bytes));
    if (!by[0].empty()) step = std::max(step, std::min(n, budget_now() / 8 / (2 * layer * bytes)));
    if (cube) {
        const int64_t cstep = by[0].empty() ? step : n;
        auto cpu_left = std::chrono::steady_clock::duration(std::chrono::seconds(2));
        for (int64_t s = 0; s < n; s += cstep) {
            boost_pass_if_asked();
            yield_cpu_to_maps(cpu_left);
            sum_slab(cube->data() + s * layer * bytes, s, std::min(n, s + cstep));
        }
        check_lost(vf->path, cube);
        return gp;
    }
    const ReadFd in(vf->path);
    std::vector<char> cur, next;
    auto read_slab = [&](std::vector<char>& b, int64_t s) {      // in 4 parts side by side (one stream of preads
        const int64_t e = std::min(n, s + step);                  // copies out of the page cache at half the speed)
        const int64_t total = (e - s) * layer * bytes, part = (total + 3) / 4;
        b.resize(size_t(total));
        std::exception_ptr err;
        std::mutex m;
        std::vector<std::thread> ts;
        for (int64_t p0 = 0; p0 < total; p0 += part)
            ts.emplace_back([&, p0] {
                try {
                    in.read(b.data() + p0, std::min(part, total - p0), s * layer * bytes + p0);
                } catch (...) {
                    std::lock_guard<std::mutex> l(m);
                    if (!err) err = std::current_exception();
                }
            });
        for (auto& t : ts) t.join();
        if (err) std::rethrow_exception(err);
    };
    // work ahead of the user lets a map being made read first (its slabs would queue the map's reads behind them)
    auto pause_left = std::chrono::steady_clock::duration(std::chrono::seconds(30));
    std::atomic<bool> paused{false};
    auto cpu_left = std::chrono::steady_clock::duration(std::chrono::seconds(2));
    auto yield = [&] {
        boost_pass_if_asked();
        if (t_background > 0 && t_urgent == 0 && !t_boosted) yield_to_maps(nullptr, pause_left, paused);
        yield_cpu_to_maps(cpu_left);
    };
    yield();
    read_slab(cur, 0);
    for (int64_t s = 0; s < n; s += step) {
        yield();
        std::exception_ptr err;
        std::thread ahead;
        if (s + step < n)
            ahead = std::thread([&] {
                try {
                    read_slab(next, s + step);
                } catch (...) {
                    err = std::current_exception();
                }
            });
        try {
            sum_slab(cur.data(), s, std::min(n, s + step));
        } catch (...) {
            if (ahead.joinable()) ahead.join();
            throw;
        }
        if (ahead.joinable()) ahead.join();
        if (err) std::rethrow_exception(err);
        std::swap(cur, next);
    }
    return gp;
}

// the gradient planes g[p * 9 + a * 3 + b] = dv_a/dx_b of the planes 'at' (each normal to its axis), one pass for all
std::vector<std::vector<double>> compute_gradient_planes(const OutputSet& o, const FieldFile* vf,
                                                         const std::vector<PlaneAt>& at) {
    const int64_t n = o.n;
    for (const PlaneAt& p : at)
        if (p.axis < 0 || p.axis > 2 || p.index < 0 || p.index >= n)
            throw std::runtime_error("plane " + std::to_string(p.index) + " along axis " + std::to_string(p.axis) +
                                     " is outside an " + std::to_string(n) + "^3 grid");
    const double box = o.length()[0];
    const auto Kd = derivative_kernel(n, box);
    std::vector<std::vector<double>> w;
    for (const PlaneAt& p : at) {
        std::vector<double> wk(static_cast<size_t>(n));
        for (int64_t j = 0; j < n; j++) wk[size_t(j)] = Kd[size_t(((p.index - j) % n + n) % n)];
        w.push_back(std::move(wk));
    }
    GradPass gp;
    bool made = false;
    if (auto g = o.bytes == 4 ? gradient_sums() : nullptr) {
        const int64_t layer = n * n * 3 * 4;
        const std::string key = vf->path + "|" + file_identity(vf->path).value_or("");
        // the file in the cube cache (loaded if it fits); not when the GPU keeps the grid already: no reads then
        Bytes cube;
        if (g->holds(key, n)) {
            if (const auto ck = cube_key(vf->path)) {
                std::lock_guard<std::mutex> l(g_lock);
                cube = find_cube_locked(*ck);
            }
        } else {
            await_cube_load(vf->path);              // (a load of this grid running: its cube, not a second read)
            cube = cached_cube(vf->path, n * layer, std::nullopt);
        }
        std::unique_ptr<ReadFd> in;
        // work ahead of the user lets a map being made read first, as gradient_pass does (read runs on the GPU's thread)
        const bool background = t_background > 0;
        auto pause_left = std::chrono::steady_clock::duration(std::chrono::seconds(30));
        std::atomic<bool> paused{false};
        auto read = [&](int64_t s, int64_t e, char* out) {     // in 4 parts side by side, as gradient_pass reads
            if (background) yield_to_maps(nullptr, pause_left, paused);
            if (!in) in = std::make_unique<ReadFd>(vf->path);
            const int64_t total = (e - s) * layer, part = (total + 3) / 4;
            std::exception_ptr err;
            std::mutex m;
            std::vector<std::thread> ts;
            for (int64_t p0 = 0; p0 < total; p0 += part)
                ts.emplace_back([&, p0] {
                    try {
                        in->read(out + p0, std::min(part, total - p0), s * layer + p0);
                    } catch (...) {
                        std::lock_guard<std::mutex> l(m);
                        if (!err) err = std::current_exception();
                    }
                });
            for (auto& t : ts) t.join();
            if (err) std::rethrow_exception(err);
        };
        std::vector<int> axes;
        std::vector<int64_t> idx;
        for (const PlaneAt& p : at) axes.push_back(p.axis), idx.push_back(p.index);
        made = g->sums(key, cube ? cube->data() : nullptr, n, read, axes, idx, w, gp.normal, gp.plane);
        if (made && cube) check_lost(vf->path, cube);
    }
    // (the GPU may take the grid for the passes after this) -- only for a map the user waits for: a pass ahead of
    // the user (another field's ranges or slices while the density is shown) copied the 12.9 GB grid to the GPU on
    // the Mac for nothing
    if (!made && o.bytes == 4 && t_background == 0)
        if (auto g = gradient_sums()) {
            const int64_t layer = n * n * 3 * 4;
            const std::string key = vf->path + "|" + file_identity(vf->path).value_or("");
            if (!g->holds(key, n))
                if (Bytes cube = cached_cube(vf->path, n * layer, std::nullopt)) g->warm(key, n, cube, cube->data());
        }
    if (!made) {
        const bool in_memory = cube_kept(vf->path);         // (a pass from memory: its time tells the GPU's choice)
        const auto t0 = std::chrono::steady_clock::now();
        gp = o.bytes == 4 ? gradient_pass<float>(o, vf, at, w) : gradient_pass<double>(o, vf, at, w);
        if (auto g = o.bytes == 4 && in_memory ? gradient_sums() : nullptr)
            g->cpu_pass(n, at.size(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::vector<std::vector<double>> out;
    const MfPass* pass = t_pass;
    for (size_t q = 0; q < at.size(); q++) {
#pragma omp parallel
        follow_pass_qos(pass);                          // (a boost asked during the sums, taken before the planes')
        const int axis = at[q].axis;
        int rest[2], r = 0;
        for (int a = 0; a < 3; a++)
            if (a != axis) rest[r++] = a;
        std::vector<double> g(static_cast<size_t>(n * n * 9));
        std::vector<double> d(static_cast<size_t>(n * n * 3));
        const std::vector<double>& normal = gp.normal[q];
#pragma omp parallel for schedule(static)
        for (int64_t p = 0; p < n * n; p++)
            for (int a = 0; a < 3; a++) g[size_t(p * 9 + a * 3 + axis)] = normal[size_t(p * 3 + a)];
        std::vector<double>().swap(gp.normal[q]);
        for (int pa = 0; pa < 2; pa++) {
            spectral_derivative(gp.plane[q], n, pa, box, d);
#pragma omp parallel for schedule(static)
            for (int64_t p = 0; p < n * n; p++)
                for (int a = 0; a < 3; a++) g[size_t(p * 9 + a * 3 + rest[pa])] = d[size_t(p * 3 + a)];
        }
        std::vector<double>().swap(gp.plane[q]);
        out.push_back(std::move(g));
    }
    return out;
}
}  // namespace

namespace {
// mean_field_gradient_plane for several planes: the kept ones as kept (either store), the rest found in one pass and
// kept, each in its store: a map's planes within the largest of kMfPlaneBytes, two planes and a quarter of the cube
// budget (room for the planes made ahead while scrolling), the colour range's while all of a pass's fit a quarter of the cube budget (else none: a range that
// cannot be kept whole would need its pass again anyway)
std::vector<std::shared_ptr<const std::vector<double>>> gradient_planes(const OutputSet& o,
                                                                        const std::vector<PlaneAt>& at) {
    const FieldFile* vf = o.file("velocity");
    if (!vf) throw std::runtime_error("no velocity grid");
    const auto key = cube_key(vf->path);
    if (!key) throw std::runtime_error(vf->path + " cannot be read");
    std::vector<std::shared_ptr<const std::vector<double>>> out(at.size());
    std::vector<PlaneAt> missing;
    std::vector<std::pair<size_t, std::shared_ptr<MfPass>>> waits;     // (plane asked for, the pass finding it)
    auto mine = std::make_shared<MfPass>();
    {
        std::lock_guard<std::mutex> l(g_lock);
        for (size_t q = 0; q < at.size(); q++) {
            const MfKey k{*key, at[q].axis, at[q].index, o.length()[0]};
            for (auto* store : {&g_mf, &g_mf_range}) {
                for (auto it = store->begin(); it != store->end(); ++it)
                    if (it->first == k) {
                        store->splice(store->end(), *store, it);
                        out[q] = store->back().second;
                        break;
                    }
                if (out[q]) break;
            }
            if (out[q]) continue;
            std::shared_ptr<MfPass> other;
            for (const auto& p : g_mf_passes)
                if (std::find(p->keys.begin(), p->keys.end(), k) != p->keys.end()) other = p;
            if (other) waits.emplace_back(q, other);
            else if (std::find(missing.begin(), missing.end(), at[q]) == missing.end()) {
                missing.push_back(at[q]);
                mine->keys.push_back(k);
            }
        }
        mine->background = t_background > 0 && t_urgent == 0;
        if (!missing.empty()) g_mf_passes.push_back(mine);
    }
    if (!missing.empty()) {
        std::vector<std::vector<double>> found;
        struct PassScope {                          // (t_pass for boost_pass_if_asked; back at utility after a boost)
            explicit PassScope(MfPass* p) { t_pass = p; }
            ~PassScope() {
                t_pass = nullptr;
                if (t_boosted) {
                    t_boosted = false;
                    if (t_background > 0 && t_urgent == 0) (void)lower_thread_qos();
                }
            }
        };
        try {
            const PassScope scope(mine.get());
            found = compute_gradient_planes(o, vf, missing);
        } catch (...) {
            std::lock_guard<std::mutex> l(g_lock);
            mine->done = mine->failed = true;
            g_mf_passes.remove(mine);
            g_mf_cv.notify_all();
            throw;
        }
        std::lock_guard<std::mutex> l(g_lock);
        for (auto* store : {&g_mf, &g_mf_range})
            store->remove_if([&](const auto& e) { return e.first.key.path == key->path && !(e.first.key == *key); });
        const int64_t nb = int64_t(o.n * o.n * 9 * int64_t(sizeof(double)));
        int64_t ranged = 0;
        for (const PlaneAt& p : missing) ranged += p.range ? nb : 0;
        const bool keep_range = ranged <= budget_now() / 4;
        for (size_t m = 0; m < missing.size(); m++) {
            auto g = std::make_shared<const std::vector<double>>(std::move(found[m]));
            mine->got.push_back(g);
            for (size_t q = 0; q < at.size(); q++)
                if (at[q] == missing[m]) out[q] = g;
            auto& store = missing[m].range ? g_mf_range : g_mf;
            const int64_t budget = missing[m].range ? (keep_range ? budget_now() / 4 : 0)
                                                    : std::max({kMfPlaneBytes, 2 * nb, budget_now() / 4});
            if (nb <= budget) {
                int64_t used = 0;
                for (const auto& e : store) used += int64_t(e.second->size() * sizeof(double));
                while (!store.empty() && used + nb > budget) {
                    used -= int64_t(store.front().second->size() * sizeof(double));
                    store.pop_front();
                }
                store.emplace_back(mine->keys[m], g);
            }
        }
        mine->done = true;
        g_mf_passes.remove(mine);
        g_mf_cv.notify_all();
    }
    if (waits.empty()) return out;
    std::vector<PlaneAt> again;                          // (another pass failed: found here)
    std::vector<size_t> again_q;
    {
        const ForegroundRead::Pause pause;      // (a pass ahead of the user finds them: it goes on meanwhile)
        std::unique_lock<std::mutex> l(g_lock);
        for (auto& [q, p] : waits) {
            if ((t_background == 0 || t_urgent > 0) && p->background && !p->boost.exchange(true)) {   // (its maker speeds up)
                static const bool times = std::getenv("LAMINA_RANGE_TIMES") != nullptr;
                if (times) std::fprintf(stderr, "range: a pass ahead asked to boost (a %s waits on it)\n", t_urgent ? "range" : "map");
            }
            g_mf_cv.wait(l, [&] { return p->done; });
            if (!p->failed) {
                const MfKey k{*key, at[q].axis, at[q].index, o.length()[0]};
                const size_t i = size_t(std::find(p->keys.begin(), p->keys.end(), k) - p->keys.begin());
                if (i < p->got.size()) out[q] = p->got[i];
            }
            if (!out[q]) again.push_back(at[q]), again_q.push_back(q);
        }
    }
    if (!again.empty()) {
        auto g = gradient_planes(o, again);
        for (size_t i = 0; i < again.size(); i++) out[again_q[i]] = g[i];
    }
    return out;
}
}  // namespace

void prefetch_mean_field(const OutputSet& o, int axis, const std::vector<int64_t>& indices) {
    if (indices.empty() || o.dim != 3 || !o.box || !o.file("velocity")) return;
    const int64_t n = o.n, per = 6 * 8 * n * n;
    const size_t group = size_t(std::clamp<int64_t>(budget_now() / 4 / std::max<int64_t>(1, per), 1, 32));
    for (size_t b = 0; b < indices.size(); b += group) {
        std::vector<PlaneAt> at;
        for (size_t i = b; i < std::min(indices.size(), b + group); i++)
            if (indices[i] >= 0 && indices[i] < n) at.push_back(PlaneAt{axis, indices[i], false});
        if (!at.empty()) gradient_planes(o, at);
    }
}

std::vector<std::vector<double>> mean_field_gradient_planes(const OutputSet& o, int axis,
                                                            const std::vector<int64_t>& indices) {
    std::vector<PlaneAt> at;
    for (int64_t i : indices) at.push_back(PlaneAt{axis, i, false});
    std::vector<std::vector<double>> out;
    for (const auto& p : gradient_planes(o, at)) out.push_back(*p);
    return out;
}

std::vector<double> mean_field_gradient_plane(const OutputSet& o, int axis, int64_t index) {
    return *gradient_planes(o, {PlaneAt{axis, index, false}})[0];
}

std::vector<double> mean_field_from_gradient(const std::vector<double>& g, int64_t cells, const std::string& name,
                                             int bytes) {
    // (the terms flattened once: a component's (offset, coef) pairs, summed in the order the table gives them)
    const auto terms = velgrad_terms(name);
    const int nc = int(terms.size());
    std::vector<int> start(size_t(nc) + 1, 0), off;
    std::vector<double> coef;
    for (int c = 0; c < nc; c++) {
        for (const auto& [a, b, k] : terms[size_t(c)]) off.push_back(a * 3 + b), coef.push_back(k);
        start[size_t(c) + 1] = int(off.size());
    }
    std::vector<double> out(static_cast<size_t>(cells * nc));
#pragma omp parallel for schedule(static) if (cells >= 16384)
    for (int64_t i = 0; i < cells; i++) {
        const double* gi = g.data() + i * 9;
        for (int c = 0; c < nc; c++) {
            double s = 0.0;
            for (int t = start[size_t(c)]; t < start[size_t(c) + 1]; t++) s = s + coef[size_t(t)] * gi[off[size_t(t)]];
            out[size_t(i * nc + c)] = to_real(s, bytes);
        }
    }
    return out;
}

namespace {
// the grid 'lamina meanfield' wrote of a mean-field derivative, when it did
std::optional<FieldFile> written_mean_field(const OutputSet& o, const std::string& name) {
    const std::string path = o.mean_field_file(name);
    if (path.empty()) return std::nullopt;
    return FieldFile{name, path, ncomp_of(name, 3), o.file("velocity")->averaged};
}

// a mean-field derivative's values on a plane from its velocity gradient there
std::vector<double> mean_values(const OutputSet& o, const std::string& name, const std::vector<double>& g) {
    return mean_field_from_gradient(g, o.n * o.n, name, o.bytes);
}

// the plane a map takes its values from: as stored (components last), or the mean field from the velocity
std::vector<double> slice_source(const OutputSet& o, const std::string& name, int axis, int64_t index,
                                 const std::string& gradient) {
    const bool mean = o.from_velocity(name, gradient);
    if (mean) {
        if (const auto ff = written_mean_field(o, name)) return raw_plane(o, *ff, axis, index);
        const auto gp = gradient_planes(o, {PlaneAt{axis, index, false}})[0];      // (shared, not copied: 9 n^2 doubles)
        return mean_values(o, name, *gp);
    }
    const FieldFile* f = o.file(name);
    if (!f) throw std::runtime_error("no " + name + " grid");
    return raw_plane(o, *f, axis, index);
}

}  // namespace

namespace {
Plane make_slice(const OutputSet& o, const std::string& name, int axis, std::optional<int64_t> index_in,
                 const std::string& component, const std::string& gradient) {
    const int64_t index = index_in ? *index_in : o.n / 2;
    const int64_t n = o.n;
    Plane p = make_plane(n, n);
    if (name == "caustic" && fold_exact(o)) {
        p.v = fold_plane(o, axis, index);
        return p;
    }
    if (o.dim == 3 && !o.from_velocity(name, gradient)) {
        // the map's values loaded whole (full_load_plan's 'component'): a z-plane waits for such a load that runs
        if (const auto cc = component_cube(o, name, component, axis == 2)) {
            if (axis < 0 || axis > 2 || index < 0 || index >= n)
                throw std::runtime_error("plane " + std::to_string(index) + " outside 0.." + std::to_string(n - 1));
            size_t at = 0;
            for (int64_t a = 0; a < n; a++)
                for (int64_t b = 0; b < n; b++) {
                    const int64_t c = axis == 0 ? (index * n + a) * n + b : axis == 1 ? (a * n + index) * n + b
                                                                                        : (a * n + b) * n + index;
                    p.v[at++] = double((*cc)[size_t(c)]);
                }
            return p;
        }
    }
    p.v = component_values(o, name, slice_source(o, name, axis, index, gradient), n * n, component);
    return p;
}
}  // namespace

Plane slice(const OutputSet& o, const std::string& name, int axis, std::optional<int64_t> index_in,
            const std::string& component, const std::string& gradient) {
    const int64_t index = index_in ? *index_in : o.n / 2;
    const FieldFile* f =
        o.dim == 3 && name != "caustic" && !o.from_velocity(name, gradient) ? o.file(name) : nullptr;
    const auto key = f ? cube_key(f->path) : std::nullopt;
    if (!key || index < 0 || index >= o.n) return make_slice(o, name, axis, index_in, component, gradient);
    {
        std::lock_guard<std::mutex> l(g_lock);
        for (auto it = g_recent.begin(); it != g_recent.end(); ++it)
            if (it->axis == axis && it->index == index && it->name == name && it->component == component &&
                it->key == *key) {
                g_recent.splice(g_recent.end(), g_recent, it);
                Plane p = make_plane(o.n, o.n);
                p.v = *g_recent.back().v;
                return p;
            }
    }
    Plane p = make_slice(o, name, axis, index_in, component, gradient);
    auto v = std::make_shared<const std::vector<double>>(p.v);
    {
        std::lock_guard<std::mutex> l(g_lock);
        g_recent.remove_if([&](const RecentPlane& r) { return r.key.path == key->path && !(r.key == *key); });
        g_recent.push_back(RecentPlane{*key, name, component, axis, index, std::move(v)});
        int64_t used = 0;
        for (const auto& r : g_recent) used += int64_t(r.v->size() * sizeof(double));
        while (g_recent.size() > 1 && used > recent_budget()) {
            used -= int64_t(g_recent.front().v->size() * sizeof(double));
            g_recent.pop_front();
        }
    }
    return p;
}

std::vector<Plane> slices(const OutputSet& o, const std::string& name, int axis, const std::vector<int64_t>& indices,
                          const std::string& component, const std::string& gradient, bool range,
                          std::optional<std::pair<int, int64_t>> also) {
    std::vector<Plane> out;
    const bool batch = (indices.size() > 1 || also) && o.dim == 3 && o.box && o.from_velocity(name, gradient) &&
                       o.file("velocity") && !written_mean_field(o, name);
    if (!batch) {
        for (int64_t i : indices) out.push_back(slice(o, name, axis, i, component, gradient));
        return out;
    }
    // a mean-field derivative: the planes' gradients a pass over the velocity grid at a time, as many as a quarter of
    // the cube budget holds while the pass sums them (6 values a point)
    const int64_t n = o.n, per = 6 * 8 * n * n;
    const size_t group = size_t(std::clamp<int64_t>(budget_now() / 4 / std::max<int64_t>(1, per), 1, 32));
    for (size_t b = 0; b < indices.size(); b += group) {
        const std::vector<int64_t> part(indices.begin() + b, indices.begin() + std::min(indices.size(), b + group));
        std::vector<PlaneAt> at;
        for (int64_t i : part) at.push_back(PlaneAt{axis, i, range});
        if (b == 0 && also) at.push_back(PlaneAt{also->first, also->second, false});    // (kept as a map's plane)
        auto g = gradient_planes(o, at);
        for (size_t q = 0; q < part.size(); q++) {
            Plane p = make_plane(n, n);
            p.v = component_values(o, name, mean_values(o, name, *g[q]), n * n, component);
            g[q].reset();
            out.push_back(std::move(p));
        }
    }
    return out;
}

Plane map_plane(const OutputSet& o, const std::string& name, int axis, int64_t index, const std::string& component,
                const std::string& gradient, double smooth_sigma, bool smooth3d, std::optional<bool> wrap) {
    if (smooth3d && smooth_sigma > 0 && smooth3d_kind(o, name, gradient).empty()) {
        if (!smoothed3d_kept(o, name, component, smooth_sigma)) {
            const std::string why = smooth3d_why(o, name, gradient);
            if (!why.empty())
                throw Smooth3DRefused("Not smoothed in 3D: " + why + ". Untick 3D beside Smoothing to see the map.");
        }
        const auto cube = smoothed3d_cube(o, name, component, smooth_sigma);
        const int64_t n = o.n;
        if (axis < 0 || axis > 2 || index < 0 || index >= n)
            throw std::runtime_error("plane " + std::to_string(index) + " outside 0.." + std::to_string(n - 1));
        Plane p = make_plane(n, n);
        size_t at = 0;
        for (int64_t a = 0; a < n; a++)
            for (int64_t b = 0; b < n; b++) {
                const int64_t c = axis == 0 ? (index * n + a) * n + b : axis == 1 ? (a * n + index) * n + b
                                                                                    : (a * n + b) * n + index;
                p.v[at++] = double((*cube)[size_t(c)]);
            }
        return p;
    }
    Plane p = slice(o, name, axis, index, component, gradient);
    smooth(p, smooth_sigma, wrap.value_or(o.wraps()));
    return p;
}

std::string average_why_not(const std::string& name, const std::string& component) {
    if (component == "class") return "a class map shows one plane";
    if (name == "caustic" || name == "caustic_class" || name == "hidden_streams")
        return "a map of flags shows one plane";
    return "";
}

namespace {
// planes i0 .. i0+k-1 (mod n) and f x f blocks, by volume
Plane volume_average(const OutputSet& o, const std::string& name, int axis, int64_t i0, int64_t k, int64_t f,
                     const std::string& component, const std::string& gradient) {
    const int64_t n = o.n, m = n / f;
    Plane out = make_plane(m, m);
    for (int64_t t0 = 0; t0 < k; t0 += 16) {        // (a mean-field derivative's planes: 16 to a pass)
        std::vector<int64_t> part;
        for (int64_t t = t0; t < std::min(k, t0 + 16); t++) part.push_back(((i0 + t) % n + n) % n);
        for (const Plane& p : slices(o, name, axis, part, component, gradient))
            for (int64_t r = 0; r < n; r++)
                for (int64_t c = 0; c < n; c++) out.v[size_t((r / f) * m + c / f)] += p.v[size_t(r * n + c)];
    }
    const double cells = double(k * f * f);
    for (double& v : out.v) v /= cells;
    return out;
}
}  // namespace

Plane averaged_plane(const OutputSet& o, const std::string& name, int axis, int64_t i0, int64_t k, int64_t f,
                     const std::string& component, const std::string& gradient, std::optional<bool> wrap_in) {
    const int64_t n = o.n;
    if (o.dim == 2) k = 1, axis = 2, i0 = 0;
    k = std::max<int64_t>(1, std::min(k, n));
    f = std::max<int64_t>(1, f);
    if (n % f) throw std::runtime_error("a block of " + std::to_string(f) + " cells does not divide " + std::to_string(n));
    if (k > 1 || f > 1) {
        const std::string why = average_why_not(name, component);
        if (!why.empty()) throw std::runtime_error("not averaged: " + why);
    }
    if (!wrap_in.value_or(o.wraps())) i0 = std::min(std::max<int64_t>(0, i0), n - k);
    const bool mass = name == "velocity" && o.has("density") &&
                      (component == "norm" || component == "x" || component == "y" || component == "z");
    if (!mass) return volume_average(o, name, axis, i0, k, f, component, gradient);
    const int64_t m = n / f;
    const int comps = o.dim == 2 ? 2 : 3;
    std::vector<double> W(size_t(m * m), 0.0), M[3];
    for (auto& v : M) v.assign(size_t(m * m), 0.0);
    for (int64_t t = 0; t < k; t++) {
        const int64_t i = ((i0 + t) % n + n) % n;
        const Plane rho = slice(o, "density", axis, i, "value");
        for (int q = 0; q < comps; q++) {
            const Plane vq = slice(o, "velocity", axis, i, std::string(1, "xyz"[q]));
            for (int64_t r = 0; r < n; r++)
                for (int64_t c = 0; c < n; c++) {
                    const double w0 = rho.v[size_t(r * n + c)];
                    const double w = std::isfinite(w0) && w0 > 0 ? w0 : 0.0;     // no negative mass
                    const size_t b = size_t((r / f) * m + c / f);
                    M[q][b] += w * vq.v[size_t(r * n + c)];
                    if (q == 0) W[b] += w;
                }
        }
    }
    std::vector<double> plain[3];               // a block without mass: its plain mean
    if (std::any_of(W.begin(), W.end(), [](double w) { return !(w > 0); }))
        for (int q = 0; q < comps; q++)
            plain[q] = volume_average(o, "velocity", axis, i0, k, f, std::string(1, "xyz"[q]), gradient).v;
    Plane out = make_plane(m, m);
    for (size_t b = 0; b < out.v.size(); b++) {
        double v[3] = {0, 0, 0};
        for (int q = 0; q < comps; q++) v[q] = W[b] > 0 ? M[q][b] / W[b] : plain[q][b];
        out.v[b] = component == "norm" ? std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) : v[component[0] - 'x'];
    }
    return out;
}

Plane slab_plane(const OutputSet& o, const std::string& name, int axis, int64_t index, int64_t thickness,
                 const std::string& component, const std::string& gradient, std::optional<bool> wrap) {
    if (thickness <= 1 || o.dim == 2) return slice(o, name, axis, index, component, gradient);
    return averaged_plane(o, name, axis, index - (thickness - 1) / 2, thickness, 1, component, gradient, wrap);
}

Plane matched_plane(const OutputSet& fine, int64_t coarse_n, const std::string& name, int axis, int64_t index,
                    const std::string& component, const std::string& gradient) {
    if (coarse_n <= 0 || fine.n % coarse_n)
        throw std::runtime_error(std::to_string(coarse_n) + " cells do not divide the " + std::to_string(fine.n) +
                                 "-cell grid");
    const int64_t f = fine.n / coarse_n;
    if (f == 1) return slice(fine, name, axis, index, component, gradient);
    return averaged_plane(fine, name, axis, index * f, fine.dim == 2 ? 1 : f, f, component, gradient, false);
}

bool comparable_across(const OutputSet& a, const OutputSet& b, const std::string& name) {
    if (a.root == b.root || a.dim != b.dim || !a.n || !b.n) return false;
    if (std::max(a.n, b.n) % std::min(a.n, b.n)) return false;
    if (a.field_key(name) != b.field_key(name)) return false;
    if (a.box.has_value() != b.box.has_value()) return false;
    const auto la = a.lo(), lb = b.lo(), na = a.length(), nb = b.length();
    for (size_t i = 0; i < la.size(); i++)
        if (std::fabs(la[i] - lb[i]) > 1e-8 + 1e-5 * std::fabs(lb[i]) || std::fabs(na[i] - nb[i]) > 1e-8 + 1e-5 * std::fabs(nb[i]))
            return false;
    const auto fa = a.field_names(), fb = b.field_names();
    if (std::find(fa.begin(), fa.end(), name) == fa.end() || std::find(fb.begin(), fb.end(), name) == fb.end())
        return false;
    return a.ncomp(name) == b.ncomp(name);
}

std::vector<int64_t> range_planes(int64_t n, int planes) {
    std::vector<int64_t> out;
    const int64_t k = std::max<int64_t>(1, std::min<int64_t>(n, planes));
    for (int64_t j = 0; j < k; j++) {
        const int64_t i = std::min(n - 1, int64_t((double(j) + 0.5) * double(n) / double(k)));
        if (out.empty() || out.back() != i) out.push_back(i);
    }
    return out;
}

std::pair<double, double> cube_range(const OutputSet& o, const std::string& name, const std::string& component,
                                     const std::string& gradient, bool log, double clip_lo, double clip_hi,
                                     bool symmetric, bool nodata, int planes) {
    std::vector<double> all;
    if (o.dim == 2) {
        all = slice(o, name, 2, 0, component, gradient).v;
    } else {
        for (const Plane& p : slices(o, name, 0, range_planes(o.n, planes), component, gradient, true)) {
            all.insert(all.end(), p.v.begin(), p.v.end());
        }
    }
    return value_range(all, log, clip_lo, clip_hi, symmetric, nodata);
}

std::vector<std::string> source_files(const OutputSet& o, const std::string& name, const std::string& gradient) {
    std::vector<std::string> names;
    if (name == "caustic" && fold_exact(o)) {
        names = {"caustic_class", "streams", "hidden_streams"};
    } else if (o.from_velocity(name, gradient)) {
        const FieldFile* vel = o.file("velocity");
        if (vel && o.dim == 3 && o.box) {
            const auto written = mean_field_files(vel->path, o.length()[0]);
            if (auto it = written.find(name); it != written.end()) {
                struct stat st {};
                if (::stat(it->second.c_str(), &st) == 0 &&
                    int64_t(st.st_size) == o.n * o.n * o.n * ncomp_of(name, 3) * o.bytes)
                    return {it->second};
            }
        }
        names = {"velocity"};
    } else {
        names = {name};
    }
    std::vector<std::string> out;
    for (const auto& nm : names)
        if (const FieldFile* f = o.file(nm)) out.push_back(f->path);
    return out;
}

std::optional<Arrows> arrow_field(const OutputSet& o, const std::string& name, int axis, std::optional<int64_t> index_in,
                                  int per_side, double smooth_sigma, const std::string& gradient,
                                  const ArrowOptions& opt) {
    const FieldFile* ff = o.file(name);
    if (!ff || ff->ncomp != o.dim) return std::nullopt;
    int rest[2] = {0, 1};
    if (o.dim == 3) {
        int r = 0;
        for (int a = 0; a < 3; a++)
            if (a != axis) rest[r++] = a;
    }
    const int64_t index = index_in ? *index_in : o.n / 2;
    const auto src = slice_source(o, name, axis, index, gradient);
    const int64_t n = o.n;
    const bool wrap = opt.wrap.value_or(o.wraps());
    Plane u = make_plane(n, n), v = make_plane(n, n);
    u.v = component_values(o, name, src, n * n, std::string(1, "xyz"[rest[0]]));
    v.v = component_values(o, name, src, n * n, std::string(1, "xyz"[rest[1]]));
    // the weights: the density (the velocity's mass), smoothed with the momentum so the ratio stays a velocity
    std::optional<Plane> rho;
    std::vector<double> ru, rv;     // the velocity itself, for a block without mass
    if (opt.mass && name == "velocity" && o.has("density")) {
        rho = slice(o, "density", axis, index);
        ru = u.v, rv = v.v;
        for (size_t k = 0; k < rho->v.size(); k++) {
            const double w = std::isfinite(rho->v[k]) ? std::max(rho->v[k], 0.0) : 0.0;
            rho->v[k] = w;
            u.v[k] *= w;
            v.v[k] *= w;
        }
    }
    if (smooth_sigma > 0) {
        smooth(u, smooth_sigma, wrap);
        smooth(v, smooth_sigma, wrap);
        if (rho) smooth(*rho, smooth_sigma, wrap);
    }
    const int64_t n0 = n, n1 = n;
    const int64_t step = std::max<int64_t>(1, int64_t(std::nearbyint(double(std::max(n0, n1)) / per_side)));
    const int64_t m0 = n0 / step * step, m1 = n1 / step * step;
    if (m0 == 0 || m1 == 0) return std::nullopt;
    Arrows a;
    a.rows = m0 / step;
    a.cols = m1 / step;
    a.weighting = rho ? "mass" : "volume";
    a.u.assign(size_t(a.rows * a.cols), 0.0);
    a.v.assign(size_t(a.rows * a.cols), 0.0);
    const double inv = 1.0 / double(step * step);
    for (int64_t i = 0; i < a.rows; i++)
        for (int64_t j = 0; j < a.cols; j++) {
            double su = 0, sv = 0, sm = 0;
            for (int64_t p = 0; p < step; p++)
                for (int64_t q = 0; q < step; q++) {
                    const size_t c = size_t((i * step + p) * n1 + j * step + q);
                    su += u.v[c];
                    sv += v.v[c];
                    if (rho) sm += rho->v[c];
                }
            double bu = su * inv, bv = sv * inv;
            if (rho) {
                if (sm > 0) {
                    bu = su / sm, bv = sv / sm;
                } else {        // no mass in the block: the plain mean of the velocity
                    bu = bv = 0;
                    for (int64_t p = 0; p < step; p++)
                        for (int64_t q = 0; q < step; q++) {
                            const size_t c = size_t((i * step + p) * n1 + j * step + q);
                            bu += ru[c] * inv;
                            bv += rv[c] * inv;
                        }
                }
            }
            a.u[size_t(i * a.cols + j)] = bu;
            a.v[size_t(i * a.cols + j)] = bv;
        }
    for (int64_t i = 0; i < a.rows; i++) a.c0.push_back((double(i) + 0.5) * double(step));
    for (int64_t j = 0; j < a.cols; j++) a.c1.push_back((double(j) + 0.5) * double(step));
    double vmax = 0.0;
    std::vector<double> speeds;
    for (size_t k = 0; k < a.u.size(); k++) {
        const double sp = std::sqrt(a.u[k] * a.u[k] + a.v[k] * a.v[k]);
        if (std::isfinite(sp)) speeds.push_back(sp);
        vmax = std::max(vmax, sp);
    }
    double ref = vmax;
    if (opt.p95 && !speeds.empty()) ref = np_percentiles(speeds, {kArrowPercentile})[0];
    const double scale = ref > 0 ? 1.0 / ref : 0.0;
    for (int64_t i = 0; i < a.rows; i++)
        for (int64_t j = 0; j < a.cols; j++) {
            double du = a.u[size_t(i * a.cols + j)] * scale, dv = -a.v[size_t(i * a.cols + j)] * scale;
            if (opt.p95) {
                const double len = std::hypot(du, dv);
                if (len > kArrowCap) {
                    du *= kArrowCap / len;
                    dv *= kArrowCap / len;
                    a.capped++;
                }
            }
            a.x.push_back(a.c0[size_t(i)]);
            a.y.push_back(double(n1) - a.c1[size_t(j)]);
            a.dx.push_back(du);
            a.dy.push_back(dv);
        }
    a.spacing = double(step);
    a.vmax = vmax;
    a.ref = ref;
    if (ref > 0 && std::isfinite(ref)) {
        const double mag = std::pow(10.0, std::floor(std::log10(ref)));
        double key = mag;
        for (double m : {2.0, 5.0, 10.0})
            if (m * mag <= ref * (1 + 1e-12)) key = m * mag;
        a.key_speed = key;
        a.key_length = key / ref;
    }
    a.axes[0] = rest[0];
    a.axes[1] = rest[1];
    return a;
}


// ------------------------------------------------------------------------------------------------ coarse copies
namespace {
struct CoarseMemo {
    std::string stamp;                              // the stamp file's mtime and size, and the files vouched for
    std::shared_ptr<const OutputSet> out;
};
std::mutex& g_coarse_lock = *new std::mutex;   // (never destroyed, as the caches above)
std::map<std::pair<std::string, int>, CoarseMemo>& g_coarse = *new std::map<std::pair<std::string, int>, CoarseMemo>;     // (output root, level)

std::vector<std::string> preview_names(const OutputSet& o, const std::string& name) {
    std::vector<std::string> out;
    if (name == "caustic" && fold_exact(o)) {
        for (const char* nm : {"caustic_class", "streams", "hidden_streams"})
            if (o.has(nm)) out.emplace_back(nm);
    } else if (o.has(name)) {
        out.push_back(name);
    }
    return out;
}
int64_t file_bytes(const OutputSet& o, const std::string& name) {
    const FieldFile* f = o.file(name);
    int64_t cells = 1;
    for (int d = 0; d < o.dim; d++) cells *= o.n;
    return f ? cells * f->ncomp * o.bytes : 0;
}
}  // namespace

std::shared_ptr<const OutputSet> coarse_output(const std::shared_ptr<const OutputSet>& o, int level) {
    if (!o || o->dim != 3 || o->parent || !o->n || level >= o->n) return nullptr;
    struct stat st {};
    if (::stat(coarse_stamp_path(o->root, level).c_str(), &st) != 0) return nullptr;
    const auto vouched = coarse_files(o->root, level);
    std::string stamp = std::to_string(int64_t(st.st_size));
#ifdef __APPLE__
    stamp += ":" + std::to_string(int64_t(st.st_mtimespec.tv_sec)) + "." + std::to_string(st.st_mtimespec.tv_nsec);
#else
    stamp += ":" + std::to_string(int64_t(st.st_mtim.tv_sec)) + "." + std::to_string(st.st_mtim.tv_nsec);
#endif
    for (const auto& [k, v] : vouched) stamp += "|" + k + "=" + v;
    const auto mk = std::make_pair(o->root, level);
    {
        std::lock_guard<std::mutex> l(g_coarse_lock);
        auto it = g_coarse.find(mk);
        if (it != g_coarse.end() && it->second.stamp == stamp) return it->second.out;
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
        if (*c) made = c;
    }
    std::lock_guard<std::mutex> l(g_coarse_lock);
    g_coarse[mk] = CoarseMemo{stamp, made};
    return made;
}

std::shared_ptr<const OutputSet> preview_output(const std::shared_ptr<const OutputSet>& o, const std::string& name,
                                                const std::string& gradient, const std::vector<int>& levels_in) {
    if (!o || o->dim != 3 || o->from_velocity(name, gradient)) return nullptr;
    const auto names = preview_names(*o, name);
    if (names.empty()) return nullptr;
    std::vector<int> levels = levels_in;
    std::sort(levels.rbegin(), levels.rend());
    for (int level : levels) {
        const auto c = coarse_output(o, level);
        if (!c || std::any_of(names.begin(), names.end(), [&](const std::string& nm) { return !c->has(nm); })) continue;
        int64_t total = 0;
        for (const auto& nm : names) total += file_bytes(*c, nm);
        if (total <= kPreviewBytes) return c;
    }
    return nullptr;
}

bool plane_ready(const OutputSet& o, const std::string& name, int axis, int64_t index, const std::string& gradient,
                 int64_t min_bytes, const std::string& component) {
    if (o.dim != 3 || axis != 2) return true;
    if (o.from_velocity(name, gradient)) return true;
    if (!component.empty() && component_cube(o, name, component)) return true;
    int64_t total = 0;
    for (const auto& nm : preview_names(o, name)) {
        const FieldFile* f = o.file(nm);
        const auto key = cube_key(f->path);
        bool quick = false;
        if (key) {
            std::lock_guard<std::mutex> l(g_lock);
            quick = std::any_of(g_cubes.begin(), g_cubes.end(), [&](const auto& e) { return e.first == *key; }) ||
                    std::any_of(g_windows.begin(), g_windows.end(), [&](const Window& w) {
                        return w.key == *key && w.w0 <= index && index < w.w0 + w.w;
                    });
        }
        if (!quick) total += file_bytes(o, nm);
    }
    return total < min_bytes;
}

// ------------------------------------------------------------------------------------------------ 3D smoothing
void gauss3d(std::vector<float>& cube, int64_t n0, int64_t n1, int64_t n2, double sigma, bool wrap) {
    if (!(sigma > 0)) return;
    const int64_t dims[3] = {n0, n1, n2};
    static std::mutex& plan_lock = *new std::mutex;   // (never destroyed: a worker may plan at exit)
    for (int axis = 0; axis < 3; axis++) {
        // a line of m values; mirrored (an open box) it is transformed as m values and their mirror image: 2m
        const int64_t m = dims[axis], M = wrap ? m : 2 * m, h = M / 2 + 1;
        std::vector<float> g(static_cast<size_t>(h));
        for (int64_t k = 0; k < h; k++) {
            const double x = sigma * 2.0 * M_PI * (double(k) * (1.0 / double(M)));   // numpy rfftfreq: k * (1/M)
            g[size_t(k)] = float(std::exp(-0.5 * (x * x)));
        }
        // the lines along 'axis': start offsets and the stride between their values
        const int64_t stride = axis == 0 ? n1 * n2 : axis == 1 ? n2 : 1;
        const int64_t lines = (n0 * n1 * n2) / m;
        auto line_start = [&](int64_t L) -> int64_t {
            if (axis == 0) return L;                                   // L over (j, k)
            if (axis == 1) return (L / n2) * n1 * n2 + (L % n2);       // L over (i, k)
            return L * n2;                                             // L over (i, j)
        };
        fftwf_plan fwd, inv;
        float* probe = fftwf_alloc_real(size_t(M));
        fftwf_complex* pspec = fftwf_alloc_complex(size_t(h));
        {
            std::lock_guard<std::mutex> l(plan_lock);
            fwd = fftwf_plan_dft_r2c_1d(int(M), probe, pspec, FFTW_ESTIMATE);
            inv = fftwf_plan_dft_c2r_1d(int(M), pspec, probe, FFTW_ESTIMATE);
        }
        const unsigned nt = unsigned(std::min(16, usable_threads()));
        const int64_t per = (lines + nt - 1) / nt;
        std::vector<std::thread> pool;
        for (unsigned t = 0; t < nt; t++) {
            const int64_t L0 = int64_t(t) * per, L1 = std::min(lines, L0 + per);
            if (L0 >= L1) break;
            pool.emplace_back([&, L0, L1] {
                float* line = fftwf_alloc_real(size_t(M));
                fftwf_complex* spec = fftwf_alloc_complex(size_t(h));
                const float inv_m = 1.0f / float(M);
                for (int64_t L = L0; L < L1; L++) {
                    float* base = cube.data() + line_start(L);
                    for (int64_t q = 0; q < m; q++) line[q] = base[q * stride];
                    if (!wrap)
                        for (int64_t q = 0; q < m; q++) line[M - 1 - q] = line[q];
                    fftwf_execute_dft_r2c(fwd, line, spec);
                    for (int64_t k = 0; k < h; k++) {
                        spec[k][0] *= g[size_t(k)];
                        spec[k][1] *= g[size_t(k)];
                    }
                    spec[0][1] = 0.0f;                     // irfft drops the imaginary parts of DC and Nyquist
                    if (M % 2 == 0) spec[h - 1][1] = 0.0f;
                    fftwf_execute_dft_c2r(inv, spec, line);
                    for (int64_t q = 0; q < m; q++) base[q * stride] = line[q] * inv_m;
                }
                fftwf_free(line);
                fftwf_free(spec);
            });
        }
        for (auto& th : pool) th.join();
        std::lock_guard<std::mutex> l(plan_lock);
        fftwf_destroy_plan(fwd);
        fftwf_destroy_plan(inv);
        fftwf_free(probe);
        fftwf_free(pspec);
    }
}

std::string smooth3d_kind(const OutputSet& o, const std::string& name, const std::string& gradient, bool hires) {
    const auto derived = o.derived_fields();
    const bool is_derived =
        std::any_of(derived.begin(), derived.end(), [&](const auto& p) { return p.first == name; });
    if (!o.has(name) && !is_derived) return "no map shown";
    if (o.dim != 3) return "a 2D grid is its one plane";
    if (hires) return "a hi-res slice is a plane of points, not a slice of the grid";
    if (name == "caustic" && fold_exact(o)) return "the fold map is computed slice by slice";
    if (is_derived || (gradient == "mean-field" && o.gradient_family(name, gradient) == "mean" &&
                       o.estimator_label() == "PS-DTFE" && !o.face_gradient())) {
        bool written = false;
        if (const FieldFile* vel = o.file("velocity"); vel && o.box && !o.parent) {
            const auto files = mean_field_files(vel->path, o.length()[0]);
            if (auto it = files.find(name); it != files.end()) {
                struct stat st {};
                written = ::stat(it->second.c_str(), &st) == 0 &&
                          int64_t(st.st_size) == o.n * o.n * o.n * ncomp_of(name, 3) * o.bytes;
            }
        }
        return written ? "the pipeline's mean-field grid is smoothed in 2D only"
                       : "this map is computed slice by slice from the velocity (the mean field): this output's "
                         "mean-field grids are not written (Runs tab: Write mean-field grids)";
    }
    return "";
}

double smooth3d_need(const OutputSet& o, const std::string& name) {
    const FieldFile* f = o.file(name);
    if (!f) return 0.0;
    const double cells = double(o.n) * double(o.n) * double(o.n);
    const double raw = cube_kept(f->path) ? 0.0 : cells * f->ncomp * o.bytes;
    const double values = (f->ncomp > 1 || is_curl_field(name) || o.bytes > 4) ? 8.0 * cells : 0.0;
    return raw + values + 4.0 * cells + 2 * kSmooth3dChunk;
}

std::string smooth3d_why(const OutputSet& o, const std::string& name, const std::string& gradient, bool hires) {
    const std::string why = smooth3d_kind(o, name, gradient, hires);
    if (!why.empty()) return why;
    if (4.0 * double(o.n) * double(o.n) * double(o.n) > double(budget_now()))
        return g_capped ? "while a job runs Explore keeps no cube this large, so every layer would be smoothed again"
                        : "the smoothed cube is larger than the memory Explore keeps for grids, so every layer would be "
                          "smoothed again";
    const double need = smooth3d_need(o, name);
    if (need > 0) {
        const double free_b = available_memory_bytes();
        if (free_b > 0 && need / 1e9 > free_b / 1e9 - kSmooth3dHeadroomGB) {
            char b[256];
            std::snprintf(b, sizeof b,
                          "smoothing this %lld\u00b3 cube needs about %.1f GB and %.0f GB is free (it keeps %.0f GB "
                          "for the other programs)",
                          (long long)o.n, need / 1e9, free_b / 1e9, kSmooth3dHeadroomGB);
            return b;
        }
    }
    return "";
}

namespace {
std::optional<SmoothKey> smooth_key(const OutputSet& o, const std::string& name, const std::string& component,
                                    double sigma) {
    const FieldFile* f = o.file(name);
    if (!f) return std::nullopt;
    const auto k = cube_key(f->path);
    if (!k) return std::nullopt;
    return SmoothKey{*k, name, component, py_round(sigma, 6), py_round(o.velocity_factor(name), 12)};
}
}  // namespace

bool smoothed3d_kept(const OutputSet& o, const std::string& name, const std::string& component, double sigma) {
    const auto key = smooth_key(o, name, component, sigma);
    if (!key) return false;
    std::lock_guard<std::mutex> l(g_lock);
    return std::any_of(g_smooth.begin(), g_smooth.end(), [&](const auto& e) { return e.first == *key; });
}

std::shared_ptr<const std::vector<float>> smoothed3d_cube(const OutputSet& o, const std::string& name,
                                                          const std::string& component, double sigma) {
    const FieldFile* f = o.file(name);
    const auto key = smooth_key(o, name, component, sigma);
    if (!f || !key) throw std::runtime_error((f ? f->path : name) + " cannot be read");
    {
        std::lock_guard<std::mutex> l(g_lock);
        for (auto it = g_smooth.begin(); it != g_smooth.end(); ++it)
            if (it->first == *key) {
                g_smooth.splice(g_smooth.end(), g_smooth, it);
                return g_smooth.back().second;
            }
    }
    const int64_t n = o.n, cells = n * n * n, nbytes = cells * f->ncomp * o.bytes;
    Bytes raw = cached_cube(f->path, nbytes, std::nullopt);
    if (!raw) raw = std::make_shared<const CubeBytes>(read_bytes(f->path, 0, nbytes));
    auto cube = std::make_shared<std::vector<float>>(static_cast<size_t>(cells));
    // (the whole-grid conversions on every core, a plane or a chunk each: 1.5-3.5 s of a velocity's first 3D-smoothed
    // 1024^3 map on one thread before; each value is made as before, so the same cube)
    float* const dst = cube->data();
    const char* const src = raw->data();
    if (f->ncomp == 1 && !is_curl_field(name)) {
        const int64_t per = n * n;
        parallel_for(n, 4, [&](int64_t p) {
            for (int64_t i = p * per; i < (p + 1) * per; i++) dst[i] = float(value_at(src, i, o.bytes));
        });
        gauss3d(*cube, n, n, n, sigma, o.wraps());
        const double factor = o.velocity_factor(name);
        if (factor != 1.0) {
            const float ff = float(factor);
            parallel_for(n, 4, [&](int64_t p) {
                for (int64_t i = p * per; i < (p + 1) * per; i++) dst[i] *= ff;
            });
        }
    } else {                                // a vector's or tensor's component: the map's values first, in chunks
        const int64_t chunk = std::max<int64_t>(1, int64_t(4) << 20);
        parallel_for((cells + chunk - 1) / chunk, 1, [&](int64_t c) {
            const int64_t s = c * chunk, k = std::min(chunk, cells - s);
            std::vector<double> part(size_t(k * f->ncomp));
            for (int64_t i = 0; i < k * f->ncomp; i++) part[size_t(i)] = value_at(src, s * f->ncomp + i, o.bytes);
            const auto vals = component_values(o, name, part, k, component);
            for (int64_t i = 0; i < k; i++) dst[s + i] = float(vals[size_t(i)]);
        });
        raw.reset();
        gauss3d(*cube, n, n, n, sigma, o.wraps());
    }
    std::shared_ptr<const std::vector<float>> out = cube;
    const int64_t bytes = cells * int64_t(sizeof(float));
    std::lock_guard<std::mutex> l(g_lock);
    g_smooth.remove_if([&](const auto& e) { return e.first.file.path == key->file.path && !(e.first.file == key->file); });
    if (bytes <= budget_now()) {
        make_room_locked(bytes);
        g_smooth.emplace_back(*key, out);
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ full loads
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
}  // namespace

namespace {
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
    const auto id = file_identity(vf->path);
    if (!id) return std::nullopt;
    if (auto g = o->bytes == 4 ? gradient_sums() : nullptr; g && g->holds(vf->path + "|" + *id, o->n))
        return std::nullopt;                            // (the GPU keeps it: a pass reads nothing)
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
    p.slow_disk = slow_disk_of(vf->path);
    return p;
}
}  // namespace

bool slow_disk(const std::string& path) { return slow_disk_of(path); }

std::optional<FullLoadPlan> full_load_plan(const std::shared_ptr<const OutputSet>& o, const std::string& name,
                                           const std::string& component, const std::string& gradient) {
    if (!o || o->dim != 3 || o->parent) return std::nullopt;
    if (o->from_velocity(name, gradient))
        return o->computes_mean_field(name, gradient) && !std::getenv("LAMINA_NO_DERIVED_LOAD")
                   ? velocity_load_plan(o, name)
                   : std::nullopt;
    const auto names = preview_names(*o, name);
    if (names.empty()) return std::nullopt;
    const int64_t budget = budget_now();
    int64_t read = 0;
    for (const auto& nm : names) read += file_bytes(*o, nm);
    if (read <= kEagerBytes) return std::nullopt;       // a z-plane reads it whole anyway
    FullLoadPlan p;
    p.names = names;
    p.bytes = read;
    p.label = o->field_label(name);
    p.output = o;
    p.field = name;
    p.component = component;
    p.feeds_derived = names.size() == 1 && names[0] == "velocity" && velocity_feeds_derived(*o);
    p.slow_disk = slow_disk_of(o->file(names[0])->path);
    // grids with fast-read copies (bricks) read any plane of any axis off them in a fraction of a second: no whole
    // load for their planes (on the Mac's T7 the density's 4.3 GB load, queued after a z map the copy had served
    // already, held up the velocity the first divergence map waited for) -- unless the fields computed from the
    // velocity grid need it whole anyway
    if (!p.feeds_derived) {                            // (bricks_of: none under LAMINA_NO_BRICKS)
        bool all = true;
        for (const auto& nm : names) {
            const FieldFile* f = o->file(nm);
            all = all && f && bricks_of(*o, *f).has_value();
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

void begin_loading(const FullLoadPlan& plan, const std::shared_ptr<LoadProgress>& progress) {
    auto job = std::make_shared<LoadJob>();
    job->progress = progress;
    std::lock_guard<std::mutex> l(g_load_lock);
    for (const auto& k : plan.keys) g_loading[k] = job;
}

void end_loading(const FullLoadPlan& plan) {
    std::vector<std::shared_ptr<LoadJob>> jobs;
    {
        std::lock_guard<std::mutex> l(g_load_lock);
        for (const auto& k : plan.keys) {
            auto it = g_loading.find(k);
            if (it == g_loading.end()) continue;
            jobs.push_back(it->second);
            g_loading.erase(it);
        }
    }
    for (const auto& j : jobs) {
        {
            std::lock_guard<std::mutex> l(j->m);
            j->done = true;
        }
        j->cv.notify_all();
    }
}

bool loading(const std::string& key) {
    std::lock_guard<std::mutex> l(g_load_lock);
    return g_loading.count(key) > 0;
}

namespace {
// component_values for a whole chunk of a grid file, straight from its bytes, for a field that is not a curl: a scalar,
// a vector's norm, one component or a tensor's trace (the same numbers, in the same order of operations); mode -1:
// another case (component_values itself)
struct DirectValues {
    int mode = -1;                       // 0 the value, 1 the norm, 2 component idx, 3 the trace of a d x d tensor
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
        const auto comps = components(name, nc, o.dim);
        const std::string component =
            std::find(comps.begin(), comps.end(), component_in) == comps.end() ? comps[0] : component_in;
        if (component == "norm") {
            mode = 1;
        } else if (component.rfind("trace", 0) == 0) {
            mode = 3;
            d = int(std::lround(std::sqrt(double(nc))));
        } else {
            const int shift = comps[0] == "norm" || comps[0].rfind("trace", 0) == 0 ? 1 : 0;
            idx = int(std::find(comps.begin(), comps.end(), component) - comps.begin()) - shift;
            mode = 2;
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

void load_full(const FullLoadPlan& plan, LoadProgress& progress) {
    struct End {
        const FullLoadPlan& p;
        ~End() { end_loading(p); }
    } end{plan};
    const OutputSet& o = *plan.output;
    progress.total.store(plan.bytes);
    if (plan.kind == "cube") {
        for (const auto& nm : plan.names) {
            const FieldFile* f = o.file(nm);
            const int64_t nb = file_bytes(o, nm);
            const auto key = cube_key(f->path);
            if (!key) throw std::runtime_error(f->path + ": cannot be read");
            {
                std::lock_guard<std::mutex> l(g_lock);
                if (find_cube_locked(*key)) {
                    progress.done.fetch_add(nb);
                    continue;
                }
            }
            Bytes cube = load_cube(f->path, nb, &progress);
            std::lock_guard<std::mutex> l(g_lock);
            keep_cube_locked(*key, cube, nb);
        }
        return;
    }
    // the map's component for every cell, float32, from one pass over the file
    const std::string& name = plan.field;
    const FieldFile* f = o.file(name);
    if (!f) throw std::runtime_error("this output has no " + name + " grid");
    const int64_t n = o.n, nc = f->ncomp, item = o.bytes, cells = n * n * n;
    const int64_t out_bytes = cells * int64_t(sizeof(float));
    uint64_t gen;
    {
        std::lock_guard<std::mutex> l(g_lock);      // room first: the cache and this cube never over the budget together
        gen = g_drop_gen;
        make_room_locked(out_bytes);
    }
    auto out = std::make_shared<CompCube>(static_cast<size_t>(cells));      // (every value written below)
    const int64_t layer = n * n * nc * item;
    const int64_t step = std::max<int64_t>(1, kReadChunk / layer);
    const int fd = ::open(f->path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error(fs::path(f->path).filename().generic_string() + " cannot be read");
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
    const bool yields = t_foreground == 0;
    std::chrono::steady_clock::duration pause_left = std::chrono::seconds(30);
    std::atomic<bool> waited{false};
    auto read_chunk = [&](std::vector<char>& buf, int64_t i0) {
        if (progress.cancel.load()) throw LoadCancelled("the load was stopped");
        if (yields && !yield_to_maps(&progress, pause_left, waited)) throw LoadCancelled("the load was stopped");
        const int64_t want = std::min(step, n - i0) * layer, part = (want + readers - 1) / readers;
        buf.resize(size_t(want));
        std::exception_ptr err;
        std::mutex m;
        auto piece = [&](int64_t p0) {
            try {
                const int64_t end = std::min(want, p0 + part);
                int64_t got = p0;
                while (got < end) {
                    const ssize_t r = ::pread(fd, buf.data() + got, size_t(end - got), off_t(i0 * layer + got));
                    if (r < 0 && errno == EINTR) continue;
                    if (r <= 0)
                        throw std::runtime_error(fs::path(f->path).filename().generic_string() +
                                                 (r == 0 ? ": shorter than its grid" : ": cannot be read"));
                    got += r;
                }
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
    std::lock_guard<std::mutex> l(g_lock);
    if (gen != g_drop_gen || out_bytes > budget_now() || !key || *key != plan.key) return;   // dropped, or rewritten
    make_room_locked(out_bytes);
    g_comp.emplace_back(*key, out);
}

std::shared_ptr<const CompCube> component_cube(const OutputSet& o, const std::string& name,
                                               const std::string& component, bool wait) {
    const auto key = comp_key(o, name, component);
    if (!key) return nullptr;
    if (wait) await_loading(*key);
    std::lock_guard<std::mutex> l(g_lock);
    for (auto it = g_comp.begin(); it != g_comp.end(); ++it)
        if (it->first == *key) {
            g_comp.splice(g_comp.end(), g_comp, it);
            return g_comp.back().second;
        }
    return nullptr;
}

}  // namespace lamina::explore
