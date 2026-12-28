// One plane of a run's grids as the Explore map shows it: see explore_slice.h.
#include "explore_slice.h"

#include "../posix_compat.h"
#ifdef __APPLE__
#include <sys/mount.h>
#include <sys/param.h>
#endif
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
#include "cancel.h"
#include "derived_cube.h"
#include "explore_hires.h"
#include "fieldset.h"
#include "free_later.h"
#include "half_smooth.h"
#include "line_filter.h"
#include "line_sums.h"
#include "manifest.h"
#include "npstats.h"
#include "numpy_ops.h"
#include "side_by_side.h"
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
// doubles whose values are not set when they are made: a plane's gradient is 75 MB at 1024^2, whose pages the threads
// that write it touch first (set to zero by one thread before, they cost more than the sums)
template <class T>
struct Unset : std::allocator<T> {
    template <class U>
    struct rebind {
        using other = Unset<U>;
    };
    template <class U>
    void construct(U* p) noexcept {
        ::new (static_cast<void*>(p)) U;
    }
    template <class U, class... A>
    void construct(U* p, A&&... a) {
        ::new (static_cast<void*>(p)) U(std::forward<A>(a)...);
    }
};
using RawDoubles = std::vector<double, Unset<double>>;
using Gradient = std::shared_ptr<const RawDoubles>;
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
struct Smooth3d {
    std::vector<float> full;                       // every cell, or
    std::shared_ptr<const HalfSmoothed> half;      // ... the way there from half of them a side (half_smooth.h), or
    bool none = false;                             // ... no cell a number, as one of the grid's is none
    int64_t n = 0;
    size_t size() const { return none ? 0 : half ? size_t(HalfSmoothed::kept_bytes(n)) / sizeof(float) : full.size(); }
};
using Smooth = std::shared_ptr<const Smooth3d>;
// a window of neighbouring z-planes of a grid not kept whole (grids._PLANE_WIN): raw bytes (n, n, w, ncomp)
using RawChars = std::vector<char, Unset<char>>;
struct Window {
    CubeKey key;
    int64_t w0 = 0, w = 0;
    std::shared_ptr<const RawChars> v;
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
// What they let go of under it (gigabytes: tenths of a second to give back) is freed by the same thread, once the lock is
// open again: the window's thread asks for it too
std::vector<std::shared_ptr<const void>>& g_let_go = *new std::vector<std::shared_ptr<const void>>;
struct CachesLock {
    CachesLock() { g_lock.lock(); }
    ~CachesLock() {
        const auto gone = std::exchange(g_let_go, {});
        g_lock.unlock();
    }
    CachesLock(const CachesLock&) = delete;
    CachesLock& operator=(const CachesLock&) = delete;
};
std::list<std::pair<CubeKey, Bytes>>& g_cubes = *new std::list<std::pair<CubeKey, Bytes>>;   // least recently used first
// the map's component for every cell, loaded whole in the background (grids.component_cube): key 'file identity|field|
// component|factor'; the same budget, dropped after the grids' cubes (a pass over a large file) and before the
// smoothed ones
std::list<std::pair<std::string, std::shared_ptr<const CompCube>>>& g_comp =
    *new std::list<std::pair<std::string, std::shared_ptr<const CompCube>>>;
std::list<std::pair<SmoothKey, Smooth>>& g_smooth = *new std::list<std::pair<SmoothKey, Smooth>>;   // the same budget as g_cubes, dropped after them
uint64_t g_drop_gen = 0;                            // bumped by drop_cubes (grids._DROP_GEN)
std::list<Window>& g_windows = *new std::list<Window>;                        // the last ones used at the end
// (those being read, and how many threads with what the user waits for wait for each)
std::map<std::pair<std::string, int64_t>, std::shared_ptr<std::atomic<int>>>& g_windows_making =
    *new std::map<std::pair<std::string, int64_t>, std::shared_ptr<std::atomic<int>>>;
std::condition_variable& g_windows_cv = *new std::condition_variable;       // (one of those being read is done)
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
std::list<std::pair<MfKey, Gradient>>& g_mf = *new std::list<std::pair<MfKey, Gradient>>;
// ... and of the whole cube's colour-range planes (cube_range's x-planes), apart: a range's 16 planes never push the
// map's own out, and another derivative of the same velocity takes its range from them without a pass over the grid
std::list<std::pair<MfKey, Gradient>>& g_mf_range = *new std::list<std::pair<MfKey, Gradient>>;
// the passes over the velocity grid under way: a plane one of them finds is waited for, never found again by another
struct MfPass {
    std::vector<MfKey> keys;
    std::vector<Gradient> got;
    bool done = false, failed = false;
    bool background = false;              // made by work ahead of the user (a BackgroundWork thread, not urgent)
    std::atomic<int> waiting{0};          // the threads that wait for it
    std::atomic<bool> boost{false};       // a map (or the shown view's range) now waits for it: full speed
    std::atomic<bool> dropped{false};     // given up while nobody waited (GivenUp): what it finds is used no more
};
std::list<std::shared_ptr<MfPass>>& g_mf_passes = *new std::list<std::shared_ptr<MfPass>>;
std::condition_variable& g_mf_cv = *new std::condition_variable;
std::atomic<bool> g_capped{false};
constexpr int64_t kMfPlaneBytes = int64_t(256e6);

// ---- the loads running in the background (grids._LOADING): key -> its end and its progress
struct LoadJob {
    std::mutex m;
    std::condition_variable cv;
    bool done = false;
    std::shared_ptr<LoadProgress> progress;
    std::atomic<int> wanted{0};           // a map's own read of a whole file (read_once): what the user waits for waits on it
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
thread_local bool t_passing = false;                            // this thread reads planes no map shows (PlanesPassing)
// Is the work of the thread this was made on given up (cancel.h)? Asked by every thread that works for it. A pass ahead
// of the user that somebody has come to wait for goes on to its end; once one of its threads was told yes, and left
// some of the sums out, the answer stays yes for whoever comes to wait after that (they find the planes themselves)
struct GivenUp {
    const std::atomic<bool>* flag = cancel_flag();
    MfPass* pass = t_pass;
    bool operator()() const {
        if (!is_cancelled(flag)) return false;
        if (!pass || !pass->background) return true;
        if (pass->waiting.load() == 0) pass->dropped = true;
        return pass->dropped.load();
    }
    void check() const {
        if ((*this)()) throw Cancelled();
    }
};
// a wait on 'cv' under the lock 'l' until done(); Cancelled soon after the waiting thread's work is given up
template <class Done>
void wait_here(std::condition_variable& cv, std::unique_lock<std::mutex>& l, const Done& done) {
    const GivenUp given_up;
    if (!given_up.flag) return cv.wait(l, done);
    while (!cv.wait_for(l, std::chrono::milliseconds(10), done)) given_up.check();
}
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
    const std::atomic<int>* wanted = nullptr;      // (above 0: the user waits for this very read, LoadJob::wanted)
};
AheadOf ahead_here() { return AheadOf{t_background > 0, t_urgent > 0, t_boosted, t_pass}; }
// some map or the shown view's range may be waiting (cheap: three counters; yield_to_maps says whether to pause)
bool maps_may_wait() { return foreground_count().load() > 0 || awaited_count().load() > 0 || urgent_count().load() > 0; }
bool yield_to_maps(LoadProgress* progress, std::chrono::steady_clock::duration& left, std::atomic<bool>& waited,
                   const AheadOf& me = ahead_here(), const GivenUp& given_up = {}) {
    // read afresh at every check: a map that comes to wait for this load promotes it (await_loading), and a load
    // that maps wait for must never pause for them (it did, read once: the map and its load each waited for the
    // other until the 30 s ran out -- the Mac's intermittent 31 s first velocity map)
    auto held = [&] {
        // (a read or a pass that a map waits for: that map may itself be counted among those under way)
        if ((me.wanted && me.wanted->load() > 0) || (me.pass && me.pass->boost.load())) return false;
        if (foreground_count().load() > 0) return true;
        if (progress && progress->awaited.load() > 0) return false;
        const bool ahead = me.background || (progress && progress->background.load());
        if (!ahead) return false;
        if (awaited_count().load() > 0) return true;
        // (not a pass the urgent work waits on: boost asked, read afresh -- it goes on at once)
        return !me.urgent && !me.boosted && urgent_count().load() > 0;
    };
    if (left <= std::chrono::steady_clock::duration::zero() || !held()) return true;
    waited.store(true);
    const auto t0 = std::chrono::steady_clock::now();
    while (held() && std::chrono::steady_clock::now() - t0 < left) {
        if (progress && progress->cancel.load()) return false;
        if (given_up()) return true;                              // (the caller's next step says so)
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

// the share of [off, off + len) of a mapping in memory now (the file cache's), -1 when unknown; of a large stretch 256
// pieces of 64 pages spread evenly over it stand for all (asking after the million pages of a 1024^3 grid takes longer
// than gathering a z-plane from them)
double resident_part(const char* base, int64_t off, int64_t len);
double resident_share(const char* base, int64_t off, int64_t len) {
    constexpr int64_t kPieces = 256, kPiece = int64_t(64) * 16384;
    if (!base || len < 4 * kPieces * kPiece) return resident_part(base, off, len);
    double sum = 0;
    for (int64_t k = 0; k < kPieces; k++) {
        const double part = resident_part(base, off + (len - kPiece) / (kPieces - 1) * k, kPiece);
        if (part < 0) return -1.0;
        sum += part;
    }
    return sum / double(kPieces);
}
double resident_part(const char* base, int64_t off, int64_t len) {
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
// (0: not measured yet. The window's thread asks at every map: the file is opened only for a disk not asked about before)
double disk_rate_of(const std::string& path) {
    static auto& seen = *new std::map<uint64_t, std::string>;       // (under disk_lock) the disks' names
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) return 0;
    const auto d = uint64_t(st.st_dev);
    std::optional<std::string> name;
    {
        std::lock_guard<std::mutex> l(disk_lock());
        if (const auto it = disk_rate_map().find(d); it != disk_rate_map().end()) return it->second;
        if (const auto it = seen.find(d); it != seen.end()) name = it->second;
    }
    if (!name) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return 0;
        name = disk_name(fd);
        ::close(fd);
    }
    std::lock_guard<std::mutex> l(disk_lock());
    seen[d] = *name;
    const auto m = disk_memo_locked().find(*name);        // (a rate measured in an earlier session)
    if (name->empty() || m == disk_memo_locked().end() || !(m->second.rate > 0)) return 0;
    return disk_rate_map()[d] = m->second.rate;
}
bool slow_disk_of(const std::string& path) {
    if (const char* e = std::getenv("LAMINA_SLOW_DISK"); e && *e) return std::string(e) != "0";
    const double rate = disk_rate_of(path);
    return rate > 0 && rate < 1.5e9;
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
                if (p->background.exchange(false)) p->was_ahead.store(true);
            }
            awaited_count().fetch_add(1);
        }
        ~Awaited() {
            awaited_count().fetch_sub(1);       // (the map was given up: the load is work ahead of the user again)
            if (p && p->awaited.fetch_sub(1) == 1 && p->was_ahead.exchange(false)) p->background.store(true);
        }
    } awaited(job->progress);
    std::unique_lock<std::mutex> l(job->m);
    wait_here(job->cv, l, [&] { return job->done; });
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
    while (!job->cv.wait_for(l, std::chrono::milliseconds(20), [&] { return job->done; })) {
        GivenUp().check();
        if (t_pass && t_pass->boost.load()) {
            l.unlock();
            await_loading(key);
            return;
        }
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
    const FileStamp st = file_stamp(path);
    if (!st.ok()) return std::nullopt;
    const std::string canon = OneLook::once<std::string>("real|", path, [&] {
        std::error_code ec;
        return fs::weakly_canonical(fs::absolute(path, ec), ec).generic_string();
    });
    return CubeKey{canon, st.mtime_ns, st.size};
}

int64_t cache_bytes() {
    if (const char* e = ::Env::value("LAMINA_GUI_CUBE_GB"); e && *e) {
        char* end = nullptr;
        const double gb = std::strtod(e, &end);
        if (end && end != e) return int64_t(gb * gb::kMemory);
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
    return std::min<int64_t>(int64_t(128) << 20, kCacheBytes);
}
const int64_t kEagerBytes = eager_bytes();
constexpr int64_t kRunCubeBytes = int64_t(1e9);
constexpr int64_t kSmallCube = int64_t(256) << 20;       // (a 256^3 velocity of three single-precision values is 192 MB)
// grid files mapped read-only (CubeBytes::map: a page its disk cannot give any more reads as zeros, marked lost), with
// their identity (cached_map)
struct FileMap {
    CubeKey key;
    std::shared_ptr<const CubeBytes> bytes;
};
std::mutex& g_maps_lock = *new std::mutex;
std::list<FileMap>& g_maps = *new std::list<FileMap>;      // least recently made first

int64_t budget_now() { return g_capped ? std::min(kCacheBytes, kRunCubeBytes) : kCacheBytes; }
int64_t recent_budget() { return std::max<int64_t>(int64_t(256) << 20, budget_now() / 16); }

// under g_lock: the least recently used cubes dropped, the grids' own before the smoothed ones (a re-read is cheap, a
// smoothing is not), until 'nbytes' more fit in the budget both share (grids._make_room)
// (freed when the lock is let go of, before what is read next needs their memory; 'gone': takes them, to be freed later)
void make_room_locked(int64_t nbytes, int64_t budget = budget_now(), std::vector<std::shared_ptr<const void>>* gone = &g_let_go) {
    int64_t used = 0;
    for (const auto& e : g_cubes) used += int64_t(e.second->size());
    for (const auto& e : g_comp) used += int64_t(e.second->size() * sizeof(float));
    for (const auto& e : g_smooth) used += int64_t(e.second->size() * sizeof(float));
    // (small ones, the coarse copies previews come from among them, last while they take little of it: the whole of them
    // costs no more than a corner of a full grid, and a picture is there at once as long as they are kept)
    auto small = [](const auto& e) { return int64_t(e.second->size()) <= kSmallCube; };
    int64_t in_small = 0;
    for (const auto& e : g_cubes) in_small += small(e) ? int64_t(e.second->size()) : 0;
    while (!g_cubes.empty() && used + nbytes > budget) {
        auto it = in_small > budget / 8 ? g_cubes.begin() : std::find_if_not(g_cubes.begin(), g_cubes.end(), small);
        if (it == g_cubes.end()) it = g_cubes.begin();
        in_small -= small(*it) ? int64_t(it->second->size()) : 0;
        used -= int64_t(it->second->size());
        gone->push_back(it->second);
        g_cubes.erase(it);
    }
    while (!g_comp.empty() && used + nbytes > budget) {
        used -= int64_t(g_comp.front().second->size() * sizeof(float));
        gone->push_back(g_comp.front().second);
        g_comp.pop_front();
    }
    while (!g_smooth.empty() && used + nbytes > budget) {
        used -= int64_t(g_smooth.front().second->size() * sizeof(float));
        gone->push_back(g_smooth.front().second);
        g_smooth.pop_front();
    }
}

// what is said of a grid file that fails
std::string unread(const std::string& path) { return fs::path(path).filename().generic_string() + " cannot be read"; }
std::string cut_short(const std::string& path) {
    return fs::path(path).filename().generic_string() + " is incomplete: make this grid again";
}
// a grid file larger than its output was listed with (made again with more cells since) is not read: what is read of it
// by the old size would be kept as the new file's
void as_listed(const std::string& path, int64_t size, int64_t listed) {
    if (size > listed)
        throw std::runtime_error(fs::path(path).filename().generic_string() + " was made again: press Refresh");
}
std::string disk_gone(const std::string& path) {
    return "the disk with " + fs::path(path).filename().generic_string() + " stopped answering: is it unplugged?";
}

// ... and not cut short either, before its cells are kept
void check_size(const std::string& path, const CubeKey& now, int64_t nbytes) {
    as_listed(path, now.size, nbytes);
    if (now.size < nbytes) throw std::runtime_error(cut_short(path));
}

// ---- every read of a grid file goes in pieces of some milliseconds each, and between() is called before each of them:
// it throws when nobody wants the bytes any more, or waits while something else goes first
constexpr int64_t kReadPiece = int64_t(8) << 20;
template <class F>
void read_pieces(int fd, const std::string& path, char* dst, int64_t count, int64_t offset, const F& between) {
    while (count > 0) {
        between();
        const ssize_t r = ::pread(fd, dst, size_t(std::min(count, kReadPiece)), off_t(offset));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) throw std::runtime_error(r == 0 ? cut_short(path) : unread(path));
        dst += r, count -= r, offset += r;
    }
}

// ---- the coarse copy of a map (its output has a 'parent') is read for the picture that stands in until the map is
// there: a map's own reads wait between their pieces until the copy has its bytes, each file's 150 ms at most
std::atomic<int>& preview_reads() {
    static std::atomic<int>* n = new std::atomic<int>(0);
    return *n;
}
thread_local int t_preview = 0;
struct PreviewRead {
    const bool on;
    explicit PreviewRead(const OutputSet& o) : on(o.parent && t_background == 0) {
        if (on) t_preview++, preview_reads().fetch_add(1);
    }
    ~PreviewRead() {
        if (on) t_preview--, preview_reads().fetch_sub(1);
    }
    PreviewRead(const PreviewRead&) = delete;
    PreviewRead& operator=(const PreviewRead&) = delete;
};

// What the reads of a map or a pass ask before each of their pieces, whichever of its threads makes them (made on the
// thread whose work it is): Cancelled once that is given up; previews and, for work ahead of the user, maps go first
struct ReadTurn {
    const GivenUp given_up;
    const AheadOf me;
    const bool preview = t_preview > 0;
    // 'wanted': LoadJob's, of a read that others may wait for
    explicit ReadTurn(const std::atomic<int>* wanted = nullptr)
        : me([&] { AheadOf a = ahead_here(); a.wanted = wanted; return a; }()) {}
    void previews_first() const {
        if (!preview && preview_reads().load(std::memory_order_relaxed) > 0) after_previews();
    }
    void operator()() const {
        given_up.check();
        previews_first();
        if (me.background && !me.urgent && !me.boosted && !(me.pass && me.pass->boost.load()) &&
            !(me.wanted && me.wanted->load() > 0) && maps_may_wait()) {
            std::lock_guard<std::mutex> l(m_);
            (void)yield_to_maps(nullptr, left_, waited_, me, given_up);
        }
        given_up.check();
    }

private:
    void after_previews() const {
        auto now = [] {
            return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        int64_t end = 0;
        if (until_.compare_exchange_strong(end, now() + 150)) end = until_.load();
        while (preview_reads().load() > 0 && now() < end && !given_up())
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    mutable std::atomic<int64_t> until_{0};         // (when the waiting for previews ends, ms)
    mutable std::mutex m_;
    mutable std::chrono::steady_clock::duration left_ = std::chrono::seconds(2);
    mutable std::atomic<bool> waited_{false};
};

// a grid file opened for preads (closed with it)
struct ReadFd {
    int fd;
    std::string path;
    const ReadTurn turn;
    explicit ReadFd(const std::string& p, const std::atomic<int>* wanted = nullptr)
        : fd(::open(p.c_str(), O_RDONLY | O_CLOEXEC)), path(p), turn(wanted) {
        if (fd < 0) throw std::runtime_error(unread(p));
    }
    ~ReadFd() { ::close(fd); }
    ReadFd(const ReadFd&) = delete;
    ReadFd& operator=(const ReadFd&) = delete;
    // 'count' bytes at 'offset' (short reads and interrupts retried); throws past the end of the file
    void read(char* dst, int64_t count, int64_t offset) const { read_pieces(fd, path, dst, count, offset, turn); }
};
constexpr int kReaders = 16;            // reads of planes at a time
// parts of a file read side by side, in the order they lie in it
struct FilePart {
    int64_t at = 0, bytes = 0;
    char* to = nullptr;
};
void read_parts(const ReadFd& in, const std::vector<FilePart>& parts) {
    constexpr int64_t kPart = int64_t(1) << 20;
    std::vector<FilePart> all;
    for (const FilePart& p : parts)
        for (int64_t b = 0; b < p.bytes; b += kPart) all.push_back({p.at + b, std::min(kPart, p.bytes - b), p.to + b});
    std::sort(all.begin(), all.end(), [](const FilePart& a, const FilePart& b) { return a.at < b.at; });
    side_by_side(int64_t(all.size()), kReaders, [&](int64_t i) { in.read(all[size_t(i)].to, all[size_t(i)].bytes, all[size_t(i)].at); });
}

std::vector<char> read_bytes(const std::string& path, int64_t offset, int64_t count, const std::atomic<int>* wanted = nullptr) {
    std::vector<char> b(static_cast<size_t>(count));
    ReadFd(path, wanted).read(b.data(), count, offset);
    return b;
}

// ---- reading a mapped file through: the file cache filled by large reads (the disk's speed), then the mapping's pages
// touched so that the first plane cut from it finds them mapped; 'progress' counts and cancels (LoadCancelled)
constexpr int64_t kReadChunk = int64_t(64) << 20;     // grids.READ_CHUNK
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
    const bool ahead_read = !progress && me.background && !me.urgent && !me.boosted && t_foreground == 0;
    const bool yields = (progress && t_foreground == 0) || ahead_read;
    const GivenUp given_up;
    std::chrono::steady_clock::duration pause_left = std::chrono::seconds(30);
    std::mutex pause_lock;
    const ReadTurn turn;
    auto between = [&] {
        turn.previews_first();
        given_up.check();
        if (progress && (progress->cancel.load() || (progress->cancel_too && progress->cancel_too->load())))
            throw LoadCancelled("the load was stopped");
        if (yields && maps_may_wait() && !(ahead_read && me.pass && me.pass->boost.load())) {
            std::lock_guard<std::mutex> l(pause_lock);         // (one reader waits, the others behind it)
            if (!yield_to_maps(progress, pause_left, waited, me, given_up)) throw LoadCancelled("the load was stopped");
        }
    };
    const bool here = c.mapped() && resident_share(c.data(), 0, size) >= 0.99;
    auto reader = [&](int64_t limit) {
        std::vector<char, Unset<char>> buf;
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
        Running() { warms_running().fetch_add(1); }
        ~Running() { warms_running().fetch_sub(1); }
    } running;
    int k = here ? std::clamp(omp_get_max_threads(), 2, 8) : known_readers(fd);
    if (k == 0 && size >= 12 * chunk) {
        if (yields) {                           // (the map that started this load reads first: no probe pause)
            std::atomic<bool> before{false};
            if (!yield_to_maps(progress, pause_left, before, me, given_up)) {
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
Bytes load_cube(const std::string& path, int64_t nbytes, LoadProgress* progress, const std::atomic<int>* wanted = nullptr) {
    std::shared_ptr<CubeBytes> m = CubeBytes::map(path, nbytes);
    if (!m) {
        if (progress && progress->cancel.load()) throw LoadCancelled("the load was stopped");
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

// under g_lock: the place of a cube kept. One whose pages have left the file cache since (another program's memory, the
// system's own choice) is let go of: a plane cut from it would read the disk a page at a time
std::list<std::pair<CubeKey, Bytes>>::iterator cube_at_locked(const CubeKey& key) {
    const auto it = std::find_if(g_cubes.begin(), g_cubes.end(), [&](const auto& e) { return e.first == key; });
    if (it == g_cubes.end() || it->second->in_memory()) return it;
    g_let_go.push_back(it->second);
    g_cubes.erase(it);
    return g_cubes.end();
}

// under g_lock: a cube kept (one copy: another thread's read of the same version wins); the cube to use
Bytes keep_cube_locked(const CubeKey& key, Bytes cube, int64_t nbytes) {
    if (const auto it = cube_at_locked(key); it != g_cubes.end()) {    // another thread read it meanwhile: one copy, theirs
        g_cubes.splice(g_cubes.end(), g_cubes, it);
        return g_cubes.back().second;
    }
    g_cubes.remove_if([&](const auto& e) { return e.first.path == key.path && (g_let_go.push_back(e.second), true); });
    if (nbytes > budget_now()) return cube;        // the cap came on while this was read: use it, keep none
    make_room_locked(nbytes);
    g_cubes.emplace_back(key, cube);
    return cube;
}

Bytes find_cube_locked(const CubeKey& key) {
    const auto it = cube_at_locked(key);
    if (it == g_cubes.end()) return nullptr;
    g_cubes.splice(g_cubes.end(), g_cubes, it);
    return g_cubes.back().second;
}

// the whole file into the cube cache, by one thread at a time: the others wait for it, and when its work was given up
// one of them reads on (what it had read is in the file cache)
std::map<std::string, std::shared_ptr<LoadJob>>& g_reading = *new std::map<std::string, std::shared_ptr<LoadJob>>;   // (g_load_lock)
Bytes read_once(const CubeKey& key, const std::string& path, int64_t nbytes, LoadProgress* progress = nullptr) {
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
            std::lock_guard<std::mutex> l(g_load_lock);
            auto& at = g_reading[id];
            if (!at) at = std::make_shared<LoadJob>(), mine = true;
            job = at;
        }
        if (mine) {
            struct End {
                const std::string& id;
                LoadJob& job;
                ~End() {
                    {
                        std::lock_guard<std::mutex> l(g_load_lock);
                        g_reading.erase(id);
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
                    if (!on) on = true, job.wanted.fetch_add(1), awaited_count().fetch_add(1);
                }
                ~Wanted() {
                    if (on) job.wanted.fetch_sub(1), awaited_count().fetch_sub(1);
                }
            } wanted{*job};
            const bool ahead = t_background > 0 && t_urgent == 0 && !t_boosted;
            std::unique_lock<std::mutex> l(job->m);
            do {
                GivenUp().check();
                if (progress && progress->cancel.load()) throw LoadCancelled("the load was stopped");
                if (!ahead || (t_pass && t_pass->boost.load())) wanted.take();
            } while (!job->cv.wait_for(l, std::chrono::milliseconds(10), [&] { return job->done; }));
        }
        if (Bytes b = kept()) return b;
    }
}

// a cube whose disk stopped answering: out of the cache, and the read fails as an unreadable file would
void check_lost(const std::string& path, const Bytes& cube) {
    if (!cube || !cube->lost()) return;
    {
        const CachesLock l;
        g_cubes.remove_if([&](const auto& e) { return e.second == cube; });
    }
    throw std::runtime_error(disk_gone(path));
}

// the whole file, cached; null when the caller should read planes instead (grids.cached_cube)
Bytes cached_cube(const std::string& path, int64_t nbytes, std::optional<int> axis) {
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

// a coarse copy's grid into memory whole, before the map's own reads (nothing to do for another output)
void read_copy(const OutputSet& o, const FieldFile& f) {
    if (!o.parent) return;
    const PreviewRead preview(o);
    (void)cached_cube(f.path, o.n * o.n * o.n * f.ncomp * o.bytes, std::nullopt);
}

bool cube_kept(const std::string& path) {
    const auto key = cube_key(path);
    if (!key) return false;
    const CachesLock l;
    return cube_at_locked(*key) != g_cubes.end();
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

// body(i) for i in [0, n) on the OpenMP threads; the first exception thrown is rethrown here. Cancelled once the
// caller's work is given up, what is left of it not done
template <class F>
void parallel_for(int64_t n, int64_t chunk, const F& body) {
    std::exception_ptr err;
    std::atomic<bool> failed{false};
    const GivenUp given_up;
#pragma omp parallel for schedule(dynamic, chunk)
    for (int64_t i = 0; i < n; i++) {
        if (failed.load(std::memory_order_relaxed)) continue;
        try {
            given_up.check();
            body(i);
        } catch (...) {
#pragma omp critical(lamina_slice_parallel_for)
            if (!err) err = std::current_exception();
            failed.store(true);
        }
    }
    if (err) std::rethrow_exception(err);
}

// ... with something of each thread's own: body(i, *make()), made once a thread (work arrays)
template <class M, class F>
void parallel_for_with(int64_t n, int64_t chunk, const M& make, const F& body) {
    std::exception_ptr err;
    std::atomic<bool> failed{false};
    const GivenUp given_up;
#pragma omp parallel
    {
        decltype(make()) mine;
        auto guarded = [&](const auto& what) {
            if (failed.load(std::memory_order_relaxed)) return;
            try {
                given_up.check();
                what();
            } catch (...) {
#pragma omp critical(lamina_slice_parallel_for)
                if (!err) err = std::current_exception();
                failed.store(true);
            }
        };
        guarded([&] { mine = make(); });
#pragma omp for schedule(dynamic, chunk)
        for (int64_t i = 0; i < n; i++) guarded([&] { body(i, *mine); });
    }
    if (err) std::rethrow_exception(err);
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

// the derivative along one axis of a plane (rows x cols x 3), spectral: the transform of each line times i k and back;
// point p's component a goes to out[p point + a comp]. The lines are independent, a line holding a value that is not
// finite is NaN throughout. (Given up: what is left of 'out' is not set; the caller's check says so)
void spectral_derivative(const double* plane, int64_t n, int pa, double box, double* out, int64_t point, int64_t comp,
                         const GivenUp& given_up) {
    using Filter = LineFilter<double>;
    constexpr int64_t P = Filter::P;
    const Filter d(n, half_wavenumbers(n, box), true);
    // the lines: 3 n of them, value m of line q (component q % 3) at the point first(q) + m step
    const int64_t lines = 3 * n, step = pa == 0 ? n : 1;
    auto first = [&](int64_t q) { return pa == 0 ? q / 3 : q / 3 * n; };
#pragma omp parallel if (n >= 128)
    {
        AlignedArray<double> x(d.buffer()), work(d.buffer());
#pragma omp for schedule(static)
        for (int64_t q0 = 0; q0 < lines; q0 += P) {
            if (given_up()) continue;
            const int64_t have = std::min(P, lines - q0);
            int64_t at[P], to[P];                   // (each line's first value in the plane and in 'out')
            for (int64_t l = 0; l < P; l++) {
                const int64_t q = q0 + std::min(l, have - 1);
                at[l] = first(q) * 3 + q % 3, to[l] = first(q) * point + q % 3 * comp;
            }
            double* const in = x.data();
            double bad[P] = {};                     // (0 for finite values, else NaN)
            for (int64_t m = 0; m < n; m++)
                for (int64_t l = 0; l < P; l++) {
                    const double v = plane[at[l] + m * step * 3];
                    in[P * m + l] = v;
                    bad[l] += v * 0.0;
                }
            for (int64_t l = 0; l < P; l++)
                if (std::isnan(bad[l]))
                    for (int64_t m = 0; m < n; m++) in[P * m + l] = 0.0;
            const double* r = d.apply(in, work.data());
            for (int64_t m = 0; m < n; m++)
                for (int64_t l = 0; l < have; l++) out[to[l] + m * step * point] = r[P * m + l] + bad[l];
        }
    }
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
        throw std::invalid_argument("no mean-field " + name);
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
    const CachesLock l;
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
bool cubes_capped() { return g_capped; }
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

// ------------------------------------------------------------------------------------------------ mapped cubes
CubeBytes::CubeBytes(std::vector<char> v) : own_(std::move(v)) {
    p_ = own_.data();
    n_ = own_.size();
}
CubeBytes::CubeBytes(std::shared_ptr<const std::vector<char>> v) : shared_(std::move(v)) {
    p_ = shared_ ? shared_->data() : nullptr;
    n_ = shared_ ? shared_->size() : 0;
}
std::shared_ptr<const CubeBytes> CubeBytes::copy_of(const CubeBytes& of) {
    std::shared_ptr<CubeBytes> c(new CubeBytes());
    c->n_ = of.n_;
    c->copy_.reset(new char[std::max<size_t>(1, of.n_)]);       // (not set to zeros first)
    c->p_ = c->copy_.get();
    constexpr int64_t part = int64_t(4) << 20;
    const int64_t n = int64_t(of.n_);
#pragma omp parallel for schedule(static)
    for (int64_t at = 0; at < n; at += part) std::memcpy(c->copy_.get() + at, of.p_ + at, size_t(std::min(part, n - at)));
    return c;
}
CubeBytes::~CubeBytes() {
    if (slot_ < 0) return;
    g_slots[slot_].lo.store(0, std::memory_order_release);
    g_slots[slot_].hi.store(0, std::memory_order_release);
    ::munmap(const_cast<char*>(p_), len_);
    std::lock_guard<std::mutex> l(g_slot_lock);
    g_slots[slot_].lost.store(false);
}
double CubeBytes::sample() const {
    // 64 pages spread evenly over the file: the file cache lets go of long stretches, and asking after all of them (a
    // million of a 1024^3 grid) would take longer than the plane
    const int64_t step = std::max<int64_t>(1, int64_t(n_) / 64);
    double in = 0;
    int asked = 0;
    for (int64_t at = 0; at < int64_t(n_); at += step, asked++) {
        const double part = resident_part(p_, at, 1);
        if (part < 0) return -1.0;
        in += part;
    }
    return in / asked;
}
namespace {
int64_t steady_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace
void CubeBytes::watch() {
    watched_ = mapped() && sample() >= 0.99;        // (a system that does not say: taken to stay)
    looked_ = steady_ms();
}
bool CubeBytes::in_memory() const {
    if (!watched_) return true;
    const int64_t now = steady_ms();                // (a map asks many times)
    if (now - looked_.load() < 250) return true;
    looked_ = now;
    return sample() >= 0.9;
}
bool CubeBytes::lost() const { return slot_ >= 0 && g_slots[slot_].lost.load(std::memory_order_acquire); }

std::shared_ptr<CubeBytes> CubeBytes::map(const std::string& path, int64_t nbytes) {
    if (const char* e = std::getenv("LAMINA_NO_MMAP"); e && *e && std::string(e) != "0") return nullptr;
    if (nbytes <= 0) return nullptr;
    install_bus_handler();
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error(unread(path));
    struct stat st {};
    if (::fstat(fd, &st) != 0 || int64_t(st.st_size) < nbytes) {
        ::close(fd);
        throw std::runtime_error(cut_short(path));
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
    const int64_t points = drop_pts_planes();
    {
        std::lock_guard<std::mutex> l(g_maps_lock);     // (a file replaced or deleted gives its disk space back)
        free_later(g_maps);
    }
    const CachesLock l;
    int64_t freed = points, mapped = 0;
    g_drop_gen++;
    for (const auto& e : g_comp) freed += int64_t(e.second->size() * sizeof(float));
    for (const auto& e : g_cubes)                     // (a mapped cube's pages are the file's: macOS drops them itself)
        (e.second->mapped() ? mapped : freed) += int64_t(e.second->size());
    g_closed_mapped = mapped;
    for (const auto& e : g_smooth) freed += int64_t(e.second->size() * sizeof(float));
    for (const auto& w : g_windows) freed += int64_t(w.v->size());
    for (const auto& r : g_recent) freed += int64_t(r.v->size() * sizeof(double));
    for (const auto& e : g_mf) freed += int64_t(e.second->size() * sizeof(double));
    for (const auto& e : g_mf_range) freed += int64_t(e.second->size() * sizeof(double));
    free_later(g_cubes, g_comp, g_smooth, g_windows, g_recent, g_mf, g_mf_range);
    return freed;
}
int64_t trim_cubes() {
    const CachesLock l;
    auto used = [] {   // (the app's own bytes: a mapped cube's pages are the file's)
        int64_t u = 0;
        for (const auto& e : g_cubes)
            if (!e.second->mapped()) u += int64_t(e.second->size());
        for (const auto& e : g_comp) u += int64_t(e.second->size() * sizeof(float));
        for (const auto& e : g_smooth) u += int64_t(e.second->size() * sizeof(float));
        return u;
    };
    const int64_t before = used();
    std::vector<std::shared_ptr<const void>> gone;
    make_room_locked(0, std::min(budget_now(), kRunCubeBytes), &gone);
    int64_t freed = before - used();
    // (... and the windows of z-planes but the last, 128-400 MB each at 1024^3)
    while (g_windows.size() > 1) {
        freed += int64_t(g_windows.front().v->size());
        gone.push_back(g_windows.front().v);
        g_windows.pop_front();
    }
    free_later(gone);
    return freed;
}

int64_t drop_smoothed3d(const OutputSet* keep) {
    std::set<std::string> files;
    if (keep)
        for (const auto& f : keep->files)
            if (auto k = cube_key(f.path)) files.insert(k->path);
    const CachesLock l;
    int64_t freed = 0;
    std::vector<std::shared_ptr<const void>> gone;
    for (auto it = g_smooth.begin(); it != g_smooth.end();)
        if (!files.count(it->first.file.path)) {
            freed += int64_t(it->second->size() * sizeof(float));
            gone.push_back(it->second);
            it = g_smooth.erase(it);
        } else {
            ++it;
        }
    free_later(gone);
    return freed;
}

// ------------------------------------------------------------------------------------------------ planes

// the mapping of a grid file whose first 'nbytes' bytes are all in the file cache now (mincore), null when they are
// not (or it cannot be mapped). The last six used are kept (g_maps): the next planes find their pages mapped already
std::shared_ptr<const CubeBytes> cached_map(const std::string& path, int64_t nbytes) {
#ifdef _WIN32
    // (it cannot say what its file cache holds, and a mapped file there can be neither replaced nor deleted)
    (void)path, (void)nbytes;
    return nullptr;
#else
    const auto key = cube_key(path);
    if (!key || nbytes <= 0) return nullptr;
    std::shared_ptr<const CubeBytes> f;
    {
        std::lock_guard<std::mutex> l(g_maps_lock);
        for (const auto& e : g_maps)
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
    std::lock_guard<std::mutex> l(g_maps_lock);
    g_maps.remove_if([&](const FileMap& x) { return x.key.path == key->path; });
    if (!all) return nullptr;
    g_maps.push_back(FileMap{*key, f});
    while (g_maps.size() > 6) g_maps.pop_front();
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
    if (const char* e = std::getenv("LAMINA_CACHED_READ"); e && *e) copies = *e != '0';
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

// the pipeline's fast-read copy of a grid file ('<dir>/bricks/<prefix>.<suffix>', bricks.h) while its manifest vouches
// for it; checked again whenever the grid file's size or time changes (LAMINA_NO_BRICKS: never used)
namespace {
std::mutex g_whole_lock;
std::set<std::string> g_whole_reads;           // outputs whose z-planes read a whole grid file (no fast-read copy)
int64_t whole_read_tip_bytes() {
    static const char* const e = std::getenv("LAMINA_WHOLE_READ_BYTES");      // (tests: a lower limit)
    return e ? std::atoll(e) : int64_t(1) << 30;
}
void note_whole_read(const std::string& root) {
    std::lock_guard<std::mutex> l(g_whole_lock);
    g_whole_reads.insert(root);
}
}  // namespace

std::set<std::string> take_whole_reads() {
    std::lock_guard<std::mutex> l(g_whole_lock);
    return std::exchange(g_whole_reads, {});
}

// the fast-read copy of a grid, open as long as the caller holds it
std::optional<BrickedGrid> bricks_of(const OutputSet& o, const FieldFile& ff) {
    static const bool off = std::getenv("LAMINA_NO_BRICKS") != nullptr;
    if (off || ff.path.size() <= o.root.size() + 1 || ff.path.compare(0, o.root.size() + 1, o.root + ".") != 0)
        return std::nullopt;
    try {
        auto copy = bricked_grid(o.root, ff.path.substr(o.root.size() + 1));
        if (copy && copy->n == o.n && copy->ncomp == ff.ncomp && copy->itemsize == o.bytes) return copy;
    } catch (const std::exception&) {
    }
    return std::nullopt;
}
// ... whether there is one: remembered while the grid, the records that vouch for the copy (the manifest, the run's own)
// and the copy are as they were
bool has_bricks(const OutputSet& o, const FieldFile& ff) {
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

std::optional<Window> kept_window_locked(const CubeKey& key, int64_t index) {
    for (auto it = g_windows.begin(); it != g_windows.end(); ++it)
        if (it->key == key && it->w0 <= index && index < it->w0 + it->w) {
            g_windows.splice(g_windows.end(), g_windows, it);
            return g_windows.back();
        }
    return std::nullopt;
}
std::optional<Window> kept_window(const CubeKey& key, int64_t index) {
    const CachesLock l;
    return kept_window_locked(key, index);
}
// kept with the others: as many as an eighth of the memory for grids holds, two within a third of it, the last always
void keep_window(Window w) {
    const CachesLock l;
    g_windows.remove_if([&](const Window& x) { return x.key.path == w.key.path && !(x.key == w.key) && (g_let_go.push_back(x.v), true); });
    g_windows.push_back(std::move(w));
    int64_t used = 0;
    for (const auto& x : g_windows) used += int64_t(x.v->size());
    while (g_windows.size() > 1 && used > budget_now() / (g_windows.size() > 2 ? 8 : 3)) {
        used -= int64_t(g_windows.front().v->size());
        g_let_go.push_back(g_windows.front().v);
        g_windows.pop_front();
    }
}

// The window of z-planes holding 'index', without a pass over the grid file: one kept, or read now
// - from a mapping of the file when it is all in the file cache (a grid read lately, the background load's own pages)
//   and not small (kGatherBytes; a small grid is read whole at once): a few pages an x-layer, a small part of the pass;
//   on a file not cached such random reads lose to one sequential pass on the disk;
// - off the fast-read copy (32^3 bricks: 128 MB read instead of a pass over the file).
// Both take the neighbouring planes along: 16 float32 of a z-row lie in one or two cache lines and a plane's bricks hold
// 32 planes, so they come with the plane for (nearly) nothing and the next steps along z only take them out. A window
// one thread reads is waited for by the others (the map's and the planes ahead). None: raw_plane's pass over the file.
constexpr int64_t kGatherBytes = int64_t(64e6);
std::optional<Window> quick_window(const OutputSet& o, const FieldFile& ff, int64_t nbytes, int64_t index, bool more = false) {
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
        static auto& last = *new std::map<std::string, int64_t>;       // (under g_lock) the last plane taken of a grid
        std::unique_lock<std::mutex> l(g_lock);
        const auto was = last.find(ff.path);
        alone = !more && !background_thread() && (was == last.end() || std::llabs(was->second - index) > 16);
        last[ff.path] = index;
        for (;;) {
            if (auto k = kept_window_locked(*key, index)) return k;
            const auto at = g_windows_making.find(mark);
            if (at == g_windows_making.end()) break;
            struct Wanted {                         // (work ahead of the user that reads it does not wait for this map)
                std::shared_ptr<std::atomic<int>> n;
                explicit Wanted(std::shared_ptr<std::atomic<int>> n_) : n(std::move(n_)) { n->fetch_add(1); }
                ~Wanted() { n->fetch_sub(1); }
            };
            std::optional<Wanted> waits;
            if (t_background == 0 || t_urgent > 0) waits.emplace(at->second);
            const ForegroundRead::Pause pause;      // (the read this map waits for goes on)
            wait_here(g_windows_cv, l, [&] { return !g_windows_making.count(mark); });
        }
        g_windows_making.emplace(mark, wanted);
    }
    struct Making {
        const std::pair<std::string, int64_t>& mark;
        ~Making() {
            {
                const CachesLock l;
                g_windows_making.erase(mark);
            }
            g_windows_cv.notify_all();
        }
    } const making{mark};
    if (nbytes > std::min(cube_eager_bytes(), kGatherBytes) && !std::getenv("LAMINA_NO_PLANE_GATHER"))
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

namespace {
// a plane of a stored 3D grid where its cells lie: in a grid kept in memory, in a window of z-planes, or in its own bytes
// read off the file. Cell c of row r is at 'at' + r row + c step
struct PlaneCells {
    std::shared_ptr<const void> hold;
    Bytes cube;                                     // (a kept grid's: check_lost once they are read)
    const char* at = nullptr;
    int64_t row = 0, step = 0;                      // bytes
};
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
// x-layers, keeping a window of planes centred on this one (the arrow keys go either way; grids._read_plane)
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

// the planes 'indices' normal to 'axis' of a stored 3D grid, their reads side by side in the order they lie in the file
std::vector<PlaneCells> plane_cells(const OutputSet& o, const FieldFile& ff, int axis, const std::vector<int64_t>& indices) {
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

// ... as doubles, a cell's values together
std::vector<double> plane_values(const PlaneCells& c, int64_t n, int ncomp, int bytes) {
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
}  // namespace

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

std::vector<std::string> shown_components(const OutputSet& o, const std::string& name) {
    const FieldFile* f = name == "caustic_class" ? o.file(name) : nullptr;
    if (!f) return components(name, o.ncomp(name), o.dim);
    static std::mutex m;
    static std::map<std::string, int64_t> known;         // the flags of a file as it is now
    const std::string key = file_identity(f->path).value_or("");
    std::lock_guard<std::mutex> l(m);
    auto it = known.find(key);
    if (it == known.end()) {
        int64_t flags = 0;
        try {            // (asked for on the window's thread: a stretch in the box's middle, read once for a file, remembered)
            flags = std::llround(remembered_value(f->path, "class-flags", [&]() -> std::optional<double> {
                const int64_t plane = o.n * o.n * f->ncomp, planes = o.dim == 2 ? 1 : o.n, m = std::min<int64_t>(plane, 1 << 20);
                if (const auto now = cube_key(f->path)) check_size(f->path, *now, planes * plane * o.bytes);
                const std::vector<char> b = read_bytes(f->path, (planes / 2 * plane + (plane - m) / 2) * o.bytes, m * o.bytes);
                int64_t all = 0;
                for (int64_t i = 0; i < m; i++)
                    if (const double v = value_at(b.data(), i, o.bytes); std::isfinite(v)) all |= std::llround(v);
                return double(all);
            }, false).value_or(0));
        } catch (const Cancelled&) {
            throw;
        } catch (const std::exception&) {                // (the map says so)
        }
        it = known.emplace(key, flags).first;
    }
    std::vector<std::string> out{"class"};
    if (it->second & 64) out.push_back("umbilic");
    if (it->second & 128) out.push_back("cusp");
    if (it->second & 256) out.push_back("swallowtail");
    return out;
}

std::vector<std::string> map_components(const OutputSet& o, const std::string& name) {
    auto out = shown_components(o, name);
    if (shows_vectors(name, o.ncomp(name), o.dim)) out.insert(out.begin(), kVectors);
    return out;
}

std::vector<double> component_values(const OutputSet& o, const std::string& name, const std::vector<double>& arr_in,
                                     int64_t cells, const std::string& component_in) {
    if (name == "caustic_class" && is_class_part(component_in)) {
        std::vector<double> out(static_cast<size_t>(cells));
#pragma omp parallel for schedule(static) if (cells >= 65536)
        for (int64_t i = 0; i < cells; i++) out[size_t(i)] = class_part(arr_in[size_t(i)], component_in);
        return out;
    }
    const int nc = o.ncomp(name);
    std::vector<double> curl;                // (a copy only where the values change: the curl's)
    const std::vector<double>& arr = is_curl_field(name) ? (curl = arr_in) : arr_in;
    if (is_curl_field(name)) {          // [W_xy, W_xz, W_yz] = [-w_z, w_y, -w_x] / 2 -> the curl w
        std::vector<double>& arr = curl;
        if (nc == 1) {
            for (double& v : arr) v = -2.0 * v;
        } else {
#pragma omp parallel for schedule(static) if (cells >= 65536)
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
        const ComponentRule rule = component_rule(name, nc, o.dim, component_in);
        if (rule.kind == ComponentRule::Kind::norm) {
#pragma omp parallel for schedule(static) if (cells >= 65536)
            for (int64_t i = 0; i < cells; i++) {
                double acc = 0.0;
                for (int c = 0; c < nc; c++) {
                    const double x = arr[size_t(i * nc + c)];
                    acc += x * x;
                }
                out[size_t(i)] = std::sqrt(acc);
            }
        } else if (rule.kind == ComponentRule::Kind::magnitude) {
#pragma omp parallel for schedule(static) if (cells >= 65536)
            for (int64_t i = 0; i < cells; i++) out[size_t(i)] = shear_magnitude(&arr[size_t(i * nc)], nc);
        } else if (rule.kind == ComponentRule::Kind::trace) {
            const int d = rule.at;
#pragma omp parallel for schedule(static) if (cells >= 65536)
            for (int64_t i = 0; i < cells; i++) {
                double s = 0.0;                 // Python's sum(): 0 + the first, then the rest
                for (int c = 0; c < d; c++) s += arr[size_t(i * nc + c * d + c)];
                out[size_t(i)] = s;
            }
        } else {
            const int idx = rule.at;
#pragma omp parallel for schedule(static) if (cells >= 65536)
            for (int64_t i = 0; i < cells; i++) out[size_t(i)] = arr[size_t(i * nc + idx)];
        }
    } else {
        out = arr;
        out.resize(size_t(cells));
    }
    const double f = o.velocity_factor(name);
    if (f != 1.0) {                      // (times one: the same value)
#pragma omp parallel for schedule(static) if (cells >= 65536)
        for (int64_t i = 0; i < cells; i++) out[size_t(i)] *= f;
    }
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
    const size_t cells = size_t(o.n * o.n);
    std::vector<double> out(cells, 0.0);
    const float tol = 1e-3f;                    // dtfelib.io.STREAM_TOL, compared in float32
#pragma omp parallel for schedule(static) if (cells >= 65536)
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
    std::vector<RawDoubles> normal, plane;
};
template <class T>
GradPass gradient_pass(const OutputSet& o, const FieldFile* vf, const std::vector<PlaneAt>& at,
                       const std::vector<std::vector<double>>& w) {
    const int64_t n = o.n, row = n * 3, layer = n * row, K = int64_t(at.size());
    constexpr int64_t bytes = sizeof(T);
    GradPass gp;
    for (int64_t k = 0; k < K; k++)                      // (set to zero where the first sums go in)
        gp.normal.emplace_back(static_cast<size_t>(n * n * 3)), gp.plane.emplace_back(static_cast<size_t>(n * n * 3));
    std::array<std::vector<int64_t>, 3> by;             // the planes normal to each axis (their places in 'at')
    for (int64_t k = 0; k < K; k++) by[size_t(at[size_t(k)].axis)].push_back(k);
    const MfPass* pass = t_pass;                         // (follow_pass_qos in the loops)
    const GivenUp given_up;                              // (asked in the loops too: what is summed is then not used)
    auto sum_slab = [&](const char* base, int64_t s, int64_t e) {
        auto val = [&](int64_t i, int64_t t) {          // value t of x-layer i (s <= i < e)
            T x;
            std::memcpy(&x, base + ((i - s) * layer + t) * bytes, bytes);
            return double(x);
        };
        // the weights and the sums of the planes 'ks', from row 'first' and value 't0' on
        struct Lines {
            std::vector<const double*> w;
            std::vector<double*> out;
        };
        auto lines_of = [&](const std::vector<int64_t>& ks, int64_t first, int64_t t0) {
            Lines L;
            for (int64_t k : ks) L.w.push_back(w[size_t(k)].data() + first), L.out.push_back(gp.normal[size_t(k)].data() + t0);
            return L;
        };
        // out[t] += sum over the rows r of w[r] v[from + r stride + t], t < count
        auto line_sums = [&](const char* b, int64_t from, int64_t stride, int64_t rows, int64_t count, const Lines& L) {
            if constexpr (sizeof(T) == sizeof(float)) {
                add_line_sums(reinterpret_cast<const float*>(b) + from, stride, rows, count, L.w.data(), L.out.data(),
                              int(L.w.size()));
            } else {
                for (int64_t r = 0; r < rows; r++)
                    for (size_t q = 0; q < L.w.size(); q++)
                        for (int64_t t = 0; t < count; t++) {
                            T x;
                            std::memcpy(&x, b + (from + r * stride + t) * bytes, bytes);
                            L.out[q][t] += L.w[q][r] * double(x);
                        }
            }
        };
        if (!by[0].empty()) {                           // normal[t] += w[i] v[i, t], i in order
            // a chunk of the layer at a time, every layer of the slab summed into it (line_sums.h)
            constexpr int64_t kChunk = 2048;
            const int64_t chunks = (layer + kChunk - 1) / kChunk;
#pragma omp parallel for schedule(static)
            for (int64_t ch = 0; ch < chunks; ch++) {
                follow_pass_qos(pass);
                if (given_up()) continue;
                const int64_t t0 = ch * kChunk, m = std::min(layer, t0 + kChunk) - t0;
                const Lines L = lines_of(by[0], s, t0);
                if (s == 0)
                    for (double* to : L.out) std::fill_n(to, m, 0.0);
                line_sums(base, t0, layer, e - s, m, L);
                for (int64_t k : by[0])
                    if (const int64_t i = at[size_t(k)].index; i >= s && i < e)
                        for (int64_t t = t0; t < t0 + m; t++) gp.plane[size_t(k)][size_t(t)] = val(i, t);
            }
        }
        if (!by[1].empty()) {                           // normal[i, l, c] += v[i, j, l, c] w[j], j in order
            // (a chunk of the rows at a time: a slab may have fewer layers than there are cores)
            constexpr int64_t kChunk = 1024;
            const int64_t chunks = (row + kChunk - 1) / kChunk;
#pragma omp parallel for collapse(2) schedule(static)
            for (int64_t i = s; i < e; i++)
                for (int64_t ch = 0; ch < chunks; ch++) {
                    follow_pass_qos(pass);
                    if (given_up()) continue;
                    const int64_t t0 = ch * kChunk, m = std::min(row, t0 + kChunk) - t0;
                    const Lines L = lines_of(by[1], 0, i * row + t0);
                    for (double* to : L.out) std::fill_n(to, m, 0.0);
                    line_sums(base, (i - s) * layer + t0, row, n, m, L);
                    for (int64_t k : by[1])
                        for (int64_t t = t0; t < t0 + m; t++)
                            gp.plane[size_t(k)][size_t(i * row + t)] = val(i, at[size_t(k)].index * row + t);
                }
        }
        if (!by[2].empty()) {                           // normal[i, j, c] = sum over l of v[i, j, l, c] w[l]
#pragma omp parallel
            {
                Lines L = lines_of(by[2], 0, 0);
#pragma omp for collapse(2) schedule(static)
                for (int64_t i = s; i < e; i++)
                    for (int64_t j = 0; j < n; j++) {
                        if (j % 64 == 0) follow_pass_qos(pass);
                        if (given_up()) continue;
                        for (size_t q = 0; q < by[2].size(); q++)
                            L.out[q] = gp.normal[size_t(by[2][q])].data() + (i * n + j) * 3;
                        if constexpr (sizeof(T) == sizeof(float)) {
                            dot_line_sums(reinterpret_cast<const float*>(base) + (i - s) * layer + j * row, n, L.w.data(),
                                          L.out.data(), int(L.w.size()));
                        } else {
                            for (size_t q = 0; q < L.w.size(); q++)
                                for (int c = 0; c < 3; c++) {
                                    double sum = 0.0;
                                    for (int64_t l = 0; l < n; l++) sum += val(i, j * row + l * 3 + c) * L.w[q][l];
                                    L.out[q][c] = sum;
                                }
                        }
                        for (int64_t k : by[2])
                            for (int c = 0; c < 3; c++)
                                gp.plane[size_t(k)][size_t((i * n + j) * 3 + c)] =
                                    val(i, j * row + at[size_t(k)].index * 3 + c);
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
            given_up.check();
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
        given_up.check();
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
std::vector<RawDoubles> compute_gradient_planes(const OutputSet& o, const FieldFile* vf, const std::vector<PlaneAt>& at) {
    const int64_t n = o.n;
    for (const PlaneAt& p : at)
        if (p.axis < 0 || p.axis > 2 || p.index < 0 || p.index >= n)
            throw std::runtime_error("plane " + std::to_string(p.index) + " along axis " + std::to_string(p.axis) +
                                     " is outside the " + std::to_string(n) + "³ grid");
    read_copy(o, *vf);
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
                const CachesLock l;
                cube = find_cube_locked(*ck);
            }
        } else {
            await_cube_load(vf->path);              // (a load of this grid running: its cube, not a second read)
            cube = cached_cube(vf->path, n * layer, std::nullopt);
        }
        // work ahead of the user lets a map being made read first, as gradient_pass does (read runs on the GPU's thread,
        // for this one: its marks, and the flag that gives the pass up)
        const bool background = t_background > 0;
        const AheadOf me = ahead_here();
        const GivenUp given_up;
        const auto in = cube ? nullptr : std::make_unique<ReadFd>(vf->path);
        auto pause_left = std::chrono::steady_clock::duration(std::chrono::seconds(30));
        std::atomic<bool> paused{false};
        auto read = [&](int64_t s, int64_t e, char* out) {     // in 4 parts side by side, as gradient_pass reads
            if (background) yield_to_maps(nullptr, pause_left, paused, me, given_up);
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
        std::vector<std::vector<double>> normal, plane;
        made = g->sums(key, cube ? cube->data() : nullptr, n, read, axes, idx, w, normal, plane, given_up);
        given_up.check();
        if (made)
            for (size_t q = 0; q < at.size(); q++)
                gp.normal.emplace_back(normal[q].begin(), normal[q].end()), gp.plane.emplace_back(plane[q].begin(), plane[q].end());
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
    const MfPass* pass = t_pass;
    const GivenUp given_up;
#pragma omp parallel
    follow_pass_qos(pass);                              // (a boost asked during the sums, taken before the planes')
    const int64_t K = int64_t(at.size());
    std::vector<RawDoubles> out(static_cast<size_t>(K));
    std::exception_ptr err;
    // several planes side by side, each on a thread; a few of them one after another, each on all
#pragma omp parallel for schedule(dynamic, 1) if (2 * K >= omp_get_max_threads())
    for (int64_t q = 0; q < K; q++) {
        try {
            const int axis = at[size_t(q)].axis;
            int rest[2], r = 0;
            for (int a = 0; a < 3; a++)
                if (a != axis) rest[r++] = a;
            RawDoubles g(static_cast<size_t>(n * n * 9));
            const RawDoubles &normal = gp.normal[size_t(q)], &plane = gp.plane[size_t(q)];
#pragma omp parallel for schedule(static)
            for (int64_t p = 0; p < n * n; p++)
                for (int a = 0; a < 3; a++) g[size_t(p * 9 + a * 3 + axis)] = normal[size_t(p * 3 + a)];
            if (given_up()) continue;
            for (int pa = 0; pa < 2; pa++) spectral_derivative(plane.data(), n, pa, box, g.data() + rest[pa], 9, 3, given_up);
            RawDoubles().swap(gp.normal[size_t(q)]);
            RawDoubles().swap(gp.plane[size_t(q)]);
            out[size_t(q)] = std::move(g);
        } catch (...) {
#pragma omp critical(lamina_gradient_planes)
            if (!err) err = std::current_exception();
        }
    }
    if (err) std::rethrow_exception(err);
    given_up.check();
    return out;
}
}  // namespace

namespace {
// mean_field_gradient_plane for several planes: the kept ones as kept (either store), the rest found in one pass and
// kept, each in its store: a map's planes within the largest of kMfPlaneBytes, two planes and a quarter of the cube
// budget (room for the planes made ahead while scrolling), the colour range's while all of a pass's fit a quarter of the cube budget (else none: a range that
// cannot be kept whole would need its pass again anyway)
std::vector<Gradient> gradient_planes(const OutputSet& o, const std::vector<PlaneAt>& at) {
    const FieldFile* vf = o.file("velocity");
    if (!vf) throw std::runtime_error("no velocity grid");
    const auto key = cube_key(vf->path);
    if (!key) throw std::runtime_error(unread(vf->path));
    as_listed(vf->path, key->size, o.n * o.n * o.n * vf->ncomp * o.bytes);
    std::vector<Gradient> out(at.size());
    std::vector<PlaneAt> missing;
    std::vector<std::pair<size_t, std::shared_ptr<MfPass>>> waits;     // (plane asked for, the pass finding it)
    auto mine = std::make_shared<MfPass>();
    {
        const CachesLock l;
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
        for (const auto& wait : waits) wait.second->waiting.fetch_add(1);
        if (!missing.empty()) g_mf_passes.push_back(mine);
    }
    struct Waiting {                                     // (however this thread leaves)
        std::vector<std::pair<size_t, std::shared_ptr<MfPass>>>& on;
        ~Waiting() {
            for (const auto& wait : on) wait.second->waiting.fetch_sub(1);
        }
    } const waiting{waits};
    if (!missing.empty()) {
        std::vector<RawDoubles> found;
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
            const CachesLock l;
            mine->done = mine->failed = true;
            g_mf_passes.remove(mine);
            g_mf_cv.notify_all();
            throw;
        }
        const CachesLock l;
        for (auto* store : {&g_mf, &g_mf_range})
            store->remove_if([&](const auto& e) { return e.first.key.path == key->path && !(e.first.key == *key); });
        const int64_t nb = int64_t(o.n * o.n * 9 * int64_t(sizeof(double)));
        int64_t ranged = 0;
        for (const PlaneAt& p : missing) ranged += p.range ? nb : 0;
        const bool keep_range = ranged <= budget_now() / 4;
        for (size_t m = 0; m < missing.size(); m++) {
            auto g = std::make_shared<const RawDoubles>(std::move(found[m]));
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
        for (auto& wait : waits) {
            const auto q = wait.first;
            const auto& p = wait.second;
            if ((t_background == 0 || t_urgent > 0) && p->background && !p->boost.exchange(true)) {   // (its maker speeds up)
                static const bool times = std::getenv("LAMINA_RANGE_TIMES") != nullptr;
                if (times) std::fprintf(stderr, "range: a pass ahead asked to boost (a %s waits on it)\n", t_urgent ? "range" : "map");
            }
            wait_here(g_mf_cv, l, [&] { return p->done; });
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
    for (const auto& p : gradient_planes(o, at)) out.emplace_back(p->begin(), p->end());
    return out;
}

std::vector<double> mean_field_gradient_plane(const OutputSet& o, int axis, int64_t index) {
    const Gradient g = gradient_planes(o, {PlaneAt{axis, index, false}})[0];
    return {g->begin(), g->end()};
}

namespace {
std::vector<double> values_from_gradient(const double* g, int64_t cells, const std::string& name, int bytes) {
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
        const double* gi = g + i * 9;
        for (int c = 0; c < nc; c++) {
            double s = 0.0;
            for (int t = start[size_t(c)]; t < start[size_t(c) + 1]; t++) s = s + coef[size_t(t)] * gi[off[size_t(t)]];
            out[size_t(i * nc + c)] = to_real(s, bytes);
        }
    }
    return out;
}
}  // namespace
std::vector<double> mean_field_from_gradient(const std::vector<double>& g, int64_t cells, const std::string& name,
                                             int bytes) {
    return values_from_gradient(g.data(), cells, name, bytes);
}

namespace {
// the grid 'lamina meanfield' wrote of a mean-field derivative, when it did
std::optional<FieldFile> written_mean_field(const OutputSet& o, const std::string& name) {
    const std::string path = o.mean_field_file(name);
    if (path.empty()) return std::nullopt;
    return FieldFile{name, path, ncomp_of(name, 3), o.file("velocity")->averaged};
}

// how many planes of a grid file are read at a time: 256 MB of them, and 16 at most
size_t planes_at_once(const OutputSet& o, const FieldFile& f) {
    return size_t(std::clamp<int64_t>((int64_t(256) << 20) / (o.n * o.n * f.ncomp * o.bytes), 1, 16));
}

// a mean-field derivative's values on a plane from its velocity gradient there
std::vector<double> mean_values(const OutputSet& o, const std::string& name, const RawDoubles& g) {
    return values_from_gradient(g.data(), o.n * o.n, name, o.bytes);
}

// ---- a mean-field derivative for every cell (derived_cube.h), kept with the component cubes (g_comp): once the
// velocity grid is in memory it costs about what a colour range's 16 planes do, and every plane, range and average of
// the map is then read off it. Its values are the planes' own: each component rounded to float32 as theirs, times the
// map's factor when read (a norm is rounded to float32 once more).
std::mutex& g_derived_lock = *new std::mutex;
std::set<std::string>& g_derived_making = *new std::set<std::string>;  // the cubes being made
std::set<std::string>& g_derived_none = *new std::set<std::string>;    // velocity grids holding values that are not finite

// what the map shows of the field (component_values' cases), as derived_cube takes it
DerivedField derived_field_of(const std::string& name, const std::string& component_in) {
    const auto terms = velgrad_terms(name);
    const int nc = int(terms.size());
    std::vector<std::pair<int, double>> all;                 // (the grid's component, its factor), in the map's order
    if (is_curl_field(name) && nc == 3) all = {{2, -2.0}, {1, 2.0}, {0, -2.0}};
    else
        for (int c = 0; c < nc; c++) all.emplace_back(c, is_curl_field(name) ? -2.0 : 1.0);
    DerivedField f;
    std::vector<int> take;
    if (nc > 1) {
        const ComponentRule rule = component_rule(name, nc, 3, component_in);
        if (rule.kind == ComponentRule::Kind::norm || rule.kind == ComponentRule::Kind::magnitude) {
            f.value = rule.kind == ComponentRule::Kind::norm ? DerivedField::Value::norm : DerivedField::Value::magnitude;
            for (int c = 0; c < nc; c++) take.push_back(c);
        } else if (rule.kind == ComponentRule::Kind::trace) {
            f.value = DerivedField::Value::sum;
            for (int c = 0; c < rule.at; c++) take.push_back(c * rule.at + c);
        } else {
            take.push_back(rule.at);
        }
    } else {
        take.push_back(0);
    }
    for (int c : take) {
        std::vector<DerivedField::Term> t;
        for (const auto& [a, b, k] : terms[size_t(all[size_t(c)].first)]) t.push_back({a, b, k});
        f.comps.push_back(std::move(t));
        f.scale.push_back(all[size_t(c)].second);
    }
    return f;
}

std::optional<std::string> derived_key(const OutputSet& o, const std::string& name, const std::string& component) {
    const FieldFile* vf = o.file("velocity");
    const auto id = vf ? file_identity(vf->path) : std::nullopt;
    if (!id) return std::nullopt;
    char box[40];
    std::snprintf(box, sizeof box, "%.17g", o.length()[0]);
    return "derived|" + *id + "|" + name + "|" + component + "|" + box;
}

// the velocity's gradient on this plane is kept (gradient_planes): any derivative's plane is a few ms from it
bool gradient_kept(const OutputSet& o, int axis, int64_t index) {
    const FieldFile* vf = o.file("velocity");
    const auto key = vf ? cube_key(vf->path) : std::nullopt;
    if (!key) return false;
    const MfKey k{*key, axis, index, o.length()[0]};
    const CachesLock l;
    for (const auto* store : {&g_mf, &g_mf_range})
        if (std::any_of(store->begin(), store->end(), [&](const auto& e) { return e.first == k; })) return true;
    return false;
}

// is the shown component of a mean-field derivative made of derivatives within the planes normal to 'axis' alone (the
// vorticity along their normal, a component of the gradient)? Those planes need the velocity on them, no pass over it
bool within_planes(const std::string& name, const std::string& component, int axis) {
    const DerivedField f = derived_field_of(name, component);
    for (const auto& terms : f.comps)
        for (const auto& t : terms)
            if (t.b == axis) return false;
    return true;
}
// ... the map's values on them
std::vector<Plane> planes_within(const OutputSet& o, const std::string& name, const std::string& component, int axis,
                                 const std::vector<int64_t>& indices) {
    const FieldFile& vf = *o.file("velocity");
    const int64_t n = o.n;
    const int rest[2] = {axis == 0 ? 1 : 0, axis == 2 ? 1 : 2};
    const GivenUp given_up;
    std::vector<Plane> out;
    const size_t group = planes_at_once(o, vf);
    for (size_t b = 0; b < indices.size(); b += group) {
        const std::vector<int64_t> part(indices.begin() + b, indices.begin() + std::min(indices.size(), b + group));
        for (const PlaneCells& c : plane_cells(o, vf, axis, part)) {
            const auto v = plane_values(c, n, 3, o.bytes);
            check_lost(vf.path, c.cube);
            RawDoubles g(static_cast<size_t>(n * n * 9));
#pragma omp parallel for schedule(static) if (n >= 128)
            for (int64_t p = 0; p < n * n; p++)
                for (int a = 0; a < 3; a++) g[size_t(p * 9 + a * 3 + axis)] = 0.0;         // (not used)
            for (int pa = 0; pa < 2; pa++)
                spectral_derivative(v.data(), n, pa, o.length()[0], g.data() + rest[pa], 9, 3, given_up);
            given_up.check();
            Plane p = make_plane(0, 0);
            p.n0 = p.n1 = n;
            p.v = component_values(o, name, mean_values(o, name, g), n * n, component);
            out.push_back(std::move(p));
        }
    }
    return out;
}

std::shared_ptr<const CompCube> kept_comp(const std::string& key) {
    const CachesLock l;
    for (auto it = g_comp.begin(); it != g_comp.end(); ++it)
        if (it->first == key) {
            g_comp.splice(g_comp.end(), g_comp, it);
            return g_comp.back().second;
        }
    return nullptr;
}

// The derivative's cube when it is kept (a map does not wait for one: its planes take a pass over the velocity grid of
// about the memory's speed). 'make': made now when it fits beside the grids kept, for work ahead of the user, whose
// planes to come are then read off it; null when it does not fit, was stopped or another thread is making it
std::shared_ptr<const CompCube> derived_values(const OutputSet& o, const std::string& name, const std::string& component,
                                               bool make = false, const std::function<bool()>& go_on = {}) {
    static const bool off = ::Env::flag("LAMINA_NO_DERIVED_CUBE");
    const FieldFile* vf = o.file("velocity");
    if (off || !vf || o.dim != 3 || !o.box || o.bytes != 4 || vf->ncomp != 3 || o.n < 16) return nullptr;
    const auto key = derived_key(o, name, component);
    if (!key) return nullptr;
    if (auto v = kept_comp(*key)) return v;
    if (!make) return nullptr;
    const int64_t n = o.n, cells = n * n * n, vb = cells * 12, bytes = cells * int64_t(sizeof(float));
    if (vb + bytes > budget_now()) return nullptr;
    const DerivedField field = derived_field_of(name, component);
    const bool user = t_background == 0 || t_urgent > 0;
    const std::string vid = file_identity(vf->path).value_or("");
    {
        std::lock_guard<std::mutex> l(g_derived_lock);
        if (g_derived_none.count(vid)) return nullptr;
    }
    static const bool times = std::getenv("LAMINA_RANGE_TIMES") != nullptr;
    // work ahead of the user keeps to the room there is; the memory: the cube, the derivatives along x of a part of
    // the box, and what is left to the other programs
    if (!user) {
        const int64_t held = cube_kept(vf->path) ? 0 : vb;
        if (cube_room() < bytes + held) return nullptr;
    }
    int64_t most = bytes;
    if (const double free_b = available_memory_bytes(); free_b > 0) {
        const double leave = std::min(kSmooth3dHeadroomGB * gb::kMemory, physical_memory_bytes() / 16);
        const double left = free_b - double(bytes) - leave - (cube_kept(vf->path) ? 0.0 : double(vb));
        if (left < double(bytes) / 4) return nullptr;
        most = std::min(most, int64_t(left));
    }
    struct Making {                                         // one thread at a time makes it
        const std::string& key;
        const bool mine;
        explicit Making(const std::string& k) : key(k), mine(take(k)) {}
        ~Making() {
            if (!mine) return;
            std::lock_guard<std::mutex> l(g_derived_lock);
            g_derived_making.erase(key);
        }
        static bool take(const std::string& k) {
            std::lock_guard<std::mutex> l(g_derived_lock);
            return g_derived_making.insert(k).second;
        }
    } const making(*key);
    if (!making.mine) return nullptr;
    await_cube_load(vf->path);                              // (a load of this grid running: its cube)
    if (go_on && !go_on()) return nullptr;
    if (!user && !cube_kept(vf->path)) return nullptr;      // (ahead of the user: no read of a whole grid, which
                                                            // could not be stopped)
    const Bytes vel = cached_cube(vf->path, vb, std::nullopt);
    if (!vel) return nullptr;
    uint64_t gen;
    {
        const CachesLock l;
        gen = g_drop_gen;
        if (const auto ck = cube_key(vf->path)) (void)find_cube_locked(*ck);     // (used now: not the one let go of)
        make_room_locked(bytes);
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto out = std::make_shared<CompCube>(static_cast<size_t>(cells));
    auto cpu_left = std::chrono::steady_clock::duration(std::chrono::seconds(4));
    bool finite = true;
    const bool ok = derived_cube(reinterpret_cast<const float*>(vel->data()), n, o.length()[0], field, most, out->data(),
                                 [&] {
                                     if (!user) yield_cpu_to_maps(cpu_left);
                                     if (go_on && !go_on()) return false;
                                     return !(g_capped || vel->lost());
                                 },
                                 &finite, cancel_flag());
    stop_if_cancelled();
    if (times)
        std::fprintf(stderr, "derived: %s %s, every cell, %d parts, %.2f s%s\n", name.c_str(), component.c_str(),
                     int(derived_cube_parts(n, field, most)),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), ok ? "" : " (stopped)");
    check_lost(vf->path, vel);
    if (!ok) {
        if (!finite) {
            std::lock_guard<std::mutex> l(g_derived_lock);
            g_derived_none.insert(vid);
        }
        return nullptr;
    }
    const CachesLock l;
    if (gen == g_drop_gen && bytes <= budget_now()) {
        make_room_locked(bytes);
        g_comp.emplace_back(*key, out);
    }
    return out;
}

// plane 'index' normal to 'axis' of n^3 values, times 'factor'
void plane_of_cube(const float* v, int64_t n, int axis, int64_t index, double factor, std::vector<double>& out) {
    if (axis < 0 || axis > 2 || index < 0 || index >= n)
        throw std::runtime_error("plane " + std::to_string(index) + " outside 0.." + std::to_string(n - 1));
    out.resize(size_t(n * n));
#pragma omp parallel for schedule(static) if (n >= 256)
    for (int64_t a = 0; a < n; a++) {
        double* to = out.data() + a * n;
        if (axis == 2) {
            const float* from = v + a * n * n + index;
            for (int64_t b = 0; b < n; b++) to[b] = double(from[b * n]) * factor;
        } else {
            const float* from = v + (axis == 0 ? index * n + a : a * n + index) * n;
            for (int64_t b = 0; b < n; b++) to[b] = double(from[b]) * factor;
        }
    }
}

// the grid file whose cells a map shows: the field as stored, or the mean-field derivative as written; none for one
// found from the velocity
std::optional<FieldFile> source_file(const OutputSet& o, const std::string& name, const std::string& gradient) {
    if (o.from_velocity(name, gradient)) return written_mean_field(o, name);
    const FieldFile* f = o.file(name);
    if (!f) throw std::runtime_error("no " + name + " grid");
    return *f;
}

}  // namespace

bool prefetch_derived(const OutputSet& o, const std::string& name, const std::string& component,
                      const std::string& gradient, const std::function<bool()>& go_on) {
    return o.dim == 3 && o.computes_mean_field(name, gradient) && derived_values(o, name, component, true, go_on) != nullptr;
}

bool derived_kept(const OutputSet& o, const std::string& name, const std::string& component, const std::string& gradient) {
    if (o.dim != 3 || !o.computes_mean_field(name, gradient)) return false;
    const auto key = derived_key(o, name, component);
    return key && kept_comp(*key) != nullptr;
}

namespace {
// The map's values of float32 cells as a grid file holds them, a plane's row at a time: component_values' numbers, with
// no plane of doubles made first
struct CellRule {
    int64_t n = 0;
    int ncomp = 1, at = 0;                       // the values a cell, the one shown
    bool norm = false, magnitude = false;        // ... or the length of all of them, the shear tensor's magnitude
    double factor = 1.0;
    // nullopt: values that component_values makes in another way (a curl, a trace, the parts of a class, doubles)
    static std::optional<CellRule> of(const OutputSet& o, const std::string& name, const std::string& component, int ncomp) {
        if (o.dim != 3 || o.bytes != 4 || is_curl_field(name) || is_class_part(component)) return std::nullopt;
        CellRule c;
        c.n = o.n;
        c.ncomp = ncomp;
        if (ncomp > 1) {
            const ComponentRule rule = component_rule(name, ncomp, 3, component);
            if (rule.kind == ComponentRule::Kind::trace) return std::nullopt;
            c.norm = rule.kind == ComponentRule::Kind::norm;
            c.magnitude = rule.kind == ComponentRule::Kind::magnitude;
            c.at = rule.at;
        }
        c.factor = o.velocity_factor(name);
        return c;
    }
    // the n cells from 'p' on, 'step' values from one to the next
    void row(const float* p, int64_t step, double* out) const {
        const double f = factor;
        if (norm) {
            for (int64_t c = 0; c < n; c++, p += step) {
                double acc = 0.0;
                for (int q = 0; q < ncomp; q++) acc += double(p[q]) * double(p[q]);
                out[c] = std::sqrt(acc) * f;
            }
        } else if (magnitude) {
            for (int64_t c = 0; c < n; c++, p += step) out[c] = shear_magnitude(p, ncomp) * f;
        } else if (step == 1) {
            for (int64_t c = 0; c < n; c++) out[c] = double(p[c]) * f;
        } else {
            for (int64_t c = 0; c < n; c++) out[c] = double(p[c * step + at]) * f;
        }
    }
    void row(const PlaneCells& c, int64_t r, double* out) const {
        row(reinterpret_cast<const float*>(c.at + r * c.row), c.step / int64_t(sizeof(float)), out);
    }
};
// ... of a grid kept in memory: the averages over many planes need no plane of doubles each
struct CellValues {
    Bytes cube;                                  // a grid as stored,
    std::shared_ptr<const CompCube> comp;        // ... or the map's own values
    const float* v = nullptr;
    CellRule rule;
    // row r of the plane 'index' normal to 'axis'
    void row(int axis, int64_t index, int64_t r, double* out) const {
        const int64_t n = rule.n;
        const int64_t cell = axis == 0 ? (index * n + r) * n : axis == 1 ? (r * n + index) * n : r * n * n + index;
        rule.row(v + cell * rule.ncomp, (axis == 2 ? n : 1) * rule.ncomp, out);
    }
};
// (a field stored in float32 whose grid is kept)
std::optional<CellValues> plain_values(const OutputSet& o, const std::string& name, const std::string& component,
                                       const std::string& gradient) {
    if (o.dim != 3 || o.bytes != 4 || name == "caustic" || o.from_velocity(name, gradient)) return std::nullopt;
    const FieldFile* f = o.file(name);
    if (!f || !cube_kept(f->path)) return std::nullopt;
    const auto rule = CellRule::of(o, name, component, f->ncomp);
    if (!rule) return std::nullopt;
    CellValues c;
    c.rule = *rule;
    c.cube = cached_cube(f->path, o.n * o.n * o.n * f->ncomp * o.bytes, std::nullopt);
    if (!c.cube) return std::nullopt;
    c.v = reinterpret_cast<const float*>(c.cube->data());
    return c;
}

// the map's values of a plane of a grid file
std::vector<double> values_of(const OutputSet& o, const std::string& name, const std::string& component, const FieldFile& f,
                              const PlaneCells& c) {
    const int64_t n = o.n;
    const auto rule = CellRule::of(o, name, component, f.ncomp);
    if (!rule) {
        auto out = component_values(o, name, plane_values(c, n, f.ncomp, o.bytes), n * n, component);
        check_lost(f.path, c.cube);
        return out;
    }
    std::vector<double> out(static_cast<size_t>(n * n));
    const GivenUp given_up;
#pragma omp parallel for schedule(static) if (n >= 256)
    for (int64_t r = 0; r < n; r++)
        if (!given_up()) rule->row(c, r, out.data() + r * n);        // (a z-plane of a mapped grid touches every page of it)
    given_up.check();
    check_lost(f.path, c.cube);
    return out;
}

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
            plane_of_cube(cc->data(), n, axis, index, 1.0, p.v);
            return p;
        }
    }
    if (o.dim == 3 && index >= 0 && index < n && o.computes_mean_field(name, gradient))
        if (const auto dc = derived_values(o, name, component)) {
            plane_of_cube(dc->data(), n, axis, index, o.velocity_factor(name), p.v);
            return p;
        }
    if (const auto f = source_file(o, name, gradient)) {
        p.v = o.dim == 3 ? values_of(o, name, component, *f, plane_cells(o, *f, axis, {index})[0])
                         : component_values(o, name, raw_plane(o, *f, axis, index), n * n, component);
        return p;
    }
    if (o.computes_mean_field(name, gradient) && within_planes(name, component, axis) && !gradient_kept(o, axis, index))
        return std::move(planes_within(o, name, component, axis, {index})[0]);
    const auto gp = gradient_planes(o, {PlaneAt{axis, index, false}})[0];      // (shared, not copied: 9 n^2 doubles)
    p.v = component_values(o, name, mean_values(o, name, *gp), n * n, component);
    return p;
}

// a stored grid's file a slice of it is kept by (g_recent); none: not a stored grid's, or not as it was listed
std::optional<CubeKey> recent_key(const OutputSet& o, const std::string& name, int64_t index, const std::string& gradient) {
    const FieldFile* f = o.dim == 3 && name != "caustic" && !o.from_velocity(name, gradient) ? o.file(name) : nullptr;
    const auto key = f ? cube_key(f->path) : std::nullopt;
    const int64_t listed = f ? o.n * o.n * o.n * f->ncomp * o.bytes : 0;
    if (key) as_listed(f->path, key->size, listed);
    return key && key->size == listed && index >= 0 && index < o.n ? key : std::nullopt;
}
Doubles recent_plane(const CubeKey& key, const std::string& name, const std::string& component, int axis, int64_t index) {
    const CachesLock l;
    for (auto it = g_recent.begin(); it != g_recent.end(); ++it)
        if (it->axis == axis && it->index == index && it->name == name && it->component == component && it->key == key) {
            g_recent.splice(g_recent.end(), g_recent, it);
            return g_recent.back().v;
        }
    return nullptr;
}
void keep_recent(const CubeKey& key, const std::string& name, const std::string& component, int axis, int64_t index,
                 const std::vector<double>& plane) {
    if (t_passing) return;
    auto v = std::make_shared<const std::vector<double>>(plane);
    const CachesLock l;
    g_recent.remove_if([&](const RecentPlane& r) {
        return r.key.path == key.path && (!(r.key == key) || (r.axis == axis && r.index == index && r.name == name && r.component == component));
    });
    g_recent.push_back(RecentPlane{key, name, component, axis, index, std::move(v)});
    int64_t used = 0;
    for (const auto& r : g_recent) used += int64_t(r.v->size() * sizeof(double));
    while (g_recent.size() > 1 && used > recent_budget()) {
        used -= int64_t(g_recent.front().v->size() * sizeof(double));
        g_recent.pop_front();
    }
}

// two components of one slice, off one reading of it
std::array<Plane, 2> two_slices(const OutputSet& o, const std::string& name, int axis, int64_t index,
                                const std::array<std::string, 2>& components, const std::string& gradient) {
    const int64_t n = o.n;
    const auto key = recent_key(o, name, index, gradient);
    std::array<Plane, 2> out{make_plane(0, 0), make_plane(0, 0)};
    Doubles kept[2];
    if (key)
        for (int j : {0, 1}) kept[j] = recent_plane(*key, name, components[size_t(j)], axis, index);
    std::optional<FieldFile> file;
    PlaneCells cells;                               // of a 3D grid file, else
    std::vector<double> src;                        // ... the values a cell as doubles
    if (!kept[0] || !kept[1]) {
        file = source_file(o, name, gradient);
        if (file && o.dim == 3) cells = plane_cells(o, *file, axis, {index})[0];
        else if (file) src = raw_plane(o, *file, axis, index);
        else src = mean_values(o, name, *gradient_planes(o, {PlaneAt{axis, index, false}})[0]);
    }
    for (int j : {0, 1}) {
        Plane& p = out[size_t(j)];
        const std::string& component = components[size_t(j)];
        p.n0 = p.n1 = n;
        p.v = kept[j]    ? *kept[j]
              : cells.at ? values_of(o, name, component, *file, cells)
                         : component_values(o, name, src, n * n, component);
        if (key && !kept[j]) keep_recent(*key, name, components[size_t(j)], axis, index, p.v);
    }
    return out;
}
}  // namespace

PlanesPassing::PlanesPassing() : before_(t_passing) { t_passing = true; }
PlanesPassing::~PlanesPassing() { t_passing = before_; }

Plane slice(const OutputSet& o, const std::string& name, int axis, std::optional<int64_t> index_in,
            const std::string& component, const std::string& gradient) {
    const int64_t index = index_in ? *index_in : o.n / 2;
    const auto key = recent_key(o, name, index, gradient);
    if (!key) return make_slice(o, name, axis, index_in, component, gradient);
    if (const auto v = recent_plane(*key, name, component, axis, index)) {
        Plane p = make_plane(o.n, o.n);
        p.v = *v;
        return p;
    }
    Plane p = make_slice(o, name, axis, index_in, component, gradient);
    keep_recent(*key, name, component, axis, index, p.v);
    return p;
}

namespace {
// slices() of a stored 3D grid, read many at a time; a range's planes are kept nowhere, so that they never push the
// planes shown lately out ('also' is one of those). false: not such a grid, or its values are in memory whole
bool stored_planes(const OutputSet& o, const std::string& name, int axis, const std::vector<int64_t>& indices,
                   const std::string& component, const std::string& gradient, bool range,
                   std::optional<std::pair<int, int64_t>> also, std::vector<Plane>& out) {
    if (o.dim != 3 || (name == "caustic" && fold_exact(o)) || (o.from_velocity(name, gradient) && !written_mean_field(o, name)))
        return false;
    if (!o.from_velocity(name, gradient) && component_cube(o, name, component, axis == 2)) return false;
    const auto f = source_file(o, name, gradient);
    std::vector<int64_t> want = indices;
    if (also && also->first == axis) want.push_back(also->second);
    out.assign(indices.size(), Plane{});
    std::vector<size_t> missing;
    std::vector<std::optional<CubeKey>> keys;           // (the files as they were before the read)
    for (size_t k = 0; k < want.size(); k++) {
        const auto key = recent_key(o, name, want[k], gradient);
        const auto v = key ? recent_plane(*key, name, component, axis, want[k]) : nullptr;
        if (!v) missing.push_back(k), keys.push_back(key);
        else if (k < indices.size()) out[k] = make_plane(0, 0), out[k].n0 = out[k].n1 = o.n, out[k].v = *v;
    }
    const size_t group = planes_at_once(o, *f);
    for (size_t b = 0; b < missing.size(); b += group) {
        std::vector<int64_t> part;
        for (size_t k = b; k < std::min(missing.size(), b + group); k++) part.push_back(want[missing[k]]);
        const auto cells = plane_cells(o, *f, axis, part);
        for (size_t k = 0; k < part.size(); k++) {
            const size_t at = missing[b + k];
            Plane p = make_plane(0, 0);
            p.n0 = p.n1 = o.n;
            p.v = values_of(o, name, component, *f, cells[k]);
            if (const auto& key = keys[b + k]; key && (!range || at >= indices.size()))
                keep_recent(*key, name, component, axis, part[k], p.v);
            if (at < indices.size()) out[at] = std::move(p);
        }
    }
    if (also && also->first != axis) (void)slice(o, name, also->first, also->second, component, gradient);
    return true;
}
}  // namespace

std::vector<Plane> slices(const OutputSet& o, const std::string& name, int axis, const std::vector<int64_t>& indices,
                          const std::string& component, const std::string& gradient, bool range,
                          std::optional<std::pair<int, int64_t>> also) {
    std::vector<Plane> out;
    const bool batch = (indices.size() > 1 || also) && o.dim == 3 && o.box && o.from_velocity(name, gradient) &&
                       o.file("velocity") && !written_mean_field(o, name);
    // (a mean-field derivative's planes off its cube, when it is kept)
    if (!batch || derived_values(o, name, component)) {
        if (indices.size() + (also ? 1 : 0) < 2 || !stored_planes(o, name, axis, indices, component, gradient, range, also, out))
            for (int64_t i : indices) out.push_back(slice(o, name, axis, i, component, gradient));
        return out;
    }
    if (within_planes(name, component, axis) && (!also || within_planes(name, component, also->first)) &&
        std::any_of(indices.begin(), indices.end(), [&](int64_t i) { return !gradient_kept(o, axis, i); }))
        return planes_within(o, name, component, axis, indices);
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
            stop_if_cancelled();
            Plane p = make_plane(n, n);
            p.v = component_values(o, name, mean_values(o, name, *g[q]), n * n, component);
            g[q].reset();
            out.push_back(std::move(p));
        }
    }
    return out;
}

namespace {
Smooth smoothed3d(const OutputSet& o, const std::string& name, const std::string& component, double sigma);
}

Plane map_plane(const OutputSet& o, const std::string& name, int axis, int64_t index, const std::string& component,
                const std::string& gradient, double smooth_sigma, bool smooth3d, std::optional<bool> wrap) {
    if (smooth3d && smooth_sigma > 0 && smooth3d_kind(o, name, gradient).empty()) {
        if (!smoothed3d_kept(o, name, component, smooth_sigma)) {
            const std::string why = smooth3d_why(o, name, gradient, false, smooth_sigma);
            if (!why.empty())
                throw Smooth3DRefused("Not smoothed in 3D: " + why + ". Untick 3D.");
        }
        const int64_t n = o.n;
        if (axis < 0 || axis > 2 || index < 0 || index >= n)
            throw std::runtime_error("plane " + std::to_string(index) + " outside 0.." + std::to_string(n - 1));
        const Smooth cube = smoothed3d(o, name, component, smooth_sigma);
        Plane p = make_plane(n, n);
        if (cube->none) std::fill(p.v.begin(), p.v.end(), std::numeric_limits<double>::quiet_NaN());
        else if (cube->half) cube->half->plane(axis, index, p.v);
        else plane_of_cube(cube->full.data(), n, axis, index, 1.0, p.v);
        return p;
    }
    Plane p = slice(o, name, axis, index, component, gradient);
    smooth(p, smooth_sigma, wrap.value_or(o.wraps()));
    return p;
}

std::string average_why_not(const std::string& name) {
    if (name == "caustic" || name == "caustic_class" || name == "hidden_streams" || is_class_field(name))
        return "one plane only";
    return "";
}

std::string weight_of(const OutputSet& o, const std::string& name) {
    const std::string by = name == "velocity" || name == "velocity_rho"                ? "density"
                         : name == "gas_temperature" || name == "gas_metallicity" ? "gas_density" : "";
    return !by.empty() && o.has(by) ? by : "";
}

bool mass_weighted(const OutputSet& o, const std::string& name) { return !weight_of(o, name).empty(); }

namespace {
// ... of any field, kept in memory in one form or another (slice()'s order of choice). 'wait': for a load of the map's
// values that runs, as a z-plane does
std::optional<CellValues> cell_values(const OutputSet& o, const std::string& name, const std::string& component,
                                      const std::string& gradient, bool wait) {
    if (o.dim != 3 || o.bytes != 4 || name == "caustic") return std::nullopt;
    CellValues c;
    c.rule.n = o.n;
    if (o.from_velocity(name, gradient)) {
        if (!o.computes_mean_field(name, gradient)) return std::nullopt;
        c.comp = derived_values(o, name, component);
        c.rule.factor = o.velocity_factor(name);
    } else {
        c.comp = component_cube(o, name, component, wait);
        if (!c.comp) return plain_values(o, name, component, gradient);
    }
    if (!c.comp) return std::nullopt;
    c.v = c.comp->data();
    return c;
}

// a stored float32 grid that is not in memory, whose planes a slab reads many at a time; nullopt: another kind of field
struct SlabCells {
    FieldFile f;
    CellRule rule;
    static std::optional<SlabCells> of(const OutputSet& o, const std::string& name, const std::string& component,
                                       const std::string& gradient) {
        if (o.dim != 3 || name == "caustic" || (o.from_velocity(name, gradient) && !written_mean_field(o, name))) return std::nullopt;
        const auto f = source_file(o, name, gradient);
        const auto rule = CellRule::of(o, name, component, f->ncomp);
        return rule ? std::make_optional(SlabCells{*f, *rule}) : std::nullopt;
    }
};

// planes i0 .. i0+k-1 (mod n) and f x f blocks, by volume. (Every block's cells are added in the order of the planes,
// their rows and their columns, whatever the threads)
Plane volume_average(const OutputSet& o, const std::string& name, int axis, int64_t i0, int64_t k, int64_t f,
                     const std::string& component, const std::string& gradient) {
    const int64_t n = o.n, m = n / f;
    Plane out = make_plane(m, m);
    const GivenUp given_up;
    // 'planes' planes added: row r of the t-th
    auto add = [&](int64_t planes, const auto& row_of) {
#pragma omp parallel if (planes * n * n >= 65536)
        {
            std::vector<double> buf(static_cast<size_t>(n));
#pragma omp for schedule(static)
            for (int64_t b = 0; b < m; b++) {
                double* to = out.v.data() + b * m;
                for (int64_t t = 0; t < planes && !given_up(); t++)
                    for (int64_t r = b * f; r < b * f + f; r++) {
                        const double* p = row_of(t, r, buf.data());
                        if (f == 1) {
                            for (int64_t c = 0; c < n; c++) to[c] += p[c];
                        } else {
                            for (int64_t c = 0; c < m; c++) {
                                double s = to[c];
                                for (int64_t q = 0; q < f; q++) s += p[c * f + q];
                                to[c] = s;
                            }
                        }
                    }
            }
        }
        given_up.check();
    };
    auto plane_at = [&](int64_t t) { return ((i0 + t) % n + n) % n; };
    if (const auto v = cell_values(o, name, component, gradient, axis == 2)) {
        add(k, [&](int64_t t, int64_t r, double* buf) {
            v->row(axis, plane_at(t), r, buf);
            return static_cast<const double*>(buf);
        });
        if (v->cube) check_lost(o.file(name)->path, v->cube);
    } else if (const auto slab = SlabCells::of(o, name, component, gradient)) {
        const int64_t group = int64_t(planes_at_once(o, slab->f));
        for (int64_t t0 = 0; t0 < k; t0 += group) {
            std::vector<int64_t> part;
            for (int64_t t = t0; t < std::min(k, t0 + group); t++) part.push_back(plane_at(t));
            const auto cells = plane_cells(o, slab->f, axis, part);
            add(int64_t(part.size()), [&](int64_t t, int64_t r, double* buf) {
                slab->rule.row(cells[size_t(t)], r, buf);
                return static_cast<const double*>(buf);
            });
            check_lost(slab->f.path, cells.back().cube);        // (the first ones may come from a window)
        }
    } else {
        for (int64_t t0 = 0; t0 < k; t0 += 16) {        // (a mean-field derivative's planes: 16 to a pass)
            std::vector<int64_t> part;
            for (int64_t t = t0; t < std::min(k, t0 + 16); t++) part.push_back(plane_at(t));
            const auto planes = slices(o, name, axis, part, component, gradient);
            add(int64_t(planes.size()), [&](int64_t t, int64_t r, double*) { return planes[size_t(t)].v.data() + r * n; });
        }
    }
    const double cells = double(k * f * f);
    for (double& v : out.v) v /= cells;
    return out;
}
}  // namespace

namespace {
// the mass W of averaged_plane's blocks (k planes from i0 on, f x f cells) and the sums M of mass times the field: of a vector
// the components wanted, of one value a cell M[0]
struct MassSums {
    std::vector<double> W, M[3];
};
std::string part_of(const OutputSet& o, const std::string& name, const std::string& component, int q) {
    return o.ncomp(name) > 1 ? std::string(1, "xyz"[q]) : component;
}
MassSums mass_sums(const OutputSet& o, const std::string& name, const std::string& component, int axis, int64_t i0, int64_t k,
                   int64_t f, const std::vector<int>& wanted) {
    const int64_t n = o.n, m = n / f;
    const std::string by = weight_of(o, name);
    MassSums s;
    s.W.assign(size_t(m * m), 0.0);
    for (int q : wanted) s.M[q].assign(size_t(m * m), 0.0);
    // the t-th plane's rows of the density and the field's components: off the grids in memory, else its planes
    std::optional<CellValues> grid[4];
    if (o.dim == 3) grid[0] = cell_values(o, by, "value", "stored", axis == 2);
    bool here = o.dim == 3;                             // (the field: every component wanted of it)
    for (int q : wanted) here = here && (grid[q + 1] = cell_values(o, name, part_of(o, name, component, q), "stored", axis == 2));
    const GivenUp given_up;
    auto add = [&](int64_t planes, const auto& row_of) {
#pragma omp parallel if (planes * n * n >= 65536)
        {
            std::vector<double> buf(static_cast<size_t>(4 * n));
#pragma omp for schedule(static)
            for (int64_t b = 0; b < m; b++)
                for (int64_t t = 0; t < planes && !given_up(); t++)
                    for (int64_t r = b * f; r < b * f + f; r++) {
                        const double* rho = row_of(0, t, r, buf.data());
                        double* const w = buf.data() + 3 * n;           // (after the rows read: no negative mass)
                        for (int64_t c = 0; c < n; c++) w[c] = std::isfinite(rho[c]) && rho[c] > 0 ? rho[c] : 0.0;
                        for (int q : wanted) {
                            const double* vq = row_of(q + 1, t, r, buf.data() + n);
                            double* to = s.M[q].data() + b * m;
                            for (int64_t c = 0; c < m; c++)
                                for (int64_t e = c * f; e < c * f + f; e++) to[c] += w[e] * vq[e];
                        }
                        double* to = s.W.data() + b * m;
                        for (int64_t c = 0; c < m; c++)
                            for (int64_t e = c * f; e < c * f + f; e++) to[c] += w[e];
                    }
        }
        given_up.check();
    };
    auto plane_at = [&](int64_t t) { return ((i0 + t) % n + n) % n; };
    std::optional<SlabCells> slab[4];                   // (the field's file read once for all its components)
    bool rows = o.dim == 3 && (grid[0] || (slab[0] = SlabCells::of(o, by, "value", "stored")));
    for (int q : wanted) rows = rows && (here || (slab[q + 1] = SlabCells::of(o, name, part_of(o, name, component, q), "stored")));
    if (rows) {
        const std::string path[2] = {o.file(by)->path, o.file(name)->path};
        const int64_t group = grid[0] && here ? k : int64_t(planes_at_once(o, *o.file(name)));
        for (int64_t t0 = 0; t0 < k; t0 += group) {
            std::vector<int64_t> part;
            for (int64_t t = t0; t < std::min(k, t0 + group); t++) part.push_back(plane_at(t));
            std::vector<PlaneCells> cells[2];
            if (!grid[0]) cells[0] = plane_cells(o, slab[0]->f, axis, part);
            if (!here) cells[1] = plane_cells(o, slab[wanted[0] + 1]->f, axis, part);
            add(int64_t(part.size()), [&](int which, int64_t t, int64_t r, double* buf) {
                const auto& c = cells[which > 0];
                if (c.empty()) grid[which]->row(axis, part[size_t(t)], r, buf);
                else slab[which]->rule.row(c[size_t(t)], r, buf);
                return static_cast<const double*>(buf);
            });
            for (int s : {0, 1})
                if (!cells[s].empty()) check_lost(path[s], cells[s].back().cube);
        }
        if (grid[0] && grid[0]->cube) check_lost(path[0], grid[0]->cube);
        for (int q : wanted)
            if (here && grid[q + 1]->cube) check_lost(path[1], grid[q + 1]->cube);
        return s;
    }
    for (int64_t t = 0; t < k; t++) {
        Plane p[4];
        p[0] = slice(o, by, axis, plane_at(t), "value");
        for (int q : wanted) p[q + 1] = slice(o, name, axis, plane_at(t), part_of(o, name, component, q));
        add(1, [&](int which, int64_t, int64_t r, double*) { return p[which].v.data() + r * n; });
    }
    return s;
}
}  // namespace

Plane averaged_plane(const OutputSet& o, const std::string& name, int axis, int64_t i0, int64_t k, int64_t f,
                     const std::string& component, const std::string& gradient, std::optional<bool> wrap_in) {
    const int64_t n = o.n;
    if (o.dim == 2) k = 1, axis = 2, i0 = 0;
    k = std::max<int64_t>(1, std::min(k, n));
    f = std::max<int64_t>(1, f);
    if (n % f) throw std::runtime_error("a " + std::to_string(f) + "-cell block does not divide " + std::to_string(n));
    if (k > 1 || f > 1) {
        const std::string why = average_why_not(name);
        if (!why.empty()) throw std::runtime_error("not averaged: " + why);
    }
    if (!wrap_in.value_or(o.wraps())) i0 = std::min(std::max<int64_t>(0, i0), n - k);
    const bool vector = o.ncomp(name) > 1;
    const bool mass = mass_weighted(o, name) &&
                      (!vector || component == "norm" || component == "x" || component == "y" || component == "z");
    if (!mass) return volume_average(o, name, axis, i0, k, f, component, gradient);
    const int64_t m = n / f;
    std::vector<int> wanted{0, 1, 2};
    if (!vector) wanted = {0};
    else if (o.dim == 2) wanted = {0, 1};
    else if (component != "norm") wanted = {component[0] - 'x'};
    const MassSums sums = mass_sums(o, name, component, axis, i0, k, f, wanted);
    const std::vector<double>& W = sums.W;
    std::vector<double> plain[3];               // a block without mass: its plain mean
    if (std::any_of(W.begin(), W.end(), [](double w) { return !(w > 0); }))
        for (int q : wanted)
            plain[q] = volume_average(o, name, axis, i0, k, f, part_of(o, name, component, q), gradient).v;
    Plane out = make_plane(m, m);
    for (size_t b = 0; b < out.v.size(); b++) {
        double v[3] = {0, 0, 0};
        for (int q : wanted) v[q] = W[b] > 0 ? sums.M[q][b] / W[b] : plain[q][b];
        out.v[b] = !vector ? v[0] : component == "norm" ? std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) : v[component[0] - 'x'];
    }
    return out;
}

Plane slab_plane(const OutputSet& o, const std::string& name, int axis, int64_t index, int64_t thickness,
                 const std::string& component, const std::string& gradient, std::optional<bool> wrap) {
    if (thickness <= 1 || o.dim == 2) return slice(o, name, axis, index, component, gradient);
    return averaged_plane(o, name, axis, index - (thickness - 1) / 2, thickness, 1, component, gradient, wrap);
}

std::vector<Plane> slab_planes(const OutputSet& o, const std::string& name, int axis, const std::vector<int64_t>& indices,
                               int64_t thickness, const std::string& component, const std::string& gradient) {
    const PlanesPassing passing;
    prefetch_derived(o, name, component, gradient);     // (a mean-field derivative's values in one go, when they fit)
    std::vector<Plane> out;
    for (int64_t i : indices) out.push_back(slab_plane(o, name, axis, i, thickness, component, gradient));
    return out;
}

Plane matched_plane(const OutputSet& fine, int64_t coarse_n, const std::string& name, int axis, int64_t index,
                    const std::string& component, const std::string& gradient, int64_t thickness,
                    std::optional<bool> wrap) {
    if (coarse_n <= 0 || fine.n % coarse_n)
        throw std::runtime_error(std::to_string(coarse_n) + " cells do not divide the " + std::to_string(fine.n) +
                                 "-cell grid");
    const int64_t f = fine.n / coarse_n;
    if (f == 1) return slab_plane(fine, name, axis, index, thickness, component, gradient, wrap);
    const int64_t k = std::max<int64_t>(1, thickness);
    return averaged_plane(fine, name, axis, (index - (k - 1) / 2) * f, k * f, f, component, gradient, wrap);
}

std::pair<Plane, Plane> matched_planes(const OutputSet& a, const OutputSet& b, int64_t coarse_n, const std::string& name, int axis,
                                       int64_t index, const std::string& component, const std::string& gradient,
                                       int64_t thickness, std::optional<bool> wrap) {
    std::pair<Plane, Plane> out{make_plane(0, 0), make_plane(0, 0)};
    auto make = [&](const OutputSet& o) { return matched_plane(o, coarse_n, name, axis, index, component, gradient, thickness, wrap); };
    // the second one's on a thread with this one's marks: a map's (or work ahead of the user's), given up with it
    const auto* const flag = cancel_flag();
    const bool reads = t_foreground > 0, computes = t_compute > 0, behind = t_background > 0, urgent = t_urgent > 0, passing = t_passing;
    std::exception_ptr err;
    std::thread second([&] {
        try {
            const CancelScope scope(flag);
            const auto ahead = behind ? std::make_unique<BackgroundWork>() : nullptr;
            const auto wanted = urgent ? std::make_unique<UrgentWork>() : nullptr;
            const auto reading = reads ? std::make_unique<ForegroundRead>() : nullptr;
            const auto computing = computes ? std::make_unique<ForegroundCompute>() : nullptr;
            const auto pass_by = passing ? std::make_unique<PlanesPassing>() : nullptr;
            out.second = make(b);
        } catch (...) {
            err = std::current_exception();
        }
    });
    try {
        out.first = make(a);
    } catch (...) {
        const ForegroundRead::Pause pause;
        second.join();
        throw;
    }
    {
        const ForegroundRead::Pause pause;              // (a load the second one waits for goes on)
        second.join();
    }
    if (err) std::rethrow_exception(err);
    return out;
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
        const auto made = slices(o, name, 0, range_planes(o.n, planes), component, gradient, true);
        all.reserve(made.size() * size_t(o.n * o.n));
        for (const Plane& p : made) {
            stop_if_cancelled();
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
        if (const std::string written = o.written_mean_field(name); !written.empty()) return {written};
        names = {"velocity"};
    } else {
        names = {name};
    }
    std::vector<std::string> out;
    for (const auto& nm : names)
        if (const FieldFile* f = o.file(nm)) out.push_back(f->path);
    return out;
}

namespace {
// is the field a vector with a component along every axis?
bool has_vectors(const OutputSet& o, const std::string& name, const std::string& gradient) {
    const FieldFile* ff = o.file(name);
    return o.from_velocity(name, gradient) ? o.ncomp(name) == o.dim : ff && ff->ncomp == o.dim;
}

// the axes in a slice's plane, its rows' first
std::array<int, 2> plane_axes(const OutputSet& o, int axis) {
    std::array<int, 2> rest{0, 1};
    if (o.dim == 3)
        for (int a = 0, r = 0; a < 3; a++)
            if (a != axis) rest[size_t(r++)] = a;
    return rest;
}

// two components of a vector field on a slice (or averaged over a slab), smoothed
struct TwoComponents {
    Plane u, v;                     // times the weights when there are any
    // the weights: the density (the velocity's mass), smoothed with the momentum so the ratio stays a velocity
    std::optional<Plane> rho;
    std::vector<double> ru, rv;     // the velocity itself, for a block without mass
};
TwoComponents two_components(const OutputSet& o, const std::string& name, int axis, int64_t index, double smooth_sigma,
                             const std::string& gradient, const ArrowOptions& opt, const std::array<int, 2>& axes) {
    const int64_t n = o.n;
    const bool wrap = opt.wrap.value_or(o.wraps());
    const bool mass = opt.mass && mass_weighted(o, name);
    const std::array<std::string, 2> along{std::string(1, "xyz"[axes[0]]), std::string(1, "xyz"[axes[1]])};
    // the slab's planes (slab_plane's)
    const int64_t thick = o.dim == 2 ? 1 : std::clamp<int64_t>(opt.thickness, 1, n);
    int64_t first = index - (thick - 1) / 2;
    if (thick > 1 && !wrap) first = std::clamp<int64_t>(first, 0, n - thick);
    TwoComponents out{make_plane(n, n), make_plane(n, n), std::nullopt, {}, {}};
    Plane &u = out.u, &v = out.v;
    std::optional<Plane>& rho = out.rho;
    std::vector<double>&ru = out.ru, &rv = out.rv;
    if (thick > 1 && !mass) {
        u = slab_plane(o, name, axis, index, thick, along[0], gradient, wrap);
        v = slab_plane(o, name, axis, index, thick, along[1], gradient, wrap);
    } else if (thick > 1) {
        MassSums s = mass_sums(o, name, "", axis, first, thick, 1, {axes[0], axes[1]});
        // the velocity itself: the momentum over the mass, without mass the plain mean
        const bool empty = std::any_of(s.W.begin(), s.W.end(), [](double w) { return !(w > 0); });
        for (int j : {0, 1}) {
            std::vector<double>& plain = j ? rv : ru;
            if (empty) plain = volume_average(o, name, axis, first, thick, 1, along[j], gradient).v;
            else plain.assign(s.W.size(), 0.0);
            const std::vector<double>& m = s.M[axes[size_t(j)]];
            for (size_t k = 0; k < plain.size(); k++)
                if (s.W[k] > 0) plain[k] = m[k] / s.W[k];
        }
        rho = make_plane(n, n);
        rho->v = std::move(s.W), u.v = std::move(s.M[axes[0]]), v.v = std::move(s.M[axes[1]]);
    } else {
        auto two = two_slices(o, name, axis, index, along, gradient);
        u = std::move(two[0]), v = std::move(two[1]);
    }
    if (mass && thick <= 1) {
        const int64_t cells = n * n;
        rho = slice(o, "density", axis, index);
        ru = u.v, rv = v.v;
        double *const m = rho->v.data(), *const a0 = u.v.data(), *const a1 = v.v.data();
#pragma omp parallel for schedule(static) if (cells >= 65536)
        for (int64_t k = 0; k < cells; k++) {
            const double w = std::isfinite(m[k]) ? std::max(m[k], 0.0) : 0.0;
            m[k] = w;
            a0[k] *= w;
            a1[k] *= w;
        }
    }
    if (smooth_sigma > 0) {
        smooth(u, smooth_sigma, wrap);
        smooth(v, smooth_sigma, wrap);
        if (rho) smooth(*rho, smooth_sigma, wrap);
    }
    return out;
}
}  // namespace

std::optional<Arrows> arrow_field(const OutputSet& o, const std::string& name, int axis, std::optional<int64_t> index_in,
                                  int per_side, double smooth_sigma, const std::string& gradient,
                                  const ArrowOptions& opt) {
    if (!has_vectors(o, name, gradient)) return std::nullopt;
    const std::array<int, 2> rest = plane_axes(o, axis);
    const int64_t index = index_in ? *index_in : o.n / 2;
    const int64_t n = o.n;
    const TwoComponents two = two_components(o, name, axis, index, smooth_sigma, gradient, opt, rest);
    const Plane &u = two.u, &v = two.v;
    const std::optional<Plane>& rho = two.rho;
    const std::vector<double>&ru = two.ru, &rv = two.rv;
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
#pragma omp parallel for collapse(2) schedule(static) if (n * n >= 65536)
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
            a.u[size_t(i * a.cols + j)] = bu - opt.motion[size_t(rest[0])];
            a.v[size_t(i * a.cols + j)] = bv - opt.motion[size_t(rest[1])];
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

// ------------------------------------------------------------------------------------------------ a map of vectors
Plane VectorField::speed() const {
    Plane p = make_plane(n0, n1);
    const int64_t cells = n0 * n1;
#pragma omp parallel for schedule(static) if (cells >= 65536)
    for (int64_t i = 0; i < cells; i++) {
        const double a = u[size_t(i)], b = v[size_t(i)];
        p.v[size_t(i)] = std::sqrt(a * a + b * b);
    }
    return p;
}

VectorField vector_field(const Plane& u, const Plane& v, const Plane* weights) {
    VectorField f;
    f.n0 = u.n0, f.n1 = u.n1;
    const int64_t cells = f.n0 * f.n1;
    if (v.n0 != f.n0 || v.n1 != f.n1 || (weights && (weights->n0 != f.n0 || weights->n1 != f.n1)))
        throw std::runtime_error("the components' planes differ in size");
    f.u.resize(size_t(cells)), f.v.resize(size_t(cells));
    if (weights) f.w.resize(size_t(cells));
#pragma omp parallel for schedule(static) if (cells >= 65536)
    for (int64_t i = 0; i < cells; i++) {
        f.u[size_t(i)] = float(u.v[size_t(i)]);
        f.v[size_t(i)] = float(v.v[size_t(i)]);
        if (weights) {
            const double w = weights->v[size_t(i)];
            f.w[size_t(i)] = std::isfinite(w) && w > 0 ? float(w) : 0.0f;
        }
    }
    return f;
}

std::optional<VectorField> vector_field(const OutputSet& o, const std::string& name, int axis, int64_t index, double sigma,
                                        const std::string& gradient, int64_t thickness,
                                        std::optional<std::array<int, 2>> along, bool smooth3d) {
    if (!has_vectors(o, name, gradient)) return std::nullopt;
    ArrowOptions opt;
    opt.thickness = thickness;
    const auto axes = along.value_or(plane_axes(o, axis));
    const std::string first(1, "xyz"[axes[0]]), second(1, "xyz"[axes[1]]);
    smooth3d = smooth3d && sigma > 0 && thickness <= 1 && smooth3d_kind(o, name, gradient).empty();
    if (thickness <= 1 && (smooth3d || !(sigma > 0))) {       // one plane, of the grid or of its cubes smoothed in 3D
        Plane u = make_plane(0, 0), v = u;
        if (smooth3d) {
            u = map_plane(o, name, axis, index, first, gradient, sigma, true);
            v = map_plane(o, name, axis, index, second, gradient, sigma, true);
        } else {
            auto two = two_slices(o, name, axis, index, {first, second}, gradient);
            u = std::move(two[0]), v = std::move(two[1]);
        }
        if (!mass_weighted(o, name)) return vector_field(u, v);
        const Plane rho = slice(o, "density", axis, index);
        return vector_field(u, v, &rho);
    }
    TwoComponents two = two_components(o, name, axis, index, sigma, gradient, opt, axes);
    if (two.rho) {                          // the momentum over the mass
        const int64_t cells = o.n * o.n;
        double *const u = two.u.v.data(), *const v = two.v.v.data();
        const double *const m = two.rho->v.data(), *const u0 = two.ru.data(), *const v0 = two.rv.data();
#pragma omp parallel for schedule(static) if (cells >= 65536)
        for (int64_t i = 0; i < cells; i++) {
            const bool some = m[i] > 0;
            u[i] = some ? u[i] / m[i] : u0[i];
            v[i] = some ? v[i] / m[i] : v0[i];
        }
    }
    return vector_field(two.u, two.v, two.rho ? &*two.rho : nullptr);
}

VectorBlocks vector_blocks(const VectorField& f, int64_t s0, int64_t s1, const std::array<int64_t, 4>& part) {
    VectorBlocks b;
    b.s0 = s0 = std::max<int64_t>(1, s0), b.s1 = s1 = std::max<int64_t>(1, s1);
    // a last block of at least half its cells counts too
    auto count = [](int64_t n, int64_t s) { return std::max<int64_t>(1, (n + s / 2) / s); };
    const int64_t all0 = count(f.n0, s0), all1 = count(f.n1, s1);
    const int64_t i0 = std::clamp<int64_t>(part[0] / s0, 0, all0), i1 = std::clamp<int64_t>((part[1] + s0 - 1) / s0, i0, all0);
    const int64_t j0 = std::clamp<int64_t>(part[2] / s1, 0, all1), j1 = std::clamp<int64_t>((part[3] + s1 - 1) / s1, j0, all1);
    const int64_t rows = i1 - i0, cols = j1 - j0;
    std::vector<std::array<double, 4>> at(static_cast<size_t>(rows * cols));
#pragma omp parallel for schedule(static) if (rows * cols * s0 * s1 >= 65536)
    for (int64_t k = 0; k < rows * cols; k++) {
        const int64_t r0 = (i0 + k / cols) * s0, r1 = std::min(f.n0, r0 + s0);
        const int64_t c0 = (j0 + k % cols) * s1, c1 = std::min(f.n1, c0 + s1);
        double su = 0, sv = 0, sw = 0, pu = 0, pv = 0;
        int64_t cells = 0;
        for (int64_t r = r0; r < r1; r++)
            for (int64_t c = c0; c < c1; c++) {
                const size_t i = size_t(r * f.n1 + c);
                const double u = f.u[i], v = f.v[i];
                if (!std::isfinite(u) || !std::isfinite(v)) continue;
                const double w = f.w.empty() ? 1.0 : double(f.w[i]);
                su += w * u, sv += w * v, sw += w, pu += u, pv += v, cells++;
            }
        const double nan = std::numeric_limits<double>::quiet_NaN();
        at[size_t(k)] = {0.5 * double(r0 + r1), 0.5 * double(c0 + c1),
                         !cells ? nan : sw > 0 ? su / sw : pu / double(cells),
                         !cells ? nan : sw > 0 ? sv / sw : pv / double(cells)};
    }
    for (const auto& [r, c, u, v] : at) {
        if (!std::isfinite(u) || !std::isfinite(v)) continue;
        b.r.push_back(r), b.c.push_back(c), b.u.push_back(u), b.v.push_back(v);
        b.speed.push_back(std::sqrt(u * u + v * v));
    }
    return b;
}

int64_t vector_step(int64_t n, double shown, int per_side) {
    const double base = std::max(1.0, std::nearbyint(double(n) / std::max(1, per_side)));
    // two steps for every halving of the part shown, so that the arrows stay in place while the view zooms between
    const double halvings = shown > 0 && shown < 1 ? 0.5 * std::floor(2.0 * std::log2(1.0 / shown) + 0.5) : 0.0;
    return std::max<int64_t>(1, int64_t(std::ceil(base / std::exp2(halvings) - 0.25)));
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
int64_t file_bytes(const OutputSet& o, const FieldFile& f) {
    int64_t cells = 1;
    for (int d = 0; d < o.dim; d++) cells *= o.n;
    return cells * f.ncomp * o.bytes;
}
int64_t file_bytes(const OutputSet& o, const std::string& name) {
    const FieldFile* f = o.file(name);
    return f ? file_bytes(o, *f) : 0;
}
void as_listed(const OutputSet& o, const std::string& name) {
    const FieldFile* f = o.file(name);
    if (const auto key = f ? cube_key(f->path) : std::nullopt) as_listed(f->path, key->size, file_bytes(o, name));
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
        c->learn();
        if (*c) made = c;
    }
    std::lock_guard<std::mutex> l(g_coarse_lock);
    g_coarse[mk] = CoarseMemo{stamp, made};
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
// ... or, the velocity's, on the GPU that makes the passes
bool velocity_here(const OutputSet& o) {
    if (cells_here(o, "velocity")) return true;
    const FieldFile* vf = o.file("velocity");
    const auto g = o.bytes == 4 ? gradient_sums() : nullptr;
    return g && g->holds(vf->path + "|" + file_identity(vf->path).value_or(""), o.n);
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
        w.read = w.whole = velocity_here(o) ? 0 : all;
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
            quick = cube_at_locked(*key) != g_cubes.end() ||
                    std::any_of(g_windows.begin(), g_windows.end(), [&](const Window& w) {
                        return w.key == *key && w.w0 <= index && index < w.w0 + w.w;
                    });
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

// ------------------------------------------------------------------------------------------------ 3D smoothing
namespace {
// A width of some cells: the Gaussian's own sums over its neighbours in single precision (gauss_rows), the kernel cut
// where it is 10^-15 of its middle. From 2.5 cells its values and the inverse transform of exp(-k^2 sigma^2 / 2) are the
// same to 10^-13; the transforms' time does not grow with the width: with NEON the sums are the faster way up to seven
// cells, else up to a few. false: not such a width, or a cell that is not finite (the transforms spread it over the
// whole cube at every width)
bool gauss3d_direct(float* v, int64_t n0, int64_t n1, int64_t n2, double sigma, bool wrap, double least = 2.5) {
    const int R = int(std::ceil(sigma * std::sqrt(2.0 * std::log(1e15))));
    const char* env = std::getenv("LAMINA_DIRECT_SMOOTH");            // (checks: 0 never, else up to this many cells)
#ifdef __aarch64__
    constexpr double kMost = 7.0;
#else
    constexpr double kMost = 3.5;
#endif
    const double most = env && *env ? std::atof(env) : kMost;
    if (!(sigma >= least) || sigma > (least < 2.5 ? std::max(most, 2.5) : most) || 2 * R + 1 > (wrap ? 1 : 2) * std::min({n0, n1, n2})) return false;
    std::atomic<bool> finite{true};
    parallel_for(n0, 1, [&](int64_t i) {
        const float* p = v + i * n1 * n2;
        int64_t bad = 0;
        for (int64_t k = 0; k < n1 * n2; k++) bad += !(std::abs(p[k]) <= std::numeric_limits<float>::max());
        if (bad) finite = false;
    });
    if (!finite) return false;
    std::vector<float> w(static_cast<size_t>(R) + 1);
    for (int m = 0; m <= R; m++) w[size_t(m)] = float(std::exp(-0.5 * (m / sigma) * (m / sigma)) / (sigma * std::sqrt(2.0 * M_PI)));
    // line j of the m there are: past the ends the other side's, or (an open box) mirrored
    auto inside = [wrap](int64_t j, int64_t m) {
        if (wrap) return ((j % m) + m) % m;
        const int64_t q = ((j % (2 * m)) + 2 * m) % (2 * m);
        return q < m ? q : 2 * m - 1 - q;
    };
    struct Work {
        std::vector<float> part, line;
        std::vector<const float*> rows;
    };
    constexpr int64_t kPad = 16, kBlock = 256;
    const int64_t s2 = n2 + kPad;
    const auto work = [] { return std::make_unique<Work>(); };
    // each x-layer along z (a copy with longer rows, as below), then along y back into its place
    parallel_for_with(n0, 1, work, [&](int64_t i, Work& own) {
        float* const layer = v + i * n1 * n2;
        own.part.resize(size_t(n1 * s2));
        own.line.resize(size_t(n2 + 2 * R));
        own.rows.resize(size_t(std::max<int64_t>(2 * R + 1, n1 + 2 * R)));
        for (int m = 0; m <= 2 * R; m++) own.rows[size_t(m)] = own.line.data() + m;
        for (int64_t j = 0; j < n1; j++) {
            const float* from = layer + j * n2;
            std::copy_n(from, n2, own.line.data() + R);
            for (int64_t k = 0; k < R; k++) {
                own.line[size_t(k)] = from[inside(k - R, n2)];
                own.line[size_t(R + n2 + k)] = from[inside(n2 + k, n2)];
            }
            gauss_rows(own.rows.data(), w.data(), R, 1, n2, own.part.data() + j * s2, s2);
        }
        for (int64_t j = -R; j < n1 + R; j++) own.rows[size_t(j + R)] = own.part.data() + inside(j, n1) * s2;
        gauss_rows(own.rows.data(), w.data(), R, n1, n2, layer, n2);
    });
    // ... then along x, a block of z at a time
    const int64_t blocks = (n2 + kBlock - 1) / kBlock, s = kBlock + kPad;
    parallel_for_with(n1 * blocks, 1, work, [&](int64_t q, Work& own) {
        const int64_t j = q / blocks, k0 = (q % blocks) * kBlock, m = std::min(kBlock, n2 - k0);
        own.part.resize(size_t(n0 * s));
        own.rows.resize(size_t(n0 + 2 * R));
        for (int64_t i = 0; i < n0; i++) std::copy_n(v + (i * n1 + j) * n2 + k0, m, own.part.data() + i * s);
        for (int64_t i = -R; i < n0 + R; i++) own.rows[size_t(i + R)] = own.part.data() + inside(i, n0) * s;
        gauss_rows(own.rows.data(), w.data(), R, n0, m, v + j * n2 + k0, n1 * n2);
    });
    return true;
}
}  // namespace

void gauss3d(float* v, int64_t n0, int64_t n1, int64_t n2, double sigma, bool wrap) {
    if (!(sigma > 0) || n0 < 1 || n1 < 1 || n2 < 1) return;
    if (gauss3d_direct(v, n0, n1, n2, sigma, wrap)) return;
    using Filter = LineFilter<double>;
    constexpr int64_t P = Filter::P;
    // a line of m values; mirrored (an open box) it is transformed as m values and their mirror image: 2m. Double
    // precision: a void's cells on a line through a cluster keep their digits (single precision leaves 1e-7 of the
    // cluster's in them), at the cost of single, as the lines are transformed side by side (batch_fft.h)
    auto filter_of = [&](int64_t m) {
        const int64_t M = wrap ? m : 2 * m;
        std::vector<double> g(static_cast<size_t>(M / 2 + 1));
        for (int64_t k = 0; k <= M / 2; k++) {
            const double x = sigma * 2.0 * M_PI * (double(k) * (1.0 / double(M)));   // numpy rfftfreq: k * (1/M)
            g[size_t(k)] = std::exp(-0.5 * (x * x));
        }
        return Filter(M, g);
    };
    const Filter f0 = filter_of(n0), f1 = filter_of(n1), f2 = filter_of(n2);
    // 'lines' lines of m values side by side (line l at base + l, its values 'stride' apart), P at a time
    auto across = [&](const Filter& f, double* x, double* work, float* base, int64_t m, int64_t stride, int64_t lines) {
        const int64_t M = f.size();
        for (int64_t l0 = 0; l0 < lines; l0 += P) {
            const int64_t w = std::min(P, lines - l0);
            for (int64_t j = 0; j < m; j++) {
                const float* row = base + j * stride + l0;
                double* to = x + P * j;
                for (int64_t l = 0; l < w; l++) to[l] = double(row[l]);
                for (int64_t l = w; l < P; l++) to[l] = 0.0;
            }
            for (int64_t j = m; j < M; j++) std::copy_n(x + P * (M - 1 - j), P, x + P * j);
            const double* r = f.apply(x, work);
            for (int64_t j = 0; j < m; j++) {
                float* row = base + j * stride + l0;
                for (int64_t l = 0; l < w; l++) row[l] = float(r[P * j + l]);
            }
        }
    };
    // each x-layer along z and y, in the core's cache; then along x, a block of z at a time copied together, so a pass
    // over the cube reads it in order. (Both work in a copy whose rows are a little longer than a power of two: the
    // values of a column would fall on the same few places of the cache)
    struct Work {
        AlignedArray<double> x, work;
        std::vector<float> part;
        Work(size_t n, size_t p) : x(n), work(n), part(p) {}
    };
    constexpr int64_t kPad = 16, kBlock = 256;
    const int64_t s2 = n2 + kPad;
    const auto layer_work = [&] {
        return std::make_unique<Work>(std::max(f1.buffer(), f2.buffer()), size_t(n1 * s2));
    };
    parallel_for_with(n0, 1, layer_work, [&](int64_t i, Work& own) {
        float* const layer = v + i * n1 * n2;
        float* const part = own.part.data();
        double* const x = own.x.data();
        const int64_t M = f2.size();
        for (int64_t j0 = 0; j0 < n1; j0 += P) {
            lines_in<P>(layer + j0 * n2, n2, n2, n1 - j0, x);
            for (int64_t k = n2; k < M; k++) std::copy_n(x + P * (M - 1 - k), P, x + P * k);
            lines_out<P>(f2.apply(x, own.work.data()), n2, n1 - j0, part + j0 * s2, s2);
        }
        across(f1, x, own.work.data(), part, n1, s2, n2);
        for (int64_t j = 0; j < n1; j++) std::copy_n(part + j * s2, n2, layer + j * n2);
    });
    const int64_t blocks = (n2 + kBlock - 1) / kBlock;
    const auto block_work = [&] { return std::make_unique<Work>(f0.buffer(), size_t(n0 * (kBlock + kPad))); };
    parallel_for_with(n1 * blocks, 1, block_work, [&](int64_t q, Work& own) {
        const int64_t j = q / blocks, k0 = (q % blocks) * kBlock, w = std::min(kBlock, n2 - k0), s = kBlock + kPad;
        float* const part = own.part.data();
        for (int64_t i = 0; i < n0; i++) std::copy_n(v + (i * n1 + j) * n2 + k0, w, part + i * s);
        across(f0, own.x.data(), own.work.data(), part, n0, s, w);
        for (int64_t i = 0; i < n0; i++) std::copy_n(part + i * s, w, v + (i * n1 + j) * n2 + k0);
    });
}

void gauss3d_corners(float* v, int64_t n, double sigma, bool wrap) {
    if (sigma < 2.5 && gauss3d_direct(v, n, n, n, sigma, wrap, 0.5)) return;
    gauss3d(v, n, n, n, sigma, wrap);
}

std::string smooth3d_kind(const OutputSet& o, const std::string& name, const std::string& gradient, bool hires) {
    const auto derived = o.derived_fields();
    const bool is_derived =
        std::any_of(derived.begin(), derived.end(), [&](const auto& p) { return p.first == name; });
    if (!o.has(name) && !is_derived) return "no map shown";
    if (o.dim != 3) return "2D grid";
    if (hires) return "hi-res slice";
    if (name == "caustic" && fold_exact(o)) return "fold map";
    if (is_class_field(name)) return "class map";
    if (!o.equal_sides()) return "the box is not a cube";
    if (is_derived || (gradient == "mean-field" && o.gradient_family(name, gradient) == "mean" &&
                       o.is_ps() && !o.face_gradient()))
        return "mean-field map";
    return "";
}

namespace {
// is a Gaussian of sigma cells made through half the cells a side (LAMINA_HALF_SMOOTH=0: never)
bool half_smooths(const OutputSet& o, double sigma) {
    const char* env = std::getenv("LAMINA_HALF_SMOOTH");
    return !(env && std::string(env) == "0") && HalfSmoothed::fits(o.n, sigma);
}
}  // namespace

double smooth3d_need(const OutputSet& o, const std::string& name, double sigma) {
    const FieldFile* f = o.file(name);
    if (!f) return 0.0;
    if (half_smooths(o, sigma)) {                 // (and a layer of the file on each thread)
        const double layer = cube_kept(f->path) || (f->ncomp == 1 && o.bytes == 4) ? 0.0 : double(o.n) * double(o.n) * f->ncomp * o.bytes;
        return HalfSmoothed::need(o.n, omp_get_max_threads()) + omp_get_max_threads() * layer + 2 * kSmooth3dChunk;
    }
    const double cells = double(o.n) * double(o.n) * double(o.n);
    const double raw = cube_kept(f->path) ? 0.0 : cells * f->ncomp * o.bytes;
    const double values = (f->ncomp > 1 || is_curl_field(name) || o.bytes > 4) ? 8.0 * cells : 0.0;
    return raw + values + 4.0 * cells + 2 * kSmooth3dChunk;
}

std::string smooth3d_why(const OutputSet& o, const std::string& name, const std::string& gradient, bool hires, double sigma,
                         int cubes) {
    const std::string why = smooth3d_kind(o, name, gradient, hires);
    if (!why.empty()) return why;
    const double one = half_smooths(o, sigma) ? double(HalfSmoothed::kept_bytes(o.n)) : 4.0 * double(o.n) * double(o.n) * double(o.n);
    if (cubes * one > double(budget_now()))
        return g_capped ? "not enough memory while a job runs" : "the cube is larger than the memory Explore may use";
    const double need = smooth3d_need(o, name, sigma) + (cubes - 1) * one;
    if (need > 0) {
        const double free_b = available_memory_bytes();
        if (free_b > 0 && need / gb::kMemory > free_b / gb::kMemory - kSmooth3dHeadroomGB)
            return "needs " + gb::memory(need) + ", " + gb::memory(std::max(0.0, free_b - kSmooth3dHeadroomGB * gb::kMemory)) +
                   " is free for it";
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
    const CachesLock l;
    return std::any_of(g_smooth.begin(), g_smooth.end(), [&](const auto& e) { return e.first == *key; });
}

namespace {
// the smoothed cube through half the cells a side, an x-layer at a time from the grid in memory or its file (never the
// whole grid beside it); null when a cell is no finite number
std::shared_ptr<const HalfSmoothed> half_smoothed(const OutputSet& o, const std::string& name, const std::string& component,
                                                  double sigma, const FieldFile& f) {
    const int64_t n = o.n, values = n * n * f.ncomp, bytes = values * o.bytes;
    const Bytes kept = kept_cube(f.path);
    std::optional<ReadFd> file;
    if (!kept) file.emplace(f.path);
    const bool plain = f.ncomp == 1 && !is_curl_field(name);
    auto half = HalfSmoothed::make(n, sigma, o.wraps(), plain ? o.velocity_factor(name) : 1.0,
                                   [&](int64_t i, std::vector<float>& own, std::vector<char>& raw) -> const float* {
        const char* src = kept ? kept->data() + i * bytes : nullptr;
        if (plain && o.bytes == 4) {
            if (src) return reinterpret_cast<const float*>(src);
            own.resize(size_t(n * n));
            file->read(reinterpret_cast<char*>(own.data()), bytes, i * bytes);
            return own.data();
        }
        if (!src) {
            raw.resize(size_t(bytes));
            file->read(raw.data(), bytes, i * bytes);
            src = raw.data();
        }
        own.resize(size_t(n * n));
        if (plain) {
            for (int64_t k = 0; k < n * n; k++) own[size_t(k)] = float(value_at(src, k, o.bytes));
            return own.data();
        }
        const int64_t chunk = int64_t(1) << 15;
        for (int64_t s = 0; s < n * n; s += chunk) {        // a vector's or tensor's component: the map's values first
            const int64_t k = std::min(chunk, n * n - s);
            std::vector<double> part(size_t(k * f.ncomp));
            for (int64_t q = 0; q < k * f.ncomp; q++) part[size_t(q)] = value_at(src, s * f.ncomp + q, o.bytes);
            const auto vals = component_values(o, name, part, k, component);
            for (int64_t q = 0; q < k; q++) own[size_t(s + q)] = float(vals[size_t(q)]);
        }
        return own.data();
    });
    check_lost(f.path, kept);
    return half;
}

// ... or every cell of it: the whole grid in memory
std::vector<float> full_smoothed(const OutputSet& o, const std::string& name, const std::string& component, double sigma,
                                 const FieldFile& f) {
    const int64_t n = o.n, cells = n * n * n, nbytes = cells * f.ncomp * o.bytes;
    Bytes raw = cached_cube(f.path, nbytes, std::nullopt);
    if (!raw) raw = std::make_shared<const CubeBytes>(read_bytes(f.path, 0, nbytes));
    std::vector<float> cube(static_cast<size_t>(cells));
    // (the whole-grid conversions on every core, a plane or a chunk each: 1.5-3.5 s of a velocity's first 3D-smoothed
    // 1024^3 map on one thread before; each value is made as before, so the same cube)
    float* const dst = cube.data();
    const char* const src = raw->data();
    if (f.ncomp == 1 && !is_curl_field(name)) {
        const int64_t per = n * n;
        parallel_for(n, 4, [&](int64_t p) {
            for (int64_t i = p * per; i < (p + 1) * per; i++) dst[i] = float(value_at(src, i, o.bytes));
        });
        gauss3d(cube, n, n, n, sigma, o.wraps());
        const double factor = o.velocity_factor(name);
        if (factor != 1.0) {
            const float ff = float(factor);
            parallel_for(n, 4, [&](int64_t p) {
                for (int64_t i = p * per; i < (p + 1) * per; i++) dst[i] *= ff;
            });
        }
    } else {                                // a vector's or tensor's component: the map's values first, in chunks
        const int64_t chunk = int64_t(1) << 15;      // (each thread's own arrays: in its cache, not in smooth3d_need's count)
        parallel_for((cells + chunk - 1) / chunk, 1, [&](int64_t c) {
            const int64_t s = c * chunk, k = std::min(chunk, cells - s);
            std::vector<double> part(size_t(k * f.ncomp));
            for (int64_t i = 0; i < k * f.ncomp; i++) part[size_t(i)] = value_at(src, s * f.ncomp + i, o.bytes);
            const auto vals = component_values(o, name, part, k, component);
            for (int64_t i = 0; i < k; i++) dst[s + i] = float(vals[size_t(i)]);
        });
        raw.reset();
        gauss3d(cube, n, n, n, sigma, o.wraps());
    }
    return cube;
}

// the whole cube of a field's component in the map's units, smoothed in 3D, kept within the budget
Smooth smoothed3d(const OutputSet& o, const std::string& name, const std::string& component, double sigma) {
    const FieldFile* f = o.file(name);
    const auto key = smooth_key(o, name, component, sigma);
    if (!f || !key) throw std::runtime_error(unread(f ? f->path : name));
    {
        const CachesLock l;
        for (auto it = g_smooth.begin(); it != g_smooth.end(); ++it)
            if (it->first == *key) {
                g_smooth.splice(g_smooth.end(), g_smooth, it);
                return g_smooth.back().second;
            }
    }
    read_copy(o, *f);
    auto out = std::make_shared<Smooth3d>();
    out->n = o.n;
    if (half_smooths(o, sigma)) out->half = half_smoothed(o, name, component, sigma, *f), out->none = !out->half;
    else out->full = full_smoothed(o, name, component, sigma, *f);
    const int64_t bytes = int64_t(out->size() * sizeof(float));
    const CachesLock l;
    g_smooth.remove_if([&](const auto& e) {
        return e.first.file.path == key->file.path && !(e.first.file == key->file) && (g_let_go.push_back(e.second), true);
    });
    if (bytes <= budget_now()) {
        make_room_locked(bytes);
        g_smooth.emplace_back(*key, out);
    }
    return out;
}
}  // namespace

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
    as_listed(*o, "velocity");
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

void learn_grids(const OutputSet& o) {
    for (const FieldFile& f : o.files) {
        stop_if_cancelled();
        (void)has_bricks(o, f);
        (void)slow_disk_of(f.path);
    }
}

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
    p.slow_disk = slow_disk_of(o->file(names[0])->path);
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
        gen = g_drop_gen;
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
    const bool yields = t_foreground == 0;
    std::chrono::steady_clock::duration pause_left = std::chrono::seconds(30);
    std::atomic<bool> waited{false};
    const GivenUp given_up;
    std::mutex pause_lock;
    auto between = [&] {
        given_up.check();
        if (progress.cancel.load()) throw LoadCancelled("the load was stopped");
        if (!yields || !maps_may_wait()) return;
        std::lock_guard<std::mutex> l(pause_lock);
        if (!yield_to_maps(&progress, pause_left, waited)) throw LoadCancelled("the load was stopped");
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
    if (gen != g_drop_gen || out_bytes > budget_now() || !key || *key != plan.key) return;   // dropped, or rewritten
    make_room_locked(out_bytes);
    g_comp.emplace_back(*key, out);
}

std::shared_ptr<const CompCube> component_cube(const OutputSet& o, const std::string& name,
                                               const std::string& component, bool wait) {
    const auto key = comp_key(o, name, component);
    if (!key) return nullptr;
    if (wait) await_loading(*key);
    const CachesLock l;
    for (auto it = g_comp.begin(); it != g_comp.end(); ++it)
        if (it->first == *key) {
            g_comp.splice(g_comp.end(), g_comp, it);
            return g_comp.back().second;
        }
    return nullptr;
}

}  // namespace lamina::explore
