// One plane of a run's grids as the Explore map shows it: see explore_slice.h.
#include "explore_slice.h"

#include <fcntl.h>
#include <fftw3.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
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
#include <set>
#include <thread>
#include <stdexcept>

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
std::list<std::pair<std::string, Floats>>& g_comp = *new std::list<std::pair<std::string, Floats>>;
std::list<std::pair<SmoothKey, Floats>>& g_smooth = *new std::list<std::pair<SmoothKey, Floats>>;   // the same budget as g_cubes, dropped after them
uint64_t g_drop_gen = 0;                            // bumped by drop_cubes (grids._DROP_GEN)
std::list<Window>& g_windows = *new std::list<Window>;                        // the last two
std::list<std::pair<MfKey, Doubles>>& g_mf = *new std::list<std::pair<MfKey, Doubles>>;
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
// a background load's pause for maps being made: until none is, at most 'left' in all (taken off it: a load that
// is somehow waited for by a map still ends); false once the load is cancelled; 'waited' set when it paused
bool yield_to_maps(LoadProgress* progress, std::chrono::steady_clock::duration& left, std::atomic<bool>& waited) {
    if (left <= std::chrono::steady_clock::duration::zero() || foreground_count().load() <= 0) return true;
    waited.store(true);
    const auto t0 = std::chrono::steady_clock::now();
    while (foreground_count().load() > 0 && std::chrono::steady_clock::now() - t0 < left) {
        if (progress && progress->cancel.load()) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    left -= std::chrono::steady_clock::now() - t0;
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
int known_readers(int fd) {
    if (const int f = forced_readers()) return f;
    const auto d = disk_of(fd);
    if (!d) return 0;
    std::lock_guard<std::mutex> l(disk_lock());
    const auto it = disk_readers_map().find(*d);
    return it == disk_readers_map().end() ? 0 : it->second;
}
void note_readers(int fd, int k) {
    if (const auto d = disk_of(fd)) {
        std::lock_guard<std::mutex> l(disk_lock());
        disk_readers_map()[*d] = k;
    }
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
    std::unique_lock<std::mutex> l(job->m);
    job->cv.wait(l, [&] { return job->done; });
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
struct sigaction g_prev_bus {};
long g_page = 0;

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

void install_bus_handler() {
    static std::once_flag once;
    std::call_once(once, [] {
        g_page = ::sysconf(_SC_PAGESIZE) > 0 ? ::sysconf(_SC_PAGESIZE) : 4096;
        struct sigaction sa {};
        sa.sa_sigaction = on_bus;
        sa.sa_flags = SA_SIGINFO | SA_NODEFER;
        sigemptyset(&sa.sa_mask);
        ::sigaction(SIGBUS, &sa, &g_prev_bus);
    });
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
    return CubeKey{canon.string(), mt, int64_t(st.st_size)};
}

int64_t cache_bytes() {
    if (const char* e = ::Env::value("LAMINA_GUI_CUBE_GB"); e && *e) {
        char* end = nullptr;
        const double gb = std::strtod(e, &end);
        if (end && end != e) return int64_t(gb * 1e9);
    }
    const long page = ::sysconf(_SC_PAGESIZE), pages = ::sysconf(_SC_PHYS_PAGES);
    const double ram = page > 0 && pages > 0 ? double(page) * double(pages) : 8e9;
    return int64_t(std::min(std::max(0.25 * ram, 1.5e9), 16.0 * double(int64_t(1) << 30)));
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

// under g_lock: the least recently used cubes dropped, the grids' own before the smoothed ones (a re-read is cheap, a
// smoothing is not), until 'nbytes' more fit in the budget both share (grids._make_room)
void make_room_locked(int64_t nbytes) {
    int64_t used = 0;
    for (const auto& e : g_cubes) used += int64_t(e.second->size());
    for (const auto& e : g_comp) used += int64_t(e.second->size() * sizeof(float));
    for (const auto& e : g_smooth) used += int64_t(e.second->size() * sizeof(float));
    const int64_t budget = budget_now();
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
    if (fd < 0) throw std::runtime_error(fs::path(path).filename().string() + " cannot be read");
#ifdef POSIX_FADV_SEQUENTIAL
    (void)::posix_fadvise(fd, 0, off_t(c.size()), POSIX_FADV_SEQUENTIAL);
#endif
    // chunks taken in file order by readers side by side, each chunk's pages then touched through the mapping. A
    // background load (load_full's: 'progress', on a thread making no map) lets maps being made go first
    // (yield_to_maps between chunks, at most 30 s in all). How many readers: the disk's (known_readers), else the
    // first 2 chunks read by 1 and the next 6 by 4 decide it (4 only when they go 1.25x faster, pauses for maps left out); the choice is
    // kept for the disk only when it measured the disk: those chunks not in the file cache before (mincore), no
    // pause for a map between its chunks (the map that started the load is waited for before) and no other
    // whole-file read meanwhile
    const int64_t size = int64_t(c.size()), chunk = std::min<int64_t>(kReadChunk, size);
    const long page = ::sysconf(_SC_PAGESIZE) > 0 ? ::sysconf(_SC_PAGESIZE) : 4096;
    std::atomic<int64_t> next{0};
    std::atomic<bool> stop{false}, waited{false};
    std::exception_ptr err;
    std::mutex err_lock;
    const bool yields = progress && t_foreground == 0;
    std::chrono::steady_clock::duration pause_left = std::chrono::seconds(30);
    std::mutex pause_lock;
    auto reader = [&](int64_t limit) {
        std::vector<char> buf(static_cast<size_t>(chunk));
        volatile char sink = 0;
        try {
            for (;;) {
                if (stop.load()) return;
                if (progress && progress->cancel.load()) throw LoadCancelled("the load was stopped");
                if (yields && foreground_count().load() > 0) {
                    std::lock_guard<std::mutex> l(pause_lock);         // (one reader waits, the others behind it)
                    if (!yield_to_maps(progress, pause_left, waited)) throw LoadCancelled("the load was stopped");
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
                        throw std::runtime_error(fs::path(path).filename().string() +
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
    struct Running {
        Running() { warms_running().fetch_add(1); }
        ~Running() { warms_running().fetch_sub(1); }
    } running;
    int k = known_readers(fd);
    if (k == 0 && size >= 8 * chunk) {
        if (yields) {                           // (the map that started this load reads first: no probe pause)
            std::atomic<bool> before{false};
            if (!yield_to_maps(progress, pause_left, before)) {
                ::close(fd);
                throw LoadCancelled("the load was stopped");
            }
        }
        const double cached = c.mapped() ? resident_share(c.data(), 0, 8 * chunk) : -1.0;
        const bool alone = warms_running().load() == 1;
        const double t1 = run(1, 2 * chunk);
        const double t4 = err ? 0.0 : run(4, 8 * chunk);
        if (!err) {
            const double r1 = 2.0 * double(chunk) / std::max(t1, 1e-6), r4 = 6.0 * double(chunk) / std::max(t4, 1e-6);
            k = r4 > 1.25 * r1 ? 4 : 1;
            if (waited.load()) {                // (a pause between its chunks flatters the 4 readers a little: the
                const int kk = known_readers(fd);   //  disk's choice if one came meanwhile, else 4 only when clear)
                k = kk > 0 ? kk : r4 > 1.4 * r1 ? 4 : 1;   // (paused, Mac: T7 <= 1.28, SSD >= 1.47)
            }
            const bool keep = cached >= 0 && cached < 0.05 && alone && warms_running().load() == 1 && !waited.load();
            if (keep) note_readers(fd, k);
            static const bool say = std::getenv("LAMINA_DISK_READERS_LOG") != nullptr;   // (timing checks)
            if (say)
                std::fprintf(stderr, "lamina readers %s: 1 reader %.2f GB/s, 4 readers %.2f GB/s -> %d%s "
                             "(in cache before %.0f%%%s%s)\n", fs::path(path).filename().c_str(), r1 / 1e9, r4 / 1e9,
                             k, keep ? ", kept for the disk" : "", 100.0 * cached, alone ? "" : ", another read",
                             waited.load() ? ", paused for a map" : "");
        }
    }
    if (!err) run(k > 0 ? k : 4, size);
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
    throw std::runtime_error(fs::path(path).filename().string() +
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

// the derivative along one axis of a plane (rows x cols x 3), spectral: rfft, times i k, irfft (pocketfft's way)
void spectral_derivative(const std::vector<double>& plane, int64_t n, int pa, double box, std::vector<double>& out) {
    const auto k = half_wavenumbers(n, box);
    std::vector<double> line(static_cast<size_t>(n));
    fftw_complex* spec = fftw_alloc_complex(size_t(n / 2 + 1));
    static std::mutex& plan_lock = *new std::mutex;   // (never destroyed: a worker may plan at exit)
    fftw_plan fwd, inv;
    {
        std::lock_guard<std::mutex> l(plan_lock);
        fwd = fftw_plan_dft_r2c_1d(int(n), line.data(), spec, FFTW_ESTIMATE);
        inv = fftw_plan_dft_c2r_1d(int(n), spec, line.data(), FFTW_ESTIMATE);
    }
    for (int64_t a = 0; a < n; a++)
        for (int c = 0; c < 3; c++) {
            for (int64_t m = 0; m < n; m++)
                line[size_t(m)] = pa == 0 ? plane[size_t((m * n + a) * 3 + c)] : plane[size_t((a * n + m) * 3 + c)];
            fftw_execute(fwd);
            for (int64_t m = 0; m <= n / 2; m++) {
                const double re = spec[m][0], im = spec[m][1], km = k[size_t(m)];
                spec[m][0] = -im * km;              // (re + i im) * (i k)
                spec[m][1] = re * km;
            }
            spec[0][1] = 0.0;
            if (n % 2 == 0) spec[n / 2][1] = 0.0;
            fftw_execute(inv);
            for (int64_t m = 0; m < n; m++) {
                const size_t at = pa == 0 ? size_t((m * n + a) * 3 + c) : size_t((a * n + m) * 3 + c);
                out[at] = line[size_t(m)] / double(n);
            }
        }
    std::lock_guard<std::mutex> l(plan_lock);
    fftw_destroy_plan(fwd);
    fftw_destroy_plan(inv);
    fftw_free(spec);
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
    } else if (name == "vweb_tensor") {
        const int pairs[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
        for (const auto& p : pairs) {
            if (p[0] == p[1]) t.push_back({{p[0], p[0], 2.0}});
            else t.push_back({{p[0], p[1], 1.0}, {p[1], p[0], 1.0}});
        }
    } else {
        throw std::invalid_argument("no mean-field derivative '" + name + "'");
    }
    return t;
}

double to_real(double v, int bytes) { return bytes == 4 ? double(float(v)) : v; }

void eigen3_desc(double a00, double a01, double a02, double a11, double a12, double a22, double e[3]) {
    const double p1 = a01 * a01 + a02 * a02 + a12 * a12;
    const double q = (a00 + a11 + a22) / 3.0;
    const double b00 = a00 - q, b11 = a11 - q, b22 = a22 - q;
    const double p = std::sqrt((b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * p1) / 6.0);
    if (p < 1.0e-15) {
        e[0] = a00, e[1] = a11, e[2] = a22;
    } else {
        const double inv_p = 1.0 / p;
        const double B00 = b00 * inv_p, B01 = a01 * inv_p, B02 = a02 * inv_p, B11 = b11 * inv_p, B12 = a12 * inv_p,
                     B22 = b22 * inv_p;
        const double det = B00 * (B11 * B22 - B12 * B12) - B01 * (B01 * B22 - B12 * B02) + B02 * (B01 * B12 - B11 * B02);
        const double phi = std::acos(std::min(1.0, std::max(-1.0, det / 2.0))) / 3.0;
        e[0] = q + 2.0 * p * std::cos(phi);
        e[2] = q + 2.0 * p * std::cos(phi + 2.0 * M_PI / 3.0);
        e[1] = 3.0 * q - e[0] - e[2];
    }
    std::sort(e, e + 3, [](double x, double y) { return x > y; });
}

}  // namespace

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
ForegroundRead::Pause::Pause() : n_(t_foreground) {
    if (n_ > 0) foreground_count().fetch_sub(n_);
    t_foreground = 0;
}
ForegroundRead::Pause::~Pause() {
    t_foreground += n_;
    if (n_ > 0) foreground_count().fetch_add(n_);
}


// ------------------------------------------------------------------------------------------------ cache
int64_t cube_budget() { return budget_now(); }
void cap_cubes(bool on) {
    g_capped = on;
    if (on) drop_cubes();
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

int64_t drop_cubes() {
    std::lock_guard<std::mutex> l(g_lock);
    int64_t freed = 0;
    g_drop_gen++;
    for (const auto& e : g_comp) freed += int64_t(e.second->size() * sizeof(float));
    g_comp.clear();
    for (const auto& e : g_cubes) freed += int64_t(e.second->size());
    for (const auto& e : g_smooth) freed += int64_t(e.second->size() * sizeof(float));
    for (const auto& w : g_windows) freed += int64_t(w.v->size());
    for (const auto& e : g_mf) freed += int64_t(e.second->size() * sizeof(double));
    g_cubes.clear();
    g_smooth.clear();
    g_windows.clear();
    g_mf.clear();
    return freed;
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
    // a z-plane is a pass over the file: the load running in the background serves it (full_load_plan)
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
    std::vector<double> arr = arr_in;
    if (is_curl_field(name)) {          // [W_xy, W_xz, W_yz] = [-w_z, w_y, -w_x] / 2 -> the curl w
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
// One pass over the velocity grid for the planes 'idx' normal to 'axis': each plane's derivative along the axis (the
// grid's line through each point summed with the spectral kernel, 'normal') and its own velocity ('plane', for the two
// derivatives in it). Every sum runs over the line in the same order as a pass for one plane alone, so a plane comes
// out the same whichever planes share its pass. Slabs of x-layers: the cached cube, else read off the file on a thread
// of its own while the one before is summed on all of them.
struct GradPass {
    std::vector<std::vector<double>> normal, plane;
};
template <class T>
GradPass gradient_pass(const OutputSet& o, const FieldFile* vf, int axis, const std::vector<int64_t>& idx,
                       const std::vector<std::vector<double>>& w) {
    const int64_t n = o.n, row = n * 3, layer = n * row, K = int64_t(idx.size());
    constexpr int64_t bytes = sizeof(T);
    GradPass gp;
    gp.normal.assign(size_t(K), std::vector<double>(static_cast<size_t>(n * n * 3), 0.0));
    gp.plane.assign(size_t(K), std::vector<double>(static_cast<size_t>(n * n * 3), 0.0));
    auto sum_slab = [&](const char* base, int64_t s, int64_t e) {
        auto val = [&](int64_t i, int64_t t) {          // value t of x-layer i (s <= i < e)
            T x;
            std::memcpy(&x, base + ((i - s) * layer + t) * bytes, bytes);
            return double(x);
        };
        if (axis == 0) {                                // normal[t] += w[i] v[i, t], i in order
            constexpr int64_t kChunk = 2048;
            const int64_t chunks = (layer + kChunk - 1) / kChunk;
#pragma omp parallel for schedule(static)
            for (int64_t ch = 0; ch < chunks; ch++) {
                const int64_t t0 = ch * kChunk, t1 = std::min(layer, t0 + kChunk);
                for (int64_t i = s; i < e; i++)
                    for (int64_t k = 0; k < K; k++) {
                        const double wi = w[size_t(k)][size_t(i)];
                        double* nm = gp.normal[size_t(k)].data();
                        for (int64_t t = t0; t < t1; t++) nm[t] += wi * val(i, t);
                        if (i == idx[size_t(k)])
                            for (int64_t t = t0; t < t1; t++) gp.plane[size_t(k)][size_t(t)] = val(i, t);
                    }
            }
        } else if (axis == 1) {                         // normal[i, l, c] += v[i, j, l, c] w[j], j in order
            constexpr int64_t kChunk = 768;
            const int64_t chunks = (row + kChunk - 1) / kChunk;
#pragma omp parallel for collapse(2) schedule(static)
            for (int64_t i = s; i < e; i++)
                for (int64_t ch = 0; ch < chunks; ch++) {
                    const int64_t t0 = ch * kChunk, t1 = std::min(row, t0 + kChunk);
                    for (int64_t j = 0; j < n; j++)
                        for (int64_t k = 0; k < K; k++) {
                            const double wj = w[size_t(k)][size_t(j)];
                            double* nm = gp.normal[size_t(k)].data() + i * row;
                            for (int64_t t = t0; t < t1; t++) nm[t] += val(i, j * row + t) * wj;
                            if (j == idx[size_t(k)])
                                for (int64_t t = t0; t < t1; t++)
                                    gp.plane[size_t(k)][size_t(i * row + t)] = val(i, j * row + t);
                        }
                }
        } else {                                        // normal[i, j, c] += v[i, j, l, c] w[l], l in order
#pragma omp parallel for collapse(2) schedule(static)
            for (int64_t i = s; i < e; i++)
                for (int64_t j = 0; j < n; j++)
                    for (int64_t k = 0; k < K; k++) {
                        const double* wk = w[size_t(k)].data();
                        double acc[3] = {0.0, 0.0, 0.0};
                        for (int64_t l = 0; l < n; l++)
                            for (int c = 0; c < 3; c++) acc[c] += val(i, j * row + l * 3 + c) * wk[l];
                        for (int c = 0; c < 3; c++) {
                            gp.normal[size_t(k)][size_t((i * n + j) * 3 + c)] = acc[c];
                            gp.plane[size_t(k)][size_t((i * n + j) * 3 + c)] = val(i, j * row + idx[size_t(k)] * 3 + c);
                        }
                    }
        }
    };
    Bytes cube = cached_cube(vf->path, n * layer * bytes, std::nullopt);
    const int64_t step = std::max<int64_t>(1, (int64_t(64) << 20) / (layer * bytes));
    if (cube) {
        for (int64_t s = 0; s < n; s += step) sum_slab(cube->data() + s * layer * bytes, s, std::min(n, s + step));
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
    read_slab(cur, 0);
    for (int64_t s = 0; s < n; s += step) {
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

// the gradient planes g[p * 9 + a * 3 + b] = dv_a/dx_b of the planes 'idx' normal to 'axis', one pass for all
std::vector<std::vector<double>> compute_gradient_planes(const OutputSet& o, const FieldFile* vf, int axis,
                                                         const std::vector<int64_t>& idx) {
    const int64_t n = o.n;
    for (int64_t index : idx)
        if (axis < 0 || axis > 2 || index < 0 || index >= n)
            throw std::runtime_error("plane " + std::to_string(index) + " along axis " + std::to_string(axis) +
                                     " is outside an " + std::to_string(n) + "^3 grid");
    const double box = o.length()[0];
    const auto Kd = derivative_kernel(n, box);
    std::vector<std::vector<double>> w;
    for (int64_t index : idx) {
        std::vector<double> wk(static_cast<size_t>(n));
        for (int64_t j = 0; j < n; j++) wk[size_t(j)] = Kd[size_t(((index - j) % n + n) % n)];
        w.push_back(std::move(wk));
    }
    GradPass gp = o.bytes == 4 ? gradient_pass<float>(o, vf, axis, idx, w) : gradient_pass<double>(o, vf, axis, idx, w);
    int rest[2], r = 0;
    for (int a = 0; a < 3; a++)
        if (a != axis) rest[r++] = a;
    std::vector<std::vector<double>> out;
    for (size_t q = 0; q < idx.size(); q++) {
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
// mean_field_gradient_plane for several planes: the cached ones as kept, the rest found in one pass and kept as one
std::vector<std::shared_ptr<const std::vector<double>>> gradient_planes(const OutputSet& o, int axis,
                                                                        const std::vector<int64_t>& indices) {
    const FieldFile* vf = o.file("velocity");
    if (!vf) throw std::runtime_error("no velocity grid");
    const auto key = cube_key(vf->path);
    if (!key) throw std::runtime_error(vf->path + " cannot be read");
    std::vector<std::shared_ptr<const std::vector<double>>> out(indices.size());
    std::vector<int64_t> missing;
    {
        std::lock_guard<std::mutex> l(g_lock);
        for (size_t q = 0; q < indices.size(); q++) {
            const MfKey k{*key, axis, indices[q], o.length()[0]};
            for (auto it = g_mf.begin(); it != g_mf.end(); ++it)
                if (it->first == k) {
                    g_mf.splice(g_mf.end(), g_mf, it);
                    out[q] = g_mf.back().second;
                    break;
                }
            if (!out[q] && std::find(missing.begin(), missing.end(), indices[q]) == missing.end())
                missing.push_back(indices[q]);
        }
    }
    if (missing.empty()) return out;
    auto found = compute_gradient_planes(o, vf, axis, missing);
    std::lock_guard<std::mutex> l(g_lock);
    g_mf.remove_if([&](const auto& e) { return e.first.key.path == key->path && !(e.first.key == *key); });
    for (size_t m = 0; m < missing.size(); m++) {
        auto g = std::make_shared<const std::vector<double>>(std::move(found[m]));
        for (size_t q = 0; q < indices.size(); q++)
            if (indices[q] == missing[m]) out[q] = g;
        const int64_t nb = int64_t(g->size() * sizeof(double)), budget = std::min(kMfPlaneBytes, budget_now() / 4);
        if (nb <= budget) {
            int64_t used = 0;
            for (const auto& e : g_mf) used += int64_t(e.second->size() * sizeof(double));
            while (!g_mf.empty() && used + nb > budget) {
                used -= int64_t(g_mf.front().second->size() * sizeof(double));
                g_mf.pop_front();
            }
            g_mf.emplace_back(MfKey{*key, axis, missing[m], o.length()[0]}, g);
        }
    }
    return out;
}
}  // namespace

std::vector<double> mean_field_gradient_plane(const OutputSet& o, int axis, int64_t index) {
    return *gradient_planes(o, axis, {index})[0];
}

std::vector<double> mean_field_from_gradient(const std::vector<double>& g, int64_t cells, const std::string& name,
                                             int bytes, std::optional<double> scale_factor,
                                             std::optional<double> hubble_h, double lambda_th) {
    auto combine = [&](const std::vector<std::tuple<int, int, double>>& t, int64_t i) {
        double s = 0.0;
        for (const auto& [a, b, coef] : t) s = s + coef * g[size_t(i * 9 + a * 3 + b)];
        return s;
    };
    if (name == "vweb" || name == "vweb_eigenvalues") {
        const auto tensor = velgrad_terms("vweb_tensor");
        const double sqrt_a = scale_factor && *scale_factor > 0 ? std::sqrt(*scale_factor) : 1.0;
        const double h0 = hubble_h && *hubble_h > 0 ? 100.0 * *hubble_h : 1.0;
        const double norm = -sqrt_a / (2.0 * h0);
        const bool eig = name == "vweb_eigenvalues";
        std::vector<double> out(static_cast<size_t>(cells * (eig ? 3 : 1)));
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < cells; i++) {
            double c[6];
            for (int k = 0; k < 6; k++) c[k] = norm * to_real(combine(tensor[size_t(k)], i), bytes);
            double e[3];
            eigen3_desc(c[0], c[1], c[2], c[3], c[4], c[5], e);
            if (eig) {
                for (int k = 0; k < 3; k++) out[size_t(i * 3 + k)] = to_real(e[k], bytes);
            } else {
                int count = 0;
                for (int k = 0; k < 3; k++)
                    count += bytes == 4 ? int(float(e[k]) > float(lambda_th)) : int(e[k] > lambda_th);
                out[size_t(i)] = double(count);
            }
        }
        return out;
    }
    const auto terms = velgrad_terms(name);
    const int nc = int(terms.size());
    std::vector<double> out(static_cast<size_t>(cells * nc));
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < cells; i++)
        for (int c = 0; c < nc; c++) out[size_t(i * nc + c)] = to_real(combine(terms[size_t(c)], i), bytes);
    return out;
}

namespace {
// the grid 'lamina meanfield' wrote of a mean-field derivative, when it did
std::optional<FieldFile> written_mean_field(const OutputSet& o, const std::string& name) {
    const FieldFile* vel = o.file("velocity");
    if (!vel || o.dim != 3 || !o.box) return std::nullopt;
    const auto written = mean_field_files(vel->path, o.length()[0]);
    const auto it = written.find(name);
    if (it == written.end()) return std::nullopt;
    const int nc = ncomp_of(name, 3);
    struct stat st {};
    if (::stat(it->second.c_str(), &st) != 0 || int64_t(st.st_size) != o.n * o.n * o.n * nc * o.bytes) return std::nullopt;
    return FieldFile{name, it->second, nc, vel->averaged};
}

// a mean-field derivative's values on a plane from its velocity gradient there
std::vector<double> mean_values(const OutputSet& o, const std::string& name, const std::vector<double>& g) {
    const bool web = name == "vweb" || name == "vweb_eigenvalues";
    const auto a = o.redshift ? std::optional<double>(1.0 / (1.0 + *o.redshift)) : std::nullopt;
    return mean_field_from_gradient(g, o.n * o.n, name, o.bytes, a, web ? o.header_hubble() : std::nullopt,
                                    web ? run_lambda_th(o.root + ".runlog") : 0.3);
}

// the plane a map takes its values from: as stored (components last), or the mean field from the velocity
std::vector<double> slice_source(const OutputSet& o, const std::string& name, int axis, int64_t index,
                                 const std::string& gradient) {
    const bool mean = o.from_velocity(name, gradient);
    if (mean) {
        if (const auto ff = written_mean_field(o, name)) return raw_plane(o, *ff, axis, index);
        return mean_values(o, name, mean_field_gradient_plane(o, axis, index));
    }
    const FieldFile* f = o.file(name);
    if (!f) throw std::runtime_error("no " + name + " grid");
    return raw_plane(o, *f, axis, index);
}
}  // namespace

Plane slice(const OutputSet& o, const std::string& name, int axis, std::optional<int64_t> index_in,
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

std::vector<Plane> slices(const OutputSet& o, const std::string& name, int axis, const std::vector<int64_t>& indices,
                          const std::string& component, const std::string& gradient) {
    std::vector<Plane> out;
    const bool batch = indices.size() > 1 && o.dim == 3 && o.box && o.from_velocity(name, gradient) &&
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
        auto g = gradient_planes(o, axis, part);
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
    if (name == "tweb" || name == "vweb" || component == "class") return "a class map shows one plane";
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
        for (const Plane& p : slices(o, name, 0, range_planes(o.n, planes), component, gradient)) {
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
        const std::string root = (fs::path(vouched.begin()->second).parent_path() / o->prefix).string();
        auto c = std::make_shared<OutputSet>(root, o->box, o->redshift, o->title, 3, o->sim, o->snap);
        std::set<std::string> keep;
        for (const auto& [k, v] : vouched) keep.insert(fs::path(v).lexically_normal().string());
        std::vector<FieldFile> files;
        if (c->n == level)
            for (const auto& f : c->files)
                if (keep.count(fs::path(f.path).lexically_normal().string())) files.push_back(f);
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
        const unsigned nt = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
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
    if (name == "tweb" || name == "vweb") return "a class map is not smoothed";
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
        return written ? "the mean field from the velocity is smoothed in 2D only"
                       : "this map is computed slice by slice from the velocity (the mean field)";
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
    if (f->ncomp == 1 && !is_curl_field(name)) {
        for (int64_t i = 0; i < cells; i++) (*cube)[size_t(i)] = float(value_at(raw->data(), i, o.bytes));
        gauss3d(*cube, n, n, n, sigma, o.wraps());
        const double factor = o.velocity_factor(name);
        if (factor != 1.0)
            for (float& v : *cube) v *= float(factor);
    } else {                                // a vector's or tensor's component: the map's values first, in chunks
        const int64_t chunk = std::max<int64_t>(1, int64_t(4) << 20);
        std::vector<double> part;
        for (int64_t s = 0; s < cells; s += chunk) {
            const int64_t k = std::min(chunk, cells - s);
            part.resize(size_t(k * f->ncomp));
            for (int64_t i = 0; i < k * f->ncomp; i++) part[size_t(i)] = value_at(raw->data(), s * f->ncomp + i, o.bytes);
            const auto vals = component_values(o, name, part, k, component);
            for (int64_t i = 0; i < k; i++) (*cube)[size_t(s + i)] = float(vals[size_t(i)]);
        }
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

std::optional<FullLoadPlan> full_load_plan(const std::shared_ptr<const OutputSet>& o, const std::string& name,
                                           const std::string& component, const std::string& gradient) {
    if (!o || o->dim != 3 || o->parent || o->from_velocity(name, gradient)) return std::nullopt;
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
    auto out = std::make_shared<std::vector<float>>(static_cast<size_t>(cells));
    const int64_t layer = n * n * nc * item;
    const int64_t step = std::max<int64_t>(1, kReadChunk / layer);
    const int fd = ::open(f->path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error(fs::path(f->path).filename().string() + " cannot be read");
    struct Close {
        int fd;
        ~Close() { ::close(fd); }
    } closer{fd};
    std::vector<char> buf;
    std::vector<double> arr;
    for (int64_t i0 = 0; i0 < n; i0 += step) {
        if (progress.cancel.load()) throw LoadCancelled("the load was stopped");
        const int64_t k = std::min(step, n - i0), want = k * layer;
        buf.resize(size_t(want));
        int64_t got = 0;
        while (got < want) {
            const ssize_t r = ::pread(fd, buf.data() + got, size_t(want - got), off_t(i0 * layer + got));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0)
                throw std::runtime_error(fs::path(f->path).filename().string() +
                                         (r == 0 ? ": shorter than its grid" : ": cannot be read"));
            got += r;
        }
        arr.resize(size_t(k * n * n * nc));
        for (size_t q = 0; q < arr.size(); q++) arr[q] = value_at(buf.data(), int64_t(q), int(item));
        const auto vals = component_values(o, name, arr, k * n * n, plan.component);
        float* dst = out->data() + i0 * n * n;
        for (size_t q = 0; q < vals.size(); q++) dst[q] = float(vals[q]);
        progress.done.fetch_add(want);
    }
    const auto key = comp_key(o, name, plan.component);
    std::lock_guard<std::mutex> l(g_lock);
    if (gen != g_drop_gen || out_bytes > budget_now() || !key || *key != plan.key) return;   // dropped, or rewritten
    make_room_locked(out_bytes);
    g_comp.emplace_back(*key, out);
}

std::shared_ptr<const std::vector<float>> component_cube(const OutputSet& o, const std::string& name,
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
