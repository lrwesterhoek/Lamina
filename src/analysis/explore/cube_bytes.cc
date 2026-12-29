// A whole grid file in memory: see cube_bytes.h.
#include "cube_bytes.h"

#include "../../posix_compat.h"
#include <signal.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>

#include "../base/disk_speed.h"
#include "grid_reads.h"
#include "../../env_knobs.h"

namespace lamina::explore {

using namespace grids;

namespace {

// ---- the mapped files' address ranges, for the SIGBUS handler: a page that cannot be read (its disk unplugged, the
// file cut short under the mapping) becomes a page of zeros and its mapping is marked lost, in place of a crash
constexpr int kSlots = 64;
struct MapSlot {
    std::atomic<uintptr_t> lo{0}, hi{0};
    std::atomic<bool> lost{false};
};
struct Mappings {
    MapSlot slots[kSlots];                       // (atomics: nothing to destroy)
    std::mutex& lock = *new std::mutex;          // (never destroyed: a cached cube may end after the globals)
#ifndef _WIN32
    struct sigaction prev_bus {};
    long page = 0;
#endif
} g_mapped;

#ifndef _WIN32
void on_bus(int sig, siginfo_t* si, void* ctx) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(si ? si->si_addr : nullptr);
    for (auto& sl : g_mapped.slots) {
        const uintptr_t lo = sl.lo.load(std::memory_order_acquire), hi = sl.hi.load(std::memory_order_acquire);
        if (lo && lo <= a && a < hi) {
            const uintptr_t pg = a & ~uintptr_t(g_mapped.page - 1);
            void* r = ::mmap(reinterpret_cast<void*>(pg), size_t(g_mapped.page), PROT_READ, MAP_FIXED | MAP_PRIVATE | MAP_ANON,
                             -1, 0);
            if (r != MAP_FAILED) {
                sl.lost.store(true, std::memory_order_release);
                return;                             // the read is tried again: zeros
            }
        }
    }
    // not a mapped grid's page: what would have happened without this handler
    if (g_mapped.prev_bus.sa_flags & SA_SIGINFO) {
        if (g_mapped.prev_bus.sa_sigaction) {
            g_mapped.prev_bus.sa_sigaction(sig, si, ctx);
            return;
        }
    } else if (g_mapped.prev_bus.sa_handler != SIG_DFL && g_mapped.prev_bus.sa_handler != SIG_IGN && g_mapped.prev_bus.sa_handler) {
        g_mapped.prev_bus.sa_handler(sig);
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
        g_mapped.page = ::sysconf(_SC_PAGESIZE) > 0 ? ::sysconf(_SC_PAGESIZE) : 4096;
        struct sigaction sa {};
        sa.sa_sigaction = on_bus;
        sa.sa_flags = SA_SIGINFO | SA_NODEFER;
        sigemptyset(&sa.sa_mask);
        ::sigaction(SIGBUS, &sa, &g_mapped.prev_bus);
    });
#endif
}
int64_t steady_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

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
    g_mapped.slots[slot_].lo.store(0, std::memory_order_release);
    g_mapped.slots[slot_].hi.store(0, std::memory_order_release);
    ::munmap(const_cast<char*>(p_), len_);
    std::lock_guard<std::mutex> l(g_mapped.lock);
    g_mapped.slots[slot_].lost.store(false);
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
bool CubeBytes::lost() const { return slot_ >= 0 && g_mapped.slots[slot_].lost.load(std::memory_order_acquire); }

std::shared_ptr<CubeBytes> CubeBytes::map(const std::string& path, int64_t nbytes) {
    if (Env::flag("LAMINA_NO_MMAP")) return nullptr;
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
        std::lock_guard<std::mutex> l(g_mapped.lock);
        for (int i = 0; i < kSlots && slot < 0; i++)
            if (g_mapped.slots[i].lo.load() == 0 && g_mapped.slots[i].hi.load() != 1) {
                slot = i;
                g_mapped.slots[i].hi.store(1);             // taken (no range yet)
            }
    }
    if (slot < 0) {
        ::close(fd);
        return nullptr;                             // (64 mapped at once: read into memory instead)
    }
    void* p = ::mmap(nullptr, size_t(nbytes), PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);                                    // (the mapping keeps the file)
    if (p == MAP_FAILED) {
        g_mapped.slots[slot].hi.store(0);
        return nullptr;
    }
    std::shared_ptr<CubeBytes> c(new CubeBytes());
    c->p_ = static_cast<const char*>(p);
    c->n_ = c->len_ = size_t(nbytes);
    c->slot_ = slot;
    g_mapped.slots[slot].lost.store(false);
    g_mapped.slots[slot].lo.store(reinterpret_cast<uintptr_t>(p), std::memory_order_release);
    g_mapped.slots[slot].hi.store(reinterpret_cast<uintptr_t>(p) + size_t(nbytes), std::memory_order_release);
    return c;
}

}  // namespace lamina::explore
