/* Replaced global operator new/delete routing >= threshold allocations to mmap'ed scratch files (design: scratch_alloc.h).
 * Linked into the binaries only (libDTFE links scratch_alloc_stub.cc). Everything here must be allocation-free: a fixed
 * slot table, snprintf into stack buffers, no std::string (an allocation under our own mutex would deadlock). */

#include "scratch_alloc.h"

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

#include "posix_compat.h"
#include <pthread.h>
#ifdef _WIN32
#include <malloc.h>     // _aligned_malloc / _aligned_free (no windows.h here: its typedefs clash with -DDOUBLE)
#endif

namespace
{
    std::atomic<bool> g_enabled{false};
    std::size_t       g_threshold = ~std::size_t(0);
    char              g_dir[1024] = {0};
    std::atomic<std::int64_t> g_liveBytes{0};
    std::atomic<long> g_totalAllocs{0};

    // Registry of live scratch mappings: a fixed slot table, linear scan, never allocates; if full, the allocation
    // falls back to the heap. EVERYTHING here must be trivially destructible: operator delete runs during exit-time
    // static destruction of other translation units, so the lock is a statically initialized pthread mutex.

    // Deleting an ordinary heap pointer takes no lock (a global one would serialize partitions): slot pointers are
    // atomics published with release ordering BEFORE the mapping is handed out; freeImpl rules a pointer out via
    // [g_lo, g_hi) or a scan of the used slots. The mutex only guards creating or unmapping a mapping.
    struct Slot { std::atomic<void*> p; std::size_t sz; void *h; };   // std::atomic<void*>: trivially destructible
                                                                     // (h: Windows, the scratch file's handle)
    constexpr int kSlots = 512;
    Slot            g_slots[kSlots] = {};
    std::atomic<int>            g_slotHigh{0};                      // one past the highest slot ever used
    std::atomic<std::uintptr_t> g_lo{~std::uintptr_t(0)}, g_hi{0};  // address span of all mappings made
    pthread_mutex_t g_mtx = PTHREAD_MUTEX_INITIALIZER;
    std::atomic<std::uint64_t> g_counter{0};
    std::atomic<bool> g_warnedFallback{false};
    std::atomic<long> g_zeroFillMoves{0};
    std::atomic<std::int64_t> g_pendingBytes{0}, g_pendingPeak{0};   // zero fills in memory now, and at most
    std::atomic<bool> g_warnedMove{false};

    // ZeroFillScope (scratch_alloc.h): the mappings made in this thread while a scope is open, handed out as
    // anonymous memory and moved onto their scratch file (still open here, already unlinked) when it closes.
    // Plain thread-local data: no constructor, nothing to destroy.
    struct Pending { void *p; std::size_t sz; int fd; };
    constexpr int kPending = 8;
    thread_local int     t_scopeDepth = 0;
    thread_local int     t_nPending = 0;
    thread_local Pending t_pending[kPending];

    struct MutexGuard
    {
        explicit MutexGuard(pthread_mutex_t &m) : m_(m) { pthread_mutex_lock(&m_); }
        ~MutexGuard() { pthread_mutex_unlock(&m_); }
        pthread_mutex_t &m_;
    };

    inline std::size_t roundToPage(std::size_t sz)
    {
        std::size_t const page = std::size_t( sysconf(_SC_PAGESIZE) );
        return (sz + page - 1) / page * page;
    }

    void *scratchTryMap(std::size_t sz)
    {
        if ( not g_enabled.load(std::memory_order_acquire) or sz < g_threshold )
            return nullptr;

        std::size_t const mapSz = roundToPage(sz);

        // refuse to start a mapping the volume cannot hold (2 GB safety margin): a full disk
        // later means SIGBUS on a dirty-page writeback, which is far worse than a heap fallback
        struct statvfs vfs;
        if ( statvfs(g_dir, &vfs) == 0 )
        {
            double const freeBytes = double(vfs.f_bavail) * double(vfs.f_frsize);
            if ( freeBytes < double(mapSz) + 2.e9 )
            {
                if ( not g_warnedFallback.exchange(true) )
                    std::fprintf( stderr, "SCRATCH: only %.1f GB free in '%s' but %.1f GB requested; "
                                          "falling back to heap for this and any further oversized "
                                          "allocation that does not fit (expect swapping).\n",
                                  freeBytes/1.e9, g_dir, mapSz/1.e9 );
                return nullptr;
            }
        }

        char path[1200];
        std::snprintf( path, sizeof(path), "%s/dtfe_scratch_%ld_%llu.mem",
                       g_dir, long(getpid()),
                       (unsigned long long) g_counter.fetch_add(1) );
#ifdef _WIN32
        // Windows: a file that deletes itself once its handle is closed, which this block keeps until it is freed (or
        // the system at any exit, a crash included), mapped through a section. No zero-fill route (macOS only).
        bool const zeroFill = false;
        void *handle = nullptr;
        void *p = lamina_map_scratch( path, mapSz, &handle );
        if ( p == nullptr )
            return nullptr;
#else
        void *const handle = nullptr;
        int const fd = ::open( path, O_CREAT | O_EXCL | O_RDWR, 0600 );
        if ( fd < 0 )
            return nullptr;
        if ( ::ftruncate( fd, off_t(mapSz) ) != 0 )
        {
            ::close(fd); ::unlink(path);
            return nullptr;
        }
        // inside a ZeroFillScope: anonymous memory now, the file mapped over it when the scope closes (the fd
        // stays open until then); else the file mapping right away
        bool const zeroFill = t_scopeDepth > 0 and t_nPending < kPending;
        void *p = zeroFill ? ::mmap( nullptr, mapSz, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0 )
                           : ::mmap( nullptr, mapSz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0 );
        // the name is dropped IMMEDIATELY: the mapping keeps the storage alive, and the kernel
        // reclaims it when the process exits -- normally or by crash. No stale files possible.
        ::unlink(path);
        if ( p == MAP_FAILED )
        {
            ::close(fd);
            return nullptr;
        }
        if ( zeroFill )
        {
            t_pending[t_nPending++] = Pending{ p, mapSz, fd };
            std::int64_t const now = g_pendingBytes += std::int64_t(mapSz);
            std::int64_t most = g_pendingPeak.load();
            while ( now > most and not g_pendingPeak.compare_exchange_weak( most, now ) ) {}
        }
        else
            ::close(fd);
#endif

        {
            MutexGuard lock(g_mtx);
            for (int i = 0; i < kSlots; ++i)
                if ( g_slots[i].p.load(std::memory_order_relaxed) == nullptr )
                {
                    g_slots[i].sz = mapSz;
                    g_slots[i].h = handle;
                    std::uintptr_t const a = reinterpret_cast<std::uintptr_t>(p);
                    if ( a < g_lo.load(std::memory_order_relaxed) )
                        g_lo.store(a, std::memory_order_release);
                    if ( a + mapSz > g_hi.load(std::memory_order_relaxed) )
                        g_hi.store(a + mapSz, std::memory_order_release);
                    if ( i + 1 > g_slotHigh.load(std::memory_order_relaxed) )
                        g_slotHigh.store(i + 1, std::memory_order_release);
                    g_slots[i].p.store(p, std::memory_order_release);   // publish last
                    g_liveBytes  += std::int64_t(mapSz);
                    g_totalAllocs += 1;
                    return p;
                }
        }
#ifdef _WIN32
        lamina_unmap_scratch( p, handle );   // table full: extremely unlikely, but stay correct
        (void)zeroFill;
#else
        ::munmap(p, mapSz);   // table full: extremely unlikely, but stay correct
        if ( zeroFill )
        {
            ::close( t_pending[--t_nPending].fd );
            g_pendingBytes -= std::int64_t(mapSz);
        }
#endif
        return nullptr;
    }

    // a pending mapping of this thread released before its scope closed: forget it (and its file)
    void dropPending(void *p)
    {
        for (int i = 0; i < t_nPending; ++i)
            if ( t_pending[i].p == p )
            {
                ::close( t_pending[i].fd );
                t_pending[i].p = nullptr;
                g_pendingBytes -= std::int64_t(t_pending[i].sz);
            }
    }

    // the outermost scope closed: map each pending block's file over it. The block holds zeros only (the scope's
    // contract) and the fresh file reads as zeros, so the contents do not change. Should the remap fail, the block
    // simply stays anonymous memory: correct, only not disk-backed.
    void settlePending()
    {
        for (int i = 0; i < t_nPending; ++i)
        {
            Pending const &q = t_pending[i];
            if ( q.p == nullptr ) continue;
            void *r = ::mmap( q.p, q.sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, q.fd, 0 );
            if ( r == q.p )
                g_zeroFillMoves += 1;
            else if ( not g_warnedMove.exchange(true) )
                std::fprintf( stderr, "SCRATCH: could not move a zero-filled %.1f GB grid onto its scratch file "
                                      "(errno %d); it stays in memory.\n", q.sz/1.e9, errno );
            ::close( q.fd );
            g_pendingBytes -= std::int64_t(q.sz);
        }
        t_nPending = 0;
    }

    // true (+ unmap) when p was one of ours; false = ordinary heap pointer
    bool scratchRelease(void *p)
    {
        if ( g_totalAllocs.load(std::memory_order_relaxed) == 0 )
            return false;     // nothing ever mapped
        // lock-free: outside every mapping ever made, or in no used slot => an ordinary heap pointer
        std::uintptr_t const a = reinterpret_cast<std::uintptr_t>(p);
        if ( a < g_lo.load(std::memory_order_acquire) or a >= g_hi.load(std::memory_order_acquire) )
            return false;
        int const high = g_slotHigh.load(std::memory_order_acquire);
        bool ours = false;
        for (int i = 0; i < high and not ours; ++i)
            ours = ( g_slots[i].p.load(std::memory_order_acquire) == p );
        if ( not ours )
            return false;
        if ( t_nPending > 0 ) dropPending(p);
        MutexGuard lock(g_mtx);
        for (int i = 0; i < kSlots; ++i)
            if ( g_slots[i].p.load(std::memory_order_relaxed) == p )
            {
#ifdef _WIN32
                lamina_unmap_scratch( p, g_slots[i].h );   // (the file deletes itself)
                g_slots[i].h = nullptr;
#else
                ::munmap( p, g_slots[i].sz );
#endif
                g_liveBytes -= std::int64_t(g_slots[i].sz);
                g_slots[i].p.store(nullptr, std::memory_order_release);
                g_slots[i].sz = 0;
                return true;
            }
        return false;
    }

    inline void *allocImpl(std::size_t sz)
    {
        if ( void *p = scratchTryMap(sz) )
            return p;
        return std::malloc( sz ? sz : 1 );
    }

    inline void *allocAlignedImpl(std::size_t sz, std::size_t al)
    {
        // mmap memory is page-aligned, satisfying any alignment up to the page size
        if ( al <= std::size_t(sysconf(_SC_PAGESIZE)) )
            if ( void *p = scratchTryMap(sz) )
                return p;
#ifdef _WIN32
        return _aligned_malloc( sz ? sz : 1, al < sizeof(void*) ? sizeof(void*) : al );
#else
        void *p = nullptr;
        if ( posix_memalign( &p, al < sizeof(void*) ? sizeof(void*) : al, sz ? sz : 1 ) != 0 )
            return nullptr;
        return p;
#endif
    }

    inline void freeImpl(void *p)
    {
        if ( p == nullptr ) return;
        if ( scratchRelease(p) ) return;
        std::free(p);   // covers malloc AND posix_memalign pointers
    }

    // the aligned deletes (Windows: _aligned_malloc's blocks need _aligned_free; elsewhere freeImpl)
    inline void freeAlignedImpl(void *p)
    {
#ifdef _WIN32
        if ( p == nullptr ) return;
        if ( scratchRelease(p) ) return;
        _aligned_free(p);
#else
        freeImpl(p);
#endif
    }
}

namespace ScratchAlloc
{
    bool scratchArm(char const *dir, std::size_t thresholdBytes)
    {
        std::snprintf( g_dir, sizeof(g_dir), "%s", dir );
        g_threshold = thresholdBytes;
        g_enabled.store( true, std::memory_order_release );
        return true;
    }
    bool scratchOn() { return g_enabled.load( std::memory_order_acquire ); }
    std::int64_t scratchLiveBytes()   { return g_liveBytes.load(); }
#if defined(__APPLE__)
    std::int64_t scratchUnwrittenBytes() { return g_liveBytes.load(); }
#else
    std::int64_t scratchUnwrittenBytes() { return 0; }
#endif
    long scratchTotalAllocs() { return g_totalAllocs.load(); }
    long scratchZeroFillMoves() { return g_zeroFillMoves.load(); }
    std::int64_t scratchZeroFillPeak() { return g_pendingPeak.load(); }

    // macOS only (scratch_alloc.h): on Linux the anonymous zeros would all be resident until the remap
    // (SCRATCH_ZERO_FILL_ANYWHERE: tests/scratch_fill_check.cpp)
#if defined(__APPLE__) || defined(SCRATCH_ZERO_FILL_ANYWHERE)
    ZeroFillScope::ZeroFillScope(bool on) : on_( on and g_enabled.load(std::memory_order_acquire) )
#else
    ZeroFillScope::ZeroFillScope(bool on) : on_( false )
#endif
    {
        (void)on;
        if ( on_ ) ++t_scopeDepth;
    }
    ZeroFillScope::~ZeroFillScope()
    {
        if ( on_ and --t_scopeDepth == 0 and t_nPending > 0 )
            settlePending();
    }
}

// ------------------------- replaced global allocation functions -------------------------
// The full replaceable set: plain, nothrow, array, sized-delete and aligned variants. Every
// delete funnels through freeImpl's registry check, so any new/delete pairing is safe.

void *operator new(std::size_t sz)
{
    if ( void *p = allocImpl(sz) ) return p;
    throw std::bad_alloc();
}
void *operator new[](std::size_t sz)
{
    if ( void *p = allocImpl(sz) ) return p;
    throw std::bad_alloc();
}
void *operator new(std::size_t sz, std::nothrow_t const &) noexcept  { return allocImpl(sz); }
void *operator new[](std::size_t sz, std::nothrow_t const &) noexcept{ return allocImpl(sz); }

void *operator new(std::size_t sz, std::align_val_t al)
{
    if ( void *p = allocAlignedImpl(sz, std::size_t(al)) ) return p;
    throw std::bad_alloc();
}
void *operator new[](std::size_t sz, std::align_val_t al)
{
    if ( void *p = allocAlignedImpl(sz, std::size_t(al)) ) return p;
    throw std::bad_alloc();
}
void *operator new(std::size_t sz, std::align_val_t al, std::nothrow_t const &) noexcept
{ return allocAlignedImpl(sz, std::size_t(al)); }
void *operator new[](std::size_t sz, std::align_val_t al, std::nothrow_t const &) noexcept
{ return allocAlignedImpl(sz, std::size_t(al)); }

void operator delete(void *p) noexcept                                   { freeImpl(p); }
void operator delete[](void *p) noexcept                                 { freeImpl(p); }
void operator delete(void *p, std::size_t) noexcept                      { freeImpl(p); }
void operator delete[](void *p, std::size_t) noexcept                    { freeImpl(p); }
void operator delete(void *p, std::nothrow_t const &) noexcept           { freeImpl(p); }
void operator delete[](void *p, std::nothrow_t const &) noexcept         { freeImpl(p); }
void operator delete(void *p, std::align_val_t) noexcept                 { freeAlignedImpl(p); }
void operator delete[](void *p, std::align_val_t) noexcept               { freeAlignedImpl(p); }
void operator delete(void *p, std::size_t, std::align_val_t) noexcept    { freeAlignedImpl(p); }
void operator delete[](void *p, std::size_t, std::align_val_t) noexcept  { freeAlignedImpl(p); }
