// Who goes first when Explore reads and computes: what the user waits for before the loads and passes ahead of the user. A
// thread says what its work is with one of the marks below, for as long as that lasts.
#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>

#include "../base/cancel.h"
#include "explore_data.h"

namespace lamina::explore {

// while one lives on a thread, a map is being made there: background whole-grid loads (load_full) pause between their
// chunks so the map's own reads go first, at most 30 s in all per file (a map that waits for such a load lets it go
// on meanwhile). reads_done(): this thread's maps have read what they need (the rest is computing), loads go on.
// Pause: this thread waits on another one (that may wait on a load): its holds let the loads go on meanwhile
struct ForegroundRead {
    ForegroundRead();
    ~ForegroundRead();
    ForegroundRead(const ForegroundRead&) = delete;
    ForegroundRead& operator=(const ForegroundRead&) = delete;
    static void reads_done();
    struct Pause {
        Pause();
        ~Pause();
        Pause(const Pause&) = delete;
        Pause& operator=(const Pause&) = delete;
    private:
        int n_ = 0, c_ = 0;
    };
};
// while one lives on a thread, a map is being computed there or its contour lines traced: the passes ahead of the user
// on the CPU (BackgroundWork) pause between their slabs, at most 250 ms a time and 2 s in all per pass, so the map
// has the cores. A ForegroundRead::Pause on the thread lets them go on meanwhile (it may wait on one of them).
struct ForegroundCompute {
    ForegroundCompute();
    ~ForegroundCompute();
    ForegroundCompute(const ForegroundCompute&) = delete;
    ForegroundCompute& operator=(const ForegroundCompute&) = delete;
};
// while one lives on a thread, that thread works ahead of the user (colour ranges, planes ahead): its passes over a
// velocity grid pause between their slabs while a map is being made (ForegroundRead), at most 30 s in all per pass.
// On macOS the thread runs at the utility QoS class meanwhile (lower_thread_qos, util.h)
struct BackgroundWork {
    BackgroundWork();
    ~BackgroundWork();
    BackgroundWork(const BackgroundWork&) = delete;
    BackgroundWork& operator=(const BackgroundWork&) = delete;
};
bool background_thread();                 // a BackgroundWork lives on this thread
// while one lives on a BackgroundWork thread, its work is what the map shown waits for (the colour range of the view
// itself): the thread runs at its usual QoS class meanwhile and does not pause for maps being computed
struct UrgentWork {
    UrgentWork();
    ~UrgentWork();
    UrgentWork(const UrgentWork&) = delete;
    UrgentWork& operator=(const UrgentWork&) = delete;
};
// a whole-grid load's progress, and what stops it
struct LoadProgress {
    std::atomic<bool> cancel{false};
    std::atomic<bool> background{false};     // a load ahead of the user: it also pauses while a map waits for another
    std::atomic<int64_t> done{0}, total{0};
    std::atomic<int> awaited{0};             // maps waiting for this very load (await_loading): it never pauses for them
    std::atomic<bool> was_ahead{false};      // ... and it was ahead of the user until they came
    const std::atomic<bool>* cancel_too = nullptr;   // another job's stop flag (flow lines'), read beside 'cancel'
};
struct LoadCancelled : Cancelled {
    LoadCancelled() : Cancelled("the load was stopped") {}
};

// ---- for the parts that read grids
namespace grids {

// a pass over a whole grid that several may wait for
struct AheadPass {
    bool background = false;              // made by work ahead of the user (a BackgroundWork thread, not urgent)
    std::atomic<int> waiting{0};          // the threads that wait for it
    std::atomic<bool> boost{false};       // a map (or the shown view's range) now waits for it: full speed
    std::atomic<bool> dropped{false};     // given up while nobody waited (GivenUp): what it finds is used no more
};
// the marks of the thread that asks
struct Marks {
    int foreground = 0;                   // its ForegroundReads holding ...
    int released = 0;                     // ... and those let go (reads_done)
    int computing = 0;                    // its ForegroundComputes
    int background = 0, urgent = 0;       // its BackgroundWorks, its UrgentWorks
    int preview = 0;                      // its PreviewReads
    int qos_before = -1;                  // its QoS class before the first BackgroundWork (lower_thread_qos)
    AheadPass* pass = nullptr;            // the pass it makes ...
    bool boosted = false;                 // ... sped up for one waiting on it (boost_pass_if_asked)
    bool passing = false;                 // it reads planes no map shows (PlanesPassing)
};
Marks& marks();
// how many threads hold which (never destroyed: read by loads at exit)
struct Counts {
    std::atomic<int> foreground{0}, computing{0}, previews{0};
    // maps waiting for a background load (await_loading): work ahead of the user pauses for them too, so the load they wait
    // for has the disk to itself
    std::atomic<int> awaited{0};
    // the colour ranges the user waits for (UrgentWork: the map shown in colours for now): work ahead pauses for them too,
    // so the shown map's whole-cube pass has the disk (the Mac's cold T7 output: 19.4 s to its colours beside the velocity's
    // pass ahead, 4.9 s without it)
    std::atomic<int> urgent{0};
};
Counts& counts();
// Is the work of the thread this was made on given up (cancel.h)? Asked by every thread that works for it. A pass ahead
// of the user that somebody has come to wait for goes on to its end; once one of its threads was told yes, and left
// some of the sums out, the answer stays yes for whoever comes to wait after that (they find the planes themselves)
struct GivenUp {
    const std::atomic<bool>* flag = cancel_flag();
    AheadPass* pass = marks().pass;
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
// the thread-local marks of the thread whose work this is (taken where the work started: readers it spawns have none)
struct AheadOf {
    bool background = false, urgent = false, boosted = false;
    AheadPass* pass = nullptr;
    const std::atomic<int>* wanted = nullptr;      // (above 0: the user waits for this very read, LoadJob::wanted)
};
inline AheadOf ahead_here() { return AheadOf{marks().background > 0, marks().urgent > 0, marks().boosted, marks().pass}; }
// some map or the shown view's range may be waiting (cheap: three counters; yield_to_maps says whether to pause)
inline bool maps_may_wait() { return counts().foreground.load() > 0 || counts().awaited.load() > 0 || counts().urgent.load() > 0; }
// a background load's pause for maps being made: until none is, at most 'left' in all (taken off it: a load that
// is somehow waited for by a map still ends); false once the load is cancelled; 'waited' set when it paused
bool yield_to_maps(LoadProgress* progress, std::chrono::steady_clock::duration& left, std::atomic<bool>& waited,
                   const AheadOf& me = ahead_here(), const GivenUp& given_up = {});
// work ahead of the user (a BackgroundWork thread) waits here between its slabs while a map is computed
// (ForegroundCompute), each time at most 250 ms and in all at most 'left'
void yield_cpu_to_maps(std::chrono::steady_clock::duration& left);
// a pass ahead of the user that a map now waits for (AheadPass::boost): the thread making it back at its own QoS class
// for the rest of it, without pausing (its OpenMP workers are at the default class throughout)
void boost_pass_if_asked();

// ---- the coarse copy of a map (its output has a 'parent') is read for the picture that stands in until the map is
// there: a map's own reads wait between their pieces until the copy has its bytes, each file's 150 ms at most
struct PreviewRead {
    const bool on;
    explicit PreviewRead(const OutputSet& o) : on(o.parent && marks().background == 0) {
        if (on) marks().preview++, counts().previews.fetch_add(1);
    }
    ~PreviewRead() {
        if (on) marks().preview--, counts().previews.fetch_sub(1);
    }
    PreviewRead(const PreviewRead&) = delete;
    PreviewRead& operator=(const PreviewRead&) = delete;
};

// What the reads of a map or a pass ask before each of their pieces, whichever of its threads makes them (made on the
// thread whose work it is): Cancelled once that is given up; previews and, for work ahead of the user, maps go first
struct ReadTurn {
    const GivenUp given_up;
    const AheadOf me;
    const bool preview = marks().preview > 0;
    // 'wanted': LoadJob's, of a read that others may wait for
    explicit ReadTurn(const std::atomic<int>* wanted = nullptr)
        : me([&] { AheadOf a = ahead_here(); a.wanted = wanted; return a; }()) {}
    void previews_first() const {
        if (!preview && counts().previews.load(std::memory_order_relaxed) > 0) after_previews();
    }
    void operator()() const;

private:
    void after_previews() const;
    mutable std::atomic<int64_t> until_{0};         // (when the waiting for previews ends, ms)
    mutable std::mutex m_;
    mutable std::chrono::steady_clock::duration left_ = std::chrono::seconds(2);
    mutable std::atomic<bool> waited_{false};
};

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

}  // namespace grids

}  // namespace lamina::explore
