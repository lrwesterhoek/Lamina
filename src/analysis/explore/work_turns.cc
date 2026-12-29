// Who goes first when Explore reads and computes: see work_turns.h.
#include "work_turns.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <thread>

#include "../base/util.h"
#include "../../env_knobs.h"

namespace lamina::explore {

namespace grids {

Marks& marks() {
    thread_local Marks m;
    return m;
}
Counts& counts() {
    static Counts& c = *new Counts;
    return c;
}

bool yield_to_maps(LoadProgress* progress, std::chrono::steady_clock::duration& left, std::atomic<bool>& waited,
                   const AheadOf& me, const GivenUp& given_up) {
    // read afresh at every check: a map that comes to wait for this load promotes it (await_loading), and a load
    // that maps wait for must never pause for them (it did, read once: the map and its load each waited for the
    // other until the 30 s ran out -- the Mac's intermittent 31 s first velocity map)
    auto held = [&] {
        // (a read or a pass that a map waits for: that map may itself be counted among those under way)
        if ((me.wanted && me.wanted->load() > 0) || (me.pass && me.pass->boost.load())) return false;
        if (counts().foreground.load() > 0) return true;
        if (progress && progress->awaited.load() > 0) return false;
        const bool ahead = me.background || (progress && progress->background.load());
        if (!ahead) return false;
        if (counts().awaited.load() > 0) return true;
        // (not a pass the urgent work waits on: boost asked, read afresh -- it goes on at once)
        return !me.urgent && !me.boosted && counts().urgent.load() > 0;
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
    static const bool times = Env::flag("LAMINA_RANGE_TIMES");
    if (times && dt > std::chrono::milliseconds(20))
        std::fprintf(stderr, "range: %s ahead paused %.2f s for the user's reads or the shown map's range\n",
                     progress ? "a grid load" : "a pass", std::chrono::duration<double>(dt).count());
    return true;
}

void yield_cpu_to_maps(std::chrono::steady_clock::duration& left) {
    if (marks().background <= 0 || marks().urgent > 0 || marks().boosted || left <= std::chrono::steady_clock::duration::zero())
        return;
    if (counts().computing.load() <= 0) return;
    const auto t0 = std::chrono::steady_clock::now();
    const auto most = std::min<std::chrono::steady_clock::duration>(left, std::chrono::milliseconds(250));
    while (counts().computing.load() > 0 && std::chrono::steady_clock::now() - t0 < most)
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    left -= std::chrono::steady_clock::now() - t0;
}

void boost_pass_if_asked() {
    if (marks().boosted || !marks().pass || !marks().pass->boost.load()) return;
    marks().boosted = true;
    restore_thread_qos(marks().qos_before);
    static const bool times = Env::flag("LAMINA_RANGE_TIMES");
    if (times) std::fprintf(stderr, "range: a pass ahead boosted (taken)\n");
}

void ReadTurn::operator()() const {
    given_up.check();
    previews_first();
    if (me.background && !me.urgent && !me.boosted && !(me.pass && me.pass->boost.load()) &&
        !(me.wanted && me.wanted->load() > 0) && maps_may_wait()) {
        std::lock_guard<std::mutex> l(m_);
        (void)yield_to_maps(nullptr, left_, waited_, me, given_up);
    }
    given_up.check();
}
void ReadTurn::after_previews() const {
    auto now = [] {
        return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    int64_t end = 0;
    if (until_.compare_exchange_strong(end, now() + 150)) end = until_.load();
    while (counts().previews.load() > 0 && now() < end && !given_up())
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

}  // namespace grids

using namespace grids;

BackgroundWork::BackgroundWork() {
    if (marks().background++ == 0) marks().qos_before = lower_thread_qos();
}
bool background_thread() { return marks().background > 0; }
UrgentWork::UrgentWork() {
    counts().urgent.fetch_add(1);
    if (marks().urgent++ == 0 && marks().background > 0) restore_thread_qos(marks().qos_before);
}
UrgentWork::~UrgentWork() {
    if (--marks().urgent == 0 && marks().background > 0) (void)lower_thread_qos();
    counts().urgent.fetch_sub(1);
}
BackgroundWork::~BackgroundWork() {
    if (--marks().background == 0) {
        restore_thread_qos(marks().qos_before);
        marks().qos_before = -1;
    }
}

ForegroundRead::ForegroundRead() {
    marks().foreground++;
    counts().foreground.fetch_add(1);
}
ForegroundRead::~ForegroundRead() {
    if (marks().foreground > 0) {
        marks().foreground--;
        counts().foreground.fetch_sub(1);
    } else if (marks().released > 0) {
        marks().released--;
    }
}
void ForegroundRead::reads_done() {
    if (marks().foreground <= 0) return;
    counts().foreground.fetch_sub(marks().foreground);
    marks().released += marks().foreground;
    marks().foreground = 0;
}
ForegroundRead::Pause::Pause() : n_(marks().foreground), c_(marks().computing) {
    if (n_ > 0) counts().foreground.fetch_sub(n_);
    if (c_ > 0) counts().computing.fetch_sub(c_);
    marks().foreground = 0;
    marks().computing = 0;
}
ForegroundRead::Pause::~Pause() {
    marks().foreground += n_;
    if (n_ > 0) counts().foreground.fetch_add(n_);
    marks().computing += c_;
    if (c_ > 0) counts().computing.fetch_add(c_);
}
ForegroundCompute::ForegroundCompute() {
    marks().computing++;
    counts().computing.fetch_add(1);
}
ForegroundCompute::~ForegroundCompute() {
    if (marks().computing > 0) {
        marks().computing--;
        counts().computing.fetch_sub(1);
    }
}

}  // namespace lamina::explore
