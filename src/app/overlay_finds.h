// What an overlay's searches are asked for and what they find (the voids' panel, the critical points'): the search going,
// the finds kept, and which one is searched for ahead. The searches themselves: overlay_search.h
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "../analysis/base/free_later.h"

namespace lamina::app {

constexpr double kKeptSearchBytes = 256e6;
constexpr double kNoRoomS = 60;             // no room for a search ahead: tried again after this
constexpr double kHurryS = 0.6;             // a search asked for this soon after another: a box or a menu held down
constexpr int kHurryMs = 400;               // ... starts once nothing else is asked for this long (what is on disk at once)

// the memory free now, and the DTFE run going (its name, '' for none)
struct MemoryNow {
    std::optional<double> free_gb;
    std::string run;
};

struct OverlaySearch {
    enum class End {
        read,              // 'read' has taken the answer
        failed,            // 'error' says why
        memory_short,      // not started: the person is asked first ('memory')
        no_room            // one ahead that a run or the memory leaves no room for
    };
    // what is asked for
    std::string command;                                       // 'voids', 'critical'
    std::vector<std::string> argv, env;                        // the program and its arguments; 'NAME=value' entries
    std::optional<double> need_gb;
    bool ahead = false;                                        // nobody waits for it: on a lower priority, never beside a run
    bool agreed = false;                                       // the person was asked about the memory
    int rest_ms = 0;                                           // a result not on disk is searched for this long after 'asked'
    std::chrono::steady_clock::time_point asked = std::chrono::steady_clock::now();
    std::function<void(const std::string& line)> read;         // takes the answer, on the search's thread; throws why not
    // while it runs
    std::atomic<bool> stop{false};
    std::atomic<double> share{0}, read_share{-1}, read_s{0};   // its progress lines: the share done, the grid's read (share, s)
    // once it has ended
    End end = End::failed;
    std::string error;
    MemoryNow memory;
};

// One overlay's, each under the key of what was searched for (the grid's file, its field, the smoothing); all of it on the
// window's thread. The finds kept take kKeptSearchBytes at most, those shown longest ago go first, the map's own ('shown', its
// key) never
template <class T>
class OverlayFinds {
public:
    struct Find {
        std::shared_ptr<T> what;             // null: 'error' says why there is nothing
        std::string error;
        double bytes = 0;
        int64_t used = 0;                    // when it was shown last (uses_)
    };
    explicit OverlayFinds(std::function<std::string()> shown) : shown_(std::move(shown)) {}

    bool has(const std::string& key) const { return kept_.count(key) > 0; }
    const Find* get(const std::string& key) const {
        const auto it = kept_.find(key);
        return it == kept_.end() ? nullptr : &it->second;
    }
    // ... for a picture of it now
    const Find* show(const std::string& key) {
        const auto it = kept_.find(key);
        if (it == kept_.end()) return nullptr;
        it->second.used = ++uses_;
        return &it->second;
    }
    void keep(const std::string& key, Find f) {
        f.used = ++uses_;
        kept_[key] = std::move(f);
        const std::string shown = shown_();
        for (double all = held(); all > kKeptSearchBytes;) {
            auto old = kept_.end();
            for (auto it = kept_.begin(); it != kept_.end(); ++it)
                if (it->second.what && it->first != shown && it->first != key && (old == kept_.end() || it->second.used < old->second.used)) old = it;
            if (old == kept_.end()) break;
            all -= old->second.bytes;
            no_room_.insert(old->first);     // (else two found ahead could push each other out for ever)
            kept_.erase(old);
        }
    }
    double held() const {
        double b = 0;
        for (const auto& [k, f] : kept_) b += f.bytes;
        return b;
    }
    // memory is short: those not shown go (their bytes)
    int64_t let_go() {
        const std::string shown = shown_();
        double freed = 0;
        std::vector<std::shared_ptr<const void>> gone;
        for (auto it = kept_.begin(); it != kept_.end();) {
            if (!it->second.what || it->first == shown) {
                ++it;
                continue;
            }
            freed += it->second.bytes;
            gone.push_back(it->second.what);
            it = kept_.erase(it);
        }
        free_later(gone);
        return int64_t(freed);
    }
    void forget_errors() {                   // (searched for again)
        std::erase_if(kept_, [](const auto& k) { return !k.second.error.empty(); });
    }
    void another_map() { no_room_.clear(); }

    // ---- the search going (null: none)
    const std::shared_ptr<OverlaySearch>& going() const { return going_; }
    const std::string& key() const { return key_; }            // ... what it looks for ('': none is going)
    bool ahead() const { return ahead_; }                      // it is one ahead, that nobody waits for
    bool waited_for() const { return going_ && !ahead_; }
    void ask_for_it() { ahead_ = false; }                      // it was one ahead, and is asked for now
    // 's' starts now, whose answer 'find' takes; true when somebody waits for it
    bool begin(const std::shared_ptr<OverlaySearch>& s, std::string key, std::shared_ptr<Find> find) {
        going_ = s, key_ = std::move(key), find_ = std::move(find);
        if (ahead_) return false;
        const double now = now_s();
        if (now - last_asked_ < kHurryS) s->rest_ms = kHurryMs;
        last_asked_ = now;
        return true;
    }
    void stop() {
        ahead_ = false;
        if (!going_) return;
        going_->stop = true;                 // (its thread ends the program and waits until its memory is given back)
        going_.reset(), find_.reset(), key_.clear();
    }
    void put_off() { later_[key_] = now_s() + kNoRoomS; }      // no room for the one ahead: not again for a while
    // What is likely asked for next, the likeliest first (each with its 'key'): the first that is not there is searched for
    // ahead by 'start'. One ahead that goes on already stays where it is among them, and is stopped by 'stop' where it is not.
    // Whether one ahead is going then
    template <class W, class Stop, class Start>
    bool look_ahead(const std::vector<W>& wanted, Stop&& stop, Start&& start) {
        if (going_) {
            if (!ahead_ || std::any_of(wanted.begin(), wanted.end(), [&](const W& w) { return w.key == key_; })) return ahead_;
            stop();
        }
        for (const W& w : wanted) {
            if (has(w.key) || no_room_.count(w.key)) continue;
            if (const auto it = later_.find(w.key); it != later_.end() && now_s() < it->second) continue;
            ahead_ = true;
            start(w);
            return true;
        }
        return false;
    }
    // 's' has ended. False: it is not the one going any more, or starts again by 'again(agreed)' -- one ahead without room that
    // is asked for by now, or one that memory was short for and the person ('ask': '' for yes, else why not) starts all the same
    template <class Ask, class Again>
    bool over(const std::shared_ptr<OverlaySearch>& s, Ask&& ask, Again&& again) {
        if (s != going_) return false;
        if (!ahead_ && s->end == OverlaySearch::End::no_room) return again(false), false;
        if (s->end != OverlaySearch::End::memory_short) return true;
        const std::string why = ask();
        if (s != going_) return false;       // (something else was asked for meanwhile)
        if (why.empty()) return again(true), false;
        s->error = why;
        return true;
    }
    // ... and what it found is kept, or why it found nothing; one ahead says nothing, and is tried again once it is asked for
    void finish() {
        const std::shared_ptr<OverlaySearch> s = going_;
        if (s->end == OverlaySearch::End::read) keep(key_, *find_);
        else if (!ahead_) keep(key_, Find{nullptr, s->error});
        else if (s->end == OverlaySearch::End::no_room) put_off();
        else later_[key_] = std::numeric_limits<double>::infinity();
        stop();
    }

private:
    static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    std::function<std::string()> shown_;
    std::map<std::string, Find> kept_;
    int64_t uses_ = 0;
    std::set<std::string> no_room_;          // let go of for others while this map is shown: not found ahead again
    std::map<std::string, double> later_;    // not tried ahead (again) before this time: one that failed never
    std::shared_ptr<OverlaySearch> going_;
    std::shared_ptr<Find> find_;
    std::string key_;
    bool ahead_ = false;
    double last_asked_ = -1e9;               // when one was last asked for (a box held down asks for many)
};

}  // namespace lamina::app
