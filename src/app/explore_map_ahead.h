// The maps of the Explore tab that are kept or made ahead: those finished last, and a slice's neighbours along its axis.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <boost/json.hpp>

#include "../analysis/base/util.h"
#include "explore_map.h"
#include "explore_map_ranges.h"
#include "explore_map_request.h"

namespace lamina::app {

// The maps finished last, whatever they show: going back to a field, a redshift, an axis or a look just seen, or on to a
// map made ahead (MapsAhead::next_maps), is drawn at once. A map is taken only for the very same request
// (same_drawing) while its files are unchanged; one of the same values in another look or part of
// the view is drawn again from them. At most a tenth of the memory, 6 GB; none while a run goes on.
class KeptMaps {
public:
    KeptMaps() : most_(int64_t(std::min(6e9, 0.1 * lamina::physical_memory_bytes()))) {}
    static bool keeps(const MapRequest& q);
    std::shared_ptr<MapResult> get(const MapRequest& q);
    // one of the same values (map_redone)
    std::shared_ptr<const MapResult> values(const MapRequest& q);
    // the bytes of a map got from here, as they were counted: its contour lines may be coming in on the window's thread
    int64_t bytes(const std::shared_ptr<MapResult>& r);
    bool has(const MapRequest& q);
    void put(const std::shared_ptr<MapResult>& r);
    int64_t held();
    int64_t clear();
    void cap(bool on) { capped_ = on; }              // a run goes on: none kept
    boost::json::object stats();

private:
    struct Kept {
        std::shared_ptr<MapResult> map;
        int64_t bytes = 0;                           // of its own
    };
    // a map comes (1) or goes (-1): the bytes of what no other map kept shares with it
    int64_t shared(const MapResult& r, int by);
    std::shared_ptr<MapResult> find(const MapRequest& q, const std::function<bool(const MapResult&)>& fits);
    const int64_t most_;
    std::mutex m_;
    std::list<Kept> maps_;                           // the last used first
    std::map<const void*, int> holders_;             // how many of the maps have each shared part
    int64_t total_ = 0;                              // (a shared part once)
    std::atomic<bool> capped_{false};
    std::atomic<int64_t> hits_{0};
};

// RENDER-AHEAD for slice stacks: while a stack's plane is shown, background threads make
// its neighbours along the axis shown -- first in the direction last stepped, as many a side as fit in the budget
// (a quarter of the memory, at most 24 GB, at most 256 a side) -- so the next steps draw at once. The planes kept are
// exactly the map worker's (make_map). The window shrinks when the machine runs short of memory
// (pressure(), or less than a tenth of it free when a plane is kept) and grows back once it is free again; a stack still being written drops only its cuts across the slices when a slice is added.
// Grid maps too: once a grid map is drawn, its next planes along the axis
// (kGridReach a side, the direction last stepped first) are made the same way; a mean-field derivative's are found in
// one pass over the velocity grid for all of them. The map worker takes a grid map from here when it is kept or being
// made, and makes it itself (lines after the map) otherwise.
class StackAhead {
public:
    static constexpr int64_t kGridReach = 4;
    static constexpr int64_t kMfChunk = 8;     // a mean-field derivative's planes found ahead in one pass (and its reach)
    // a grid map whose neighbours are made ahead: a plane of the grid itself (no zoom, comparison, hi-res or preview)
    static bool grid(const MapRequest& q);
    // the plane's place along the axis: a stack's cell, or the grid's plane
    static int64_t place(const MapRequest& q) { return q.hires.empty() ? q.index : q.stack_index; }
    // 'seen': the maps finished before; a grid's plane is taken from there, and one made here kept there too
    explicit StackAhead(int workers, std::shared_ptr<KeptMaps> seen = nullptr);
    ~StackAhead();

    // the maps along one axis that differ in their place alone: a request less that and what draws them the same
    static std::string family(const MapRequest& q);
    // what the pictures of one scroll through a stack share (the plane aside): its family without the contours
    static std::string scroll_key(const MapRequest& q);
    // the maps whose colours a stack's quick preview may borrow: the same stack, axis, field and scale
    static std::string range_key(const MapRequest& q);
    // the plane of 'q' is kept (drawn at once: no quick preview needed; one being made still gets its preview)
    bool ready(const MapRequest& q);
    static int stack_own_axis(const std::string& data);

    // the plane of 'q' as made before in other colours, or with other contour lines (want() keeps them): null without one
    std::shared_ptr<const MapResult> before(const MapRequest& q);

    // the worker's map: from the window (waiting while a thread makes it), else made here and kept
    std::shared_ptr<MapResult> make(const MapRequest& q);

    // a grid map made ahead (or being made: waited for), else none: the map worker makes it itself
    std::shared_ptr<MapResult> kept(const MapRequest& q);

    // the map worker makes a map of its own: a grid's planes ahead wait meanwhile (a held key's planes come first;
    // a mean-field derivative's pass goes on: it serves the planes asked for next)
    struct Foreground {
        explicit Foreground(StackAhead& a) : a_(a) {
            std::lock_guard<std::mutex> l(a_.m_);
            a_.fg_++;
        }
        ~Foreground() {
            {
                std::lock_guard<std::mutex> l(a_.m_);
                a_.fg_--;
                a_.fg_end_ = std::chrono::steady_clock::now();
            }
            a_.cv_.notify_all();
        }
        Foreground(const Foreground&) = delete;
        Foreground& operator=(const Foreground&) = delete;
        StackAhead& a_;
    };

    // the map of 'q' is asked for: the planes being made ahead for another field, colours or view (with contours) are
    // of no use any more, and their threads are the map's (a zoom's steps, one after the other)
    void turn_to(const MapRequest& q);

    // the plane of 'q' is shown: make its neighbours (the direction from the last plane asked for first)
    void want(const MapRequest& q);

    // what is being made or read ahead is given up (the next want() begins anew)
    void stop();

    int64_t clear();

    boost::json::object stats();

    // memory is short: half the window goes, or all but the nearest planes when critical; the bytes let go
    int64_t pressure(bool critical);
    // the planes take 'bytes' at most, what the other caches leave of the memory for them all (KeptCaches::limit)
    void leave_room(double bytes);
    int64_t held();

private:
    // until no thread makes the plane 'key' (or the map waiting for it is asked for no more: Cancelled)
    void wait_made(std::unique_lock<std::mutex>& l, const std::pair<std::string, int64_t>& key);
    // the budget left for the planes kept: the maps being made (here and by the map worker) and two more (the quick
    // preview's, the one shown) hold their full-size arrays meanwhile, so the whole stays near the budget
    double room() const;
    int64_t reach() const;
    void drop_old(int64_t place);
    void keep(const std::pair<std::string, int64_t>& key, const std::shared_ptr<MapResult>& r, int64_t nb);
    void trim();
    // the two maps show the same values of the same field (whatever their plane and colours)
    static bool same_values(const MapRequest& a, const MapRequest& b);
    // what is made for maps to come of the values, or along the axis, of the last one: given up for a map of others (m_ held)
    void leave_for(const MapRequest& q);
    bool in_window(const std::pair<std::string, int64_t>& key) const;
    void run();

    static constexpr int64_t kZAhead = 16;           // the planes of the smallest window (grid_planes.h quick_window)
    int workers_;
    std::shared_ptr<KeptMaps> seen_;
    std::mutex m_;
    std::condition_variable cv_;
    std::shared_ptr<std::atomic<bool>> halt_ = std::make_shared<std::atomic<bool>>(false);   // raised: the planes being
                                                     // made ahead are of another family than the map asked for (turn_to)
    std::shared_ptr<std::atomic<bool>> fetch_halt_ = std::make_shared<std::atomic<bool>>(false),      // ... their gradients
        values_halt_ = std::make_shared<std::atomic<bool>>(false);           // ... every cell's values (leave_for)
    bool away_ = false;                              // a map of another field asked for (its values ahead: no more)
    int64_t ahead_z_ = -1;                           // a z-plane whose window is to be read ahead (-1: none)
    std::pair<std::string, int64_t> asked_z_{"", -1};                    // ... the last one asked for
    std::map<std::pair<std::string, int64_t>, std::pair<std::shared_ptr<MapResult>, int64_t>> kept_;
    std::map<int64_t, std::pair<std::shared_ptr<MapResult>, int64_t>> old_;     // by place: the same values in the colours
                                                     // (or with the contour lines) shown before, until made anew
    std::vector<std::shared_ptr<const MapResult>> gone_;     // taken out of the two, to be freed later
    std::set<std::pair<std::string, int64_t>> making_, failed_;
    MapRequest target_;
    bool has_target_ = false, stop_ = false;
    bool grid_ = false, mf_ = false, window_fetched_ = false, fetching_ = false;
    std::string fetch_fam_;                          // the mean-field gradients asked for ahead: up to this plane
    int fetch_dir_ = 0;
    int64_t fetched_to_ = 0;
    int fg_ = 0;                                     // maps the map worker is making (Foreground), the last's end
    std::chrono::steady_clock::time_point fg_end_{};
    static constexpr std::chrono::milliseconds kQuiet{60};     // a grid map's window; its gradients asked for in one pass
    std::string last_fam_;
    int64_t last_k_ = 0, n_ = 0;
    int dir_ = 0;
    int64_t total_ = 0, made_ = 0, redone_ = 0, hits_ = 0, pressure_events_ = 0;
    int64_t plane_bytes_ = 0, largest_ = 0;          // the last plane kept; the largest since the window last moved
    double budget_ = 0, most_ = 0, full_budget_ = 0; // now; what the other caches leave of it (leave_room); a quarter of the memory
    std::vector<std::thread> threads_;
};

}  // namespace lamina::app
