// The threads behind the Explore tab's map: the one that makes the map asked for last, the one that finds a colour range after it, the
// one that reads its arrows.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include <QObject>

#include "explore_canvas_strokes.h"
#include "explore_map.h"
#include "explore_map_ahead.h"
#include "explore_map_arrows.h"
#include "explore_map_request.h"
#include "worker.h"

namespace lamina::app {

// the whole cube's range of the map shown in colours for now (provisional_first), found at full speed on a thread of its
// own while that map stays on screen, the plane shown in the same pass. A pass for a range that is no longer the one
// wanted is given up
class RangeWorker {
public:
    struct Job {
        MapRequest q;
        double sigma = 0;
    };
    // 'found' is told when the range is known, or that it could not be found
    RangeWorker(QObject* context, std::function<void(const MapRequest&, bool)> found);
    void want(Job j);
    // the map 'q' is asked for: a pass that finds another range than its own is of no use to it
    void turn_to(const MapRequest& q);

private:
    static bool same_planes(const MapRequest& a, const MapRequest& q);
    static bool wants_own(const Job& j);
    static bool find(const Job& j);
    const std::function<void(std::function<void()>)> back_;
    const std::function<void(const MapRequest&, bool)> found_;
    Worker<Job, bool> worker_;
};

// the arrows of a map whose planes take a long read (arrows_for), made after the map: those of the last map asked for
struct ArrowsMade {
    MadeArrows arrows;
    CanvasPrep prep;
};

class ArrowWorker : public Worker<std::shared_ptr<MapResult>, ArrowsMade> {
public:
    using Worker::Worker;
    static ArrowsMade make(const std::shared_ptr<MapResult>& r, const std::atomic<bool>&);
};

// one map at a time on its own thread; a request waiting is replaced by a newer one (only the latest is served)
// The map worker: the latest request only. A grid map with contour lines is drawn in two steps: the map at once, then
// (unless a newer map is asked for within kContourWait) its lines traced and handed over by 'lines' for the same map;
// a newer request cuts the tracing short. Scrolling through slices with contours on so draws every map as fast as
// without, the lines following once the scrolling pauses (they cost several times the map: ~170 ms a 1024² plane on
// an M1 Max, and the map waited for them).
class MapWorker {
public:
    using Done = std::function<void(std::shared_ptr<MapResult>, uint64_t)>;   // the map and the serial asked
    using Failed = std::function<void(std::string why, bool no_columns, uint64_t serial)>;
    // a map asked for within kQuickGap of the one before (a key held, a slider dragged): its contour lines wait
    // kContourWait for the next map before they are traced; a map asked for alone has them traced at once
    static constexpr std::chrono::milliseconds kContourWait{30}, kQuickGap{100};
    // 'first' is asked in the worker's thread before a map is made: it may change the request; false: no map after all
    using First = std::function<bool(MapRequest&)>;
    MapWorker(QObject* context, Done done, Failed failed, StackAhead* ahead = nullptr, Done lines = nullptr,
              std::shared_ptr<KeptMaps> kept = nullptr, First first = nullptr);
    ~MapWorker();
    // a map being made that nobody waits for any more is given up once it has taken kLeave (another field, axis or output:
    // soon; another slice: only a slow one, so a held key still draws maps on its way)
    static constexpr std::chrono::milliseconds kLeave{40}, kLeaveSlice{700};
    void submit(MapRequest q);
    // the serial of the map whose contour lines this worker is about to trace or tracing (0: none), while no newer
    // map is asked for: finish_lines waits for them instead of tracing them a second time
    uint64_t lines_coming();

private:
    void loop();
    std::shared_ptr<MapResult> last_;       // the last map made (worker thread only)
    QObject* context_;
    Done done_;
    Failed failed_;
    Done lines_;
    StackAhead* ahead_ = nullptr;
    std::shared_ptr<KeptMaps> kept_;
    First first_;
    std::mutex m_;
    std::condition_variable cv_;
    std::optional<MapRequest> pending_, making_;          // (making_: the map being made, since when)
    std::chrono::steady_clock::time_point making_since_{};
    std::atomic<bool> cancel_{false}, halt_{false};       // the contour lines', the map's: raised, it is given up
    std::atomic<uint64_t> lines_serial_{0};
    std::chrono::steady_clock::time_point last_submit_{};
    bool quick_ = false;                  // (under m_)
    bool stop_ = false;
    std::thread thread_;
};

}  // namespace lamina::app
