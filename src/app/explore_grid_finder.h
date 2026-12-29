// The threads that find the planes of a figure grid's panels, a few side by side, and what each panel shows until its own is there.
#pragma once

#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../analysis/explore/explore_data.h"
#include "explore_grid_planes.h"
#include "explore_grid_request.h"

namespace lamina::app {

// Finds a figure's panels a few side by side, each on a thread with its share of the cores: the coarse copies that
// stand in for long reads first, then the panels' planes, each with its range. Two of one grid's files wait for each
// other (the second finds in memory what the first has read). What the next picture does not need is left at once
class PanelFinder {
public:
    struct Task {
        std::string key, file;                       // what it finds; the files it reads
        std::string window;                          // ... the stretch of z-planes read together ('': its plane alone)
        std::shared_ptr<const GridRequest> q;
        GridPanelSpec p;
        std::shared_ptr<const explore::OutputSet> coarse, coarse_versus;      // stands in for the panel's plane: this coarse copy's
        bool computes = false;                       // most of its time goes into computing, not reading: every core
        // (under the finder's lock)
        bool taken = false, done = false, wanted = true;
        std::optional<FoundPanel> found;             // once its plane is there ('done': with its range)
        std::exception_ptr error;
        std::atomic<bool> cancel{false};
    };
    using Tasks = std::vector<std::shared_ptr<Task>>;
    explicit PanelFinder(std::function<void()> moved = {}) : moved_(std::move(moved)) {}
    ~PanelFinder();
    PanelFinder(const PanelFinder&) = delete;
    PanelFinder& operator=(const PanelFinder&) = delete;

    // these from now on (one under way already goes on in the place of the one given), and no other: but one that
    // reads the planes around one of them goes on, as that one waits for it and takes its plane from memory
    void want(Tasks& now);
    void want(Tasks&& now) { want(now); }
    struct Seen {
        std::optional<FoundPanel> found;
        bool done = false;
        std::exception_ptr error;
    };
    Seen see(const Task& t);
    // these found (the first one's error thrown)
    std::vector<FoundPanel> all(Tasks& now);

private:
    static constexpr size_t kLanes = 3;              // (more reads at a time make each of them slower, and all of them no faster)
    void lane();
    std::function<void()> moved_;                    // something was found (called by the lanes)
    std::mutex m_;
    std::condition_variable cv_, ended_;
    std::list<std::shared_ptr<Task>> tasks_;
    std::vector<std::thread> lanes_;
    bool stop_ = false;
};

// the finder's tasks for a picture, one per panel (null: an empty cell; one for panels of the same plane)
PanelFinder::Tasks panel_tasks(const std::shared_ptr<const GridRequest>& q);

// ... those that show the coarse copies meanwhile (null: the plane is there soon, or it has none)
PanelFinder::Tasks coarse_tasks(const PanelFinder::Tasks& own);

// everything a picture is asked for with but its slice: two requests alike in it differ in their slices alone
std::string but_slice(const GridRequest& q);

}  // namespace lamina::app
