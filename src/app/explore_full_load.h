// The whole grids of the output shown read into the memory in the background, that its next slices need no disk.
#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <utility>

#include <QObject>

#include "../analysis/explore/whole_loads.h"
#include "../analysis/explore/work_turns.h"

namespace lamina::app {

// ---- the map's whole grid in the background: one load at
// a time; a load another map no longer wants stops first, then the latest starts
class FullLoader {
public:
    struct Job {
        explore::FullLoadPlan plan;
        std::shared_ptr<explore::LoadProgress> progress;
        bool preload = false;             // another grid of the output shown, loaded while nothing else loads
    };
    FullLoader(QObject* ctx, std::function<void()> changed) : ctx_(ctx), changed_(std::move(changed)) {}
    ~FullLoader();
    // a map is asked for: its plan (nullopt: nothing to load for it)
    void want(std::optional<explore::FullLoadPlan> plan);
    // a grid of the output shown loaded ahead while nothing else loads (a map's own load stops it, and it is tried
    // again once idle); never one that would push a kept grid out of the budget (the caller checks)
    void preload(explore::FullLoadPlan plan);
    // a job starts (its memory caps drop the cubes): a running preload stops, and every grid may be preloaded again
    // once the job ends (they were marked done for good, and Explore never preloaded the output again after a job)
    void forget_preloads();
    // a preload of another output stops (the output shown changed)
    void stop_preload(const std::string& root);
    bool idle() const { return !job_ && !next_; }
    bool preloaded(const std::string& key) const { return preloaded_.count(key) > 0; }
    const Job* running() const { return job_ ? &*job_ : nullptr; }
    const Job* waiting() const { return next_ ? &*next_ : nullptr; }
    std::string last_error;

private:
    void start(Job j);
    void loaded(const std::string& err);
    QObject* ctx_;
    std::function<void()> changed_;
    std::optional<Job> job_, next_;
    std::thread th_;
    bool shut_ = false;
    std::set<std::string> preloaded_;
};

}  // namespace lamina::app
