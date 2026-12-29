// What the Explore tab's views keep for their next pictures, and what they let go of for a job or when the memory runs short.
#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include <boost/json.hpp>

namespace lamina::app {

class ExploreControls;

class KeptCaches {
public:
    explicit KeptCaches(ExploreControls& controls) : c_(controls) {}
    void register_caches();                       // every cache there is

    int64_t bytes() const;                        // of all of them
    boost::json::object dump() const;             // ... of each (tests)
    // let go of from the quickest to make again on where all of it takes over kKeptShare of the memory (bytes freed)
    int64_t limit();
    // a job starts (the run panel): Explore's memory goes to it -- the cube cache, mean-field planes,
    // smoothed and 3D volumes, flow grids and the planes made ahead are let go (the run's auto-tuner budgets from the
    // memory free at its start), and while it runs the cube cache keeps at most 1 GB and the 3D view none. 'heavy' (a
    // grids, own-snapshot or pipeline job): the void-catalogue search stops too, and the searches ahead, and the zooms
    // kept for a second look go. Bytes freed
    int64_t job_started(bool heavy);
    void job_ended();                             // the caps lift
    // the machine runs short of memory (the window hears of it, MainWindow::memory_short): a warning lets go of what
    // the map on screen does not need (flow grids, 3D volumes, the zooms kept for a second look, the cube cache down to
    // its run-time cap); critical: all a job start lets go, and Back's zoom levels but the last. The map shown stays
    // drawn. Bytes freed
    int64_t memory_pressure(bool critical);

private:
    static constexpr double kKeptShare = 0.6;
    struct KeptCache {
        const char* name;
        std::function<int64_t()> bytes;           // the app's own (not a mapped file's pages, which the system takes back itself)
        std::function<int64_t(bool all)> let_go;  // what the picture shown can do without, or all of it; the bytes freed
        bool of_a_run = false;                    // each made by a run of its own: a light job leaves them
    };

    ExploreControls& c_;
    std::vector<KeptCache> kept_;
};

}  // namespace lamina::app
