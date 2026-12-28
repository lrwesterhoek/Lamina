// Work done ahead of the person, in the quiet: what the next click is likely to ask for is made while nothing else is
// asked for. ONE thread for the whole app, so the parts that look ahead (the map, its overlays, the figure grid, the 3D
// view) never work at the same time; at the utility QoS class on macOS and with a few OpenMP threads (kThreads,
// LAMINA_QUIET_THREADS), so the machine stays cool and quiet; a job starts only once the app has rested, stops when the
// person asks for something, and none runs while a run of Lamina's is going on. Nothing depends on a job having run:
// what it makes goes into the caches that the work asked for looks into. LAMINA_NO_QUIET_WORK=1: no job ever runs.
#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace lamina::app {

class QuietWork {
public:
    static constexpr std::chrono::milliseconds kRest{600};
    static constexpr int kThreads = 4;                          // at most half the cores
    struct Job {
        std::string key;                                        // what it makes, among its owner's jobs
        std::function<void(const std::atomic<bool>& stop)> run; // on the quiet thread; back soon once 'stop' is raised
        bool goes_on = false;                                   // touched() leaves it running (a long pass that others share)
    };
    static QuietWork& app();                                    // the app's own (made at the first call, never destroyed)
    QuietWork();
    ~QuietWork();
    QuietWork(const QuietWork&) = delete;
    QuietWork& operator=(const QuietWork&) = delete;

    // the jobs of an owner ("map", "voids", "flow", "grid", "3d"...) from now on, the likeliest first: the list it gave
    // before is dropped, and one of its jobs running now stops unless the new list has its key (then it goes on and is
    // not started again). A job stopped by touched() is run again later, one that ended is not.
    // Of several owners the lowest 'rank' goes first; 'rest': none starts before the app has rested that long
    void want(const std::string& owner, std::vector<Job> jobs, int rank = 0, std::chrono::milliseconds rest = kRest);
    // the person asked for something (a map, a volume, a search): the job running stops, and none starts before kRest
    // without another
    void touched();
    // a run of Lamina's goes on: none starts, the one running stops (and is run again afterwards)
    void hold(bool on);
    void clear();                                               // memory is short: no job of any owner any more
    bool idle() const;                                          // no job left or running
    int64_t done() const { return done_.load(); }               // jobs that ran to their end
    std::vector<std::string> made() const;                      // ... as 'owner:key', the last 200 (tests)
    // back when idle, at most 'ms' (tests, timing): true when it is
    bool wait_idle(int ms) const;

private:
    struct Owned {
        std::string owner;
        int rank = 0;
        std::chrono::milliseconds rest{0};
        Job job;
    };
    void run();
    mutable std::mutex m_;
    mutable std::condition_variable cv_;
    std::list<Owned> jobs_;                                     // by rank, then as given
    std::string running_owner_, running_key_;                   // ("" while none runs)
    bool running_ = false, running_goes_on_ = false, dropped_ = false;
    std::atomic<bool> stop_job_{false};
    std::chrono::steady_clock::time_point last_{};              // the last touch
    bool held_ = false, stop_ = false, started_ = false;
    std::atomic<int64_t> done_{0};
    std::list<std::string> made_;
    std::thread th_;
};

}  // namespace lamina::app
