// The whole-grid loads running in the background: see running_loads.h.
#include "running_loads.h"

#include <chrono>
#include <map>
#include <utility>

#include "cube_bytes.h"
#include "grid_reads.h"

namespace lamina::explore {

using namespace grids;

namespace {

// ---- the loads running in the background, by their keys
struct Loads {
    std::mutex lock;
    std::map<std::string, std::shared_ptr<LoadJob>> running;
};
Loads& loads() {                 // (never destroyed: a load may still run at exit)
    static Loads& l = *new Loads;
    return l;
}

}  // namespace

void grids::await_loading(const std::string& key) {
    std::shared_ptr<LoadJob> job;
    {
        std::lock_guard<std::mutex> l(loads().lock);
        auto it = loads().running.find(key);
        if (it == loads().running.end()) return;
        job = it->second;
    }
    const ForegroundRead::Pause pause;      // (the load this map waits for goes on)
    struct Awaited {                        // (... and work ahead of the user waits; this load is the user's now)
        std::shared_ptr<LoadProgress> p;
        explicit Awaited(std::shared_ptr<LoadProgress> p_) : p(std::move(p_)) {
            if (p) {
                p->awaited.fetch_add(1);
                if (p->background.exchange(false)) p->was_ahead.store(true);
            }
            counts().awaited.fetch_add(1);
        }
        ~Awaited() {
            counts().awaited.fetch_sub(1);       // (the map was given up: the load is work ahead of the user again)
            if (p && p->awaited.fetch_sub(1) == 1 && p->was_ahead.exchange(false)) p->background.store(true);
        }
    } awaited(job->progress);
    std::unique_lock<std::mutex> l(job->m);
    wait_here(job->cv, l, [&] { return job->done; });
}

void grids::await_cube_load(const std::string& path) {
    const auto id = file_identity(path);
    if (!id) return;
    const std::string key = "cube|" + *id;
    if (!(marks().background > 0 && marks().urgent == 0 && !marks().boosted)) {
        await_loading(key);
        return;
    }
    std::shared_ptr<LoadJob> job;
    {
        std::lock_guard<std::mutex> l(loads().lock);
        auto it = loads().running.find(key);
        if (it == loads().running.end()) return;
        job = it->second;
    }
    // (a map that comes to wait on this pass meanwhile -- boost -- makes the load the user's: await_loading's rules)
    std::unique_lock<std::mutex> l(job->m);
    while (!job->cv.wait_for(l, std::chrono::milliseconds(20), [&] { return job->done; })) {
        GivenUp().check();
        if (marks().pass && marks().pass->boost.load()) {
            l.unlock();
            await_loading(key);
            return;
        }
    }
}

void grids::begin_loads(const std::vector<std::string>& keys, const std::shared_ptr<LoadProgress>& progress) {
    auto job = std::make_shared<LoadJob>();
    job->progress = progress;
    std::lock_guard<std::mutex> l(loads().lock);
    for (const auto& k : keys) loads().running[k] = job;
}

void grids::end_loads(const std::vector<std::string>& keys) {
    std::vector<std::shared_ptr<LoadJob>> jobs;
    {
        std::lock_guard<std::mutex> l(loads().lock);
        for (const auto& k : keys) {
            auto it = loads().running.find(k);
            if (it == loads().running.end()) continue;
            jobs.push_back(it->second);
            loads().running.erase(it);
        }
    }
    for (const auto& j : jobs) {
        {
            std::lock_guard<std::mutex> l(j->m);
            j->done = true;
        }
        j->cv.notify_all();
    }
}

bool loading(const std::string& key) {
    std::lock_guard<std::mutex> l(loads().lock);
    return loads().running.count(key) > 0;
}

}  // namespace lamina::explore
