// The whole-grid loads running in the background, by their keys: what registers one, and what waits for one.
#pragma once
#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "work_turns.h"

namespace lamina::explore {

// is a load of this key registered (running or about to)?
bool loading(const std::string& key);

namespace grids {

// a load that others may wait for: its end and its progress
struct LoadJob {
    std::mutex m;
    std::condition_variable cv;
    bool done = false;
    std::shared_ptr<LoadProgress> progress;
    std::atomic<int> wanted{0};           // a map's own read of a whole file (read_once): what the user waits for waits on it
};
// wait for the background load 'key' when one runs
void await_loading(const std::string& key);
// a whole grid file about to be read into the cube cache: when a background load of it runs (a map's own load or a
// preload, FullLoader), wait for it rather than read the file a second time beside it. A map waits as for a z-plane
// (await_loading: the load is the user's now); work ahead of the user waits quietly (the load keeps its place)
void await_cube_load(const std::string& path);
// a load about to start, under every key a plane may wait on; and its end, which wakes who waited
void begin_loads(const std::vector<std::string>& keys, const std::shared_ptr<LoadProgress>& progress);
void end_loads(const std::vector<std::string>& keys);

}  // namespace grids

}  // namespace lamina::explore
