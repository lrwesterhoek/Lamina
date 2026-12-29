// Whole grids loaded in the background, and the maps that wait for one.
#pragma once
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "cube_cache.h"
#include "explore_data.h"
#include "work_turns.h"

namespace lamina::explore {

// ---- whole grids loaded in the background (full_load_plan, load_full). A map's x-plane is one block of its
// file; its y- and z-planes are a pass over all of it unless the grid is in memory. So once a map is shown, Explore
// loads its grid whole in the background: the files themselves into the cube cache (mapped and read through) where
// they fit in three quarters of the budget, else the map's component for every cell (float32 n^3), computed in one
// pass and kept in the same budget. A z-plane asked for while that load runs waits for it rather than reading the
// file a second time.
struct FullLoadPlan {
    std::string key;                      // the load's identity: 'cube|<first file>' or 'component|<file>|field|comp'
    std::vector<std::string> keys;        // every key a z-plane may wait on
    std::string kind;                     // 'cube' | 'component'
    std::vector<std::string> names;       // the grid files (fields) it reads
    int64_t bytes = 0;                    // read
    std::string label;                    // the field's label
    std::shared_ptr<const OutputSet> output;
    std::string field, component;
    bool for_derived = false;             // the velocity grid, loaded for 'field', which is computed from it
    bool feeds_derived = false;           // the velocity grid, which the fields computed from it read whole
    bool slow_disk = false;               // on a disk measured slow (slow_disk): preloaded only when feeds_derived
};
// what load_full loads so that every plane of a map is quick; nullopt for a 2D output, a coarse copy, a mean field
// computed from the velocity, grids small enough to be read whole when a plane asks, grids kept already, or no room
std::optional<FullLoadPlan> full_load_plan(const std::shared_ptr<const OutputSet>& o, const std::string& name,
                                           const std::string& component, const std::string& gradient = "stored");
// what full_load_plan asks the disk about an output's grids the first time (the record of its fast-read copies), asked now:
// from another thread, before the window's thread asks for its plans
void learn_grids(const OutputSet& o);
// register a load about to start (before any plane can ask): a z-plane of its grid then waits for it; end_loading
// when it ends either way (load_full does)
void begin_loading(const FullLoadPlan& plan, const std::shared_ptr<LoadProgress>& progress);
void end_loading(const FullLoadPlan& plan);
// load what the plan planned, reporting to 'progress' and stopping on its cancel (LoadCancelled; nothing partly
// read kept); end_loading when done either way
void load_full(const FullLoadPlan& plan, LoadProgress& progress);
// the map's values of 'name' and 'component' for every cell (float32 n^3) when load_full made them and the cache keeps
// them; 'wait': first wait for such a load that runs
std::shared_ptr<const CompCube> component_cube(const OutputSet& o, const std::string& name,
                                               const std::string& component, bool wait = false);

}  // namespace lamina::explore
