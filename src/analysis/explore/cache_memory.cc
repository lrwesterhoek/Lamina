// The memory of everything Explore keeps of the grids: see cache_memory.h.
#include "cache_memory.h"

#include <atomic>
#include <memory>
#include <vector>

#include "../base/free_later.h"
#include "cube_cache.h"
#include "derivative_planes.h"
#include "explore_hires.h"
#include "grid_planes.h"

namespace lamina::explore {

using namespace grids;

namespace {

std::atomic<int64_t> closed_mapped{0};           // the mapped cubes the last drop closed (their bytes)

int64_t own_locked() { return cube_bytes_locked() + plane_bytes_locked() + gradient_bytes_locked(); }

}  // namespace

int64_t last_closed_mapped() { return closed_mapped.load(); }

int64_t cubes_held() {
    const int64_t points = pts_planes_held();
    const CachesLock l;
    return points + own_locked();
}

int64_t drop_cubes() {
    const int64_t points = drop_pts_planes();
    drop_maps();
    const CachesLock l;
    const int64_t freed = points + own_locked();
    closed_mapped = drop_cubes_locked();
    drop_planes_locked();
    drop_gradients_locked();
    return freed;
}

int64_t trim_cubes() {
    const CachesLock l;
    const int64_t before = own_locked();
    std::vector<std::shared_ptr<const void>> gone;
    trim_cubes_locked(gone);
    trim_windows_locked(gone);
    free_later(gone);
    return before - own_locked();
}

}  // namespace lamina::explore
