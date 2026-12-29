// The coarse copies ('lamina coarse': 512^3 and 256^3 block averages) that a map is previewed from, what a map costs now, and
// the reads that make the next one quick.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "explore_data.h"
#include "../grids/fieldset.h"

namespace lamina::explore {

constexpr int64_t kPreviewBytes = int64_t(1.2e9);     // the copy a preview reads whole at most
constexpr int64_t kPreviewMinBytes = int64_t(512e6);  // a z-plane read of fewer bytes is quick enough without one
// The level-L copies of the 3D output 'o' as an output of their own (parent = o), null when none is vouched for
std::shared_ptr<const OutputSet> coarse_output(const std::shared_ptr<const OutputSet>& o, int level);
// The coarse output that a map of 'name' is previewed from: the finest level holding all its files (within kPreviewBytes)
// whose plane is there within 'within' seconds -- a copy in memory costs nothing, else the disk's rate says -- and when
// there is none the one there soonest; null: no level holds them. A mean-field derivative ('gradient') is found from the
// level's velocity. ('levels': kCoarseLevels unless a test names others)
std::shared_ptr<const OutputSet> preview_output(const std::shared_ptr<const OutputSet>& o, const std::string& name,
                                                const std::string& gradient = "stored",
                                                const std::vector<int>& levels = kCoarseLevels, double within = 0.1);
// A map as it is asked for: of 'vectors' (the density read too when they are weighted by mass), a slab of 'thickness'
// planes, smoothed over 'sigma' of its output's cells ('smooth3d': the whole cube)
struct MapAsk {
    std::string name = "density", component = "norm", gradient = "stored";
    int axis = 2;
    int64_t index = 0, thickness = 1;
    double sigma = 0;
    bool smooth3d = false, vectors = false;
};
// The coarse copy to draw first when the map itself takes longer than 'within' seconds and the copy's less than half of
// that, any kind of map (a plane, slab, vectors, smoothed in 3D, a derivative found from the velocity); null: draw the
// map. The copy's map: index i -> i m / n, thickness k -> max(1, round(k m / n)), sigma s -> s m / n with n and m the two
// outputs' cells a side
std::shared_ptr<const OutputSet> quick_output(const std::shared_ptr<const OutputSet>& o, const MapAsk& q,
                                              const std::vector<int>& levels = kCoarseLevels, double within = 0.1);
// ... of a comparison of two outputs ('q' in the first one's cells): two copies on the same cells, or none
std::pair<std::shared_ptr<const OutputSet>, std::shared_ptr<const OutputSet>>
quick_outputs(const std::shared_ptr<const OutputSet>& a, const std::shared_ptr<const OutputSet>& b, const MapAsk& q,
              const std::vector<int>& levels = kCoarseLevels, double within = 0.1);
// is a z-map's preview from 'coarse' sooner there than the map itself: fewer bytes to read than the full grid's (its
// fast-read copy's bricks, else the whole file), counting nothing for what is in memory
bool preview_sooner(const OutputSet& o, const OutputSet& coarse, const std::string& name, const std::string& gradient);
// is the full plane quick to read (not a z-plane pass over a large file that no cache holds, nor a mean-field
// derivative whose values are still to be found from the velocity grid)?
bool plane_ready(const OutputSet& o, const std::string& name, int axis, int64_t index,
                 const std::string& gradient = "stored", int64_t min_bytes = kPreviewMinBytes,
                 const std::string& component = "");
// what a map costs now: the bytes it reads from files that are not in memory, and whether it goes over a whole grid (a
// mean-field derivative whose values are still to be found from the velocity, a cube smoothed). Some microseconds to a
// millisecond (it asks the file system what is in memory)
struct MapCost {
    int64_t read = 0;
    int64_t most = 0;                    // ... and what any number of planes of the same map takes: those files whole
    bool pass = false;
};
MapCost map_cost(const OutputSet& o, const MapAsk& q);
// the smallest coarse copy that a field's preview can come from read into memory ahead (cancel.h stops it), so that the
// preview is there at once; false: there is none, or no room for it beside the grids kept
bool warm_preview(const std::shared_ptr<const OutputSet>& o, const std::string& name, const std::string& component,
                  const std::string& gradient = "stored", const std::vector<int>& levels = kCoarseLevels);
// The z-planes of a stored field around 'index' read ahead of the arrow key (the window a z-map reads its plane from),
// when that takes no pass over a grid file; nothing when they are at hand.
void prefetch_z_planes(const OutputSet& o, const std::string& name, const std::string& component,
                       const std::string& gradient, int64_t index);

}  // namespace lamina::explore
