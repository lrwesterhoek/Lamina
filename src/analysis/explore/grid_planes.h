// Planes read off the stored grids: from a grid in memory, a window of neighbouring planes, the fast-read copy (bricks.h) or
// the file; and the maps' planes made lately.
#pragma once
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "cube_cache.h"
#include "explore_data.h"

namespace lamina::explore {

// the outputs whose z-planes had to read a whole grid file of 1 GiB or more (no fast-read copy, the grid not kept)
// since the last call: Explore's tip to make the copies (once per output)
std::set<std::string> take_whole_reads();
// A field's plane as stored, widened to double: rows x cols x ncomp, components last (a 2D grid: the whole grid);
// throws std::runtime_error when the file cannot be read or the index is outside the grid
std::vector<double> raw_plane(const OutputSet& o, const FieldFile& ff, int axis, int64_t index);
// ... only where that takes no pass over the file: any x- or y-plane of a 3D grid; a z-plane when the grid is in the
// cube cache or the system's file cache, a window of planes holding it is kept, or a tiled copy lies beside the grid
std::optional<std::vector<double>> quick_plane(const OutputSet& o, const FieldFile& ff, int axis, int64_t index);
// while it lives this thread reads planes no map shows: those kept of the last maps are left alone
class PlanesPassing {
public:
    PlanesPassing();
    ~PlanesPassing();
    PlanesPassing(const PlanesPassing&) = delete;
    PlanesPassing& operator=(const PlanesPassing&) = delete;

private:
    const bool before_;
};

// ---- for the parts that read grids
namespace grids {

// a window of neighbouring z-planes of a grid not kept whole: raw bytes (n, n, w, ncomp)
using RawChars = std::vector<char, UninitAlloc<char>>;
struct Window {
    CubeKey key;
    int64_t w0 = 0, w = 0;
    std::shared_ptr<const RawChars> v;
};
std::optional<Window> kept_window(const CubeKey& key, int64_t index);
bool window_kept_locked(const CubeKey& key, int64_t index);      // (under caches().lock) ... only whether there is one
// The window of z-planes holding 'index', without a pass over the grid file: one kept, or read now
// - from a mapping of the file when it is all in the file cache (a grid read lately, the background load's own pages)
//   and not small (kGatherBytes; a small grid is read whole at once): a few pages an x-layer, a small part of the pass;
//   on a file not cached such random reads lose to one sequential pass on the disk;
// - off the fast-read copy (32^3 bricks: 128 MB read instead of a pass over the file).
// Both take the neighbouring planes along: 16 float32 of a z-row lie in one or two cache lines and a plane's bricks hold
// 32 planes, so they come with the plane for (nearly) nothing and the next steps along z only take them out. A window
// one thread reads is waited for by the others (the map's and the planes ahead). None: raw_plane's pass over the file.
std::optional<Window> quick_window(const OutputSet& o, const FieldFile& ff, int64_t nbytes, int64_t index, bool more = false);
// whether a grid has a fast-read copy
bool has_bricks(const OutputSet& o, const FieldFile& ff);
// a plane of a stored 3D grid where its cells lie: in a grid kept in memory, in a window of z-planes, or in its own bytes
// read off the file. Cell c of row r is at 'at' + r row + c step
struct PlaneCells {
    std::shared_ptr<const void> hold;
    Bytes cube;                                     // (a kept grid's: check_lost once they are read)
    const char* at = nullptr;
    int64_t row = 0, step = 0;                      // bytes
};
// the planes 'indices' normal to 'axis' of a stored 3D grid, their reads side by side in the order they lie in the file
std::vector<PlaneCells> plane_cells(const OutputSet& o, const FieldFile& ff, int axis, const std::vector<int64_t>& indices);
// ... as doubles, a cell's values together
std::vector<double> plane_values(const PlaneCells& c, int64_t n, int ncomp, int bytes);

// ---- the maps' planes of stored grids made lately: going back to a field or a slice shown a moment ago reads nothing
// again, also when its grid has left the cube cache for another field's (a z-plane is a pass over the file)
using Doubles = std::shared_ptr<const std::vector<double>>;
// the grid file that a slice of it is kept by; none: not a stored grid's, or not as it was listed
std::optional<CubeKey> recent_key(const OutputSet& o, const std::string& name, int64_t index, const std::string& gradient);
Doubles recent_plane(const CubeKey& key, const std::string& name, const std::string& component, int axis, int64_t index);
void keep_recent(const CubeKey& key, const std::string& name, const std::string& component, int axis, int64_t index,
                 const std::vector<double>& plane);

// the cube cache's (under its lock): the windows' and planes' bytes; let go of all, of the windows but the last
int64_t plane_bytes_locked();
void drop_planes_locked();
void trim_windows_locked(std::vector<std::shared_ptr<const void>>& gone);

}  // namespace grids

}  // namespace lamina::explore
