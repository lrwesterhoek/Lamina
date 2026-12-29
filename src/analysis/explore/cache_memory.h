// The memory of everything Explore keeps of the grids: the cube cache, the planes and gradients beside it, and the last
// point-evaluated planes of the Hi-res slice menu (explore_hires.h). A zoom's values are not among them.
#pragma once
#include <cstdint>

namespace lamina::explore {

int64_t cubes_held();                     // the app's own bytes in all of them (not mapped files' pages)
int64_t drop_cubes();                     // empties them; the own bytes freed
int64_t trim_cubes();                     // memory pressure: down to the run-time cap (1 GB), oldest first; own bytes freed
// the mapped grid files the last drop_cubes closed (bytes): their pages are the file cache's, which the system takes
// back as it needs (not counted in what a drop frees)
int64_t last_closed_mapped();

}  // namespace lamina::explore
