// The coarse copy of a grid that stands in for a map of it while that one is read.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "../analysis/explore/explore_data.h"
#include "explore_map_request.h"

namespace lamina::app {

// the coarse copies (of a comparison both, else the first alone) that stand in for a grid map while it is made: none when
// it is there soon, or it has none
std::pair<std::shared_ptr<const explore::OutputSet>, std::shared_ptr<const explore::OutputSet>> preview_copies(const MapRequest& q);

// 'q' made the map of its coarse copy, null when that one is no help
std::optional<MapRequest> coarse_map(const MapRequest& q);

int64_t preview_min_bytes();

// the coarse levels a preview may come from (LAMINA_PREVIEW_LEVELS, comma-separated: tests, tiny grids' copies)
const std::vector<int>& preview_levels();

}  // namespace lamina::app
