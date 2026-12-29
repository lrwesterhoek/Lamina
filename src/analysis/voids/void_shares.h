// How much of the volume in and around an output's voids has a property that every cell of a grid has or has not: a fold's class
// (lamina fold-class), three streams or more (lamina multistream).
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "../base/grid.h"
#include "../grids/grid_input.h"
#include "../base/table_io.h"
#include "void_source.h"

namespace lamina {

struct VoidShares {
    size_t voids = 0;
    std::vector<double> x, inside;           // within x R_v of each void's centre: (voids, x, properties)
};

// 'fill'(k, cells) sets the g^3 cells to 1 where they have property k of 'kinds', else to 0. Writes to 't' the voids
// (void_index, void_r_v_mpc), each one's own shares (void_x, void_inside) and the mean of the voids against the distance from
// their centres in R_v with its bootstrap band (profile_x, _mean, _lo, _hi).
VoidShares void_shares(TableWriter& t, const OutputInput& in, const CatalogueOptions& o, const std::string& who, const std::function<void(const std::string&)>& say,
                       int64_t g, size_t kinds, const std::function<void(size_t, Grid<float>&)>& fill, bool keep_overlaps, int n_boot, uint64_t seed);

}  // namespace lamina
