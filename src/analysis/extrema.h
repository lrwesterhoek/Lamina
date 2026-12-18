// The extrema that mark voids in an output's other fields (the density's own minima are the void catalogue):
// maxima of a smoothed field (the velocity divergence: centres of outflow) and the single-stream regions of a
// phase-space output (local maxima of the distance to the nearest multi-stream cell, that distance their radius).
#pragma once
#include <string>

#include "grid.h"
#include "voids.h"

namespace lamina {

// The local maxima of 'g' smoothed over sigma_cells (in place, as the catalogue smooths: smooth_catalogue_field) within
// a box of 'footprint' cells, kept where the smoothed value is above 'floor'.
Extrema smoothed_maxima(Grid<float>& g, const Frame& fr, double sigma_cells, int footprint, const std::string& field,
                        float floor, const std::string& smoothing = "real");

// The exact Euclidean distance (cells, between cell centres) from every cell to the nearest cell where 'source' is
// set, periodic or not; cells with no source anywhere get +inf. Up to 32768 cells a side (squared distances are
// whole numbers in 32 bits).
Grid<float> distance_to(const Grid<uint8_t>& source, bool periodic);

// The single-stream regions of a stream-count grid: single-stream cells are |streams - 1| <= 1e-3 with bit 1 of
// 'hidden' (when given) clear (io.single_stream_mask). Their centres are the local maxima (box of 'footprint') of the
// distance to the nearest multi-stream cell of at least min_radius_cells, largest first, and a centre inside a larger
// region already kept is dropped.
Extrema single_stream_regions(const Grid<float>& streams, const Grid<float>* hidden, const Frame& fr, int footprint,
                              double min_radius_cells);

}  // namespace lamina
