// The void catalogue file (HDF5) written next to an output's grids, and the JSON the launcher's Explore map reads.
//
// Layout of '<output root>.voids[_s<sigma>].h5':
//   /               attributes: format, the source grid and its (size, mtime_ns) stamp, the frame (dim, n, cell_mpc,
//                   box_mpc, lo_mpc, periodic, coarsen), density_mean, every setting the catalogue depends on and whether
//                   the extrema were looked for (extrema_searched); of a --sparse one also window_rule and distinct_rule
//   /voids/         one row per minimum: the Python catalogue's keys (coords, eigenvalues, eigenvectors, axis_ratios,
//                   bbks_params, delta_values, deep, well_resolved, semi_axes, orientations, fit_ellipticity,
//                   fit_prolateness, positions_mpc, r_v_cells, r_v_delta08_cells, r_v_ridge_cells) plus edge,
//                   r_eff_mpc, distinct (--sparse: r_half_cells), and the raw-density radii (raw08_*, raw08rc_*)
//   /extrema/<field>_<kind>/   coords, values (and radius_cells where the kind has one)
#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "voids.h"

namespace lamina {

// Where the catalogue came from: written into the file and checked when it is read again.
struct CatalogueSource {
    std::string grid_path;            // the density grid (or stack folder) it was built from
    std::vector<int64_t> stamp;       // (size, mtime_ns) of that grid, taken before it was read
    int coarsen = 1;                  // block size the density was averaged over first (1: the grid itself)
    std::string sim, snap, method, prefix;   // the TNG layout's names ("" elsewhere)
    std::optional<Frame> frame;       // asked for (read_catalogue): the grid's box, where it is known
    // whether the maxima of the potential and the other fields were looked for. Asked for, a file without them does not
    // serve; not asked for, one with them does
    bool extrema = true;
};

void write_catalogue(const std::string& path, const VoidCatalogue& cat, const CatalogueSource& src,
                     const std::vector<Extrema>& extrema);

// Reads a catalogue file back; false (and 'why') when it is missing, unreadable or for other settings / another grid.
bool read_catalogue(const std::string& path, const VoidSettings& want, const CatalogueSource& want_src,
                    VoidCatalogue& cat, CatalogueSource& src, std::vector<Extrema>& extrema, std::string& why);

// The JSON line tools/void_outlines.py printed for Explore, from a catalogue (plus 'extrema' and 'edge').
std::string outlines_json(const VoidCatalogue& cat, const CatalogueSource& src, const std::vector<Extrema>& extrema,
                          double sigma_asked_mpc);

}  // namespace lamina
