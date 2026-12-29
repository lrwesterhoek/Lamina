// The void catalogue of one output, found or built: the smoothing, the block average that fits in memory, the
// catalogue file next to the grids (else in the cache folder), reused while the grid and the settings match. Shared by
// 'lamina voids' and the analysis subcommands that measure around the voids (profiles, environment, ...).
#pragma once
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include <boost/program_options.hpp>

#include "catalogue_io.h"
#include "grid_input.h"
#include "util.h"  // cache_root()
#include "voids.h"

namespace lamina {

struct CatalogueOptions {
    double smooth_mpc = 0, smooth_cells = 0, memory_gb = 0;
    int coarsen = 0, footprint = 0;
    bool whole = false;               // no averages where 'coarsen' is not given: the grid itself, or a refusal (need_whole_grid)
    // for halos, galaxies and other sparse samples: the "measured" distinct rule and the "sigma" window (voids.h), in a file of
    // its own ('_sparse')
    bool sparse = false;
    bool python = false, no_raw = false, no_extrema = false, force = false;
    bool status_only = false;         // find the file and test it, never build (lamina voids --status)
    std::string out, cache_dir;
    std::string gate;                 // "none" | "ellipsoid" ("": void_gate's default)
    std::string smoothing;            // "real" | "fourier" ('': real)
    // the voids themselves are enough (cells, shapes, radii on the smoothed contrast): a catalogue there serves, else one is
    // built without the raw-density radii and the fields' extrema, in a file of its own ('_light' in its name) that never
    // serves where those are wanted
    bool light = false;
    // the density averaged over 'coarsen' blocks as read_density gives it, where the caller holds it
    const Grid<float>* density = nullptr;
};

// The resolution gate a catalogue is built with: "none" (the default) keeps voids of any size, "ellipsoid" also drops
// those whose largest curvature semi-axis passes 10 smoothing lengths or half the box, which left out the largest voids.
// Under the Python pipeline's rules the default is its own, "ellipsoid".
inline std::string void_gate(const CatalogueOptions& o) { return !o.gate.empty() ? o.gate : o.python ? "ellipsoid" : "none"; }

// The rules' name in the tables made from the catalogue.
inline const char* rules_name(const CatalogueOptions& o) { return o.python ? "python" : o.sparse ? "sparse" : "default"; }

struct CatalogueResult {
    VoidCatalogue cat;
    CatalogueSource src;
    std::vector<Extrema> extrema;
    std::string file;
    double sigma_mpc = 0;          // the smoothing in Mpc (in cells when no box is known)
    bool production = true;        // the default smoothing (no --smooth-*)
    int k = 1;                     // the block size the density was averaged over
    bool cached = false;
    std::string why;               // status_only and not cached: why the file there does not serve ('no catalogue yet')
};

// A refusal with its words (no catalogue can be built with these options): the caller says it and exits 1.
struct CatalogueRefused : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The catalogue of 'in' under the options; 'say' gets the progress lines ("lamina voids: ..."). Throws
// CatalogueRefused, or std::exception for an unreadable grid.
CatalogueResult catalogue_for(const OutputInput& in, const CatalogueOptions& o, const std::string& who,
                              const std::function<void(const std::string&)>& say);

// The catalogue options the analysis subcommands share with 'lamina voids' (smoothing, footprint, block average,
// memory, rules, cache folder, the snapshot folder's estimator and box).
void add_catalogue_options(boost::program_options::options_description& opts, CatalogueOptions& o,
                           InputOverrides& ov, std::string& estimator, double& box_mpc);

// The catalogue's smoothing in Mpc for these options (in cells when no box is known).
double smoothing_mpc(const OutputInput& in, const CatalogueOptions& o);
// The smoothing in cells of the k-block grid for these options (the catalogue's sigma at that grid).
double sigma_cells_at(const OutputInput& in, const CatalogueOptions& o, double sigma_mpc, int k);

// The block size of the catalogue itself at a smoothing: the smallest that fits in memory with the smoothing still over 4
// cells; 0 when none does.
int catalogue_blocks(const OutputInput& in, const CatalogueOptions& o, double sigma_mpc);

// For a tool that measures the smoothed grid at the voids, in the catalogue's own cells. The options with the block size both
// take: --coarsen, else the catalogue's own; where averages would be too coarse for the smoothing, the grid itself ('whole').
CatalogueOptions with_blocks(const OutputInput& in, CatalogueOptions o);
// Under 'whole', before the grid is read: refuses (std::runtime_error) where a tool's 'per_cell' bytes a cell do not fit in the
// memory free now (or o.memory_gb). what: 'the critical points need'.
void need_whole_grid(const OutputInput& in, const CatalogueOptions& o, const std::string& what, double per_cell);

// The smallest block size of 1, 2, 4, 8 (dividing the grid) at which grids of 'bytes_per_cell' fit in the memory free
// now (or o.memory_gb); 0 when none does.
int blocks_that_fit(const OutputInput& in, const CatalogueOptions& o, double bytes_per_cell);
std::string plan_room_text(const CatalogueOptions& o);     // the memory it had to fit in, in words

// cache_root() (util.h): catalogues go in its voids folder when the grids' folder is not writable

}  // namespace lamina
