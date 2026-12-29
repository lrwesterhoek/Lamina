// The void tables Explore's presets read ('lamina void-tree' and 'lamina basins'), kept in lamina's cache folder, one file
// for each output (a set of outputs for the fates), smoothing length and version of its density: where each lies, and their
// contents. The app makes the ones it lacks in a helper process (app/explore_tables.h); a run with the "Voids and folds"
// preset of the Grids tab makes them ahead.
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace lamina::explore::tables {

// The basins on a grid for drawing: of every cell the row in the table, and the smoothed contrast. m^3 cells, the first at
// the box's corner; cell (i, j, k) has its centre at (i + 0.5) box / m
struct Cells {
    int64_t m = 0;
    std::vector<int32_t> label;
    std::vector<float> delta;
};

// 'lamina void-tree': a row a basin
struct Tree {
    double box = 0, sigma = 0;
    double network = 0;                                  // the density at which the voids join into one network (mean: 1)
    std::vector<std::array<double, 3>> pos, wall_pos;    // Mpc: the centre, and the lowest pass to a deeper void (NaN: none)
    std::vector<double> delta, wall, ratio;              // the contrast at both; the wall's density over the centre's
    std::vector<double> above_noise;                     // the wall over the centre in units of the particles' noise (NaN: not known)
    std::vector<double> radius;                          // Mpc, of the sphere of the same volume: alone
    std::vector<int64_t> parent;                         // (tool_voidtree.cc; -1: inside no other)
    std::vector<int64_t> across, beside;                 // the basins that meet at that pass: the other's, and its own side's
    Cells cells;
    size_t size() const { return delta.size(); }
    bool stands_out(size_t v, double times = 3) const;   // its wall is that many times the noise above its centre
};

// 'lamina basins': what the voids of one output, the first, are in the others
enum class Fate : int8_t { grows = 0, shrinks = 1, merged = 2, collapsed = 3, unknown = 4 };
struct Fates {
    struct Later {
        double a = 0, redshift = 0;
        std::vector<Fate> fate;
        std::vector<int64_t> heir, lives_in;             // the basin there that holds its core; the void that one is of (-1: none)
        std::vector<std::array<double, 3>> core_pos;     // Mpc: where its core is there (also once it has merged; NaN: no core)
        std::vector<std::array<double, 3>> pos;          // Mpc: that output's own basins
        std::vector<double> r08;                         // Mpc: out to where the matter inside is a fifth of the mean density (NaN: never)
    };
    double box = 0, sigma = 0;
    std::vector<std::array<double, 3>> pos;              // Mpc from the box's corner
    std::vector<double> delta, radius;
    std::vector<Later> at;                               // every output, in the order they were given (at[0] the voids' own)
    Cells cells;                                         // of the first
    size_t size() const { return delta.size(); }
};

// The smoothing lengths (Mpc) the presets ask for in a box of that side, and the cells of their bodies: a table made
// ahead with these is the one they read
double tree_smoothing(double box);                       // the void catalogue's own
double inside_smoothing(double box);                     // half of it: the voids inside a large void
double fates_smoothing(double box);                      // 3 Mpc in 110 Mpc, with the square root of the box
inline constexpr int kCells = 256;

// Where they are kept. 'density' the density grid's file; 'densities' those of the outputs, first the one whose voids are
// followed; 'm' the most cells a side of Cells (0: without)
std::string tree_file(const std::string& density, double sigma, int m = 0);
std::string fates_file(const std::vector<std::string>& densities, double sigma, int m = 0);
bool kept(const std::string& file);
// what 'lamina' is given to make them
std::vector<std::string> tree_args(const std::string& density, double sigma, int m, const std::string& file);
std::vector<std::string> fates_args(const std::vector<std::string>& densities, double sigma, int m, const std::string& file);
// the snapshot whose particles follow the voids of these grids: the merged file beside them, else the one they were made from
// ('' where neither is there), and why there can be no fates without
std::string particles_file(const std::string& density);
std::string no_particles(const std::string& density);
// Read back (the last few stay in memory); throws std::runtime_error
std::shared_ptr<const Tree> read_tree(const std::string& file);
std::shared_ptr<const Fates> read_fates(const std::string& file);
void prune(const std::string& keep);                     // (table_io.h prune_kept)
int64_t held();                                          // the bytes of those in memory
int64_t drop();                                          // forget them; the bytes freed
// the helper's memory; 'particles': an axis of the run followed through several outputs (their list by ID)
double need_gb(int64_t n, double sigma_cells, size_t outputs = 1, int64_t particles = 0);

}  // namespace lamina::explore::tables
