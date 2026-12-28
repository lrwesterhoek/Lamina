// The fast-read copies of a 3D output's grid files ('lamina bricks'): any x, y or z plane, a slab or a box of a 1024^3
// grid off a cold disk in a fraction of a second. A grid file gives its x-planes cheaply (each is one block of the
// file), but a z-plane is a pass over the whole file.
//
// Format "lamina-bricks-1". '<dir>/bricks/<prefix>.<suffix>' holds the grid '<dir>/<prefix>.<suffix>' (n^3 cells in C
// order, x slowest, each cell 'ncomp' values of 'itemsize' bytes) as bricks of B^3 cells, B = 32:
//   - the bricks in C order (bx slowest, bz fastest), nb = ceil(n / B) a side;
//   - each brick's cells in C order, a cell's values together, as the grid file's own bytes (little-endian, its type);
//   - the last brick along an axis padded with zero cells where B does not divide n.
// Brick (bx, by, bz) starts at ((bx nb + by) nb + bz) B^3 cell_bytes; a z-plane is nb^2 bricks of B^3 cells (a 1024^3
// float32 grid: 1024 reads of 128 KB, about 128 MB where the file would take all 4.3 GB).
// The output manifest's section "bricks" vouches for each copy while its grid file is unchanged, written once the copy
// is complete:
//   {"format": "lamina-bricks-1", "prefix": P, "n": n, "brick": B,
//    "files": {suffix: {"size": grid bytes, "mtime_ns": grid mtime, "ncomp": c, "itemsize": i, "bytes": copy bytes}}}
// A run that makes the copies itself ('--fast-read-copies', ../grid_copies.h) writes the same record as '<dir>/bricks/<prefix>.bricks.json';
// 'lamina bricks' moves it into the manifest.
#pragma once
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <boost/json.hpp>

namespace lamina {

inline constexpr int kBrick = 32;
inline constexpr const char* kBricksFormat = "lamina-bricks-1";

std::string bricks_dir(const std::string& root);                                // '<dir>/bricks'
std::string bricks_path(const std::string& root, const std::string& suffix);    // '<dir>/bricks/<prefix>.<suffix>'
std::string bricks_stamp_path(const std::string& root);                         // '<dir>/bricks/<prefix>.bricks.json'
// the record: the manifest's section, with a run's own over it where there is one
std::optional<boost::json::object> bricks_record(const std::string& root);
// The bytes the copy of an n^3 grid of 'cell_bytes' a cell takes (the padded bricks).
int64_t bricks_bytes(int64_t n, int64_t cell_bytes, int brick = kBrick);
// The grids BRICK_GRIDS=1 copies: the density and the velocity, of both passes where written ('a_den', 'a_vel', 'den',
// 'vel'); and every grid file of the output BRICK_GRIDS=all copies (the run's, the mean-field grids and extras).
std::vector<std::string> brick_default_suffixes();
std::vector<std::string> brick_all_suffixes(const std::string& root);

// One vouched-for copy, opened for reading (thread-safe: positioned reads; copies share the open file).
class BrickedGrid {
public:
    std::string path;            // the copy
    std::string grid;            // the grid file it copies
    int64_t n = 0;               // cells a side
    int ncomp = 0, itemsize = 0; // values a cell, bytes a value
    int brick = kBrick;
    int64_t nb = 0;              // bricks a side
    int64_t cell_bytes() const { return int64_t(ncomp) * itemsize; }
    // The cells [lo, hi) along each axis (0 <= lo < hi <= n), C order over the box (x slowest), a cell's values
    // together: 'out' gets (hi0-lo0)(hi1-lo1)(hi2-lo2) cell_bytes() bytes. Reads, per brick, the one byte range that
    // holds its cells of the box (ranges close together read as one), on up to 'threads' threads (0: 8).
    void read_box(const int64_t lo[3], const int64_t hi[3], std::vector<unsigned char>& out, int threads = 0) const;
    // ... into the caller's own memory, large enough for them
    void read_box(const int64_t lo[3], const int64_t hi[3], unsigned char* out, int threads = 0) const;
    // Plane 'index' across 'axis' (0 = x, 1 = y, 2 = z): n^2 cells in the plane's C order (the other two axes in order).
    void read_plane(int axis, int64_t index, std::vector<unsigned char>& out, int threads = 0) const;
    // Planes [first, last) across 'axis' (a slab), as read_box gives them.
    void read_slab(int axis, int64_t first, int64_t last, std::vector<unsigned char>& out, int threads = 0) const;
    // One component of the cells of read_plane as float (component c < ncomp; a float64 grid narrowed).
    void read_plane_component(int axis, int64_t index, int c, std::vector<float>& out, int threads = 0) const;

private:
    friend std::optional<BrickedGrid> bricked_grid(const std::string& root, const std::string& suffix, std::string& why);
    struct File;
    std::shared_ptr<File> file_;
};

// The copy of '<root>.<suffix>' when the manifest's "bricks" record vouches for it (the grid file's size and mtime as
// recorded, the copy of the recorded size); nullopt otherwise. 'why' (optional) says why not.
std::optional<BrickedGrid> bricked_grid(const std::string& root, const std::string& suffix);
std::optional<BrickedGrid> bricked_grid(const std::string& root, const std::string& suffix, std::string& why);

// Write the copy of each grid 'suffixes' names that the record does not vouch for (all with 'force'), then its record.
// Returns the line 'lamina bricks' prints. A grid that is missing, not whole n^3 cubes of the density's n, or changed
// while it was copied is left out. Throws when its disk has no room for the copies (with 1 GB to spare). 'keep_free':
// write nothing, with a note, when the copies would leave less than this fraction of their disk free (0: no rule);
// 'keep_free_bytes' the same for a fixed amount (0: no rule; with both, the larger).
std::string write_bricks(const std::string& root, const std::vector<std::string>& suffixes, bool force,
                         double keep_free = 0.0, double keep_free_bytes = 0.0);
// ... and whether it has any to write
bool bricks_missing(const std::string& root, const std::vector<std::string>& suffixes, double keep_free_bytes);

// 'lamina bricks <output>... [--all | --suffixes LIST] [--force] [--keep-free PCT] [--keep-free-gb GB]'
int run_bricks(int argc, char** argv);

}  // namespace lamina
