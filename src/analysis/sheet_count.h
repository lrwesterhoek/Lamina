// The streams at points of the box, counted straight from the particles: the matter's sheet as the sites of a lattice of any
// spacing down to the particles' own, each moved to where the particle that started there is now, with six tetrahedra a cube.
// The count at a point is a property of that sheet: a finer grid of points only makes the share less noisy. Two boxes counted at
// one spacing have sheets of equal detail, however many particles they hold. A glass's particles lie off the sites, which folds
// its sheet a little sooner: docs/running.md says how much. (lamina multistream, tool_multistream.cc)
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace lamina {

// How far apart to take the particles of a glass, in its own spacings, and the sites a side that gives
inline constexpr double kGlass = 3.;
int64_t glass_sites(int64_t particles);

// The particle of each site of an m^3 lattice, by where they started
struct SheetSites {
    int64_t m = 0, particles = 0;
    uint64_t first = 0;                     // the lowest ID
    bool lattice = false;                   // the IDs number a lattice, the sites are some of its own; else a glass
    std::vector<uint32_t> id;               // (m^3) ID - first
};

// m = 0: a lattice's own sites; for a glass those kGlass times its spacing apart. Throws where the start's particles leave a site without
// one near it.
SheetSites sheet_sites(const std::string& start, const std::string& positions, int64_t m);

// Where the sites' particles are in 'file' (a snapshot, or the start itself): (m^3, 3), in boxes
std::vector<float> sheet_positions(const SheetSites& s, const std::string& file, const std::string& positions);

// The streams at the g^3 points of the box, C order (x slowest): cell (i, j, k)'s point is a fixed place in it, off its symmetry
// planes, where a lattice at rest would have faces.
std::vector<uint32_t> sheet_streams(const std::vector<float>& x, int64_t m, int64_t g);

}  // namespace lamina
