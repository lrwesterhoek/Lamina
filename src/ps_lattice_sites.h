/* The particles of a '--ps-elements' run read straight onto their lattice sites (io/lattice_sites.cc), in place of a
   particle list: 24 bytes a site (the snapshot's own float32 position and velocity) instead of the list's 72 and the
   reader's 60 while it is filled; or the smooth sheet through the particles read off at the sites of a finer lattice
   (io/smooth_sites.cc). Site (i, j, k) of the n^3 lattice is entry (i n + j) n + k. */

#ifndef PS_LATTICE_SITES_HEADER
#define PS_LATTICE_SITES_HEADER

#include <cstddef>
#include <vector>

struct PSLatticeSites
{
    std::size_t N = 0;
    std::vector<float>  pos;     // [site][3] the position as the file stores it (float32, the file's unit): nothing is
                                 // rounded, the displacement is taken from it in double when a cell is cut
    bool moved = false;          // ... or (the smooth sheet) the displacement from the site in Mpc, in float32
    std::vector<double> disp;    // ... or, from a file of float64 positions, the displacement from the site (Mpc)
    std::vector<float>  vel;     // [site][3]
    double unit = 1.;            // the file's length units per Mpc
};

#endif
