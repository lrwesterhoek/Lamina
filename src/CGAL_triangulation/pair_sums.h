/* THE ANNIHILATION SIGNAL of a tetrahedral mesh: the mean of the density squared in every cell, <rho^2>, streams and their pairs
   summed (dark matter particles of one stream meet each other and those of every other stream there). Compiled on its own
   (pair_sums.cc), without CGAL; PyPSI's 'annihilation' mode (Powell & Abel 2015) makes the same sum by clipping every pair.

   With rho = sum_a rho_a 1_a over the tetrahedra a, each of one density,
       integral rho^2 = sum_a rho_a^2 V_a   +   sum_{a != b} rho_a rho_b |a n b| ,
   the SAME stream's part and the part between streams. V_a, a tetrahedron's volume in the cell, is exact (exact_proj.h), so the
   first part is, and so is the whole wherever the volumes add up to the cell's: one stream, no pairs.

   AT A FOLD a sheet without any thickness has no finite signal: rho^2 V = mass x rho, and the tetrahedra that a fold flattens have
   any rho whatever, the thinnest of a run a quarter of its whole sum. Dark matter's own velocities end it: for a particle of 100 GeV
   a caustic reaches some thousand times the density of the halo around it, and the signal hardly depends on that number, a tenfold
   one adds a few per cent (Vogelsberger, White, Mohayaee & Springel 2009). So a stream counts with a density of at most 'cap'
   where it meets itself. Between streams nothing diverges, and nothing is cut.

   THE PAIRS. Where few tetrahedra overlap, each pair is cut out (r3d), exactly. A halo's cell holds thousands of them and
   millions of pairs, but
       sum_{a != b} rho_a rho_b |a n b|  =  integral rho C dV,     C = ( rho^2 - sum_a rho_a^2 1_a ) / rho,
   the mean of C over the cell's MASS: points drawn by mass (a tetrahedron by its mass in the cell, then a point in it, evenly)
   need no pair at all, only the tetrahedra around each point, and a dense core gets its points however small it is. In fact a
   third is drawn by mass, a third by mass times the mass nearby, where the signal comes from, and a third by mass times the
   tetrahedron's own density: where two slivers cross, a rare point of large weight, C rho is at most the sum of the rho_a^2 that
   these are drawn by, so no point can upset the mean. A first few points say how many the cell needs for the accuracy asked;
   the answer comes from new ones alone, so it has no bias and errors average out over cells. */

#ifndef PAIR_SUMS_HEADER
#define PAIR_SUMS_HEADER

#include <cstddef>
#include <cstdint>
#include <memory>

namespace pairSums
{

struct Grid
{
    long n[3];                   // the whole grid
    long first[3];               // the window: its first cell (it may wrap a periodic axis) ...
    long dims[3];                // ... and its cells
    bool periodic = true;
};

struct Report
{
    size_t tets = 0, pieces = 0; // tetrahedra (once per layer they reach), and their pieces in cells
    size_t cells = 0;            // cells where streams overlap ...
    size_t exact = 0;            // ... those with so few pairs that each is cut out exactly ...
    size_t points = 0;           // ... and the points drawn in the others
    size_t capped = 0;           // ... and how many of them hit the most points a cell gets
    double mass = 0.;            // the density's sum over the cells
    double same = 0., pairs = 0., variance = 0.;   // the two parts' sums over the cells, the second's estimated variance
    double beyond = 0.;          // what the cap took from the first
    double cutSec = 0., pairSec = 0.;              // thread-seconds
};

/* The window's planes along x, a layer of a few at a time: begin, add every tetrahedron that reaches the layer (threads may add at
   once, each under its own number), finish. The numbers do not depend on the threads nor on the order of the adds. */
class Layers
{
public:
    // 'error': the accuracy asked of a cell's value, relative (one standard deviation). 'cap': the density at which a stream meets
    // itself, at most (0: any)
    Layers(Grid const &grid, double error, double cap, int threads);
    ~Layers();
    void begin(long at, long count);
    // corners in cells from the grid's origin, not wrapped; the density in units of the mean; 'key': the tetrahedron's own number
    void add(int thread, double const (&p)[4][3], double density, uint64_t key);
    // the layer's cells (count x dims[1] x dims[2], z fastest): the whole signal, and the same stream's part ('same' may be null)
    void finish(float *total, float *same);
    size_t bytes() const;        // held for this layer so far
    Report report() const;
private:
    struct Impl;
    std::unique_ptr<Impl> I;
};

} // namespace pairSums

#endif
