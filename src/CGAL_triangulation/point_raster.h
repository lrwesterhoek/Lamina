/* The fields AT THE CELL CENTRES ('--point-values'): each tetrahedron adds its own values at the centres inside it, found column by
   column between its lower and its upper faces, instead of a search for the tetrahedra around every centre. The density is linear
   between the vertices' (as '--sample-points' has it), the velocity too; a centre's streams are added up here, and whoever reads the
   sums takes the mean of the velocity over them.

   EACH CENTRE lies in one tetrahedron of every stream. The height of a face over a column is computed from the face's corners in their
   canonical order, so the two tetrahedra on it get the same number to the last bit, and the centres from it upwards are the upper
   one's. Centres exactly on a face (particles on a lattice that fits the grid) go to one side by moving the mesh by OFF, whose parts
   along x, y and z are far apart: the side that the point search takes (ps_exact_inside.h), which moves the point by (+e, +e^2, +e^3).

   The values are added as floats into doubles: such sums do not depend on their order but for terms 1e8 times smaller than others, so
   the grids do not on the number of threads. */

#ifndef POINT_RASTER_HEADER
#define POINT_RASTER_HEADER

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace meshDeposit { struct Mesh; struct SweepBlock; }

namespace pointRaster
{

// (in cells: far below single precision, far above the rounding of coordinates up to a million)
constexpr double OFF[3] = { -1.0e-6, -1.0e-8, -1.0e-10 };

// where the centres' sums lie
struct Planes
{
    long n[3];                               // the grid, periodic ...
    bool periodic = true;                    // ... or not: the centres of 0 .. n - 1 alone
    long first[3], cells[3];                 // the window of it that is kept (it may wrap)
    size_t stride[3];                        // of the arrays below, in centres
    std::atomic<int> const *slot = nullptr;  // of the window's plane x: its place in the arrays (null: its number)
    // or a ring along 'ring': of the unwrapped planes lo .. hi - 1 plane p lies at p mod held
    int ring = -1;
    long held = 0, lo = 0, hi = 0;
    double *sum = nullptr;                   // [2]: the density in units of the mean, the streams (null: not summed)
    double *velocity = nullptr;              // [3]
    double *gradient = nullptr;              // [9]: d v_j / d x_i at 3 j + i
    bool scalars = false;                    // ... of the mesh's three further values in the velocity's place
    uint32_t *bits = nullptr;                // the streams' bits
    // or each plane x = 0 .. n[0] - 1 has a block of its own. From the double 'from' on it holds, of all its centres one after the other, the
    // sums ('counts'), the first 'lanes' of the velocity's components, and the gradients of these ('slopes')
    int64_t *const *at = nullptr;
    size_t from = 0;
    bool counts = true, slopes = false;
    int lanes = 0;
    double perCell[3] = { 1., 1., 1. };      // a gradient per cell to one per length, along each axis
    double moved[3] = { 0., 0., 0. };        // what the positions were moved by already (mesh_deposit.h, GENERIC)
    // The same place seen from two sides of a periodic box differs by rounding: a centre this near a face (in cells, across it) belongs to both
    // tetrahedra, and the streams count it twice (0: every face looks the same from both sides, and it belongs to one)
    double slack = 0.;
};

struct Locks { std::vector<std::atomic<unsigned char>> flag = std::vector<std::atomic<unsigned char>>( size_t( 1 ) << 14 ); };

struct Report { size_t tets = 0, rows = 0, centres = 0; };

// One thread's
class Raster
{
public:
    Raster(Planes const &planes, Locks &locks) : P( planes ), L( locks ) {}

    // the mesh's tetrahedra at .. at + n - 1 (x in cells from the grid's corner, times 'scale'; rho; v or s), moved by 'shift' planes along the ring
    void mesh(meshDeposit::Mesh const &m, size_t at, size_t n, double const (&scale)[3], long shift = 0);

    /* a block of a lattice: np points an axis ([i][j][k]), x in cells from the cell 'corner' of the grid, the density at each; its
       sub-cubes from[d] .. to[d] - 1 of six Kuhn tetrahedra. 'bits' (of each tetrahedron) may be null */
    void cubes(double const *x, double const *v, double const *rho, int const (&np)[3], int const (&from)[3], int const (&to)[3],
               long const (&corner)[3], uint8_t const *bits);

    Report rep;

private:
    Planes const &P;
    Locks &L;
    struct Four;
    template <bool VEL, bool GRA> void add(Four const &t, uint32_t bits);
    long shift[3] = { 0, 0, 0 };
};

} // namespace pointRaster

#endif
