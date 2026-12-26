/* STANDARD DTFE IN ONE SWEEP: the density and the velocity, linear in every Delaunay tetrahedron of the particles, averaged exactly
   over the cells of a grid of the whole periodic box, and the velocity's gradient from the cells' faces (Gauss). The same numbers as
   the partitioned run's (triangulation.cpp, averaged_interpolation_1.cc) up to rounding, without its padding and its waiting.

   The box is cut into TASKS of about as many particles each, in slabs along x. One thread makes a task from beginning to end:
     - the task's own particles and a thin shell around them are tessellated (flat_delaunay.h). The tetrahedra that count, those
       around the task's own particles and around the vertices of its own tetrahedra, are CERTIFIED: a tetrahedron belongs to the
       tessellation of all particles when no particle lies in its circumsphere. Where a sphere reaches out of the shell, the particles
       in it are looked up and put in, until none is left. So no padding is assumed, and none is wasted;
     - a tetrahedron is the task's own when its lowest vertex (by x, then y, then z) is. Every tetrahedron of the periodic box has one
       owner, and a task's own ones reach no plane below its box;
     - a vertex's density is 4 m / the volume of the tetrahedra around it;
     - the tetrahedra are deposited by their faces (mesh_deposit.h, LinearDeposit) into fixed-point words.
   The tasks run in the order of x, so the planes of the grid come to an end one after the other: a plane is handed out and its words
   go back to the pool once no task that is left can reach it. The words are integers, so no byte depends on the number of threads.

   Two sums tell that every tetrahedron was made once: the volumes add up to the box, the deposited mass to the particles' (check). */

#ifndef STD_SWEEP_HEADER
#define STD_SWEEP_HEADER

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

#include "mesh_deposit.h"

namespace stdSweep
{
struct Input
{
    // the particles: records of 'stride' bytes with three floats at the offset position, one at weight, and 'components' (1 .. 3) at
    // velocity, or whatever else is linear in between
    char const *first = nullptr;
    size_t n = 0, stride = 0, position = 0, velocity = 0, weight = 0;
    int components = 3;
    double lo[3], length[3];             // the periodic box
    long grid[3];
    double meanDensity = 1.;             // the unit of the densities
    bool withVelocity = true, withGradient = true;
    int threads = 1;
    size_t taskPoints = 0;               // particles to a task (0: the default)
    size_t mostPlanes = 0;               // the planes of the grid in memory: no task of a further slab starts that would pass it (0: no limit)
    double taskBytes = 0.;               // the memory for the threads' tessellations: a sweep that wants more says no (0: no limit)
};

// One row (all z) of the plane x = i at y = j, any thread: the mean density, the velocity (3 to a cell; null when not asked for) and
// its gradient in the input's units (9: [3 a + b] = d v_a / d x_b). 'add': on top of what the row was given before
using Row = std::function<void(long i, long j, float const *density, float const *velocity, float const *gradient, bool add)>;
// tasks done, of how many (one call at a time)
using Progress = std::function<void(size_t done, size_t of)>;

struct Report
{
    size_t tasks = 0, points = 0, cells = 0, tets = 0, looked = 0, rounds = 0, merged = 0, flat = 0;   // points: every task's, its shell's too
    double selectSec = 0., delaunaySec = 0., certifySec = 0., densitySec = 0., depositSec = 0., rowSec = 0., planSec = 0.;
    double volumeError = 0., massError = 0.;   // relative (header: the two sums)
    size_t planesHeld = 0;                      // the most planes at once
    double planeBytes = 0.;
    meshDeposit::Report deposit;
};

/* How many threads and how large tasks fit into 'left' bytes, on at most 'most' threads. The planes that wait: about 85 mean
   spacings of them when no thread ever waits, 50 when the box's slabs (26 spacings) are made one after the other, at some 15% more
   time. A task of half the particles takes about half the memory, with more of its surroundings made twice. Of what fits the
   fastest; where nothing does (fits: false), the least there is. */
struct Share
{
    int threads = 1;
    size_t taskPoints = 0;
    double tasks = 0., planes = 0.;       // bytes
    bool fits = false;
};
struct TaskKind { size_t points; double bytes, speed; };
constexpr TaskKind taskKinds[3] = { { 200000, 350e6, 1. }, { 100000, 190e6, .97 }, { 50000, 105e6, .93 } };
// spacing: the particles' mean one, in cells along x; plane: bytes of one plane in the making; nx: the grid's planes
inline Share share(double const left, double const nx, double const spacing, double const plane, int const most)
{
    Share P;
    double const all = std::min( nx, 85. * spacing + 10. ) * plane, least = std::min( nx, 50. * spacing + 12. ) * plane;
    double best = 0.;
    for (TaskKind const &k : taskKinds)
        for (int t = most; t >= 1; --t)
        {
            double const tasks = k.bytes * double( t ), rest = left - tasks, speed = double( t ) * k.speed * ( rest < all ? .85 : 1. );
            if ( rest < least or speed <= best ) continue;
            best = speed;
            P.threads = t; P.taskPoints = k.points; P.tasks = tasks; P.planes = std::min( rest, all );
            P.fits = true;
        }
    if ( not P.fits ) { P.threads = 1; P.taskPoints = taskKinds[2].points; P.tasks = taskKinds[2].bytes; P.planes = least; }
    return P;
}

// False, with why, when the sweep does not take the particles or its own checks fail (the rows handed out are then void)
bool run(Input const &in, Row const &row, Progress const &progress, Report &report, std::string &why);

} // namespace stdSweep

#endif
