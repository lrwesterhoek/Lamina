/* STANDARD DTFE IN ONE SWEEP: the density and the velocity, linear in every Delaunay tetrahedron of the particles, averaged exactly
   over the cells of a grid of the whole periodic box, and the velocity's gradient from the cells' faces (Gauss); or their values at
   the cells' centres, with the gradient of the tetrahedron there (point_raster.h). The same numbers as the partitioned run's
   (triangulation.cpp, averaged_interpolation_1.cc) up to rounding, without its padding and its waiting.

   The box is cut into TASKS of about as many particles each, in slabs along x. One thread makes a task from beginning to end:
     - the task's own particles and a thin shell around them (of a crowd beside them only the rim) are tessellated
       (flat_delaunay.h). The tetrahedra that count, those around the task's own particles and around the vertices of its own
       tetrahedra, are CERTIFIED: a tetrahedron belongs to the tessellation of all particles when no particle lies in its
       circumsphere. A sphere that reaches out of the task's box is looked through for particles that are not in the tessellation
       yet; the deepest one goes in, which does away with the sphere, and what stands there then is looked at again, until none is
       left. So no padding is assumed, and little is wasted: some 1.35 times the particles are tessellated, and with fewer than
       1.2 times no task would have all the tetrahedra it wants;
     - a tetrahedron is the task's own when its lowest vertex (by x, then y, then z) is. Every tetrahedron of the periodic box has one
       owner, and a task's own ones reach no plane below its box;
     - a vertex's density is 4 m / the volume of the tetrahedra around it;
     - the tetrahedra are deposited by their faces (mesh_deposit.h, LinearDeposit) into fixed-point words.
   The tasks run in the order of x, so the planes of the grid come to an end one after the other: a plane is handed out and its words
   go back to the pool once no task that is left can reach it. The words are integers, so no byte depends on the number of threads.

   A PART OF THE BOX (Input::window): the tasks are made of the particles in it and around it, as far out as a tetrahedron that meets it
   can have a corner (Bins::farthest), and their tetrahedra are deposited once for each image of them that meets it.

   Two sums tell that every tetrahedron was made once: the volumes add up to the box, or inside the part to the part's, and of the whole
   box the deposited mass to the particles' (check). The centres tell it too: each has a tetrahedron. */

#ifndef STD_SWEEP_HEADER
#define STD_SWEEP_HEADER

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "flat_delaunay.h"
#include "mesh_deposit.h"

namespace stdSweep
{
/* The box in cells of about four particles, by which a sweep finds its particles, x slowest. A position is taken from the box's corner,
   in the box, in whole numbers of a power of two (some 10^-13 of the box): a move by the box's side, itself such a number, is exact,
   and ties are ties in every task. */
struct Cells
{
    long n[3];
    double lo[3], width[3], unit, per, period[3];

    Cells(double const (&from)[3], double const (&length)[3], double particles);
    inline double place(float p, int d) const;           // (std_sweep.cc)
    long cellOf(double const x, int const d) const { return std::max( 0L, std::min( n[d] - 1, long( x / width[d] ) ) ); }
    size_t cell(long const i, long const j, long const k) const { return ( size_t( i ) * size_t( n[1] ) + size_t( j ) ) * size_t( n[2] ) + size_t( k ); }
    size_t layer() const { return size_t( n[1] ) * size_t( n[2] ); }
    size_t count() const { return size_t( n[0] ) * layer(); }
    // the cells of m positions that lie 'stride' bytes apart. (Whoever sorts particles for a sweep asks here: the same arithmetic)
    void of(char const *x, size_t stride, size_t m, uint32_t *cell) const;
};

/* Particles that stay on disk: records as Input says, in groups of whole layers of cells along x. The sweep reads a group when the
   tasks come to it, sorts it by cells, and lets it go when others need its room. */
struct Source
{
    std::vector<long> layers;            // each group's first layer, and n[0]
    std::vector<uint32_t> start;         // by cell the number of the particles before it, and that of all
    double mass = 0., fastest = 0.;      // all weights together, and the largest |v_x| + |v_y| + |v_z|
    virtual ~Source() {}
    virtual void read(size_t group, char *records) const = 0;      // a group's, from any thread; throws SourceLost where the disk fails
    // the most particles that 'groups' of them in a row hold (round the box), and a single one
    size_t most(size_t const groups) const
    {
        size_t const G = layers.size() - 1, layer = ( start.size() - 1 ) / size_t( layers.back() );
        auto const before = [&](size_t const g) { return size_t( start[size_t( layers[g % G] ) * layer] ) + ( g / G ) * size_t( start.back() ); };
        size_t top = 0;
        for (size_t g = 0; g < G; ++g) top = std::max( top, before( g + std::min( groups, G ) ) - before( g ) );
        return top;
    }
};
// The particles cannot be read back: the end of the run, not a sweep that says no
struct SourceLost { std::string why; };
// The memory for the groups of n particles that a sweep works on: two slabs of tasks, what lies around them, and one group ahead. Of an
// evenly filled box, or once the particles are written ('from') as they lie: a large halo's groups hold many times the mean
constexpr long groupLayers = 8, groupsAtWork = 7;
inline double sourceBytes(double const n, double const record, long const layers, Source const *const from = nullptr)
{
    double const even = 1.1 * n * double( std::min( layers, groupsAtWork * groupLayers ) ) / double( layers );
    return record * ( from ? std::max( even, double( from->most( size_t( groupsAtWork ) ) ) ) : even );
}
// ... with the group being sorted, and 'start'
inline double sourceMemory(double const n, double const record, Cells const &c, Source const *const from = nullptr)
{
    double const even = 1.1 * n * double( groupLayers ) / double( std::max( c.n[0], groupLayers ) );
    return sourceBytes( n, record, c.n[0], from ) + ( record + 4. ) * ( from ? std::max( even, double( from->most( 1 ) ) ) : even ) + 4. * double( c.count() );
}

// What is made of the tetrahedra: the averages over the cells, or the values at their centres
struct Fields
{
    bool density = false, velocity = false, gradient = false;
    bool densityGradient = false, momentum = false;  // (of the averages)
    bool scalar = false, scalarGradient = false;     // (Input::scalars)
    bool scalars() const { return scalar or scalarGradient; }
    bool any() const { return density or velocity or gradient or densityGradient or momentum or scalars(); }
};
// ... and the eight-byte numbers to a cell that a plane in the making holds for it: fixed-point words (meshDeposit::Planes), doubles (pointRaster::Planes)
inline int scalarNumbers(Fields const &f, int const scalars) { return scalars * ( not f.scalars() ? 0 : f.scalarGradient ? 4 : 1 ); }
inline int wordsOf(Fields const &cells, int const scalars)
{
    return not cells.any() ? 0 : 1 + 3 * int( cells.velocity or cells.gradient ) + 9 * int( cells.gradient ) + 3 * int( cells.densityGradient ) + 3 * int( cells.momentum )
                                 + scalarNumbers( cells, scalars );
}
inline int doublesOf(Fields const &centres, int const scalars)
{ return not centres.any() ? 0 : ( centres.gradient ? 14 : centres.velocity ? 5 : 2 ) + scalarNumbers( centres, scalars ); }

struct Input
{
    // the particles: records of 'stride' bytes with three floats at the offset position, one at weight, and 'components' (1 .. 3) at
    // velocity, or whatever else is linear in between
    char const *first = nullptr;
    size_t n = 0, stride = 0, position = 0, velocity = 0, weight = 0;
    int components = 3;
    size_t scalar = 0;                   // ... and 'scalars' of them at scalar, linear in between too (not of a source)
    int scalars = 0;
    float weightOfAll = 0.f;             // (above zero: every particle's, and the records have none)
    Source const *source = nullptr;      // the particles are here, not at 'first' ...
    double sourceBytes = 0.;             // ... and the memory for those that are read
    size_t inBox = 0;                    // of a part of the box: they are those of the cells near() it, of so many in the box (0: they are all)
    double lo[3], length[3];             // the periodic box
    bool window = false;                 // the grid is not of all of it: from a corner, so far from the box's (which may lie beyond it), ...
    double from[3] = { 0., 0., 0. }, side[3] = { 0., 0., 0. };      // ... and of these sides (no matter how long)
    double densest = 0.;                 // its cells may be so small that the whole box's bound of their densities would leave no digits: this one
                                         // instead (at least 2^32). A sweep that meets a higher density says no, and which (Report::densest: run it again with that)
    long grid[3];
    double meanDensity = 1.;             // the unit of the densities
    Fields cells, centres;
    int threads = 1;
    size_t taskPoints = 0;               // particles to a task (0: stdSweep::taskPoints)
    size_t mostPlanes = 0;               // the planes of the grid in memory: no task of a further slab starts that would pass it (0: no limit)
    double taskBytes = 0.;               // the memory for the threads' tessellations: as many tasks at once as it holds. A sweep with one that is
                                         // larger (0: no limit) ...
    std::function<double()> moreRoom;    // ... asks this for the memory with everything gone that the run can do without, then goes on
                                         // with smaller tasks, and where they don't help either it makes the largest one alone (Report::wanted)
};

// The cells of the box whose particles the sweep of a part of it needs: those within reach of the tetrahedra that meet it, and of the spheres
// around the tetrahedra at the corners of these. 'start': as Source's, of the whole box; in: the box and its part, inBox and threads
struct Near
{
    std::vector<char> along[3];          // by cell along each axis
    double reach = 0.;                   // how far beyond the part they lie
    bool holds(long const i, long const j, long const k) const { return along[0][size_t( i )] && along[1][size_t( j )] && along[2][size_t( k )]; }
};
Near near(Input const &in, uint32_t const *start);

// What keeps a particle from being taken: a place more than the box's length outside it, no weight, or a number that is none ("": nothing does)
std::string faultOf(size_t number, float const *position, double const (&lo)[3], double const (&length)[3], float weight, float const *velocity, int components,
                    float const *scalar = nullptr, int scalars = 0);

// One row (all z) of a plane, null what is not asked for: the density, the velocity (3 to a cell), its gradient in the input's
// units (9: [3 a + b] = d v_a / d x_b) and the density's (3), the density times the velocity (3), the scalars and their gradients (as the velocity's)
struct Rows { float const *density = nullptr, *velocity = nullptr, *gradient = nullptr, *densityGradient = nullptr, *momentum = nullptr, *scalar = nullptr, *scalarGradient = nullptr; };
// The rows of the plane x = i at y = j, any thread. 'add': on top of what they were given before
using Row = std::function<void(long i, long j, Rows const &cells, Rows const &centres, bool add)>;
// tasks done, of how many (one call at a time)
using Progress = std::function<void(size_t done, size_t of)>;

struct Report
{
    size_t taskPoints = 0;                      // the size of the tasks that it took
    double wanted = 0.;                         // bytes: the largest task's, where it passes the memory for them all
    bool ownFault = false;                      // it says no for what no particles should lead to
    double densest = 0.;                        // (above zero: it says no, as this density lies above the bound of Input::densest)
    size_t tasks = 0, points = 0, cells = 0, tets = 0, looked = 0, rounds = 0, merged = 0, flat = 0;   // points: every task's, its shell's too
    flatDelaunay::Signs signs;                  // of all tessellations
    size_t tried = 0;                           // particles that the 'looked' searches around spheres held against them
    double selectSec = 0., delaunaySec = 0., certifySec = 0., densitySec = 0., depositSec = 0., rowSec = 0., planSec = 0.;
    double volumeError = 0., massError = 0.;   // relative (header: the two sums)
    double reach = 0.;                          // of a part of the box: how far beyond it a tetrahedron that meets it may have a corner
    size_t planesHeld = 0;                      // the most planes at once
    double readBack = 0.;                       // particles on disk: how many times the lot of them was read
    double planeBytes = 0.;
    meshDeposit::Report deposit;
};

// The particles of a task, and a thread's memory for one. The same in every run, as the last digits depend on it
constexpr size_t taskPoints = 50000;
constexpr double taskBytes = 105e6;
constexpr size_t mostParticles = 0xffffffefu;         // (their numbers have 32 bits)
// "", or why a sweep does not take so many
inline std::string tooMany(size_t const n)
{ return n <= mostParticles ? "" : "one sweep takes at most " + std::to_string( mostParticles ) + " particles, and these are " + std::to_string( n ); }
// The planes in the making at once, of a grid of nx with the particles' mean spacing in cells along x: about 85 spacings of them when no
// thread ever waits, 50 when the box's slabs (26 spacings) are made one after the other. At most the grid's, and those past the box's
// face that the last tasks' tetrahedra reach (some 3 spacings)
inline double wholeBox(double const nx, double const spacing) { return nx + 4. * spacing + 2.; }
inline double planesFreely(double const nx, double const spacing) { return std::min( wholeBox( nx, spacing ), 85. * spacing + 10. ); }
inline double planesAtLeast(double const nx, double const spacing) { return std::min( wholeBox( nx, spacing ), 50. * spacing + 12. ); }
/* How many threads fit into 'left' bytes, of at most 'most': with fewer planes than they freely take they need some 15% more time.
   Of what fits the fastest; where nothing does (fits: false), the least there is. */
struct Share
{
    int threads = 1;
    double tasks = 0., planes = 0.;       // bytes
    double speed = 0.;                    // (in threads that never wait)
    bool fits = false;
};
// spacing: the particles' mean one, in cells along x; plane: bytes of one plane in the making; nx: the grid's planes
inline Share share(double const left, double const nx, double const spacing, double const plane, int const most)
{
    Share P;
    double const all = planesFreely( nx, spacing ) * plane, least = planesAtLeast( nx, spacing ) * plane;
    P.tasks = taskBytes;
    P.planes = least;
    for (int t = most; t >= 1; --t)
    {
        double const tasks = taskBytes * double( t ), rest = left - tasks, speed = double( t ) * ( rest < all ? .85 : 1. );
        if ( rest < least or speed <= P.speed ) continue;
        P.threads = t; P.tasks = tasks; P.planes = std::min( rest, all );
        P.speed = speed; P.fits = true;
    }
    return P;
}

// False, with why, when the sweep does not take the particles or its own checks fail (the rows handed out are then void)
bool run(Input const &in, Row const &row, Progress const &progress, Report &report, std::string &why);

} // namespace stdSweep

#endif
