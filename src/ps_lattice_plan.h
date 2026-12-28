/* The memory of a '--ps-elements' run (dtfe/ps_lattice_run.cc): the particles on their sites, the elements' spans, the full grids
   (where the run does not write its files as it goes: output_planes.h) and the sums of the x layers of cells that are being made.
   Those take what the rest leaves: with fewer layers than its elements need at a time a run goes in passes, and only the elements
   on their edges are cut twice, so one that is short of memory loses little time. The run sizes its sums here, and
   '--auto-tune-report' (the app's memory check) prints the same numbers, with the most layers there can be. */

#ifndef PS_LATTICE_PLAN_HEADER
#define PS_LATTICE_PLAN_HEADER

#if defined(PHASE_SPACE) && NO_DIM==3

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <string>

#include "auto_tune.h"
#include "env_knobs.h"
#include "message.h"
#include "run_mode.h"
#include "user_options.h"
#include "output_planes.h"

constexpr double kLatticeSRecBytes = 40.;   // psLattice::SRec
constexpr double kLatticeSRecHeld = 50.;    // ... as the threads' lists hold it, with the parts that are being sorted

struct PSLatticePlan
{
    double sites = 0.;       // bytes: the sites' positions (or displacements) and velocities
    double spans = 0.;       // the elements' x spans
    double grids = 0.;       // the full output grids of the lattice run ...
    double copies = 0.;      // ... with, of them, the coarse and the fast-read copies in the making (output_planes.h)
    double derived = 0.;     // the grids made from the gradient after it (divergence, shear, vorticity)
    bool   files = false;    // ... or none: each x layer goes into the output files as it is done (output_planes.h), and
                             // 'grids' is a layer of them for each thread
    double perLayer = 0.;    // the sums of one x layer, with its per-stream records ('--ps-cell-streams'): ...
    double pieces = 0.;      // ... their number, a guess
    double read = 0.;        // the reader's peak (the particle list's, or the smooth sheet's solver; 0: straight onto the sites)
    double budget = 0.;      // what the run plans to stay under
    double slab = 0.;        // ... of that for the sums (and the per-stream records), ...
    double room = 0.;        // '--ps-annihilation': bytes its layers may take
    size_t most = 1;         // the x layers whose sums fit
    size_t layers = 1;       // ... and those that the run holds at a time (fewer, once it knows its elements)
    // the per-stream records that fit beside the sums of 'n' layers: a pass with more is given up and done over fewer of them
    size_t records(size_t const n) const
    { return size_t( std::max( 0., slab - ( perLayer - pieces * kLatticeSRecHeld ) * double( n ) ) / kLatticeSRecHeld ); }
    double run() const { return std::max( sites + spans + grids + perLayer * double( layers ), grids + derived ); }
    double peak() const { return std::max( read, run() ); }   // (the reader's list is gone before the grids come)
    std::string line() const   // one machine-readable line, as AutoTuneReport::line
    {
        char b[320];
        std::snprintf( b, sizeof b, "AUTO-TUNE-REPORT partition=1 mc=1 predicted_gb=%.2f budget_gb=%.2f fixed_gb=%.2f "
                       "pts_gb=%.3f slab_gb=%.3f slab_layers=%zu over_budget=%d", peak() / gb::kMemory, budget / gb::kMemory, grids / gb::kMemory,
                       sites / gb::kMemory, perLayer * double( layers ) / gb::kMemory, layers, peak() > budget ? 1 : 0 );
        return b;
    }
};

constexpr int kLatticeGroupMaxCut = 4;      // the elements go one by one above this '--ps-subdivide', and ...

// the spacings an element is wide
inline double latticeElement(User_options const &u) { return u.psElements == "cubic" ? 3. : u.psElements == "lattice-linear" ? 1. : 2.; }

// the sub-cubes a spacing for 'n' sites a side: '--ps-subdivide', or with the smooth sheet, where that is not given (0), 2 and more on a
// grid so fine that the constant density of each sub-tetrahedron would show as ribs: none is wider than 2.3 cells there (2 suffice up to 4.6 cells a site)
inline int latticeCut(User_options const &u, double const n)
{
    if ( u.psSubdivide > 0 ) return u.psSubdivide;
    double cells = 0.;   // a box side's, along the axis with the finest
    for (int d = 0; d < 3; ++d)
    {
        // (a '--region' has the grid to itself: a share of the box, or its limits in Mpc)
        double const box = u.regionMpcOn ? double( u.boxCoordinates.coords[2*d+1] ) - double( u.boxCoordinates.coords[2*d] ) : 1.;
        double const part = u.regionOn ? ( double( u.region.coords[2*d+1] ) - double( u.region.coords[2*d] ) ) / box : 1.;
        cells = std::max( cells, double( u.gridSize[d] ) / ( part > 0. ? part : 1. ) );
    }
    return int( std::min( 16., std::max( 2., std::ceil( cells / ( 2.3 * n ) - 1e-9 ) ) ) );
}

// ... else in groups, whose x spans are kept: 8 sub-cubes an axis, along x fewer on a fine grid, where each spans many cells
inline void latticeGroup(User_options const &u, double const n, long group[3])
{
    int const m = latticeCut( u, n );
    double const cut = latticeElement( u ) * m;   // the sub-cubes of an element
    for (int d = 0; d < 3; ++d)
    {
        double const cells = double( u.gridSize[d] ) / ( n * m ), want = d == 0 ? std::min( 8., std::max( 4., 16. / cells ) ) : 8.;
        group[d] = m > kLatticeGroupMaxCut ? 1 : std::max( 1l, std::lround( want / cut ) );
    }
}

// 'siteBytes' a site (24: the file's own float32 values, 36: displacements in double); 'fromList': a particle list
// first; 'spanBytes': the elements' spans, where they are known (else worked out)
inline PSLatticePlan psLatticePlan(User_options const &u, double const N, double const siteBytes, bool const fromList,
                                   double const spanBytes = -1.)
{
    PSLatticePlan P;
    double const n = std::cbrt( N ), len = latticeElement( u );
    double nx = 1., plane = 1.;
    for (int d = 0; d < NO_DIM; ++d)
    {
        double const w = u.psWindowOn and u.psWindowDims[d] > 0 ? double( u.psWindowDims[d] ) : double( u.gridSize[d] );
        ( d == 0 ? nx : plane ) *= w;
    }
    Field const &a = u.psPointValues ? u.uField : u.aField;
    bool const grad = a.velocity_gradient or a.velocity_divergence or a.velocity_shear or a.velocity_vorticity;
    double const real = sizeof(Real), cells = nx * plane;
    // a full grid of 'c' values a cell; under '--scratch-dir' one of the threshold or more is a file, not memory
    double const file = u.scratchDir.empty() ? 0. : u.scratchThresholdBytes();
    auto grid = [&](bool const on, double const c) { double const b = on ? cells * real * c : 0.; return file > 0. and b >= file ? 0. : b; };
    P.grids = grid( true, 1. ) + grid( true, 1. ) + grid( a.velocity, 3. ) + grid( grad, 9. ) + grid( a.velocity_dispersion, 6. )
            + grid( u.psCaustics, 1. ) + grid( u.psCellStreams > 0, 4. / real );
    // (straight into the output files where the run may: the planes in the making are few)
    Field plain = u.uField;
    P.files = u.psCellStreams == 0 and ( u.psPointValues or not plain.selected() ) and outputPlanesWanted( u );
    P.derived = grid( a.velocity_divergence, 1. ) + grid( a.velocity_shear, 5. ) + grid( a.velocity_vorticity, 3. );
    if ( P.files )
    {
        P.grids = std::min( 1., double( dtfeOmpMax() ) / nx ) * ( P.grids + P.derived + grid( a.velocity_dispersion, 1. ) );
        P.derived = 0.;
    }
    P.sites = N * siteBytes;
    P.read = fromList ? N * 132. : u.psReadPeak;
    double const nE = std::ceil( n / len );
    if ( spanBytes >= 0. ) P.spans = spanBytes;
    else if ( nx < double( u.gridSize[0] ) or plane < double( u.gridSize[1] ) * double( u.gridSize[2] ) )
    {
        // a window lists each element that reaches it (16 bytes): those over it, and a few beyond its edges
        double share = 1.;
        for (int d = 0; d < NO_DIM; ++d)
            if ( u.psWindowDims[d] > 0 ) share *= std::min( 1., double( u.psWindowDims[d] ) / double( u.gridSize[d] ) + 4. / nE );
        P.spans = 16. * nE * nE * nE * share;
    }
    else
    {
        long g[3];
        latticeGroup( u, n, g );
        P.spans = 8. * std::ceil( nE / g[0] ) * std::ceil( nE / g[1] ) * std::ceil( nE / g[2] );
    }
    P.spans *= 2.;               // (and their order)
    double const sums = 2. + ( a.velocity or grad ? 3. : 0. ) + ( grad ? 9. : 0. ) + ( a.velocity_dispersion ? 10. : 0. );
    // (the records: a piece for each lattice cube in each cell that it reaches)
    double const cubes = n * latticeCut( u, n ) / std::cbrt( double( u.gridSize[0] ) * double( u.gridSize[1] ) * double( u.gridSize[2] ) );   // a cell's side
    P.pieces = u.psCellStreams > 0 ? 2.9 * plane * std::pow( cubes + 1.25, 3. ) : 0.;      // (boxes of 42 Mpc at z = 0)
    P.perLayer = plane * ( sums * 8. + ( u.psCaustics ? 4. : 0. ) ) + P.pieces * kLatticeSRecHeld;
    double const ram = autoTunePhysicalRAM();
    P.budget = 0.7 * ram;
    if ( u.psAnnihilation )   // (no grid in memory: at most 8 planes' sub-tetrahedra, dtfe/ps_annihilation_run.cc)
    {
        double const m = latticeCut( u, n );
        double const wide = std::max( 1., double( u.gridSize[0] ) / ( n * m ) );
        P.grids = P.derived = 0.;
        // (twice the mean plane's: a cluster in the box, its long tetrahedra on several planes)
        P.perLayer = 2. * 6. * std::pow( m, 3. ) * N / double( u.gridSize[0] ) * wide * 1.3 * 150.
                   * plane / ( double( u.gridSize[1] ) * double( u.gridSize[2] ) );
        P.room = std::max( 2e8, P.budget - P.sites - P.spans );
        P.layers = 8;
        while ( P.layers > 1 and P.perLayer * double( P.layers + 1 ) > P.room ) P.layers /= 2;
        return P;
    }
    if ( P.files )           // (a quarter of what is left at most: the sums need it more)
        P.grids += P.copies = outputCopiesRoom( u, dtfeOmpMax(), 0.25 * ( P.budget - P.sites - P.spans - P.grids ) );
    P.slab = Env::real( "LAMINA_LATTICE_SLAB_GB", 0. ) * gb::kMemory;
    if ( not ( P.slab > 0. ) )
        P.slab = std::max( 1e9, std::min( 0.5 * ram, P.budget - P.sites - P.spans - P.grids ) );
    P.most = std::min( std::max<size_t>( 1, size_t( P.slab / P.perLayer ) ), size_t( nx ) );
    P.layers = std::min( P.most, size_t( std::ceil( 0.8 * nx ) ) );   // (before the elements are known: more than boxes at z = 0 took)
    return P;
}

#endif   // PHASE_SPACE, 3D
#endif
