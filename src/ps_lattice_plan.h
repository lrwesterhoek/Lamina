/* The memory of a '--ps-elements' run (dtfe/ps_lattice_run.cc): the particles on their sites, the elements' spans, the
   full grids and the slab of sums they are filled from. The slab takes what the rest leaves: thinner slabs cut only the
   elements on their edges twice, so a run that is short of memory loses little time. The run sizes its slab here, and
   '--auto-tune-report' (the app's memory check) prints the same numbers. */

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
#include "user_options.h"

struct PSLatticePlan
{
    double sites = 0.;       // bytes: the sites' positions (or displacements) and velocities
    double spans = 0.;       // the elements' x spans
    double grids = 0.;       // the full output grids of the lattice run
    double derived = 0.;     // the grids made from the gradient after it (divergence, shear, vorticity)
    double perLayer = 0.;    // the sums of one x layer of the slab
    double read = 0.;        // the reader's peak (the particle list's; 0: straight onto the sites)
    double budget = 0.;      // what the run plans to stay under
    size_t layers = 1;       // the slab's thickness
    double run() const { return std::max( sites + spans + grids + perLayer * double( layers ), grids + derived ); }
    double peak() const { return std::max( read, run() ); }   // (the reader's list is gone before the grids come)
    std::string line() const   // one machine-readable line, as AutoTuneReport::line
    {
        char b[320];
        std::snprintf( b, sizeof b, "AUTO-TUNE-REPORT partition=1 mc=1 predicted_gb=%.2f budget_gb=%.2f fixed_gb=%.2f "
                       "pts_gb=%.3f slab_gb=%.3f slab_layers=%zu over_budget=%d", peak() / 1e9, budget / 1e9, grids / 1e9,
                       sites / 1e9, perLayer * double( layers ) / 1e9, layers, peak() > budget ? 1 : 0 );
        return b;
    }
};

constexpr double kLatticeSRecBytes = 40.;   // psLattice::SRec
constexpr long kLatticeGroup[3] = { 2, 2, 4 };   // the elements a thread takes at a time (each group's x span is kept) ...
constexpr int kLatticeGroupMaxCut = 4;           // ... and one by one above this '--ps-subdivide'

// 'siteBytes' a site (24: the file's own float32 values, 36: displacements in double); 'fromList': a particle list
// first; 'spanBytes': the elements' spans, where they are known (else worked out)
inline PSLatticePlan psLatticePlan(User_options const &u, double const N, double const siteBytes, bool const fromList,
                                   double const spanBytes = -1.)
{
    PSLatticePlan P;
    double const n = std::cbrt( N ), len = u.psElements == "cubic" ? 3. : u.psElements == "quadratic" ? 2. : 1.;
    double nx = 1., plane = 1.;
    for (int d = 0; d < NO_DIM; ++d)
    {
        double const w = u.psWindowOn and u.psWindowDims[d] > 0 ? double( u.psWindowDims[d] ) : double( u.gridSize[d] );
        ( d == 0 ? nx : plane ) *= w;
    }
    Field const &a = u.aField;
    bool const grad = a.velocity_gradient or a.velocity_divergence or a.velocity_shear or a.velocity_vorticity;
    double const real = sizeof(Real), cells = nx * plane;
    // a full grid of 'c' values a cell; under '--scratch-dir' one of the threshold or more is a file, not memory
    double const file = u.scratchDir.empty() ? 0. : u.scratchThresholdBytes();
    auto grid = [&](bool const on, double const c) { double const b = on ? cells * real * c : 0.; return file > 0. and b >= file ? 0. : b; };
    P.grids = grid( true, 1. ) + grid( true, 1. ) + grid( a.velocity, 3. ) + grid( grad, 9. ) + grid( a.velocity_dispersion, 6. )
            + grid( u.psCaustics, 1. ) + grid( u.psCellStreams > 0, 4. / real );
    P.derived = grid( a.velocity_divergence, 1. ) + grid( a.velocity_shear, 5. ) + grid( a.velocity_vorticity, 3. );
    P.sites = N * siteBytes;
    P.read = fromList ? N * 132. : 0.;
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
    else if ( u.psSubdivide > kLatticeGroupMaxCut ) P.spans = 8. * nE * nE * nE;
    else P.spans = 8. * std::ceil( nE / kLatticeGroup[0] ) * std::ceil( nE / kLatticeGroup[1] ) * std::ceil( nE / kLatticeGroup[2] );
    double const sums = 2. + ( a.velocity or grad ? 3. : 0. ) + ( grad ? 9. : 0. ) + ( a.velocity_dispersion ? 10. : 0. );
    P.perLayer = plane * ( sums * 8. + ( u.psCaustics ? 4. : 0. ) + ( u.psCellStreams > 0 ? 32. * kLatticeSRecBytes : 0. ) );
    double const ram = autoTunePhysicalRAM();
    P.budget = 0.7 * ram;
    double slab = Env::real( "LAMINA_LATTICE_SLAB_GB", 0. ) * 1e9;
    if ( not ( slab > 0. ) )
        slab = std::max( 1e9, std::min( 0.25 * ram, P.budget - P.sites - P.spans - P.grids ) );
    P.layers = std::max<size_t>( 1, size_t( slab / P.perLayer ) );
    P.layers = std::min( P.layers, size_t( nx ) );
    return P;
}

#endif   // PHASE_SPACE, 3D
#endif
