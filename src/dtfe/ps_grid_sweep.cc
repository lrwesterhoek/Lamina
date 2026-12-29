// Part of src/DTFE.cpp (inside its PHASE_SPACE block), included once by that file, never compiled alone: a grid of the Delaunay
// tetrahedra in one sweep of the box along x (ps_plane_sweep.cc), its planes into the output files as they are done.
//   '--point-values': the fields at the cell centres (point_raster.h), in the plain fields' files
//   the exact averages of the density, the velocity and the velocity's gradients (psGridSweepTakes): the partitioned run
//   (ps_partitioned_run.cc) keeps whole grids in memory, one more for every partition at work

#if NO_DIM==3

#include "../CGAL_triangulation/point_raster.h"
#include "ps_plane_output.h"

namespace
{
struct PSGridSweep : PSPlaneSweep
{
    bool const points;
    bool velocity = false, gradient = false, caustics = false;
    size_t cells = 0;                                         // of a plane that goes out ...
    size_t ringCells = 0;                                     // ... and of the ring's: with 'faces' a window's planes have one more cell along each axis
    long show[2] = { 0, 0 };                                  // the first's cells along y and z ('wide': the second's)
    long end = 0;                                             // the planes that go out end here ('b' - 1 with 'faces', else 'b')
    psPlanes::PlaneOutput *out = nullptr;

    // the ring of the point values
    std::unique_ptr< psPlanes::ZeroPages<double> > sum, vel, grad;
    std::unique_ptr< psPlanes::ZeroPages<uint32_t> > fold;
    pointRaster::Planes planes;
    pointRaster::Locks locks;
    std::vector<pointRaster::Raster> raster;
    double toGrid[3];                                         // the mesh's coordinates (cells of dx rounded to a Real) in cells
    // ... of the exact averages
    std::unique_ptr< psPlanes::ZeroPages<int64_t> > mass, volume, flow;
    double fastest = 0.;                                      // the largest velocity component, the unit of 'flow' and of the faces' sums
    std::unique_ptr< psPlanes::ZeroPages<uint16_t> > bits;
    double const scale = std::ldexp( 1., 36 );                // words per mean cell mass, and per cell volume (ps_stack_run.cc)
    // ... of the gradients, over each cell's lower faces (mesh_deposit.h Target): the velocity (9 words a cell), the area (3), the mass
    // flux (3; a face of a dense, thin tetrahedron holds more than a cell: fewer words to the unit), the open faces' share of the
    // streams' own gradient (9) or of its trace (1)
    std::unique_ptr< psPlanes::ZeroPages<int64_t> > through, area, flux, folds;
    double const fluxScale = std::ldexp( 1., 30 );
    int foldWords = 0;                                        // 9, 1 or 0
    double perCell[3] = { 0., 0., 0. };                       // 1 / the cells' sides
    std::vector< std::atomic<unsigned char> > readers;        // per plane: who is through with its faces (its own reader, and that of the plane below)
    std::unique_ptr<meshDeposit::StackDeposit> deposit;
    struct Rows { std::vector<double> sum, flow, mean, streams, flux; std::vector<uint32_t> bits; };      // a thread's rows of them, as numbers
    std::vector<Rows> rows;
    std::function<void(long, long)> progress;                 // (planes written, of all)

    PSGridSweep(DTFE_State &s, bool const pointValues, PSPartitionPlan &p, PSLagrangianBins const &g, MESSAGE::Message &msg)
        : PSPlaneSweep( s, p, g, msg ), points( pointValues )
    {
        User_options &u = state.options;
        stars = points;
        for (int k = 0; k < 2; ++k)
        {
            across[k] = 1 + k;
            from[k] = u.psWindowOn ? long( u.psWindowLo[1+k] ) : 0;
            wide[k] = show[k] = u.psWindowOn ? long( u.psWindowDims[1+k] ) : n[1+k];
        }
        cells = ringCells = size_t( wide[0] ) * size_t( wide[1] );
        for (int d = 0; d < 3; ++d)
        {
            double const len = double( u.region[2*d+1] ) - double( u.region[2*d] );
            toGrid[d] = double( Real( ( u.region[2*d+1] - u.region[2*d] ) / u.gridSize[size_t(d)] ) ) * double( n[d] ) / len;
            planes.perCell[d] = double( n[d] ) / len;
            perCell[d] = 1. / double( Real( ( u.region[2*d+1] - u.region[2*d] ) / Real( u.gridSize[size_t(d)] ) ) );
        }
    }

    // the exact gradients too, with the twins and the mass flux of the run's options
    void withFaces(User_options const &u, unsigned const twins)
    {
        faces = true;
        for (int k = 0; k < 2; ++k) wide[k] = std::min( n[1+k], show[k] + 1 );
        ringCells = size_t( wide[0] ) * size_t( wide[1] );
        foldWords = twins & 7u ? 9 : twins ? 1 : 0;
        withFlux = not u.psNoMassFlux;
    }
    bool withFlux = false;

    // bytes of a plane of the ring
    double planeBytes() const
    {
        if ( points ) return double( cells ) * ( 16. + 24. * velocity + 72. * gradient + 4. * caustics );
        return double( ringCells ) * ( 18. + 24. * velocity + ( faces ? 96. + 24. * withFlux + 8. * foldWords : 0. ) );
    }
    // ... and of the rows each thread hands out at a time (exact averages)
    static constexpr size_t ROWS = size_t( 1 ) << 15;         // (cells of them, at least one row)
    size_t rowsAtOnce() const { return std::max( size_t( 1 ), ROWS / size_t( show[1] ) ); }

    void room()
    {
        size_t const N = size_t( held ) * ringCells;
        if ( points )
        {
            sum.reset( new psPlanes::ZeroPages<double>( 2 * N ) );
            vel.reset( new psPlanes::ZeroPages<double>( velocity ? 3 * N : 0 ) );
            grad.reset( new psPlanes::ZeroPages<double>( gradient ? 9 * N : 0 ) );
            fold.reset( new psPlanes::ZeroPages<uint32_t>( caustics ? N : 0 ) );
            return;
        }
        mass.reset( new psPlanes::ZeroPages<int64_t>( N ) );
        volume.reset( new psPlanes::ZeroPages<int64_t>( N ) );
        flow.reset( new psPlanes::ZeroPages<int64_t>( velocity ? 3 * N : 0 ) );
        bits.reset( new psPlanes::ZeroPages<uint16_t>( N ) );
        through.reset( new psPlanes::ZeroPages<int64_t>( faces ? 9 * N : 0 ) );
        area.reset( new psPlanes::ZeroPages<int64_t>( faces ? 3 * N : 0 ) );
        flux.reset( new psPlanes::ZeroPages<int64_t>( withFlux ? 3 * N : 0 ) );
        folds.reset( new psPlanes::ZeroPages<int64_t>( size_t( foldWords ) * N ) );
        rows.resize( size_t( threads ) );
    }

    void begin() override
    {
        if ( points )
        {
            for (int d = 0; d < 3; ++d) { planes.n[d] = n[d]; planes.first[d] = d ? from[d-1] : 0; planes.cells[d] = d ? wide[d-1] : held; }
            planes.stride[0] = cells; planes.stride[1] = size_t( wide[1] ); planes.stride[2] = 1;
            planes.ring = 0; planes.held = held; planes.lo = a; planes.hi = b;
            planes.sum = sum->data(); planes.velocity = vel->data(); planes.gradient = grad->data(); planes.bits = fold->data();
            raster.clear();
            for (int t = 0; t < threads; ++t) raster.emplace_back( planes, locks );
            return;
        }
        meshDeposit::Target target;
        target.mass.w = mass->data(); target.mass.scale = scale / meanMass;
        target.volume.w = volume->data(); target.volume.scale = scale;
        target.velocity.w = flow->data(); target.velocity.scale = scale / fastest;
        target.bits = bits->data();
        for (int d = 0; faces and d < 3; ++d)
        {
            target.faceVelocity[d].w = through->data(); target.faceVelocity[d].scale = scale / fastest;
            target.faceArea[d].w = area->data(); target.faceArea[d].scale = scale;
            target.faceFlux[d].w = flux->data(); target.faceFlux[d].scale = fluxScale / ( meanMass * fastest );
            // (the trace: the axes' shares over the sides of their cells, in the first's)
            meshDeposit::Words &open = ( foldWords == 1 ? target.openTrace : target.openFaces )[d];
            open.w = folds->data(); open.scale = scale / fastest * ( foldWords == 1 ? perCell[d] / perCell[0] : 1. );
        }
        if ( faces )
        {
            std::vector< std::atomic<unsigned char> > fresh( size_t( b - a ) );
            readers.swap( fresh );
            readers[0] = 1;                                   // (nothing below it)
        }
        deposit.reset( new meshDeposit::StackDeposit( this->PSPlaneSweep::cells(), target, axis, held, a, round ? std::numeric_limits<long>::max() : b, threads ) );   // ('round': all goes in)
    }

    void take(PSFlatPartition &F) override
    {
        if ( not ( velocity or gradient ) ) std::vector<float>().swap( F.mesh.v );
        if ( not points ) return;
        // the density at the vertices in units of the mean, as the point search has it: from the volumes around each, times the
        // mass there with '--ps-vertex-mass'
        double const mean = double( state.options.averageDensity );
        bool const weigh = state.options.psVertexMass;
        F.mesh.rho.resize( F.density.size() );
        for (size_t i = 0; i < F.density.size(); ++i) F.mesh.rho[i] = double( F.density[i] ) * ( weigh ? F.massRatio[i] : 1. ) / mean;
        std::vector<double>().swap( F.mesh.mass );
    }

    void add(int const thread, meshDeposit::Mesh const &M, meshDeposit::SweepBlock const &B, long const shift) override
    {
        if ( points ) raster[size_t( thread )].mesh( M, B.at, B.n, toGrid, shift );
        else deposit->block( thread, M, B, shift );
    }

    void give(int const thread, long const first, long const count) override
    {
        for (long p = first; p < first + count; ++p)
        {
            size_t const c = size_t( p % held ) * ringCells;
            if ( points )
            {
                psPlanes::PlaneSums S;
                S.sum = sum->data(); S.mv = vel->data(); S.grad = grad->data(); S.caus = fold->data();
                out->plane( size_t( p - a ), S, c, thread );
                std::memset( static_cast<void*>( S.sum + 2 * c ), 0, 2 * cells * sizeof( double ) );
                if ( velocity ) std::memset( static_cast<void*>( S.mv + 3 * c ), 0, 3 * cells * sizeof( double ) );
                if ( gradient ) std::memset( static_cast<void*>( S.grad + 9 * c ), 0, 9 * cells * sizeof( double ) );
                if ( caustics ) std::memset( static_cast<void*>( S.caus + c ), 0, cells * sizeof( uint32_t ) );
                continue;
            }
            if ( p < end )
                for (size_t j = 0; j < size_t( show[0] ); j += rowsAtOnce() )
                    handOut( rows[size_t( thread )], thread, p, j, std::min( rowsAtOnce(), size_t( show[0] ) - j ) );
            if ( round ) continue;                            // (no plane takes another's place)
            wipe( *mass, 1, c ); wipe( *volume, 1, c ); wipe( *bits, 1, c );
            if ( velocity ) wipe( *flow, 3, c );
            if ( foldWords ) wipe( *folds, size_t( foldWords ), c );
            if ( faces ) { read( p ); if ( p + 1 < b ) read( p + 1 ); }
        }
        if ( out->failed() ) out->check();
    }
    template <typename T> void wipe(psPlanes::ZeroPages<T> &of, size_t const words, size_t const c) const
    {
        std::memset( static_cast<void*>( of.data() + words * c ), 0, words * ringCells * sizeof( T ) );
    }
    // one of the two that read the faces below plane p's cells is through with them; after the last one they are zero again
    void read(long const p)
    {
        if ( readers[size_t( p - a )].fetch_add( 1, std::memory_order_acq_rel ) == 0 ) return;
        size_t const c = size_t( p % held ) * ringCells;
        wipe( *through, 9, c ); wipe( *area, 3, c );
        if ( withFlux ) wipe( *flux, 3, c );
    }

    // rows j0 .. j0 + many - 1 of plane p, from their words to the run's fields
    void handOut(Rows &R, int const thread, long const p, size_t const j0, size_t const many)
    {
        size_t const nz = size_t( show[1] ), wz = size_t( wide[1] ), n = many * nz, plane = size_t( p % held ) * ringCells;
        double const inv = 1. / scale, invFlow = inv * fastest, invFlux = fastest / fluxScale;
        R.sum.resize( 2 * n );
        R.bits.resize( n );
        if ( velocity ) R.flow.resize( 3 * n );
        if ( faces ) R.mean.resize( 9 * n );
        if ( foldWords ) R.streams.resize( size_t( foldWords ) * n );
        if ( withFlux ) R.flux.resize( n );
        for (size_t j = 0; j < many; ++j)
        {
            size_t const at = plane + ( j0 + j ) * wz, i0 = j * nz;
            int64_t const *const M = mass->data() + at, *const V = volume->data() + at;
            uint16_t const *const B = bits->data() + at;
            for (size_t k = 0; k < nz; ++k)
            {   // (what the lines through a cell leave there that no tetrahedron reaches is rounding: psMeshSilence)
                double const rho = double( M[k] ) * inv, vol = double( V[k] ) * inv;
                R.sum[2*(i0+k)] = rho >= 1e-12 ? rho : 0.;
                R.sum[2*(i0+k)+1] = vol >= 1e-9 ? vol : 0.;
                R.bits[i0+k] = B[k];
            }
            if ( velocity )
            {
                int64_t const *const W = flow->data() + 3 * at;
                for (size_t k = 0; k < 3 * nz; ++k) R.flow[3*i0+k] = double( W[k] ) * invFlow;
            }
            if ( not faces ) continue;
            // the cells whose lower faces are these cells' upper ones
            size_t const next[2] = { size_t( ( p + 1 ) % held ) * ringCells + ( j0 + j ) * wz, plane + ( j0 + j + 1 < size_t( wide[0] ) ? j0 + j + 1 : 0 ) * wz };
            for (size_t k = 0; k < nz; ++k)
            {
                size_t const c = at + k, i = i0 + k, up[3] = { next[0] + k, next[1] + k, k + 1 < wz ? c + 1 : at };
                double const vol = R.sum[2*i+1], perVol = vol > 0. ? 1. / vol : 0.;
                double *const mean = &R.mean[9*i], *const own = foldWords ? &R.streams[size_t( foldWords )*i] : nullptr;
                if ( not ( vol > 0. ) )
                {
                    std::fill( mean, mean + 9, 0. );
                    if ( own ) std::fill( own, own + foldWords, 0. );
                    if ( withFlux ) R.flux[i] = 0.;
                    continue;
                }
                double trace = 0., out = 0.;
                for (size_t a = 0; a < 3; ++a)
                {
                    int64_t const *const S0 = through->data() + 9 * c + 3 * a, *const S1 = through->data() + 9 * up[a] + 3 * a;
                    double const lo[3] = { double( S0[0] ) * invFlow, double( S0[1] ) * invFlow, double( S0[2] ) * invFlow };
                    double const hi[3] = { double( S1[0] ) * invFlow, double( S1[1] ) * invFlow, double( S1[2] ) * invFlow };
                    double const nLo = double( area->data()[3*c+a] ) * inv, nUp = double( area->data()[3*up[a]+a] ) * inv;
                    // the streams' own gradient: Gauss over each stream's part of the cell
                    double each[3] = { 0., 0., 0. };
                    if ( foldWords == 9 )
                        for (size_t m = 0; m < 3; ++m)
                            own[3*m+a] = each[m] = ( hi[m] - lo[m] + double( folds->data()[9*c+3*m+a] ) * invFlow ) * perCell[a] * perVol;
                    else if ( foldWords ) trace += ( hi[a] - lo[a] ) * perCell[a];
                    // that of the mean flow: of its means over the two faces
                    bool const both = nLo > 1e-9 and nUp > 1e-9;
                    double const f = both ? perCell[a] / nUp : 0., g = both ? perCell[a] / nLo : 0.;
                    for (size_t m = 0; m < 3; ++m) mean[3*m+a] = both ? hi[m] * f - lo[m] * g : each[m];
                    if ( withFlux ) out += double( flux->data()[3*up[a]+a] - flux->data()[3*c+a] ) * perCell[a];
                }
                if ( foldWords == 1 ) own[0] = ( trace + double( folds->data()[c] ) * invFlow * perCell[0] ) * perVol;
                if ( withFlux ) R.flux[i] = out * invFlux;
            }
        }
        psPlanes::PlaneSums S;
        S.sum = R.sum.data(); S.caus = R.bits.data();
        if ( velocity ) S.mv = R.flow.data();
        if ( faces ) S.mean = R.mean.data();
        if ( foldWords ) ( foldWords == 9 ? S.streams : S.trace ) = R.streams.data();
        if ( withFlux ) S.flux = R.flux.data();
        out->plane( size_t( p - a ), S, 0, thread, j0 * nz, n );
    }

    void given(long, long) override
    {
        if ( progress and ( not round or planesGiven == b - a ) ) progress( planesGiven, b - a );
    }
    void cut(size_t const done) override { if ( progress ) progress( long( done ), long( tasks.size() ) ); }
};
} // namespace

// Whether a run of '--point-values' can be made: everything that its options do not refuse already (user_options.cc)
static bool psPointValuesFit(User_options const &u, std::string &why)
{
    if ( not std::is_same<Real, float>::value ) why = "the double-precision build has no such sweep";
    else if ( u.psLagAlphaRadius > 0. ) why = "the particles fill no periodic box";
    else return true;
    return false;
}

/* Whether a run of exact averages goes this way by itself: with the fields that the sweep has and nothing asked for that the
   partitions alone have. Its memory is another matter (psGridSweepRun). 'why': what keeps it off ("" for a run whose engine is one of
   its own). LAMINA_PS_SWEEP=1: whatever it takes; 0: never */
static bool psGridSweepTakes(User_options &u, std::string &why)
{
    if ( u.psElements != "delaunay" or u.psAnnihilation or not u.psStackFile.empty() ) return false;
    Field others = u.aField;
    others.density = others.velocity = others.velocity_gradient = false;
    others.deselectVelocityDerivatives();
    bool const window = u.psWindowOn;
    u.psWindowOn = false;                                      // (the sweep of its planes needs no more than the whole box's)
    std::string const flat = psFlatRefuses( u );
    u.psWindowOn = window;
    if ( not u.DTFE ) why = "'" + u.gridMethodOption() + "' puts the particles on the grid without a tessellation";
    else if ( not u.psSamplePointsFile.empty() ) why = "'--sample-points' asks for values at points";
    else if ( Env::real( "LAMINA_AUTO_PTS_N", -1. ) > 0. ) why = "LAMINA_AUTO_PTS_N plans for sample points";       // (that are not made yet)
    else if ( u.psCellStreams > 0 ) why = "'--ps-cell-streams' lists the streams of each cell";
    else if ( u.redshiftConeOn ) why = "the cells of '--redshift-cone' are no boxes";
    else if ( u.poisson != 0 ) why = "'--poisson' draws its particles after the choice of engine";
    else if ( not u.periodic or u.psServe or not u.aField.selected() or not u.psExactDeposit ) why = flat;
    else if ( u.psParticlesDeferred and not u.psParticleStore ) why = "the particles are not read: the mean density is a kept one";
    else if ( u.partitionGiven or u.partitionOn or u.partNo >= 0 ) why = "'--partition', or the first pass of '--interlace', splits the box";
    else if ( u.psResume ) why = "'--resume' continues a run in partitions";
    else if ( Env::tristate( "LAMINA_PS_SWEEP" ) == 0 ) why = "LAMINA_PS_SWEEP=0";
    else if ( u.maxConcurrent != 0 ) why = "'--max-concurrent' counts partitions";
    else if ( not u.tessellationCacheDir.empty() ) why = "it keeps no tessellation";
    else if ( others.selected() ) why = "it has the density, the velocity and the velocity's gradients alone";
    else if ( u.psFlatTets ) why = "it has no place for the tetrahedra of '--ps-flat-tets'";
    else why = flat;
    return why.empty();
}

/* The run; false with 'why' when the sweep cannot make it (the particles are as they were). 'partitions': the options of the run in
   partitions, which takes over where it needs less memory (null: '--point-values', which has no other way). 'planOnly': only whether it
   fits, and what it takes ('sample': some of its particles, or none) */
static bool psGridSweepRun(DTFE_State &state, User_options &userOptions, Quantities &grids, Box &lagBoxGlobal, bool const periodicCopies, std::string &why,
                           User_options const *const partitions, double *const planOnly = nullptr, std::vector<Particle_data> const *const sample = nullptr)
{
    MESSAGE::Message message( userOptions.verboseLevel );
    double const t0 = PSPlaneSweep::now();
    bool const points = userOptions.psPointValues;
    if ( not periodicCopies ) { why = "the box is not periodic in its initial positions"; return false; }
    if ( points and not psPointValuesFit( state.options, why ) ) return false;
    bool const planned = state.options.tunePlanOnly;           // (from the header alone: '--auto-tune-plan')
    PSParticleStore *const store = state.options.psParticleStore.get();       // (the particles on disk)
    if ( state.particles.empty() and not planned and not store ) { why = "the particles are not in memory"; return false; }

    PSPartitionPlan plan;
    plan.init( state, lagBoxGlobal, periodicCopies, message );
    PSLagrangianBins bins;
    if ( not planned and not store ) bins.build( state.particles, plan, dtfeOmpMax() );
    if ( not ( store or ( planned ? state.options.psPresetN < size_t( 0xffffffffu ) : bins.on ) ) ) { why = "too many particles"; return false; }

    PSGridSweep S( state, points, plan, bins, message );
    if ( not ( S.meanMass > 0. ) or not ( S.spacing > 0. ) ) { why = "no mean density"; return false; }
    if ( store )                                               // (the disk holds each partition's surroundings: no more of them than it takes)
        for (int d = 0; d < 3; ++d) plan.lagPadding[d] = std::min( plan.lagPadding[d], Real( 5. * S.spacing ) );
    Field const &field = points ? userOptions.uField : userOptions.aField;
    Field f = field;
    S.gradient = f.velocity_gradient or f.selectedVelocityDerivatives();
    S.velocity = f.velocity or ( S.gradient and points );
    S.caustics = userOptions.psCaustics;
    if ( S.gradient and not points ) S.withFaces( userOptions, psPlanes::PlaneOutput::twins( userOptions, field ) );
    state.options.aField.deselectVelocity();                   // (of the partitions' tessellations: they need no bounds of a pass's sums)
    long const nx = userOptions.psWindowOn ? long( userOptions.psWindowDims[0] ) : S.n[0], x0 = userOptions.psWindowOn ? long( userOptions.psWindowLo[0] ) : 0;

    // THE MEMORY (ps_plane_sweep.cc). A tetrahedron of the voids reaches over some 12 spacings
    std::string budgetIs;
    double const budget = autoTuneBudget( autoTunePhysicalRAM(), budgetIs );
    S.sample = sample;
    S.a = x0; S.end = x0 + nx; S.b = S.end + S.faces;          // (one more plane for the faces above the last)
    auto const reach = S.reach();
    S.listTasks( reach );
    long const G = PSGridSweep::G, planes = Env::integer( "LAMINA_STACK_PLANES", 0 );
    long const asked = planes < 16 ? 0 : std::max( ( planes + G - 1 ) / G * G, S.faces ? 24L : 16L );      // (fewer leave a tetrahedron no room: 'tall')
    long const whole = ( S.b - S.a + G - 1 ) / G * G;
    double const cellsPerSpacing = double( S.n[0] ) / std::cbrt( S.particles );
    long const most = asked ? asked : std::max( 96L, long( 24. * cellsPerSpacing ) );
    double const planeBytes = S.planeBytes();
    // beside those: the grids that do not go into their files plane by plane (nor into those of '--scratch-dir'), else a plane of them for each
    // thread; and one of the sums as numbers
    bool const toFiles = outputPlanesWanted( userOptions );
    double const file = userOptions.scratchThresholdBytes(), all = double( S.cells ) * double( nx );
    double const inMemory = toFiles or ( file > 0. and all * sizeof( Real ) >= file ) ? 0. : all;          // (cells of them)
    psPlanes::PlaneOutput::Kind const kind = points ? psPlanes::PlaneOutput::CENTRES : psPlanes::PlaneOutput::DELAUNAY;
    double const a_cell = psPlanes::PlaneOutput::bytes( userOptions, field, kind, toFiles );
    double const atOnce = points ? double( S.cells ) : double( S.rowsAtOnce() ) * double( S.show[1] );     // (cells that a thread hands out)
    S.beside = a_cell * ( toFiles ? atOnce * double( S.threads ) : inMemory )
               + ( points ? 0. : 20. + 24. * S.velocity + ( S.faces ? 72. + 8. * S.foldWords + 8. * S.withFlux : 0. ) ) * atOnce * double( S.threads );
    double need = S.planMemory( budget, planeBytes, std::min( ( most + G - 1 ) / G * G, std::max( whole, 32L ) ), asked ? asked : 32, asked ? 0 : whole,
                                not points and not asked and nx == S.n[0] and x0 == 0 );
    double const copies = toFiles ? outputCopiesRoom( userOptions, S.threads, budget - need ) : 0.;
    if ( copies > 0. )
    {
        S.beside += copies;
        need = S.round ? need + copies : S.planMemory( budget, planeBytes, S.held, S.held );
    }
    if ( S.round ) { S.b = S.end; S.listTasks( reach ); }      // (the faces above the last plane are the first's)
    if ( store ) need = std::max( need, store->openPeak );
    need = std::max( need, inMemory * ( a_cell + psPlanes::PlaneOutput::derivedBytes( field ) ) );
    S.tall = std::max( S.held / 2, S.held - 24 );
    if ( S.faces ) S.tall = std::min( S.tall, S.held - 16 );   // (a block of the group above the first that waits must fit the ring)
    // (what a block may span decides the last digits: the same with any ring that has the room, and with the whole period, in which any block fits)
    long const span = std::max( 40L, std::lround( 24. * cellsPerSpacing ) );
    if ( S.round ) S.tall = span;
    else if ( not points ) S.tall = std::min( S.tall, span );
    bool const whatever = Env::tristate( "LAMINA_PS_SWEEP" ) == 1;
    if ( planOnly ) { *planOnly = whatever ? std::min( need, budget ) : need; return need <= budget or whatever; }
    if ( need > budget and partitions and not whatever )
    {
        PSMemoryPlan other;                                    // (with neither within the budget, the one that needs less)
        if ( not psPartitionsPlan( *partitions, size_t( S.particles ), other, planned ? nullptr : &state.particles ) or other.predicted <= need )
        {
            std::ostringstream text;
            text << std::setprecision( 3 ) << "it would take " << need / gb::kMemory << " GB, more than the memory budget (" << budgetIs << ")";
            why = text.str();
            return false;
        }
        MESSAGE::Warning warning( userOptions.verboseLevel );
        warning << "The run needs about " << std::round( 10. * need / gb::kMemory ) / 10. << " GB, more than the memory budget (" << budgetIs << "): expect swapping. In partitions it would need "
                << std::round( 10. * other.predicted / gb::kMemory ) / 10. << " GB." << MESSAGE::EndWarning;
    }
    if ( userOptions.autoTuneReport )                          // (as AutoTuneReport::line; one sweep, not partitions one by one)
    {
        // (what it needs: what it keeps for the box's end where there is room only saves some tessellations)
        double const list = store ? 0. : S.particles * sizeof( Particle_data );
        std::printf( "AUTO-TUNE-REPORT partition=1 mc=1 predicted_gb=%.2f budget_gb=%.2f fixed_gb=%.2f pts_gb=%.3f planes_gb=%.3f waiting_gb=%.3f kept_gb=%.3f over_budget=%d\n",
                     ( need - S.keepBytes ) / gb::kMemory, budget / gb::kMemory, list / gb::kMemory, list / gb::kMemory, planeBytes * double( S.held ) / gb::kMemory,
                     ( S.roomBytes - S.keepBytes ) / gb::kMemory, S.keepBytes / gb::kMemory, need > budget ? 1 : 0 );
        std::fflush( stdout );
        std::exit( 0 );
    }
    runProgressSetPredicted( need );
    message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << ( points ? " the fields at the cell centres" : " the exact averages" ) << " in one sweep of the box: "
            << std::min( S.held, nx ) << " of " << nx << " x planes in memory at a time (" << planeBytes * double( S.held ) / gb::kMemory << " GB), " << plan.total << " partitions, "
            << S.threads << " threads; about " << need / gb::kMemory << " GB of " << budget / gb::kMemory << " GB, "
            << S.workBytes / gb::kMemory << " GB for tessellations in the making, " << ( S.roomBytes - S.keepBytes ) / gb::kMemory << " GB for what waits of them and "
            << S.keepBytes / gb::kMemory << " GB for what the box's end needs of its beginning.\n" << MESSAGE::Flush;
    shortSplitLines( userOptions, userOptions.psWindowOn ? "the window in one sweep" : "the whole box in one sweep", need, budget );
    engineNote::deposit( points ? "cell centres" : "shared faces" );

    if ( store )
    {
        std::vector<int> const order = S.loads();
        std::vector<int> times( size_t( plan.total ), 0 );
        for (int const pi : order)
            if ( ++times[size_t(pi)] > 2 ) { why = "the particles move by more than the box is long"; return false; }
        std::vector<Real> lo[NO_DIM], hi[NO_DIM];              // (each axis's slabs: a partition's padded box is their product)
        for (int d = 0, stride = plan.total; d < NO_DIM; ++d)
        {
            stride /= int( plan.grid[d] );
            for (int i = 0; i < int( plan.grid[d] ); ++i)
            {
                Box region, padded;
                plan.regions( i * stride, region, padded );
                lo[d].push_back( padded[2*d] );
                hi[d].push_back( padded[2*d+1] );
            }
        }
        store->split( lo, hi, plan.eulerLen );
        std::vector<PSParticleStore::Claim> claims;            // (the output files grow beside it)
        if ( toFiles ) claims.push_back( { outputStageDirOf( userOptions.outputFilename ), a_cell * all, true } );
        if ( not store->begin( order, claims, userOptions.verboseLevel, true ) )       // (the partitions write their files once it is gone)
        {
            why = "no folder has the room for the particles beside the output files" + ( store->refusal.empty() ? std::string() : " (" + store->refusal + ")" );
            return false;
        }
        S.fastest = store->fastest;
        if ( not std::isfinite( S.fastest ) ) { why = "a particle's velocity is no finite number"; return false; }
    }
    else if ( not points )                                     // what a tessellation would stumble over, before the first; the largest velocity
    {
        std::mutex one;
        bool speeds = true, places = true, weights = true;
        parallelRanges( state.particles.size(), S.threads, [&](size_t const i0, size_t const i1)
        {
            double v = 0.;
            bool speed = true, place = true, weight = true;
            for (size_t i = i0; i < i1; ++i)
            {
                Particle_data &P = state.particles[i];
                for (int d = 0; d < 3; ++d)
                {
                    double const w = std::fabs( double( P.velocity( d ) ) );
                    speed = speed and std::isfinite( w );
                    v = std::max( v, w );
                    place = place and std::isfinite( double( P.pos[d] ) ) and std::isfinite( double( P.lagPos[d] ) );
                }
                weight = weight and P.weight() > Real(0.) and std::isfinite( double( P.weight() ) );
            }
            std::lock_guard<std::mutex> const turn( one );
            S.fastest = std::max( S.fastest, v );
            speeds = speeds and speed; places = places and place; weights = weights and weight;
        } );
        if ( not ( speeds and places and weights ) )
        {
            why = not speeds ? "a particle's velocity is no finite number" : not places ? "a particle's position is no finite number" : "a particle has no mass";
            return false;
        }
    }
    if ( not ( S.fastest > 0. ) ) S.fastest = 1.;
    S.room();
    psPlanes::PlaneOutput out( userOptions, field, kind, grids, toFiles, size_t( nx ), S.cells, S.threads );
    out.copy( copies );
    S.out = &out;
    double const setup = PSPlaneSweep::now() - t0, begun = PSPlaneSweep::now();
    double said = begun;
    runProgressPhase( "partitions", 0, plan.total );
    S.progress = [&](long const planes, long const of)         // (the partitions go by with the planes)
    {
        double const t = PSPlaneSweep::now(), f = double( planes ) / double( of );
        if ( planes < of and t - said < 5. ) return;
        said = t;
        int const done = int( f * plan.total );
        double const elapsed = t - begun, eta = elapsed * ( 1. - f ) / f;
        runProgressPhase( "partitions", done, plan.total, eta );
        partitionProgress( userOptions.verboseLevel, done, plan.total, int( 100. * f + 0.5 ), elapsed, eta );
    };
    S.sweep( S.a, S.b, reach );
    if ( not S.refused.empty() ) { why = S.refused; return false; }
    if ( S.deposit and S.deposit->full() ) { why = "a cell's sum has outgrown its 64 bits (a density beyond 6e7 times the mean)"; return false; }
    out.check();
    // the partitions' own tetrahedra fill the period once (their Lagrangian volumes), where the sweep took them all
    if ( nx == S.n[0] and S.aside == 0 )
    {
        double const period = double( plan.eulerLen[0] ) * double( plan.eulerLen[1] ) * double( plan.eulerLen[2] );
        if ( not ( std::fabs( S.volumeSum / period - 1. ) < 1e-9 ) )
            throwError( "internal: the partitions' tetrahedra fill ", S.volumeSum / period, " of the box (please report this run's command)." );
    }
    char line[400];
    std::snprintf( line, sizeof line, " the sweep took %.1f s (setup %.1f s): tessellations %.1f, deposits %.1f, writing %.1f, waiting %.1f thread-seconds; "
                   "%.4g tetrahedra in %zu blocks; %zu partitions tessellated twice, tessellations in memory at most %.2f GB. Mean density %.6f of the box's.\n",
                   PSPlaneSweep::now() - t0, setup, S.tessSec, S.depositSec, S.writeSec, S.waitSec, double( S.nTets ), S.nPieces, S.nAgain, S.peakBytes / gb::kMemory, out.mean() );
    message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << line << ( userOptions.verboseLevel >= 3 ? S.signs.line() : "" ) << MESSAGE::Flush;
    if ( S.deposit and Env::flag( "LAMINA_CPU_PROFILE" ) )
    {
        meshDeposit::Report const r = S.deposit->report();
        std::fprintf( stderr, "PS-DTFE sweep deposit: %zu blocks, %zu faces cut (%.3f open, %zu to polygons), %zu edges; fields %.2f, cutting %.2f, adding %.2f thread-s\n",
                      r.blocks, r.faces, double( r.open ) / double( std::max<size_t>( 1, r.faces ) ), r.steep, r.edges, r.gatherSec, r.cutSec, r.flushSec );
    }
    if ( not points )
    {
        auto const seen = out.streamsSeen();
        psFlatTetsLine( userOptions, 0, (long long)( S.nFlat ), 0. );
        psStreamLine( userOptions.verboseLevel, "the box in one sweep", seen.most, seen.multi, seen.covered, size_t( nx ) * S.cells );
    }
    std::vector<Particle_data>().swap( state.particles );
    if ( store ) store->close();
    userOptions.outputsWritten = out.finish();
    // the checkpoint of an earlier run in partitions with these outputs goes once they are in place, as such a run's would
    struct stat st;
    std::string const old = PartitionCheckpoint::directoryFor( userOptions );
    if ( not points and dtfeIsProgram() and ::stat( ( old + "/checkpoint" ).c_str(), &st ) == 0 ) PartitionCheckpoint::armRemovalOnSuccess( old );
    return true;
}

// Whether the run goes in one sweep with its N particles in memory, and what it takes then: from the headers, and with a sample of the
// particles from what that tells of their displacements
static bool psGridSweepFits(User_options const &userOptions, size_t const N, std::vector<Particle_data> const *const sample, double &need)
{
    User_options o = userOptions;
    std::string why;
    if ( not psGridSweepTakes( o, why ) ) return false;
    o.verboseLevel = 0;
    o.tunePlanOnly = o.psGridSweep = true;
    o.autoTuneReport = false;
    o.psPresetN = N;
    if ( o.averageDensity < Real(0.) ) o.averageDensity = Real(1.);   // (not known yet, and not the plan's)
    std::vector<Particle_data> none;
    std::vector<Sample_point> noSamples;
    Quantities noGrids;
    DTFE_State state = DTFE_setup( &none, noSamples, o );
    Box box = state.options.boxCoordinates;
    return psGridSweepRun( state, o, noGrids, box, true, why, nullptr, &need, sample );
}
#endif
