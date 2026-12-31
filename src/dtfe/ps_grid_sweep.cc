// Part of src/DTFE.cpp (inside its PHASE_SPACE block), included once by that file, never compiled alone: a grid of the Delaunay
// tetrahedra in one sweep of the box along x (ps_plane_sweep.cc), its planes into the output files as they are done.
//   the fields without '_a', '--point-values': the values at the cell centres (point_raster.h)
//   the exact averages (psGridSweepTakes): the partitioned run (ps_partitioned_run.cc) keeps whole grids in memory, one more for
//   every partition at work. Of a scalar by a deposit of its own, with the scalar in the velocity's place

#if NO_DIM==3

#include "../CGAL_triangulation/point_raster.h"
#include "ps_plane_output.h"

namespace
{
struct PSGridSweep : PSPlaneSweep
{
    bool const points;
    bool velocity = false, gradient = false, caustics = false;
    bool moving = false, spread = false;                      // the mass times the velocity, and times the velocity twice (exact averages)
    bool slope = false, slopeRho = false;                     // the gradient of the density, and of the velocity weighted by it (exact averages)
    size_t cells = 0;                                         // of a plane that goes out ...
    size_t ringCells = 0;                                     // ... and of the ring's: with 'faces' a window's planes have one more cell along each axis
    long show[2] = { 0, 0 };                                  // the first's cells along y and z ('wide': the second's)
    long end = 0;                                             // the planes that go out end here ('b' - 1 with 'faces', else 'b')
    psPlanes::PlaneOutput *out = nullptr;

    // the ring of the point values
    std::unique_ptr< psPlanes::ZeroPages<double> > sum, vel, grad, scalarSum, scalarGrad;
    std::unique_ptr< psPlanes::ZeroPages<uint32_t> > fold;
    pointRaster::Planes planes, scalarPlanes;
    pointRaster::Locks locks;
    std::vector<pointRaster::Raster> raster, scalarRaster;     // (a scalar's: in the velocity's place)
    double toGrid[3];                                         // the mesh's coordinates (cells of dx rounded to a Real) in cells
    // ... of the exact averages
    std::unique_ptr< psPlanes::ZeroPages<int64_t> > mass, volume, flow, momentum, second;
    // (the dispersion is a small difference of these: with the mass once more all of them to 16 bits below their words, else a calm cell of
    // the voids would have its rounding from the fastest particle of the box)
    std::unique_ptr< psPlanes::ZeroPages<int64_t> > weight;
    std::unique_ptr< psPlanes::ZeroPages<uint16_t> > weightLow, momentumLow, secondLow;
    double fastest = 0.;                                      // the largest velocity component, the unit of these three and of the faces' sums
    std::unique_ptr< psPlanes::ZeroPages<uint16_t> > bits;
    double const scale = std::ldexp( 1., 36 - state.options.psSweepUnit );         // words per mean cell mass, and per cell volume (ps_stack_run.cc)
    // ... of the gradients, over each cell's lower faces (mesh_deposit.h Target): the velocity (9 words a cell), the area (3), the mass
    // flux (3; a face of a dense, thin tetrahedron holds more than a cell: fewer words to the unit), the open faces' share of the
    // streams' own gradient (9) or of its trace (1)
    std::unique_ptr< psPlanes::ZeroPages<int64_t> > through, area, flux, folds;
    double const fluxScale = std::ldexp( 1., 30 - state.options.psSweepUnit );
    std::unique_ptr< psPlanes::ZeroPages<int64_t> > dense, carried;      // ... of the density's: itself (3), and times the velocity (9), as finely as the flux ...
    std::unique_ptr< psPlanes::ZeroPages<uint16_t> > denseLow, carriedLow;      // ... and 16 bits below: in a void both are small, and so is what divides them
    int foldWords = 0;                                        // 9, 1 or 0
    double perCell[3] = { 0., 0., 0. };                       // 1 / the cells' sides
    // ... of the scalar, by the middle of its range in units of half of it: a constant one is itself, with gradient 0. Per cell its volume
    // integral (3 words); for its gradient, over the lower faces, itself (9) and the open faces' share (9)
    bool tracerSlope = false;
    std::vector<double> least, most;                          // the range of each of the particle's scalars
    std::unique_ptr< psPlanes::ZeroPages<int64_t> > scalar, scalarThrough, scalarFolds;
    std::unique_ptr<meshDeposit::StackDeposit> scalars;
    std::vector< std::atomic<unsigned char> > readers;        // per plane: who is through with its faces (its own reader, and that of the plane below)
    std::unique_ptr<meshDeposit::StackDeposit> deposit;
    struct Rows { std::vector<double> sum, flow, weight, momentum, second, mean, streams, flux, slope, slopeRho, scalar, scalarSlope; std::vector<uint32_t> bits; };      // a thread's rows of them, as numbers
    std::vector<Rows> rows;
    std::unique_ptr<PSSweepStreams> streams;                  // '--ps-cell-streams'
    std::vector<size_t> listed;                               // ... per partition: so many of its tasks have their tetrahedra there
    std::function<void(long, long)> progress;                 // (planes written, of all)

    PSGridSweep(DTFE_State &s, bool const pointValues, PSPartitionPlan &p, PSLagrangianBins const &g, MESSAGE::Message &msg)
        : PSPlaneSweep( s, p, g, msg ), points( pointValues )
    {
        User_options &u = state.options;
        stars = points;
        least.assign( noScalarComp, 0. ); most.assign( noScalarComp, 0. );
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

    // the exact gradients too; the velocity's with the twins and the mass flux of the run's options
    void withFaces(User_options const &u, unsigned const twins)
    {
        faces = true;
        for (int k = 0; k < 2; ++k) wide[k] = std::min( n[1+k], show[k] + 1 );
        ringCells = size_t( wide[0] ) * size_t( wide[1] );
        foldWords = twins & 7u ? 9 : twins ? 1 : 0;
        withFlux = gradient and not u.psNoMassFlux;
    }
    bool withFlux = false;
    bool outgrown() const override { return deposit and ( deposit->full() or ( scalars and scalars->full() ) ); }

    // bytes of a plane of the ring
    double planeBytes() const
    {
        if ( points ) return double( cells ) * ( 16. + 24. * velocity + 72. * gradient + 4. * caustics + 24. * tracer + 72. * tracerSlope );
        return double( ringCells ) * ( 18. + 24. * velocity + 24. * moving + 76. * spread + 30. * slope + 90. * slopeRho + ( gradient ? 96. + 24. * withFlux + 8. * foldWords : 0. )
                                      + 24. * tracer + 144. * tracerSlope );
    }
    // ... and of a cell of the rows each thread hands out at a time (exact averages)
    double rowBytes() const
    {
        return 20. + 24. * velocity + 24. * moving + 56. * spread + 24. * slope + 72. * slopeRho + ( gradient ? 72. + 8. * foldWords + 8. * withFlux : 0. )
               + 24. * tracer + 72. * tracerSlope;
    }
    // ... and of the blocks that it deposits
    double blockBytes(double const cellsPerSpacing) const
    {
        return meshDeposit::blockBytes( cellsPerSpacing, velocity, faces and ( gradient or slope ), foldWords > 0, moving, spread, slope )
               + ( tracer ? meshDeposit::blockBytes( cellsPerSpacing, true, tracerSlope, tracerSlope, false, false, false ) : 0. );
    }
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
            scalarSum.reset( new psPlanes::ZeroPages<double>( tracer ? 3 * N : 0 ) );
            scalarGrad.reset( new psPlanes::ZeroPages<double>( tracerSlope ? 9 * N : 0 ) );
            return;
        }
        mass.reset( new psPlanes::ZeroPages<int64_t>( N ) );
        volume.reset( new psPlanes::ZeroPages<int64_t>( N ) );
        flow.reset( new psPlanes::ZeroPages<int64_t>( velocity ? 3 * N : 0 ) );
        momentum.reset( new psPlanes::ZeroPages<int64_t>( moving ? 3 * N : 0 ) );
        second.reset( new psPlanes::ZeroPages<int64_t>( spread ? 6 * N : 0 ) );
        weight.reset( new psPlanes::ZeroPages<int64_t>( spread ? N : 0 ) );
        weightLow.reset( new psPlanes::ZeroPages<uint16_t>( spread ? N : 0 ) );
        momentumLow.reset( new psPlanes::ZeroPages<uint16_t>( spread ? 3 * N : 0 ) );
        secondLow.reset( new psPlanes::ZeroPages<uint16_t>( spread ? 6 * N : 0 ) );
        bits.reset( new psPlanes::ZeroPages<uint16_t>( N ) );
        through.reset( new psPlanes::ZeroPages<int64_t>( gradient ? 9 * N : 0 ) );
        area.reset( new psPlanes::ZeroPages<int64_t>( gradient ? 3 * N : 0 ) );
        flux.reset( new psPlanes::ZeroPages<int64_t>( withFlux ? 3 * N : 0 ) );
        folds.reset( new psPlanes::ZeroPages<int64_t>( size_t( foldWords ) * N ) );
        dense.reset( new psPlanes::ZeroPages<int64_t>( slope ? 3 * N : 0 ) );
        carried.reset( new psPlanes::ZeroPages<int64_t>( slopeRho ? 9 * N : 0 ) );
        denseLow.reset( new psPlanes::ZeroPages<uint16_t>( slope ? 3 * N : 0 ) );
        carriedLow.reset( new psPlanes::ZeroPages<uint16_t>( slopeRho ? 9 * N : 0 ) );
        scalar.reset( new psPlanes::ZeroPages<int64_t>( tracer ? 3 * N : 0 ) );
        scalarThrough.reset( new psPlanes::ZeroPages<int64_t>( tracerSlope ? 9 * N : 0 ) );
        scalarFolds.reset( new psPlanes::ZeroPages<int64_t>( tracerSlope ? 9 * N : 0 ) );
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
            scalarPlanes = planes;
            scalarPlanes.scalars = true;
            scalarPlanes.sum = nullptr; scalarPlanes.velocity = scalarSum->data(); scalarPlanes.gradient = scalarGrad->data(); scalarPlanes.bits = nullptr;
            raster.clear(); scalarRaster.clear();
            for (int t = 0; t < threads; ++t) { raster.emplace_back( planes, locks ); scalarRaster.emplace_back( scalarPlanes, locks ); }
            return;
        }
        if ( streams ) { streams->begin( a, b, G ); listed.assign( size_t( plan.total ), 0 ); }
        meshDeposit::Target target;
        target.mass.w = mass->data(); target.mass.scale = scale / meanMass;
        target.volume.w = volume->data(); target.volume.scale = scale;
        target.velocity.w = flow->data(); target.velocity.scale = scale / fastest;
        target.momentum.w = momentum->data(); target.momentum.scale = scale / ( meanMass * fastest ); target.momentum.low = momentumLow->data();
        target.momentumWeight.w = weight->data(); target.momentumWeight.scale = scale / meanMass; target.momentumWeight.low = weightLow->data();
        target.second.w = second->data(); target.second.scale = scale / ( meanMass * fastest * fastest ); target.second.low = secondLow->data();
        target.bits = bits->data();
        for (int d = 0; faces and d < 3; ++d)
        {
            target.faceVelocity[d].w = through->data(); target.faceVelocity[d].scale = scale / fastest;
            target.faceArea[d].w = area->data(); target.faceArea[d].scale = scale;
            target.faceFlux[d].w = flux->data(); target.faceFlux[d].scale = fluxScale / ( meanMass * fastest );
            target.faceDensity[d].w = dense->data(); target.faceDensity[d].scale = fluxScale / meanMass; target.faceDensity[d].low = denseLow->data();
            target.faceMomentum[d].w = carried->data(); target.faceMomentum[d].scale = fluxScale / ( meanMass * fastest ); target.faceMomentum[d].low = carriedLow->data();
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
        auto const into = [&](meshDeposit::Target const &sums)
        {   // ('round': all goes in)
            long const upTo = round ? std::numeric_limits<long>::max() : b;
            return std::unique_ptr<meshDeposit::StackDeposit>( new meshDeposit::StackDeposit( this->PSPlaneSweep::cells(), sums, axis, held, a, upTo, threads ) );
        };
        deposit = into( target );
        if ( not tracer ) return;
        meshDeposit::Target field;
        field.scalars = true;
        field.velocity.w = scalar->data(); field.velocity.scale = scale;
        for (int d = 0; tracerSlope and d < 3; ++d)
        {
            field.faceVelocity[d].w = scalarThrough->data(); field.faceVelocity[d].scale = scale;
            field.openFaces[d].w = scalarFolds->data(); field.openFaces[d].scale = scale;
        }
        scalars = into( field );
    }

    // the tetrahedra for the streams: of this period, and with a partition that is kept of all those to come
    void taken(int const pi, long const shift, PSFlatPartition const &F) override
    {
        if ( not streams ) return;
        std::vector<long> shifts;
        if ( round )                          // (every period that puts one of them on the planes)
        {
            double lo = std::numeric_limits<double>::max(), hi = std::numeric_limits<double>::lowest();
            for (size_t i = size_t( axis ); i < F.mesh.x.size(); i += 3) { lo = std::min( lo, F.mesh.x[i] ); hi = std::max( hi, F.mesh.x[i] ); }
            long const first = long( std::floor( lo ) );
            for (long k = firstPeriod( long( std::floor( hi ) ) ); hi >= lo and first + k * n[axis] < b; ++k) shifts.push_back( k * n[axis] );
        }
        else
        {
            std::lock_guard<std::mutex> const lock( m );
            size_t k = 0;
            for (Task const &t : tasks)
            {
                if ( t.pi != pi ) continue;
                if ( keep[size_t(pi)] ? k >= listed[size_t(pi)] : t.shift == shift ) shifts.push_back( t.shift );
                ++k;
            }
            listed[size_t(pi)] = k;
        }
        streams->add( F, shifts );
    }

    void take(PSFlatPartition &F) override
    {
        if ( not ( velocity or gradient or weighted ) ) std::vector<float>().swap( F.mesh.v );
        if ( tracer )
        {
            size_t const nv = F.mesh.x.size() / 3, w = std::min( noScalarComp, size_t( 3 ) );
            F.mesh.values = 3;
            F.mesh.more.assign( 3 * nv, 0.f );
            for (size_t i = 0; i < nv; ++i)
                for (size_t m = 0; m < w; ++m) F.mesh.more[3*i+m] = float( ( double( F.scalar[noScalarComp*i+m] ) - middle( m ) ) / half( m ) );
        }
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
        if ( points )
        {
            raster[size_t( thread )].mesh( M, B.at, B.n, toGrid, shift );
            if ( tracer ) scalarRaster[size_t( thread )].mesh( M, B.at, B.n, toGrid, shift );
            return;
        }
        deposit->block( thread, M, B, shift );
        if ( tracer ) scalars->block( thread, M, B, shift );
    }
    double middle(size_t const m) const { return 0.5 * ( least[m] + most[m] ); }
    double half(size_t const m) const { return most[m] > least[m] ? 0.5 * ( most[m] - least[m] ) : 1.; }

    void give(int const thread, long const first, long const count) override
    {
        if ( streams and first < end )
            streams->give( first, std::min( first + count, end ) - first, [this](long const p, size_t const j, size_t const k)
            {
                double const rho = double( mass->data()[size_t( p % held ) * ringCells + j * size_t( wide[1] ) + k] ) / scale;
                return rho >= 1e-12 ? double( Real( rho * out->denNorm ) ) : 0.;       // (as handOut has it)
            } );
        for (long p = first; p < first + count; ++p)
        {
            size_t const c = size_t( p % held ) * ringCells;
            if ( points )
            {
                psPlanes::PlaneSums S;
                S.sum = sum->data(); S.mv = vel->data(); S.grad = grad->data(); S.caus = fold->data();
                S.scalar = scalarSum->data(); S.scalarSlope = scalarGrad->data();
                out->plane( size_t( p - a ), S, c, thread );
                std::memset( static_cast<void*>( S.sum + 2 * c ), 0, 2 * cells * sizeof( double ) );
                if ( velocity ) std::memset( static_cast<void*>( S.mv + 3 * c ), 0, 3 * cells * sizeof( double ) );
                if ( gradient ) std::memset( static_cast<void*>( S.grad + 9 * c ), 0, 9 * cells * sizeof( double ) );
                if ( caustics ) std::memset( static_cast<void*>( S.caus + c ), 0, cells * sizeof( uint32_t ) );
                if ( tracer ) std::memset( static_cast<void*>( S.scalar + 3 * c ), 0, 3 * cells * sizeof( double ) );
                if ( tracerSlope ) std::memset( static_cast<void*>( S.scalarSlope + 9 * c ), 0, 9 * cells * sizeof( double ) );
                continue;
            }
            if ( p < end )
                for (size_t j = 0; j < size_t( show[0] ); j += rowsAtOnce() )
                    handOut( rows[size_t( thread )], thread, p, j, std::min( rowsAtOnce(), size_t( show[0] ) - j ) );
            if ( round ) continue;                            // (no plane takes another's place)
            wipe( *mass, 1, c ); wipe( *volume, 1, c ); wipe( *bits, 1, c );
            if ( velocity ) wipe( *flow, 3, c );
            if ( moving ) wipe( *momentum, 3, c );
            if ( spread )
            {
                wipe( *second, 6, c ); wipe( *weight, 1, c );
                wipe( *secondLow, 6, c ); wipe( *momentumLow, 3, c ); wipe( *weightLow, 1, c );
            }
            if ( foldWords ) wipe( *folds, size_t( foldWords ), c );
            if ( tracer ) wipe( *scalar, 3, c );
            if ( tracerSlope ) wipe( *scalarFolds, 9, c );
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
        if ( gradient ) { wipe( *through, 9, c ); wipe( *area, 3, c ); }
        if ( withFlux ) wipe( *flux, 3, c );
        if ( slope ) { wipe( *dense, 3, c ); wipe( *denseLow, 3, c ); }
        if ( slopeRho ) { wipe( *carried, 9, c ); wipe( *carriedLow, 9, c ); }
        if ( tracerSlope ) wipe( *scalarThrough, 9, c );
    }

    // a word and the 16 bits below it
    static double number(psPlanes::ZeroPages<int64_t> const &words, psPlanes::ZeroPages<uint16_t> const &low, size_t const i)
    { return double( words.data()[i] ) + double( low.data()[i] ) / 65536.; }
    // the gradient of the density in cell c, whose upper faces are the lower ones of the cells 'up', and that of the density-weighted
    // velocity: of its means over the two faces (none where one of them holds no matter)
    void slopes(size_t const c, size_t const (&up)[3], double *const density, double *const flow) const
    {
        for (size_t a = 0; a < 3; ++a)
        {
            double const lo = number( *dense, *denseLow, 3 * c + a ), hi = number( *dense, *denseLow, 3 * up[a] + a );
            density[a] = ( hi - lo ) * perCell[a] / fluxScale;
            if ( not flow ) continue;
            size_t const s0 = 9 * c + 3 * a, s1 = 9 * up[a] + 3 * a;
            bool const both = lo > 0. and hi > 0.;
            for (size_t m = 0; m < 3; ++m) flow[3*m+a] = both ? ( number( *carried, *carriedLow, s1 + m ) / hi - number( *carried, *carriedLow, s0 + m ) / lo ) * fastest * perCell[a] : 0.;
        }
    }
    // that of the scalar, times the volume: the streams' own, Gauss over each stream's part of the cell
    void scalarSlopes(size_t const c, size_t const (&up)[3], double *const out) const
    {
        for (size_t a = 0; a < 3; ++a)
        {
            int64_t const *const S0 = scalarThrough->data() + 9 * c + 3 * a, *const S1 = scalarThrough->data() + 9 * up[a] + 3 * a, *const O = scalarFolds->data() + 9 * c + a;
            for (size_t m = 0; m < 3; ++m) out[3*m+a] = m < noScalarComp ? double( S1[m] - S0[m] + O[3*m] ) / scale * half( m ) * perCell[a] : 0.;
        }
    }
    // rows j0 .. j0 + many - 1 of plane p, from their words to the run's fields
    void handOut(Rows &R, int const thread, long const p, size_t const j0, size_t const many)
    {
        size_t const nz = size_t( show[1] ), wz = size_t( wide[1] ), n = many * nz, plane = size_t( p % held ) * ringCells;
        double const inv = 1. / scale, invFlow = inv * fastest, invFlux = fastest / fluxScale;
        R.sum.resize( 2 * n );
        R.bits.resize( n );
        if ( velocity ) R.flow.resize( 3 * n );
        if ( moving ) R.momentum.resize( 3 * n );
        if ( spread ) { R.second.resize( 6 * n ); R.weight.resize( n ); }
        if ( slope ) R.slope.resize( 3 * n );
        if ( slopeRho ) R.slopeRho.resize( 9 * n );
        if ( tracer ) R.scalar.resize( 3 * n );
        if ( tracerSlope ) R.scalarSlope.resize( 9 * n );
        if ( gradient ) R.mean.resize( 9 * n );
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
            if ( moving )
            {
                for (size_t k = 0; k < nz; ++k)
                {
                    bool const any = R.sum[2*(i0+k)] > 0.;
                    for (size_t m = 0; m < 3; ++m) R.momentum[3*(i0+k)+m] = not any ? 0. : invFlow * ( spread ? number( *momentum, *momentumLow, 3*(at+k)+m ) : double( momentum->data()[3*(at+k)+m] ) );
                    if ( not spread ) continue;
                    R.weight[i0+k] = any ? number( *weight, *weightLow, at + k ) * inv : 0.;
                    for (size_t m = 0; m < 6; ++m) R.second[6*(i0+k)+m] = number( *second, *secondLow, 6*(at+k)+m ) * invFlow * fastest;
                }
            }
            for (size_t k = 0; tracer and k < nz; ++k)
                for (size_t m = 0; m < std::min( noScalarComp, size_t( 3 ) ); ++m)
                    R.scalar[3*(i0+k)+m] = middle( m ) * R.sum[2*(i0+k)+1] + half( m ) * ( double( scalar->data()[3*(at+k)+m] ) * inv );
            if ( not faces ) continue;
            // the cells whose lower faces are these cells' upper ones
            size_t const next[2] = { size_t( ( p + 1 ) % held ) * ringCells + ( j0 + j ) * wz, plane + ( j0 + j + 1 < size_t( wide[0] ) ? j0 + j + 1 : 0 ) * wz };
            for (size_t k = 0; k < nz; ++k)
            {
                size_t const c = at + k, i = i0 + k, up[3] = { next[0] + k, next[1] + k, k + 1 < wz ? c + 1 : at };
                if ( slope ) slopes( c, up, &R.slope[3*i], slopeRho ? &R.slopeRho[9*i] : nullptr );
                if ( tracerSlope ) scalarSlopes( c, up, &R.scalarSlope[9*i] );
                if ( not gradient ) continue;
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
        if ( moving ) S.dM = R.momentum.data();
        if ( spread ) { S.dS = R.second.data(); S.dW = R.weight.data(); }
        if ( gradient ) S.mean = R.mean.data();
        if ( slope ) S.slope = R.slope.data();
        if ( slopeRho ) S.slopeRho = R.slopeRho.data();
        if ( tracer ) S.scalar = R.scalar.data();
        if ( tracerSlope ) S.scalarSlope = R.scalarSlope.data();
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
    if ( u.psElements != "delaunay" or u.psAnnihilation or not u.psStackFile.empty() or psFlatServeWanted( u ) ) return false;
    // (the sweep of a window's planes needs no more than the whole box's; and it has fields that the partitions' tessellation has not)
    bool const window = u.psWindowOn;
    Field asked = u.aField;
    u.psWindowOn = false;
    u.aField.velocity_std = false;
    if ( noScalarComp <= 3 ) u.aField.scalar = u.aField.scalar_gradient = false;
    u.aField.density = asked.density or asked.velocity_std or asked.selectedScalar();
    std::string const flat = psFlatRefuses( u );
    u.psWindowOn = window;
    u.aField = asked;
    if ( not u.DTFE ) why = "'" + u.gridMethodOption() + "' puts the particles on the grid without a tessellation";
    else if ( u.psCellStreams > 0 and Env::text( "LAMINA_CELL_STREAMS_JOIN", "faces" ) != "faces" ) why = "LAMINA_CELL_STREAMS_JOIN is not 'faces'";
    else if ( u.redshiftConeOn ) why = "the cells of '--redshift-cone' are no boxes";
    else if ( u.poisson != 0 ) why = "'--poisson' draws its particles after the choice of engine";
    else if ( not u.periodic or u.psServe or not u.aField.selected() or not u.psExactDeposit ) why = flat;
    else if ( u.psParticlesDeferred and not u.psParticleStore ) why = "the particles are not read: the mean density is a kept one";
    else if ( u.partitionGiven or u.partitionOn or u.partNo >= 0 ) why = "'--partition' splits the box";
    else if ( u.psResume ) why = "'--resume' continues a run in partitions";
    else if ( Env::tristate( "LAMINA_PS_SWEEP" ) == 0 ) why = "LAMINA_PS_SWEEP=0";
    else if ( u.maxConcurrent != 0 ) why = "'--max-concurrent' counts partitions";
    else if ( u.psFlatTets ) why = "it has no place for the tetrahedra of '--ps-flat-tets'";
    else why = flat;
    return why.empty();
}

/* Whether the fields without '_a' are the values at the cell centres, from a sweep of their own: where the sweep takes the run with averages in
   their place. Else they come from the partitions' deposit. 'why': what keeps them off */
bool psPlainAtCentres(User_options const &given, std::string &why)
{
    Field left = given.uField;
    if ( given.psPointValues or not left.selected() ) return false;
    left.density = left.velocity = left.velocity_gradient = left.velocity_divergence = left.velocity_shear = left.velocity_vorticity = false;
    if ( noScalarComp <= 3 ) left.scalar = left.scalar_gradient = false;
    User_options u = given;
    if ( left.selectedScalar() ) why = "the scalar has more than 3 components";
    else if ( left.selected() ) why = "the values at the cell centres have no 'dispersion'";
    else if ( not u.psExactDeposit and not u.averageModeSource.empty() ) why = "the averages are sampled: " + u.averageModeSource;
    else
    {
        struct stat st;
        u.uField = Field();
        if ( u.aField.selected() or u.psCaustics )             // (a stopped run's checkpoint is the averages': this pass is made anew)
            u.psResume = u.psResume and ::stat( ( PartitionCheckpoint::directoryFor( u ) + "/checkpoint" ).c_str(), &st ) != 0;
        if ( not u.aField.selected() ) u.aField.density = u.psExactDeposit = true;
        return psGridSweepTakes( u, why );
    }
    return false;
}

// The passes of such a run: 'centres' the options of the first, 'averages' those of the second; false where there is no second
static bool psPasses(User_options const &u, User_options &centres, User_options &averages)
{
    centres = averages = u;
    bool const caustics = u.psCaustics and not averages.aField.selected(), both = caustics or averages.aField.selected();     // (the folds and the strata are the cells')
    centres.psPointValues = centres.psCentresPass = true;
    centres.psExactDeposit = centres.psCaustics = centres.psResume = false;
    centres.psCellStreams = 0;
    centres.aField = averages.uField = Field();
    centres.psKeepsParticles = both;
    if ( both ) { centres.psSamplePointsFile.clear(); centres.psServeFlat = false; }      // (the averages' pass answers them, and keeps its partitions)
    if ( caustics ) averages.aField.density = averages.psExactDeposit = averages.psCausticsAlone = true;
    if ( both )                                                // (the copies of both one's grids go into one record: psCentresFirst)
        for (User_options *const pass : { &centres, &averages }) { pass->coarseCopies.clear(); pass->fastReadCopies.clear(); }
    return both;
}

/* '--tessellation-cache' without '--flat-mesh': the partitions are kept as compact copies too, where the run is a sweep's or the server's
   partitions are tessellated as it does. A folder that has CGAL's tessellation of this snapshot keeps that: a server reads it, and a sweep adds
   nothing ('--flat-mesh': of the whole box alone) */
void psKeepsCompactCopies(User_options &u)
{
    if ( u.tessellationCacheDir.empty() or u.psWindowOn or Env::tristate( "LAMINA_FLAT_PARTITION" ) == 0 ) return;
    std::array<int, 3> split{};
    bool const has = autoTuneKeptTessellation( u, split ) and not ( u.psServeFlat and split[0] > 0 );
    User_options o = u;
    o.psServeFlat = true;
    std::string why;
    if ( u.psServe )
    {
        if ( not has and psFlatServeWanted( o ) ) u.psServeFlat = true;
        return;
    }
    if ( has ) { o.psServeFlat = false; o.tessellationCacheDir.clear(); }
    if ( not ( psPlainAtCentres( o, why ) or psGridSweepTakes( o, why ) ) ) return;
    if ( has )
        MESSAGE::Message( MESSAGE::brief( u.verboseLevel ) ) << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << " '" << u.tessellationCacheDir
                << "' has the tessellation of this snapshot: this run keeps no other.\n" << MESSAGE::Flush;
    u.psServeFlat = o.psServeFlat;
    u.tessellationCacheDir = o.tessellationCacheDir;
}

// What becomes of a run in the sweep: it is made; it leaves for the partitions; or it is begun again with a coarser unit of the cells' sums (the
// options have it), with its particles in memory, or with them on disk
enum class PSSwept { MADE, LEAVES, COARSER, IN_MEMORY, TO_DISK };

/* The run, or 'why' the sweep cannot make it (the particles are as they were). 'partitions': the options of the run in
   partitions, which takes over where it needs less memory (null: '--point-values', which has no other way). 'planOnly': only whether it
   fits, and what it takes ('sample': its particles or some of them, or none) */
static PSSwept psGridSweepRun(DTFE_State &state, User_options &userOptions, Quantities &grids, Box &lagBoxGlobal, bool const periodicCopies, std::string &why,
                           User_options const *const partitions, double *const planOnly = nullptr, std::vector<Particle_data> const *const sample = nullptr)
{
    MESSAGE::Message message( userOptions.verboseLevel );
    double const t0 = PSPlaneSweep::now();
    bool const points = userOptions.psPointValues;
    bool const planned = state.options.tunePlanOnly;           // (from the header alone: '--auto-tune-plan')
    PSParticleStore *const store = state.options.psParticleStore.get();       // (the particles on disk)
    if ( state.particles.empty() and not planned and not store ) { why = "there are no particles"; return PSSwept::LEAVES; }
    if ( not periodicCopies ) { why = "the box is not periodic in its initial positions"; return PSSwept::LEAVES; }
    if ( points and not psPointValuesFit( state.options, why ) ) return PSSwept::LEAVES;

    PSPartitionPlan plan;
    plan.init( state, lagBoxGlobal, periodicCopies, message );
    PSLagrangianBins bins;
    if ( not planned and not store ) bins.build( state.particles, plan, dtfeOmpMax() );
    if ( not ( store or ( planned ? state.options.psPresetN < PSLagrangianBins::most() : bins.on ) ) )
    {
        std::string stays;
        why = psTooMany( userOptions, planned ? state.options.psPresetN : state.particles.size(), stays );
        return planned or not stays.empty() ? PSSwept::LEAVES : PSSwept::TO_DISK;
    }

    PSGridSweep S( state, points, plan, bins, message );
    if ( not ( why = S.unfit() ).empty() ) return PSSwept::LEAVES;
    std::vector<Particle_data> const *const ask = planned ? sample : &state.particles;      // (the streams at the points: all particles, or none)
    AutoTunePoints const at = autoTunePoints( userOptions, S.particles, ask and double( ask->size() ) == S.particles ? ask : nullptr );
    S.evaluates = planned or userOptions.autoTuneReport ? at.bytes > 0. : psPointEvalActive();
    S.keeps = psSweepKeeps( userOptions );
    if ( store )                                               // (the disk holds each partition's surroundings: no more of them than it takes)
        for (int d = 0; d < 3; ++d) plan.lagPadding[d] = std::min( plan.lagPadding[d], Real( ( S.evaluates or S.keeps ? 7. : 5. ) * S.spacing ) );
    Field const field = points ? userOptions.uField : userOptions.psCausticsAlone ? Field() : userOptions.aField;
    Field f = field;
    S.gradient = f.velocity_gradient or f.selectedVelocityDerivatives();
    S.velocity = f.velocity or ( S.gradient and points );
    S.caustics = userOptions.psCaustics;
    S.spread = f.velocity_dispersion or f.velocity_std;
    S.moving = S.spread or f.momentum or f.velocity_rho;
    S.slopeRho = f.selectedDensityWeightedDerivatives();
    S.slope = f.density_gradient or S.slopeRho;
    S.weighted = S.moving or S.slope;
    S.tracer = f.selectedScalar();
    S.tracerSlope = f.scalar_gradient;
    if ( ( S.gradient or S.slope or S.tracerSlope ) and not points ) S.withFaces( userOptions, psPlanes::PlaneOutput::twins( userOptions, field ) );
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
    S.beside = at.bytes + userOptions.psGridsHeld + a_cell * ( toFiles ? atOnce * double( S.threads ) : inMemory )
               + ( points ? 0. : S.rowBytes() * atOnce + S.blockBytes( cellsPerSpacing ) ) * double( S.threads );
    if ( userOptions.psCellStreams > 0 ) { S.keptEach = PSSweepStreams::EACH; S.beside += PSSweepStreams::WORK * double( S.threads ); }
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
    if ( userOptions.psKeepsParticles ) userOptions.psGridsHeld = inMemory * ( a_cell + psPlanes::PlaneOutput::derivedBytes( field ) );
    if ( planOnly ) { *planOnly = whatever ? std::min( need, budget ) : need; return need <= budget or whatever ? PSSwept::MADE : PSSwept::LEAVES; }
    if ( need > budget and not whatever )
    {
        PSMemoryPlan other;                                    // (with neither within the budget, the one that needs less)
        if ( partitions and ( not psPartitionsPlan( *partitions, size_t( S.particles ), other, planned ? nullptr : &state.particles ) or other.predicted <= need ) )
        {
            std::ostringstream text;
            text << std::setprecision( 3 ) << "it would take " << need / gb::kMemory << " GB, more than the memory budget (" << budgetIs << ")";
            why = text.str();
            return PSSwept::LEAVES;
        }
        MESSAGE::Warning warning( userOptions.verboseLevel );
        warning << "The run needs about " << std::round( 10. * need / gb::kMemory ) / 10. << " GB, more than the memory budget (" << budgetIs << "): expect swapping.";
        if ( partitions ) warning << " In partitions it would need " << std::round( 10. * other.predicted / gb::kMemory ) / 10. << " GB.";
        warning << MESSAGE::EndWarning;
    }
    if ( userOptions.autoTuneReport )                          // (as AutoTuneReport::line; one sweep, not partitions one by one)
    {
        // (what it needs: what it keeps for the box's end where there is room only saves some tessellations)
        double const fixed = at.bytes + ( store ? 0. : S.particles * sizeof( Particle_data ) );
        std::printf( "AUTO-TUNE-REPORT partition=1 mc=1 predicted_gb=%.2f budget_gb=%.2f fixed_gb=%.2f pts_gb=%.3f streams_est=%.3f streams_budget=%.3f planes_gb=%.3f waiting_gb=%.3f kept_gb=%.3f over_budget=%d\n",
                     ( need - S.keepBytes ) / gb::kMemory, budget / gb::kMemory, fixed / gb::kMemory, at.bytes / gb::kMemory, at.estimate, at.streams, planeBytes * double( S.held ) / gb::kMemory,
                     ( S.roomBytes - S.keepBytes ) / gb::kMemory, S.keepBytes / gb::kMemory, need > budget ? 1 : 0 );
        std::fflush( stdout );
        std::exit( 0 );
    }
    runProgressSetPredicted( need );
    message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << ( points ? " the fields at the cell centres" : " the exact averages" ) << " in one sweep of the box: "
            << std::min( S.held, nx ) << " of " << nx << " x planes in memory at a time (" << planeBytes * double( S.held ) / gb::kMemory << " GB), " << plan.total << " partitions, "
            << S.threads << " threads; about " << need / gb::kMemory << " GB of " << budget / gb::kMemory << " GB, "
            << S.workBytes / gb::kMemory << " GB for tessellations in the making, " << ( S.roomBytes - S.keepBytes ) / gb::kMemory << " GB for what waits of them and "
            << S.keepBytes / gb::kMemory << " GB for what the box's end needs of its beginning";
    if ( at.bytes > 0. ) message << ", " << at.bytes / gb::kMemory << " GB for the sample points (" << at.why << ")";
    message << ".\n" << MESSAGE::Flush;
    shortSplitLines( userOptions, userOptions.psWindowOn ? "the window in one sweep" : "the whole box in one sweep", need, budget );
    engineNote::deposit( points ? "cell centres" : "shared faces" );

    double files = 0.;                                         // the run's own files, whose room its flat meshes leave
    if ( S.keeps )
    {
        for (OutputPlanFile const &f : outputPlan( userOptions )) files += double( f.bytes );
        psFlatMeshReserve( outputStageDirOf( userOptions.outputFilename ), files );
    }
    if ( userOptions.psCellStreams > 0 ) psCellStreamsNumber( state );
    if ( store )
    {
        std::vector<PSParticleStore::Claim> claims;            // (the output files grow beside it)
        if ( toFiles ) claims.push_back( { outputStageDirOf( userOptions.outputFilename ), a_cell * all, true } );
        if ( S.keeps ) claims.push_back( { userOptions.tessellationCacheDir, 300. * S.particles, false } );      // (bytes a particle)
        if ( not S.splitStore( claims, userOptions.verboseLevel, why ) ) return PSSwept::IN_MEMORY;       // (the partitions write their files once it is gone)
        S.fastest = store->fastest;
        if ( not store->bad.empty() ) { why = store->bad; return PSSwept::LEAVES; }
    }
    else
    {
        PSPlaneSweep::Checked const all = S.check();
        if ( not all.fault.empty() ) { why = all.fault; return PSSwept::LEAVES; }
        S.fastest = all.fastest;
        if ( not points ) { S.least = all.least; S.most = all.most; }      // (values at the centres are sums of doubles, in no units)
    }
    if ( not ( S.fastest > 0. ) ) S.fastest = 1.;
    S.room();
    psPlanes::PlaneOutput out( userOptions, field, kind, grids, toFiles, size_t( nx ), S.cells, S.threads );
    out.copy( copies );
    S.out = &out;
    if ( userOptions.psCellStreams > 0 )
        S.streams.reset( new PSSweepStreams( userOptions, S.n, S.from, S.show, [&S](double const bytes)
        {
            std::lock_guard<std::mutex> const lock( S.m );
            S.liveBytes += bytes;
            S.peakBytes = std::max( S.peakBytes, S.liveBytes );
            if ( bytes < 0. ) S.wake.notify_all();             // (room for the next partition)
        } ) );
    if ( S.streams ) out.beside( [&S] { S.streams->drop(); } );
    double const setup = PSPlaneSweep::now() - t0, begun = PSPlaneSweep::now();
    double said = begun;
    runProgressPhase( "partitions", 0, plan.total );
    S.progress = [&](long const planes, long const of)         // (the partitions go by with the planes)
    {
        if ( S.keeps ) psFlatMeshReserve( outputStageDirOf( userOptions.outputFilename ), files * ( 1. - double( S.planesGiven ) / double( nx ) ) );
        double const t = PSPlaneSweep::now(), f = double( planes ) / double( of );
        if ( planes < of and t - said < 5. ) return;
        said = t;
        int const done = int( f * plan.total );
        double const elapsed = t - begun, eta = elapsed * ( 1. - f ) / f;
        runProgressPhase( "partitions", done, plan.total, eta );
        partitionProgress( userOptions.verboseLevel, done, plan.total, int( 100. * f + 0.5 ), elapsed, eta );
    };
    S.sweep( S.a, S.b, reach );
    if ( not S.refused.empty() )
    {
        why = S.refused;
        if ( why != S.OUTGROWN or S.coarser( userOptions.psSweepUnit ) > S.COARSEST ) return PSSwept::LEAVES;
        userOptions.psSweepUnit = S.coarser( userOptions.psSweepUnit );
        return PSSwept::COARSER;
    }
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
    message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << line << S.mergedLine() << ( userOptions.verboseLevel >= 3 ? S.signs.line() : "" ) << MESSAGE::Flush;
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
    if ( not userOptions.psKeepsParticles ) std::vector<Particle_data>().swap( state.particles );
    if ( store ) store->close();
    if ( S.keeps ) psFlatMeshesTold( userOptions, plan.total );
    userOptions.outputsWritten = out.finish();
    if ( S.streams and S.streams->finish( message ) ) psCellStreamMaps( userOptions );
    // the checkpoint of an earlier run in partitions with these outputs goes once they are in place, as such a run's would
    struct stat st;
    std::string const old = PartitionCheckpoint::directoryFor( userOptions );
    if ( dtfeIsProgram() and ::stat( ( old + "/checkpoint" ).c_str(), &st ) == 0 ) PartitionCheckpoint::armRemovalOnSuccess( old );
    return PSSwept::MADE;
}

// Whether this pass fits with its N particles in memory, and what it takes then: from the headers, and with a sample of the particles from what
// that tells of their displacements
static bool psPassFits(User_options &o, size_t const N, std::vector<Particle_data> const *const sample, double &need)
{
    std::string why;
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
    return psGridSweepRun( state, o, noGrids, box, true, why, nullptr, &need, sample ) == PSSwept::MADE;
}
// ... whether the run goes in one sweep, or in two of them, and what the larger takes
static bool psGridSweepFits(User_options const &userOptions, size_t const N, std::vector<Particle_data> const *const sample, double &need)
{
    User_options first = userOptions, second;
    std::string why;
    if ( not psPlainAtCentres( userOptions, why ) ) return psGridSweepTakes( first, why ) and psPassFits( first, N, sample, need );
    bool const both = psPasses( userOptions, first, second );
    double other = 0.;
    if ( not psPassFits( first, N, sample, need ) ) return false;
    second.psGridsHeld = first.psGridsHeld;
    if ( both and ( second.psResume or not psPassFits( second, N, sample, other ) ) ) return false;
    need = std::max( need, other );
    return true;
}

// The particles of a run from the snapshot once more, for another pass: the store's files are split for the one before, or used up. Into
// memory where no folder has the room, or not 'disk'
static void psStoreAgain(User_options &u, std::vector<Particle_data> &particles, bool const disk = true)
{
    if ( not psReopenStore( u, disk ) )
    {
        User_options const late = psReadLate( u, particles );
        u.boxCoordinates = late.boxCoordinates;
    }
}

// What a run needs that a sweep has ended for ('why'), before it begins again
static void psOnceMore(User_options &u, std::vector<Particle_data> &particles, PSSwept const end, std::string const &why)
{
    auto const say = [&](std::string const &what)
    {
        MESSAGE::Message( MESSAGE::brief( u.verboseLevel ) ) << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << " " << why << what << ".\n" << MESSAGE::Flush;
    };
    if ( end == PSSwept::COARSER ) say( psCoarserText( u.psSweepUnit ) );
    if ( end == PSSwept::IN_MEMORY )
    {
        say( "" );
        MESSAGE::Warning warning( u.verboseLevel );
        warning << "The particles are read into memory after all, " << gb::memory( double( u.psPresetN ) * sizeof( Particle_data ) ) << " of them: '--particle-store DIR' names a folder with more room."
                << MESSAGE::EndWarning;
        u.psStoreNoRoom = true;
        psStoreAgain( u, particles, false );
    }
    if ( end == PSSwept::TO_DISK )
    {
        std::vector<Particle_data>().swap( particles );
        u.boxCoordinates = u.psBoxAsGiven;
        u.psStoreNoRoom = not psOpenParticleStore( &u, std::numeric_limits<double>::infinity() );
        say( u.psStoreNoRoom ? ", which no folder has the room for: they are read into memory again" : ": they go to disk" );
        if ( u.psStoreNoRoom ) psStoreAgain( u, particles, false );      // (and go in partitions)
    }
    else if ( u.psParticleStore and u.psParticleStore->sample.empty() ) psStoreAgain( u, particles );        // (split for the sweep before)
}

void DTFE(std::vector<Particle_data> *, std::vector<Sample_point> &, User_options &, Quantities *, Quantities *);     // (DTFE.cpp)

/* A run whose fields without '_a' are the values at the cell centres: a sweep for them, then the averages' own. False with 'why' where the first
   cannot be made: the particles are there for the partitions */
static bool psCentresFirst(std::vector<Particle_data> *allParticles, std::vector<Sample_point> &samples, User_options &userOptions, Quantities *uQuantities,
                           Quantities *aQuantities, std::string &why)
{
    User_options const given = userOptions;
    User_options averages;
    bool const both = psPasses( given, userOptions, averages );
    bool first = true;
    if ( given.autoTuneReport and both )                       // the pass that needs more says what it takes
    {
        PSParticleStore const *const store = given.psParticleStore.get();
        std::vector<Particle_data> const *const sample = store ? &store->sample : allParticles;
        size_t const N = given.tunePlanOnly or store ? given.psPresetN : allParticles->size();
        User_options a = userOptions, b = averages;
        double need = 0., other = 0.;
        psPassFits( a, N, sample, need );
        averages.psGridsHeld = b.psGridsHeld = a.psGridsHeld;
        psPassFits( b, N, sample, other );
        first = need >= other;
    }
    if ( first ) DTFE( allParticles, samples, userOptions, uQuantities, aQuantities );
    bool const made = userOptions.psCentresRefused.empty(), written = userOptions.outputsWritten;
    if ( made and both )
    {
        averages.psGridsHeld = std::max( averages.psGridsHeld, userOptions.psGridsHeld );
        // (the first pass can have moved the particles to the disk, or into memory)
        bool const onDisk = first and allParticles->empty() and userOptions.psParticleStore;
        averages.psStoreNoRoom = userOptions.psStoreNoRoom;
        if ( first and not allParticles->empty() and averages.psParticleStore )
        {
            averages.psParticleStore.reset();
            averages.psParticlesDeferred = averages.psParticlesOnDisk = false;
            averages.boxCoordinates = userOptions.boxCoordinates;
        }
        userOptions = averages;
        if ( onDisk ) psStoreAgain( userOptions, *allParticles );
        userOptions.randomSample = Real(-1.);                  // (they are the '--particle-fraction' already)
        shortSplitSaid = false;                                // (the memory is another)
        Quantities none;                                       // (the first pass's grids are done)
        DTFE( allParticles, samples, userOptions, &none, aQuantities );
        if ( userOptions.psCausticsAlone ) { aQuantities->density.clear(); aQuantities->stream_count.clear(); aQuantities->hidden_streams.clear(); }
    }
    if ( not made ) why = userOptions.psCentresRefused;
    // the options of the run in place of a pass's
    userOptions.psPointValues = userOptions.psCentresPass = userOptions.psKeepsParticles = userOptions.psCausticsAlone = false;
    userOptions.psCentresRefused.clear();
    userOptions.psGridsHeld = 0.;
    userOptions.psExactDeposit = given.psExactDeposit;
    userOptions.psCaustics = given.psCaustics;
    userOptions.psCellStreams = given.psCellStreams;
    userOptions.psResume = given.psResume;
    userOptions.randomSample = given.randomSample;
    userOptions.uField = given.uField;
    userOptions.aField = given.aField;
    userOptions.coarseCopies = given.coarseCopies;
    userOptions.fastReadCopies = given.fastReadCopies;
    userOptions.psSamplePointsFile = given.psSamplePointsFile;
    userOptions.psServeFlat = given.psServeFlat;
    userOptions.partition = given.partition;
    userOptions.partitionOn = given.partitionOn;
    userOptions.partitionGiven = given.partitionGiven;
    userOptions.partNo = given.partNo;
    if ( made and both and written )
    {
        if ( userOptions.outputsWritten ) outputCopiesFromFiles( userOptions, dtfeOmpMax() );
        else std::swap( userOptions.psPlainWritten, userOptions.uField );     // (the partitions' grids are still to be written, these are not)
    }
    return made;
}
#endif
