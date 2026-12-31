// Part of src/DTFE.cpp: included once, in order, by that file and compiled only as part of its object, never alone.
/* NGP, CIC, TSC and PCS (Hockney & Eastwood 1988): each particle's mass, and its momentum and scalars with it, shared out to 1, 2, 3 or 4 cells
   along each axis by a B-spline as wide as that. A thread takes some planes of the grid at a time and goes through the particles that reach
   them, in their order: a cell's sum is that of one thread going through the list, whatever the number of threads. Of a periodic box each
   image of a particle that reaches the grid is one more particle, so the grid may be any part of the box, or reach over its edges. */

#if NO_DIM==3

// The shares of a particle that lies 'f' (0 .. 1) beyond the centre of the lowest one of its cells' stretch: n of them, their sum is 1
static void splineWeights(int const n, double const f, double (&w)[4])
{
    double const g = 1. - f;
    if ( n == 1 ) w[0] = 1.;
    else if ( n == 2 ) { w[0] = g; w[1] = f; }
    else if ( n == 3 ) { w[0] = .5 * g * g; w[2] = .5 * f * f; w[1] = 1. - w[0] - w[2]; }
    else { w[0] = g * g * g / 6.; w[1] = 2./3. - f * f + .5 * f * f * f; w[3] = f * f * f / 6.; w[2] = 1. - w[0] - w[1] - w[3]; }
}

// An axis of the grid, for a particle's places on it: its lowest cell there and how far beyond that one's centre it lies, once for each image
struct SplineAxis
{
    double lo, cell, period;               // (period: in cells; 0: the box is not periodic)
    long cells, n;                         // of the grid, and to a particle
    template <class F> void each(double const x, F const &f) const
    {
        double const u = ( x - lo ) / cell - .5 * double( n - 1 );
        if ( not std::isfinite( u ) ) return;
        long const first = period > 0. ? long( std::ceil( ( double( 1 - n ) - u ) / period - 1e-9 ) ) : 0;
        long const last = period > 0. ? long( std::floor( ( double( cells ) - u ) / period + 1e-9 ) ) : 0;
        for (long p = first; p <= last; ++p)
        {
            double const far = double( p ) * period, at = u + far;
            double low = std::floor( at );
            if ( at == low and at - far > u ) low -= 1.;       // (rounded up: a hair below the box's lower face is in the last cell, not past it)
            if ( low > double( -n ) and low < double( cells ) ) f( long( low ), at - low );
        }
    }
};

struct MassSchemePlan
{
    long planes = 0;                       // of the grid that a thread takes at a time
    int threads = 1;
    size_t values = 1;                     // sums to a cell: the mass, the momentum, the scalars
    double peak = 0., budget = 0.;
    std::string why;
};
// The cells of a particle along an axis
static int massSchemeWidth(User_options const &u) { return u.NGP ? 1 : u.CIC ? 2 : u.TSC ? 3 : 4; }
// Where the memory budget does not hold as many planes as run fastest, fewer to a thread, then fewer threads (the bytes are the same)
static MassSchemePlan massSchemePlan(User_options &u, size_t const n)
{
    MassSchemePlan P;
    P.values = 1 + ( u.aField.velocity ? noVelComp : 0 ) + ( u.aField.scalar ? noScalarComp : 0 );
    P.budget = autoTuneBudget( autoTunePhysicalRAM(), P.why );
    int const most = std::max( 1, dtfeParallelThreads( u ) );
    double const nx = double( u.gridSize[0] ), plane = double( u.gridSize[1] ) * double( u.gridSize[2] ) * double( P.values ) * 8.;
    double const grids = u.scratchThresholdBytes() > 0. ? 0. : nx * double( u.gridSize[1] ) * double( u.gridSize[2] ) * double( P.values - ( u.aField.density ? 0 : 1 ) ) * sizeof( Real );
    for (int threads = most; threads > 0; --threads)
        for (long planes = std::max( 4L, std::min( 32L, long( nx ) / ( 4L * most ) ) );; planes = std::max( 4L, planes / 2 ))
        {
            double const reached = 1. + double( massSchemeWidth( u ) - 1 ) / double( planes );      // (the blocks of planes that a particle is in)
            double const peak = double( n ) * ( sizeof( Particle_data ) + reached * ( n >> 32 ? 8. : 4. ) ) + grids + plane * std::min( nx, double( planes ) * double( threads ) );
            if ( P.peak <= 0. or peak < P.peak ) { P.planes = planes; P.threads = threads; P.peak = peak; }
            if ( peak <= P.budget ) return P;
            if ( planes == 4 ) break;
        }
    return P;
}

// The sums over 'take': Index numbers the particles
template <class Index>
static void massSchemeSum(vector<Particle_data> &p, SplineAxis const (&axis)[3], MassSchemePlan const &P, User_options const &u, Quantities &q)
{
    size_t const ny = size_t( axis[1].cells ), nz = size_t( axis[2].cells ), blocks = size_t( ( axis[0].cells + P.planes - 1 ) / P.planes ), T = size_t( P.threads ), V = P.values;
    // the particles by the blocks of planes that they reach, in their order; each once
    auto const reached = [&](size_t const i, auto const &f)
    {
        long next = 0;
        axis[0].each( double( p[i].position(0) ), [&](long const low, double)
        {
            for (next = std::max( next, std::max( 0L, low ) / P.planes ); next <= std::min( axis[0].cells - 1, low + axis[0].n - 1 ) / P.planes; ++next) f( size_t( next ) );
        } );
    };
    std::vector<size_t> to( blocks * T + 1, 0 );
    auto const stretches = [&](auto const &f)
    { parallelRanges( T, P.threads, [&](size_t const a, size_t const b) { for (size_t t = a; t < b; ++t) f( t, p.size() * t / T, p.size() * ( t + 1 ) / T ); } ); };
    stretches( [&](size_t const t, size_t const a, size_t const b)
    {
        std::vector<size_t> many( blocks, 0 );
        for (size_t i = a; i < b; ++i) reached( i, [&](size_t const k) { ++many[k]; } );
        for (size_t k = 0; k < blocks; ++k) to[k * T + t + 1] = many[k];
    } );
    for (size_t k = 0; k + 1 < to.size(); ++k) to[k + 1] += to[k];
    std::vector<Index> index( to.back() );
    std::vector<size_t> firstOf( blocks + 1 );
    for (size_t k = 0; k <= blocks; ++k) firstOf[k] = to[k * T];
    stretches( [&](size_t const t, size_t const a, size_t const b)
    {
        std::vector<size_t> at( blocks );
        for (size_t k = 0; k < blocks; ++k) at[k] = to[k * T + t];
        for (size_t i = a; i < b; ++i) reached( i, [&](size_t const k) { index[at[k]++] = Index( i ); } );
    } );

    bool const velocity = u.aField.velocity, scalar = u.aField.scalar;
    double const toDensity = 1. / ( axis[0].cell * axis[1].cell * axis[2].cell * u.rhoBar() ), toAmount = 1. / ( axis[0].cell * axis[1].cell * axis[2].cell );
    std::atomic<size_t> next{ 0 };
    parallelRanges( T, P.threads, [&](size_t, size_t)
    {
        std::vector<double> sum;
        for (size_t k; ( k = next.fetch_add( 1 ) ) < blocks; )
        {
            long const x0 = long( k ) * P.planes, x1 = std::min( axis[0].cells, x0 + P.planes );
            sum.assign( size_t( x1 - x0 ) * ny * nz * V, 0. );
            for (size_t m = firstOf[k]; m < firstOf[k + 1]; ++m)
            {
                Particle_data &a = p[size_t( index[m] )];
                double const mass = double( a.weight() );
                double value[1 + noVelComp + noScalarComp];
                value[0] = mass;
                size_t v = 1;
                if ( velocity ) for (size_t c = 0; c < noVelComp; ++c) value[v++] = mass * double( a.velocity( int( c ) ) );
                if ( scalar ) for (size_t c = 0; c < noScalarComp; ++c) value[v++] = ( u.extensive ? 1. : mass ) * double( a.scalar( int( c ) ) );
                axis[0].each( double( a.position(0) ), [&](long const i0, double const fx) {
                    if ( i0 + axis[0].n <= x0 or i0 >= x1 ) return;
                    double wx[4], wy[4], wz[4];
                    splineWeights( int( axis[0].n ), fx, wx );
                    axis[1].each( double( a.position(1) ), [&](long const j0, double const fy) {
                        splineWeights( int( axis[1].n ), fy, wy );
                        axis[2].each( double( a.position(2) ), [&](long const k0, double const fz) {
                            splineWeights( int( axis[2].n ), fz, wz );
                            long const z0 = std::max( 0L, k0 ), z1 = std::min( axis[2].cells, k0 + axis[2].n );
                            for (long i = std::max( x0, i0 ); i < std::min( x1, i0 + axis[0].n ); ++i)
                                for (long j = std::max( 0L, j0 ); j < std::min( axis[1].cells, j0 + axis[1].n ); ++j)
                                {
                                    double const w = wx[i - i0] * wy[j - j0];
                                    double *s = &sum[( ( size_t( i - x0 ) * ny + size_t( j ) ) * nz + size_t( z0 ) ) * V];
                                    for (long z = z0; z < z1; ++z) for (size_t c = 0; c < V; ++c) *s++ += w * wz[z - k0] * value[c];
                                }
                        } );
                    } );
                } );
            }
            // the means over the mass; an empty cell has none
            double const *s = sum.data();
            for (size_t c = size_t( x0 ) * ny * nz; c < size_t( x1 ) * ny * nz; ++c, s += V)
            {
                double const per = s[0] != 0. ? 1. / s[0] : 0.;
                size_t v = 1;
                if ( u.aField.density ) q.density[c] = Real( s[0] * toDensity );
                if ( velocity ) for (size_t d = 0; d < noVelComp; ++d) q.velocity[c][d] = Real( s[v++] * per );
                if ( scalar ) for (size_t d = 0; d < noScalarComp; ++d) q.scalar[c][d] = Real( s[v++] * ( u.extensive ? toAmount : per ) );
            }
        }
    } );
}

static void massSchemeRun(vector<Particle_data> *particles, User_options &userOptions, Quantities *uQuantities, Quantities *aQuantities)
{
    User_options &u = userOptions;
    drawParticles( particles, u );
    size_t const n = u.tunePlanOnly ? u.psPresetN : particles->size();
    u.updateEntries( n, false );
    setMeanDensity( u, ParticleFacts::of( *particles, dtfeOmpMax() ) );
    armScratch( u );
    if ( u.regionOn ) u.region.validSubBox( u.boxCoordinates, u.periodic );
    MassSchemePlan const P = massSchemePlan( u, n );
    if ( u.autoTuneReport )
    {
        std::printf( "AUTO-TUNE-REPORT partition=1 mc=1 predicted_gb=%.2f budget_gb=%.2f over_budget=%d\n", P.peak / gb::kMemory, P.budget / gb::kMemory, P.peak > P.budget ? 1 : 0 );
        std::fflush( stdout );
        std::exit( 0 );
    }
    if ( P.peak > P.budget )
        MESSAGE::Warning( u.verboseLevel ) << "The run needs about " << std::round( 10. * P.peak / gb::kMemory ) / 10. << " GB, more than the memory budget (" << P.why
                                           << "): expect swapping. A smaller '--grid' takes less.\n" << MESSAGE::EndWarning;
    runProgressSetPredicted( P.peak );
    std::string const name = u.NGP ? "NGP" : u.CIC ? "CIC" : u.TSC ? "TSC" : "PCS";
    shortSplitLines( u, name + ": " + ( u.regionOn ? "the region" : "the whole box" ) + ", particle by particle", P.peak, P.budget );
    auto const start = std::chrono::steady_clock::now();
    runProgressPhase( "partitions", 0, 1 );

    Box const &box = u.regionOn ? u.region : u.boxCoordinates;
    SplineAxis axis[3];
    for (int d = 0; d < 3; ++d)
    {
        double const lo = double( box.coords[2*d] ), side = double( box.coords[2*d+1] ) - lo, length = double( u.boxCoordinates.coords[2*d+1] ) - double( u.boxCoordinates.coords[2*d] );
        long const cells = long( u.gridSize[size_t(d)] );
        axis[d] = SplineAxis{ lo, side / double( cells ), u.periodic ? ( u.regionOn ? length / side * double( cells ) : double( cells ) ) : 0., cells, massSchemeWidth( u ) };
    }
    aQuantities->reserveMemory( &( u.gridSize[0] ), u.aField );
    if ( n >> 32 ) massSchemeSum<uint64_t>( *particles, axis, P, u, *aQuantities );
    else massSchemeSum<uint32_t>( *particles, axis, P, u, *aQuantities );
    vector<Particle_data>().swap( *particles );
    engineNote::deposit( name.c_str() );
    MESSAGE::Message( u.verboseLevel ) << MESSAGE::cBold() << "DTFE:" << MESSAGE::cReset() << " " << name << " on " << P.threads << " thread(s), "
        << std::round( 100. * std::chrono::duration<double>( std::chrono::steady_clock::now() - start ).count() ) / 100. << " s.\n" << MESSAGE::Flush;
    DTFE_State state;
    state.options = u;
    dtfeFinishFields( state, u, uQuantities, aQuantities );
}
#endif
