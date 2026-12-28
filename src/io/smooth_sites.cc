/* The particles of a '--ps-elements smooth' run: read, their starting positions found, and the smooth sheet through them
   (smooth_sheet.h) read off on the sites of a lattice, which the lattice run takes as it takes a lattice's own particles
   (ps_lattice_sites.h). 36 bytes a particle and 24 a site, and the solver's own.

   The starting positions are where the particles were before anything moved them. A simulation's initial conditions hold them
   after the first displacement already (TNG: at z = 127, 0.3 spacings of it), which its density at that time comes from: taken
   as they are, the sheet would lack that first part of every wave, and TNG's voids at z = 0 come out 6 to 8 per cent too full. In
   linear theory the displacement is v / (a H f), f the growth rate, so the initial conditions' own velocities take it out again.
   That those velocities belong to the positions, in the right units, is checked: the density contrast that the displacement takes
   away, on cells of 16 spacings, is the one the positions had.
   'LatticeCoordinates' in the initial conditions are such positions already ('lamina zoom' writes them). */

#if defined(PHASE_SPACE) && NO_DIM==3 && defined(HDF5)

#include "../auto_tune.h"
#include "../ps_lattice_plan.h"
#include "../run_progress.h"
#include "../smooth_sheet.h"

namespace {

// where a particle's values go: by its ID, minID + slot where the IDs are N consecutive values, else its place among the sorted
class SmoothSlots
{
public:
    void load(std::vector<SnapshotSegment> const &segs, size_t const N)
    {
        std::vector<SnapshotReader::Column> const column = { { { "ParticleIDs" }, 0, H5T_NATIVE_UINT64 } };
        uint64_t a = ~uint64_t( 0 ), z = 0;
        {
            SnapshotReader in( segs, column );
            while ( SnapshotReader::Block const *b = in.next() )
            {
                uint64_t const *const id = b->col<uint64_t>( 0 );
                #pragma omp parallel for schedule(static) reduction(min:a) reduction(max:z)
                for (std::ptrdiff_t i = 0; i < std::ptrdiff_t( b->n ); ++i) { a = std::min( a, id[i] ); z = std::max( z, id[i] ); }
            }
        }
        minID = a;
        maxID = z;
        if ( maxID - minID + 1 == N ) return;
        sorted.resize( N );
        SnapshotReader in( segs, column );
        while ( SnapshotReader::Block const *b = in.next() )
            std::copy( b->col<uint64_t>( 0 ), b->col<uint64_t>( 0 ) + b->n, sorted.begin() + std::ptrdiff_t( b->at ) );
        std::sort( sorted.begin(), sorted.end() );
    }
    static constexpr size_t kNone = ~size_t( 0 );
    size_t of(uint64_t const id) const
    {
        if ( id < minID or id > maxID ) return kNone;
        if ( sorted.empty() ) return size_t( id - minID );
        auto const it = std::lower_bound( sorted.begin(), sorted.end(), id );
        return it == sorted.end() or *it != id ? kNone : size_t( it - sorted.begin() );
    }

private:
    uint64_t minID = 0, maxID = 0;
    std::vector<uint64_t> sorted;
};

// the slots a pass over a file has filled: each is to be filled once
class SmoothSeen
{
public:
    explicit SmoothSeen(size_t const N) : bits( N / 64 + 1, 0 ) {}
    bool first(size_t const slot)
    {
        uint64_t const bit = uint64_t( 1 ) << ( slot & 63 );
        return not ( __atomic_fetch_or( &bits[slot >> 6], bit, __ATOMIC_RELAXED ) & bit );
    }

private:
    std::vector<uint64_t> bits;
};

// The density contrast of the particles on c^3 cells, each particle spread over 27 of them (the rows of a lattice then leave
// no trace, wherever they lie). One sum a thread.
class SmoothContrast
{
public:
    explicit SmoothContrast(long const cells) : c( cells ), part( size_t( most() ), std::vector<double>( size_t( c * c * c ), 0. ) ) {}
    void add(uint32_t const q[3])
    {
        std::vector<double> &to = part[size_t( mine() )];
        long at[3][3];
        double w[3][3];
        for (int d = 0; d < 3; ++d)
        {
            double const x = double( q[d] ) * double( c ) / 4294967296.;
            long const i = long( x );
            double const y = x - double( i ) - 0.5;
            at[d][0] = ( i + c - 1 ) % c; at[d][1] = i; at[d][2] = ( i + 1 ) % c;
            w[d][0] = 0.5 * ( 0.5 - y ) * ( 0.5 - y ); w[d][1] = 0.75 - y * y; w[d][2] = 0.5 * ( 0.5 + y ) * ( 0.5 + y );
        }
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                for (int k = 0; k < 3; ++k) to[size_t( ( at[0][i] * c + at[1][j] ) * c + at[2][k] )] += w[0][i] * w[1][j] * w[2][k];
    }
    std::vector<double> of(size_t const N) const
    {
        std::vector<double> all( size_t( c * c * c ), -1. );
        for (auto const &p : part)
            for (size_t i = 0; i < all.size(); ++i) all[i] += p[i] * double( all.size() ) / double( N );
        return all;
    }

private:
#ifdef OPEN_MP
    static int most() { return std::max( 1, omp_get_max_threads() ); }
    static int mine() { return omp_get_thread_num(); }
#else
    static int most() { return 1; }
    static int mine() { return 0; }
#endif
    long c;
    std::vector<std::vector<double>> part;
};

double smoothRms(std::vector<double> const &x)
{
    double sum = 0.;
    for (double const y : x) sum += y * y;
    return std::sqrt( sum / double( x.size() ) );
}

// The displacements, known up to a whole box: each the image nearest the mean (on the circle) of the 8 spacings of starting
// positions around it, where neighbours go together, and those means the images nearest the whole box's (a box that drifts, or
// was moved to another centre). Returns the farthest a particle then lies from its mean, or neighbouring means from each other.
double smoothUnwrap(smoothSheet::Particles &P, double const L)
{
    size_t const N = P.size();
    long const c = std::max( 2l, std::lround( std::cbrt( double( N ) ) / 8. ) );
    std::vector<double> sum( size_t( 6 * c * c * c ), 0. );
    auto cell = [&](size_t const i) {
        size_t at = 0;
        for (int d = 0; d < 3; ++d) at = at * size_t( c ) + size_t( ( uint64_t( P.q[3*i + size_t( d )] ) * uint64_t( c ) ) >> 32 );
        return 6 * at;
    };
    double const turn = 2. * M_PI / L;
    double c0 = 0., c1 = 0., c2 = 0., s0 = 0., s1 = 0., s2 = 0.;
    #pragma omp parallel for schedule(static) reduction(+:c0, c1, c2, s0, s1, s2)
    for (size_t i = 0; i < N; ++i)
    {
        double const a = turn * double( P.disp[3*i] ), b = turn * double( P.disp[3*i + 1] ), e = turn * double( P.disp[3*i + 2] );
        c0 += std::cos( a ); c1 += std::cos( b ); c2 += std::cos( e );
        s0 += std::sin( a ); s1 += std::sin( b ); s2 += std::sin( e );
    }
    double const box[3] = { std::atan2( s0, c0 ) / turn, std::atan2( s1, c1 ) / turn, std::atan2( s2, c2 ) / turn };
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; ++i)
    {
        double *const to = &sum[cell( i )];
        for (int d = 0; d < 3; ++d)
        {
            double const a = turn * ( double( P.disp[3*i + size_t( d )] ) - box[d] ), x = std::cos( a ), y = std::sin( a );
            #pragma omp atomic
            to[2*d] += x;
            #pragma omp atomic
            to[2*d + 1] += y;
        }
    }
    std::vector<double> mean( size_t( 3 * c * c * c ) );
    for (size_t i = 0; i < mean.size(); ++i) mean[i] = box[i % 3] + std::atan2( sum[2*i + 1], sum[2*i] ) / turn;
    double worst = 0.;
    for (long i = 0; i < c; ++i)
        for (long j = 0; j < c; ++j)
            for (long k = 0; k < c; ++k)
                for (int d = 0; d < 3; ++d)
                {
                    auto const of = [&](long const x, long const y, long const z) { return mean[size_t( 3 * ( ( x % c * c + y % c ) * c + z % c ) + d )]; };
                    double const here = of( i, j, k );
                    worst = std::max( { worst, std::fabs( of( i + 1, j, k ) - here ), std::fabs( of( i, j + 1, k ) - here ), std::fabs( of( i, j, k + 1 ) - here ) } );
                }
    #pragma omp parallel for schedule(static) reduction(max:worst)
    for (size_t i = 0; i < N; ++i)
    {
        double const *const from = &mean[cell( i ) / 2];
        for (int d = 0; d < 3; ++d)
        {
            float &x = P.disp[3*i + size_t( d )];
            double const turns = std::round( ( from[d] - double( x ) ) / L );
            if ( turns != 0. ) x = float( double( x ) + turns * L );
            worst = std::max( worst, std::fabs( double( x ) - from[d] ) );
        }
    }
    return worst;
}

// a number among a group's attributes, 0 without it
double smoothAttribute(std::string const &file, char const *group, char const *name)
{
    H5Handle f( H5Fopen( file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT ), H5Fclose );
    if ( f.id < 0 or H5Lexists( f.id, group, H5P_DEFAULT ) <= 0 ) return 0.;
    H5Handle g( H5Gopen2( f.id, group, H5P_DEFAULT ), H5Gclose );
    if ( g.id < 0 or H5Aexists( g.id, name ) <= 0 ) return 0.;
    H5Handle a( H5Aopen( g.id, name, H5P_DEFAULT ), H5Aclose );
    H5Handle s( H5Aget_space( a.id ), H5Sclose ), t( H5Aget_type( a.id ), H5Tclose );
    std::vector<double> v( size_t( std::max<hssize_t>( 1, H5Sget_simple_extent_npoints( s.id ) ) ), 0. );
    if ( H5Tget_class( t.id ) != H5T_FLOAT and H5Tget_class( t.id ) != H5T_INTEGER ) return 0.;
    return H5Aread( a.id, H5T_NATIVE_DOUBLE, v.data() ) < 0 ? 0. : v[0];
}

// GADGET-4 keeps the cosmology among its parameters
void smoothCosmology(std::string const &file, Gadget_header &h)
{
    if ( h.Omega0 > 0. ) return;
    h.Omega0 = smoothAttribute( file, "Parameters", "Omega0" );
    h.OmegaLambda = smoothAttribute( file, "Parameters", "OmegaLambda" );
    if ( not ( h.HubbleParam > 0. ) ) h.HubbleParam = smoothAttribute( file, "Parameters", "HubbleParam" );
}

// the file's lengths in a Mpc (in a Mpc/h, where they carry the h): SWIFT says it, others count in Mpc or kpc, whichever
// '--mpc-unit' is near
double smoothPerMpc(std::string const &file, bool const swift, double const mpcUnit)
{
    if ( double const cm = swift ? smoothAttribute( file, "Units", "Unit length in cgs (U_L)" ) : 0.; cm > 0. ) return 3.08567758e24 / cm;
    for (double const per : { 1., 1000. })
        if ( mpcUnit > per / 3. and mpcUnit < per * 3. ) return per;
    return mpcUnit;
}

} // namespace

// True: 'userOptions' holds the box, the mean density, the number of sites (psPresetN) and the sheet on them (psLatticeSites;
// left empty for '--auto-tune-report', which reads the headers alone).
bool readSmoothSites(User_options *userOptions)
{
    User_options &u = *userOptions;
    if ( u.psElements != "smooth" ) return false;
    auto const refuse = [](std::string const &why) { throwError( "'--ps-elements smooth' " + why ); };
    if ( u.inputFileType != 105 ) refuse( "reads HDF5 snapshots ('--input-format 105')." );
    if ( u.regionOn or u.poisson != 0 or u.randomSample >= Real(0.) or u.transformToRedshiftSpaceOn or u.interlace or u.redshiftConeOn
         or not u.scalarDataset.empty() )
        refuse( "takes a snapshot's whole box as it is: no region, redshift space or cone, interlacing, scalar, or a part of the particles." );
    if ( not u.readParticleData[0] or not u.readParticleData[2] ) refuse( "needs the particles' positions and velocities." );
    Gadget_header header{};
    std::vector<SnapshotSegment> segs;
    if ( not snapshotSegments( u.inputFilename, u, header, segs ) or segs.empty() )
        refuse( "reads HDF5 snapshots, and '" + u.inputFilename + "' holds no particles of the chosen kind in that format." );
    {
        H5Handle const f( H5Fopen( segs[0].file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT ), H5Fclose );
        if ( f.id >= 0 and H5Lexists( f.id, "Zoom", H5P_DEFAULT ) > 0 ) refuse( "does not take a zoom simulation: its particles have several sizes." );
    }
    for (auto const &s : segs)
        if ( s.group != segs[0].group )
            refuse( "takes one kind of particle: choose it with the third value of '--input-format' ('105 7 2': the dark matter)." );

    MESSAGE::Message message( u.verboseLevel ), brief( MESSAGE::brief( u.verboseLevel ) );    // (brief: in the short log too)
    auto const t0 = std::chrono::steady_clock::now();
    auto seconds = [&]() { return std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count(); };
    size_t N = 0;
    for (auto const &s : segs) N += size_t( s.rows );
    if ( N < 512 or N > size_t( std::numeric_limits<uint32_t>::max() ) ) refuse( "takes 512 to 4.29 billion particles." );
    gadgetHeaderDefaults( &header, userOptions, message );
    smoothCosmology( segs[0].file, header );
    if ( u.MpcValue != Real(1.) )
        for (size_t i = 0; i < u.boxCoordinates.size(); ++i) u.boxCoordinates[i] /= u.MpcValue;
    double lo[3], L = 0.;
    for (int d = 0; d < 3; ++d)
    {
        lo[d] = double( u.boxCoordinates[2*d] );
        double const len = double( u.boxCoordinates[2*d+1] ) - lo[d];
        if ( d > 0 and std::fabs( len - L ) > 1e-6 * L ) refuse( "needs a cubic box." );
        L = std::max( L, len );
    }
    size_t const n = smoothSheet::sitesPerAxis( N, u.psSmoothSites ), sites = n * n * n;
    smoothSheet::Plan const cut = smoothSheet::plan( N );
    u.psPresetN = sites;
    u.psSiteBytes = 24.;
    u.psReadPeak = 36. * double( N ) + 24. * double( sites ) + cut.blockBytes;
    u.psParticlesDeferred = true;
    LatticeMasses const masses = latticeMasses( u, segs, size_t( 1 ) << 24 );
    if ( masses.most > masses.least * ( 1. + 1e-4 ) )
        refuse( "needs particles of one mass: these are from " + std::to_string( masses.least ) + " to " + std::to_string( masses.most )
                + " (in the snapshot's unit)." );
    if ( u.averageDensity < Real(0.) ) latticeMeanDensity( u, masses.total, message );
    if ( u.autoTuneReport ) return true;
    // more than the machine holds, the solver or the deposit after it: said before the hour's work, with what would fit
    if ( u.gridSize.size() == NO_DIM )
    {
        double const ram = autoTunePhysicalRAM();
        auto const need = [&](double const s)
        {
            User_options t = u;
            double const k = double( smoothSheet::sitesPerAxis( N, s ) );
            t.psReadPeak = 36. * double( N ) + 24. * k * k * k + cut.blockBytes;
            if ( t.psWindowOn ) t.computePsWindow();
            return psLatticePlan( t, k * k * k, 24., false ).peak();
        };
        if ( double const all = need( u.psSmoothSites ); all > 0.9 * ram )
        {
            double fits = u.psSmoothSites;
            while ( fits > 1. and need( fits ) > 0.7 * ram ) fits = std::max( 1., fits - 0.25 );
            std::ostringstream why;
            why << "takes about " << all / gb::kMemory << " GB for these particles and this grid, and the machine has " << ram / gb::kMemory << " GB.";
            if ( fits < u.psSmoothSites and need( fits ) < 0.9 * ram ) why << " '--ps-smooth-sites " << fits << "' takes less.";
            else if ( u.psReadPeak < 0.9 * ram ) why << " A smaller '--grid', fewer fields or '--scratch-dir' takes less.";
            refuse( why.str() );
        }
    }

    // the initial conditions
    bool const fromFile = not u.lagrangianInputFilename.empty();
    if ( not fromFile and not snapshotHas( segs, "InitialCoordinates" ) ) noInitialPositions( u );
    Gadget_header startHeader{};
    std::vector<SnapshotSegment> start;
    if ( fromFile )
    {
        if ( not snapshotSegments( u.lagrangianInputFilename, u, startHeader, start ) )
            refuse( "reads the initial conditions ('--ps-lagrangian-input') in HDF5, which '" + u.lagrangianInputFilename + "' is not." );
        size_t count = 0;
        for (auto const &s : start) count += size_t( s.rows );
        if ( count != N )
            throwError( "Particle count mismatch: main file has ", N, " particles, Lagrangian file has ", count, "." );
        if ( not u.userGivenBoxCoordinates and startHeader.BoxSize > 0. and header.BoxSize > 0.
             and std::fabs( startHeader.BoxSize - header.BoxSize ) > 1e-4 * header.BoxSize )
        {
            std::ostringstream why;
            why << "The initial conditions '" << u.lagrangianInputFilename << "' have a box of " << startHeader.BoxSize << " and the snapshot one of "
                << header.BoxSize << ": both must be in the same unit.";
            throwError( why.str() );
        }
        smoothCosmology( start[0].file, startHeader );
    }
    brief << "Reading " << MESSAGE::cMagenta() << N << MESSAGE::cReset() << " particles from '" << MESSAGE::cBlue() << u.inputFilename
          << MESSAGE::cReset() << "' for the smooth sheet, on " << n << "^3 sites...\n" << MESSAGE::Flush;

    // what takes the first displacement out: Mpc a unit of the file's velocity, 0 where nothing does
    double const unit = double( PosReal( u.MpcValue ) );
    double undo = 0., aStart = 0.;
    if ( fromFile and not snapshotHas( start, "LatticeCoordinates" ) and not u.psStartsAsGiven )
    {
        aStart = startHeader.time > 0. and startHeader.time < 1. ? startHeader.time : startHeader.redshift > 0. ? 1. / ( 1. + startHeader.redshift ) : 0.;
        double const om = startHeader.Omega0 > 0. ? startHeader.Omega0 : header.Omega0, ol = startHeader.Omega0 > 0. ? startHeader.OmegaLambda : header.OmegaLambda;
        double const h = startHeader.HubbleParam > 0. ? startHeader.HubbleParam : header.HubbleParam;
        bool const swift = start[0].swift, hfree = swift or smoothAttribute( start[0].file, "Header", "HFreeUnits" ) > 0.;
        if ( not ( aStart > 0. ) or not ( om > 0. ) or ( hfree and not ( h > 0. ) ) or not snapshotHas( start, "Velocities" ) )
        {
            MESSAGE::Warning warning( u.verboseLevel );
            warning << "The initial conditions '" << u.lagrangianInputFilename << "' lack the velocities, the time or the cosmology that "
                    << "take their own displacement out: the positions are used as they are, and the density contrast misses its "
                    << "first part (6 to 8 per cent of a void's density for TNG at z = 0).\n" << MESSAGE::EndWarning;
        }
        else
        {
            // (Gadget's velocities are v / sqrt(a), SWIFT's a dx/dt; the displacement in Mpc/h with H = 100 E, else in Mpc, then
            // in the file's unit and that in '--mpc-unit')
            double const omegaA = om / ( aStart * aStart * aStart ), E2 = omegaA + ( 1. - om - ol ) / ( aStart * aStart ) + ol;
            double const f = std::pow( omegaA / E2, 0.55 );
            undo = ( swift ? 1. : std::sqrt( aStart ) ) / ( aStart * 100. * std::sqrt( E2 ) * f ) / ( hfree ? h : 1. )
                   * smoothPerMpc( start[0].file, swift, unit ) / unit;
        }
    }

    auto P = std::make_unique<smoothSheet::Particles>();
    P->q.resize( 3 * N ); P->disp.resize( 3 * N ); P->vel.resize( 3 * N );
    SmoothSlots slots;
    if ( fromFile ) slots.load( start, N );
    // a position as the fraction of the box, times 2^32
    auto fixed = [](double const share) { return uint32_t( uint64_t( ( share - std::floor( share ) ) * 4294967296. + 0.5 ) ); };
    long const cells = std::max( 4l, std::lround( std::cbrt( double( N ) ) / 16. ) );
    std::unique_ptr<SmoothContrast> before, after;
    long long bad = 0, twice = 0;
    if ( fromFile )
    {
        std::vector<SnapshotReader::Column> column = { { { "ParticleIDs" }, 0, H5T_NATIVE_UINT64 },
                                                       { { "LatticeCoordinates", "Coordinates" }, 3, H5T_NATIVE_DOUBLE } };
        if ( undo > 0. )
        {
            column.push_back( { { "Velocities" }, 3, H5T_NATIVE_FLOAT } );
            before = std::make_unique<SmoothContrast>( cells );
            after = std::make_unique<SmoothContrast>( cells );
        }
        SmoothSeen seen( N );
        double sum2 = 0.;
        SnapshotReader in( start, column );
        while ( SnapshotReader::Block const *b = in.next() )
        {
            uint64_t const *const id = b->col<uint64_t>( 0 );
            double const *const x = b->col<double>( 1 );
            float const *const v = undo > 0. ? b->col<float>( 2 ) : nullptr;
            #pragma omp parallel for schedule(static) reduction(+:bad, twice, sum2)
            for (std::ptrdiff_t ii = 0; ii < std::ptrdiff_t( b->n ); ++ii)
            {
                size_t const i = size_t( ii ), s = slots.of( id[i] );
                if ( not seen.first( s ) ) { ++twice; continue; }
                uint32_t was[3];
                bool finite = true;
                for (int d = 0; d < 3; ++d)
                {
                    double const y = x[3*i + size_t( d )] / unit - lo[d], move = v ? undo * double( v[3*i + size_t( d )] ) : 0.;
                    if ( not std::isfinite( y + move ) ) { finite = false; break; }
                    uint32_t const q = fixed( ( y - move ) / L );
                    P->q[3*s + size_t( d )] = q;
                    sum2 += move * move;
                    was[d] = fixed( y / L );
                }
                if ( not finite ) { ++bad; continue; }
                if ( not v ) continue;
                before->add( was );
                after->add( &P->q[3*s] );
            }
        }
        in.stop();
        nonFinitePositions( bad, N, "Lagrangian (initial) position", u.lagrangianInputFilename );
        if ( twice > 0 )
            throwError( twice, " particle(s) of the Lagrangian file '", u.lagrangianInputFilename, "' repeat an ID another one has." );
        if ( undo > 0. )
        {
            // the contrast the positions had, and the part of it that the displacement took away: how many times that part would
            // take all of it (1 where the velocities are right), and how well the cells tell
            std::vector<double> const had = before->of( N ), left = after->of( N );
            double both = 0., taken = 0., rest = 0.;
            for (size_t i = 0; i < had.size(); ++i) { both += had[i] * ( had[i] - left[i] ); taken += ( had[i] - left[i] ) * ( had[i] - left[i] ); }
            double const times = taken > 0. ? both / taken : 1., spacings = std::sqrt( sum2 / ( 3. * double( N ) ) ) / L * std::cbrt( double( N ) );
            for (size_t i = 0; i < had.size(); ++i) rest += std::pow( had[i] - times * ( had[i] - left[i] ), 2. );
            double const error = taken > 0. ? std::sqrt( rest / taken / double( had.size() ) ) : 0.;
            brief << "\t the starting positions: those at z = " << 1. / aStart - 1. << " less the displacement their velocities give, "
                    << spacings << " spacings rms per axis; the density contrast on cells of " << std::cbrt( double( N ) ) / double( cells )
                    << " spacings goes from " << 100. * smoothRms( had ) << "% to " << 100. * smoothRms( left ) << "%\n" << MESSAGE::Flush;
            if ( std::fabs( times - 1. ) > 0.25 + 6. * error )
                throwError( "The velocities of the initial conditions '", u.lagrangianInputFilename, "' do not belong to their positions: "
                            "the density of those positions asks for ", times, " times the displacement that the velocities give. Are "
                            "the lengths in the unit '--mpc-unit' says, the velocities in km/s (Gadget's over the root of the scale factor)? "
                            "'--ps-starts-as-given' takes the positions as they are." );
        }
        else
            brief << "\t the starting positions: those of '" << u.lagrangianInputFilename << "', as they are\n" << MESSAGE::Flush;
        message << "\t " << N << " starting positions after " << seconds() << " s\n" << MESSAGE::Flush;
    }
    else
        brief << "\t the starting positions: the snapshot's 'InitialCoordinates', as they are\n" << MESSAGE::Flush;

    // the snapshot: how far each has come, and its velocity
    long long lost = 0;
    {
        std::vector<SnapshotReader::Column> column = { { { "Coordinates" }, 3, H5T_NATIVE_DOUBLE }, { { "Velocities" }, 3, H5T_NATIVE_FLOAT } };
        if ( fromFile ) column.push_back( { { "ParticleIDs" }, 0, H5T_NATIVE_UINT64 } );
        else            column.push_back( { { "InitialCoordinates" }, 3, H5T_NATIVE_DOUBLE } );
        SmoothSeen seen( N );
        SnapshotReader in( segs, column );
        while ( SnapshotReader::Block const *b = in.next() )
        {
            double const *const x = b->col<double>( 0 );
            float const *const v = b->col<float>( 1 );
            uint64_t const *const id = fromFile ? b->col<uint64_t>( 2 ) : nullptr;
            double const *const x0 = fromFile ? nullptr : b->col<double>( 2 );
            float const vf = b->seg->swift and b->seg->time > 0. ? float( 1. / std::sqrt( b->seg->time ) ) : 1.f;
            #pragma omp parallel for schedule(static) reduction(+:bad, twice, lost)
            for (std::ptrdiff_t ii = 0; ii < std::ptrdiff_t( b->n ); ++ii)
            {
                size_t const i = size_t( ii ), s = id ? slots.of( id[i] ) : b->at + i;
                if ( s == SmoothSlots::kNone ) { ++lost; continue; }
                if ( not seen.first( s ) ) { ++twice; continue; }
                for (int d = 0; d < 3; ++d)
                {
                    size_t const k = 3*s + size_t( d ), r = 3*i + size_t( d );
                    if ( x0 ) P->q[k] = fixed( ( x0[r] / unit - lo[d] ) / L );
                    double y = x[r] / unit - lo[d] - double( P->q[k] ) / 4294967296. * L;
                    if ( not std::isfinite( y ) or not std::isfinite( v[r] ) ) { ++bad; break; }
                    y -= L * std::round( y / L );
                    P->disp[k] = float( y );
                    P->vel[k] = v[r] * vf;
                }
            }
        }
        in.stop();
    }
    slots = SmoothSlots();   // (IDs with gaps: 8 bytes a particle less while the solver runs)
    nonFinitePositions( bad, N, "position or velocity", u.inputFilename );
    if ( lost > 0 ) throwError( lost, " particle ID(s) from main file not found in Lagrangian file." );
    if ( twice > 0 ) throwError( twice, " particle(s) of '", u.inputFilename, "' repeat an ID another one has." );
    {   // (the sites all weigh the same, so the starts must fill the box, every 4 spacings of it: a glass, a lattice, even a
        // random start does; a part of a simulation's particles, or a box without a zoom's fine ones, does not)
        long const c = std::min( 128l, std::max( 4l, std::lround( std::cbrt( double( N ) ) / 4. ) ) );
        SmoothContrast fill( c );
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N; ++i) fill.add( &P->q[3*i] );
        std::vector<double> const uneven = fill.of( N );
        if ( smoothRms( uneven ) > std::max( 0.2, 3. / std::sqrt( double( N ) / double( c * c * c ) ) )
             or *std::min_element( uneven.begin(), uneven.end() ) < -0.9 )
            refuse( "needs starting positions that fill the box evenly, and these leave places empty. Are they a part of the "
                    "simulation's particles?" );
    }
    double const apart = smoothUnwrap( *P, L );
    if ( apart > 0.45 * L )
        refuse( "cannot tell which way a particle went: one lies " + std::to_string( apart ) + " Mpc from where its neighbours went, near "
                "half the box of " + std::to_string( L ) + " Mpc. Are the initial conditions this simulation's?" );
    double sum2 = 0., most = 0.;
    #pragma omp parallel for schedule(static) reduction(+:sum2) reduction(max:most)
    for (size_t k = 0; k < 3 * N; ++k) { double const y = double( P->disp[k] ); sum2 += y * y; most = std::max( most, std::fabs( y ) ); }
    message << "\t the particles have moved " << std::sqrt( sum2 / ( 3. * double( N ) ) ) << " Mpc rms per axis, " << most
            << " at most (read after " << seconds() << " s)\n" << MESSAGE::Flush;

    // the fields through them
    auto out = std::make_shared<PSLatticeSites>();
    out->N = sites;
    out->moved = true;
    runProgressSetPredicted( u.psReadPeak );
    double const from = seconds();
    message << "\t the smoothest displacement and velocity through them: " << cut.blocks * cut.blocks * cut.blocks << " block"
            << ( cut.blocks > 1 ? "s" : "" ) << " of " << cut.blockMesh << "^3 nodes, about " << u.psReadPeak / gb::kMemory << " GB\n" << MESSAGE::Flush;
    int said = 0;
    double lastSaid = from;                          // (the short log: every minute, as the deposit after it)
    MESSAGE::Message shorter( MESSAGE::shortOnly( u.verboseLevel ) );
    smoothSheet::Report const report = smoothSheet::solve( *P, n, out->pos, out->vel, [&](int const done, int const total) {
        double const spent = seconds() - from, eta = spent * double( total - done ) / double( done );
        runProgressPhase( "smooth sheet", done, total, eta );
        bool const minute = seconds() - lastSaid >= 60., eighth = done * 8 / total != said;
        said = done * 8 / total;
        if ( minute ) lastSaid = seconds();
        if ( minute ) shorter << "\t the smooth sheet: " << 100 * done / total << "% after " << spent << " s\n" << MESSAGE::Flush;
        if ( eighth ) message << "\t the smooth sheet: " << 100 * done / total << "% after " << spent << " s\n" << MESSAGE::Flush;
    } );
    if ( not report.converged )
    {
        MESSAGE::Warning warning( u.verboseLevel );
        warning << "The smooth sheet still changed after " << report.rounds << " rounds: up to " << 100. * report.residual << "% of the "
                << "scatter between neighbouring particles is left out.\n" << MESSAGE::EndWarning;
    }
    message << "\t the smooth sheet took " << seconds() - from << " s, at most " << report.rounds << " rounds a field\n" << MESSAGE::Flush;
    u.psLatticeSites = out;
    return true;
}

#else

// (only the 3-D PS-DTFE program, built with HDF5, makes the smooth sheet)
bool readSmoothSites(User_options *) { return false; }

#endif
