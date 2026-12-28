/* The particle store of standard DTFE (std_particle_store.h): opened from the snapshot and written (stdOpenParticleStore), read back a group
   of layers at a time (read). Part of input_output.cc. */

#if !defined(PHASE_SPACE) && NO_DIM==3

#ifdef HDF5

#include "../output_planes.h"
#include "../output_plan.h"
#include "../std_particle_store.h"
#include "store_files.h"

StdParticleStore::~StdParticleStore() { if ( fd >= 0 ) ::close( fd ); }

void StdParticleStore::read(size_t const group, char *records) const
{
    for (std::vector<uint64_t> const &b : pieces)
    {
        size_t const n = size_t( b[group + 1] - b[group] );
        errno = 0;                                   // (a file that ends too early sets none)
        if ( not particlestore::readAt( fd, records, n, b[group] ) )
            throw stdSweep::SourceLost{ "The particle store cannot read its particles back from '" + dir + "': " + ( errno ? std::strerror( errno ) : "the file is too short" ) + "." };
        records += n;
    }
}

// why a run cannot keep its particles on disk ("": it can)
static std::string stdStoreRefusal(User_options const &u)
{
    if ( not u.sweepOptions() ) return "only an Exact run over a whole periodic box, in one sweep on the CPU, works on a part of them at a time";
    if ( u.inputFileType != 105 ) return "the input is no Gadget HDF5 snapshot";
    if ( u.interlace ) return "'--interlace' takes the particles twice";
    if ( u.transformToRedshiftSpaceOn ) return "the particles are changed after they are read";
    if ( not snapshotStraight( u ) ) return "it holds no scalar field";
    return "";
}

bool stdOpenParticleStore(User_options *userOptions)
{
    std::string const &mode = userOptions->psParticleStoreMode;
    if ( mode == "off" ) return false;
    bool const named = mode != "auto";
    std::string const label = std::string( MESSAGE::cBold() ) + "DTFE:" + MESSAGE::cReset() + " particle store: ";
    MESSAGE::Message shortLog( MESSAGE::brief( userOptions->verboseLevel ) );
    // (what the user asked for and does not get belongs in the short log)
    auto const refused = [&](std::string const &why)
    {
        if ( named ) shortLog << label << "not used, the particles are read into memory: " << why << ".\n" << MESSAGE::Flush;
        return false;
    };
    if ( std::string const why = stdStoreRefusal( *userOptions ); not why.empty() ) return refused( why );

    // the headers, on a copy: a run the store does not take is left as it was
    User_options u = *userOptions;
    u.verboseLevel = 0;
    Gadget_header header;
    std::vector<SnapshotSegment> segs;
    if ( not snapshotSegments( u.inputFilename, u, header, segs ) or segs.empty() ) return refused( "the input is no HDF5 file with the species asked for" );
    size_t N = 0;
    HDF5_gadgetCounts( u.inputFilename, &u, &header, &N );
    HDF5_checkGadgetSelection( &u, N );
    if ( u.MpcValue != Real(1.) )
        for (size_t i = 0; i < u.boxCoordinates.size(); ++i) u.boxCoordinates[i] /= u.MpcValue;

    auto const store = std::make_shared<StdParticleStore>();
    StdParticleStore &S = *store;
#ifdef VELOCITY
    S.velocities = u.readParticleData[2] and u.needsVelocities();
#endif
    if ( u.readParticleData[1] )
    {
        for (SnapshotSegment const &s : segs) S.weights = S.weights or s.mass == 0. or Real( s.mass ) != Real( segs[0].mass );
        if ( not S.weights ) S.weight = float( segs[0].mass );
    }
    size_t const record = S.record();
    StdMemoryPlan plan;
    if ( not stdMemoryPlan( u, N, record, plan ) or not ( S.weight > 0.f ) ) return refused( "a sweep takes 10^4 to 2^32 particles with a mass, in a box that is not thin" );
    // (over the budget from the disk too: only where partitions would be so as well, and by more)
    bool const passes = plan.inMemory > plan.budget, slow = not passes and plan.gain > 1.1;
    if ( not named and not slow and not ( passes and ( plan.onDisk <= plan.budget or ( plan.partitions > plan.budget and plan.onDisk < plan.partitions ) ) ) ) return false;

    // the folder: the one named, else '--scratch-dir', the output's folder or $TMPDIR, the first with room beside the output files
    double const bytes = double( N ) * double( record );
    std::vector<particlestore::Claim> claims;
    double outputs = 0.;
    {
        User_options run = u;
        run.autoTuneReport = false;                  // (the run that is reported on: a report writes none)
        for (OutputPlanFile const &f : outputPlan( run )) outputs += double( f.bytes );
    }
    if ( not u.outputFilename.empty() ) claims.push_back( { outputStageDirOf( u.outputFilename ), outputs, true } );
    std::vector<std::string> folders;
    if ( named ) folders.push_back( mode );
    else
    {
        if ( not u.scratchDir.empty() ) folders.push_back( u.scratchDir );
        if ( not u.outputFilename.empty() ) folders.push_back( outputStageDirOf( u.outputFilename ) );
        folders.push_back( "" );   // $TMPDIR or /tmp (not a tmpfs, which is memory)
    }
    std::string tried, dir;
    for (std::string const &f : folders)
    {
        std::string why;
        std::string const at = PSMergeSpill::folder( f, why );
        if ( why.empty() and ( at.find( "Mobile Documents" ) != std::string::npos or at.find( "com~apple~CloudDocs" ) != std::string::npos ) )
            why = "'" + at + "' is in iCloud Drive";
        if ( why.empty() )
        {
            double const r = particlestore::room( at, claims, false );
            if ( r >= bytes ) { dir = at; break; }
            why = "'" + at + "' has " + particlestore::gb( r ) + " to spare";
        }
        tried += ( tried.empty() ? "" : "; " ) + why;
    }
    bool const capped = bytes > particlestore::mostBytes();
    if ( dir.empty() or capped )
    {
        std::string const need = capped ? "LAMINA_PARTICLE_STORE_GB allows the particle store " + particlestore::gb( particlestore::mostBytes() ) + ", where it needs "
              + particlestore::gb( bytes ) : "the particle store needs a folder with " + particlestore::gb( bytes ) + " beyond the "
              + particlestore::gb( particlestore::keepFree() ) + " it leaves free (LAMINA_PARTICLE_STORE_KEEP_GB): " + tried;
        if ( named ) throwError( "'--particle-store': " + need + "." );
        if ( slow ) return false;
        MESSAGE::Warning warning( userOptions->verboseLevel );
        warning << "The run with its list of " << N << " particles in memory would peak at ~" << particlestore::ram( plan.inMemory ) << ", above the budget of "
                << particlestore::ram( plan.budget ) << ", and " << need << ". The particles are read into memory after all: expect swapping. "
                << ( capped ? "A larger setting keeps them on disk." : "'--particle-store DIR' names another folder." ) << MESSAGE::EndWarning;
        return false;
    }

    double side[3], from[3];
    for (int d = 0; d < 3; ++d)
    {
        from[d] = double( u.boxCoordinates.coords[2*d] );
        side[d] = double( u.boxCoordinates.coords[2*d+1] ) - from[d];
    }
    auto const adopt = [&]()       // the options as the general reader leaves them
    {
        HDF5_checkGadgetSelection( userOptions, N );   // (its warnings)
        userOptions->boxCoordinates = u.boxCoordinates;
        userOptions->hubbleParam = u.hubbleParam;
        userOptions->scaleFactor = u.scaleFactor;
        userOptions->averageDensity = u.averageDensity;
        userOptions->averageDensityExact = u.averageDensityExact;
        userOptions->psPresetN = N;
        userOptions->psParticlesDeferred = true;
        userOptions->stdParticleStore = store;
        return true;
    };
    if ( u.autoTuneReport )        // (planned only: no pass)
    {
        if ( u.averageDensity < Real(0.) ) u.averageDensity = Real(1.);
        userOptions->tunePlanOnly = true;
        return adopt();
    }

    // the pass over the snapshot
    auto const t0 = std::chrono::steady_clock::now();
    stdSweep::Cells const cells( from, side, double( N ) );
    S.start.assign( cells.count() + 1, 0u );
    for (long l = 0; l < cells.n[0]; l += stdSweep::groupLayers) S.layers.push_back( l );
    S.layers.push_back( cells.n[0] );
    size_t const groups = S.layers.size() - 1, inGroup = size_t( stdSweep::groupLayers ) * cells.layer();
    S.dir = dir;
    S.fd = particlestore::makeFile( dir );
    shortLog << label << "the list of " << N << " particles (" << particlestore::gb( bytes ) << ") stays on disk, in '" << dir << "'"       // (the app reads the count)
             << ( named ? std::string() : slow ? ": with it in memory the budget of " + particlestore::ram( plan.budget ) + " would hold fewer threads or planes"
                  : ": with it in memory the run would peak at ~" + particlestore::ram( plan.inMemory ) + ", above the budget of "
                  + particlestore::ram( plan.budget ) + " ('--particle-store off' reads it all the same)" ) << ".\n" << MESSAGE::Flush;
    auto const giveUp = [&](std::string const &why)
    {
        MESSAGE::Warning warning( userOptions->verboseLevel );
        warning << "The particle store was given up: " << why << ". The particles are read into memory after all: expect swapping." << MESSAGE::EndWarning;
        return false;
    };
    // (a folder that the user named: the run ends, as with one that has no room to begin with)
    auto const diskFails = [&](std::string const &why)
    {
        if ( named ) throwError( "'--particle-store': " + why + "." );
        return giveUp( why );
    };
    if ( particlestore::preallocate( S.fd, 0., bytes ) == particlestore::Taken::full ) return diskFails( "'" + dir + "' is full" );

    SnapshotColumns c;
    c.pos = c.add( { "Coordinates" }, 3, h5PosReal() );
    if ( S.weights ) c.addMasses();
    if ( S.velocities ) c.vel = c.add( { "Velocities" }, 3, h5Real() );
    MESSAGE::Message message( userOptions->verboseLevel );
    size_t const wide = record / sizeof(float), T = size_t( std::max( 1, dtfeOmpMax() ) );
    PosReal const unit = PosReal( u.MpcValue );
    bool const scale = u.MpcValue != Real(1.), oneMass = not S.weights;
    struct Part { std::vector<uint64_t> to; double vmax = 0., fastest = 0.; long long badPos = 0; bool good = true; };
    std::vector<Part> part( T );
    std::vector<float> list, sorted, written;
    std::vector<uint32_t> cell;
    uint64_t at = 0;
    double totalMass = 0.;
    long long badPos = 0;
    bool good = true;
    std::future<int> writing;      // (its errno, 0: written)
    std::string bad;
    {
        SnapshotReader in( segs, c.list );
        std::string open;
        while ( SnapshotReader::Block const *const b = in.next() )
        {
            if ( b->seg->file != open )
            {
                open = b->seg->file;
                message << "Reading GADGET snapshot file '" << MESSAGE::cBlue() << open << MESSAGE::cReset() << "' ...\n" << MESSAGE::Flush;
            }
            size_t const m = b->n;
            PosReal const *const x = b->col<PosReal>( size_t( c.pos ) );
            Real const *const v = c.vel >= 0 ? b->col<Real>( size_t( c.vel ) ) : nullptr;
            Real const *const w = c.mass >= 0 and b->has( size_t( c.mass ) ) ? b->col<Real>( size_t( c.mass ) ) : nullptr;
            Real const f = v ? b->seg->velocityFactor() : Real(1.), mass = Real( b->seg->mass );
            list.resize( m * wide );
            sorted.resize( m * wide );
            cell.resize( m );
            // each thread its stretch of the block: the records, their cells, how many a group has; then each to its place, so that a group
            // keeps the snapshot's order
            auto const threads = [&](auto const &work)
            {
                parallelRanges( T, int( T ), [&](size_t const a, size_t const e) { for (size_t t = a; t < e; ++t) work( part[t], m * t / T, m * ( t + 1 ) / T ); } );
            };
            threads( [&](Part &P, size_t const a, size_t const e)
            {
                P.to.assign( groups, 0 );
                P.badPos = 0;
                for (size_t i = a; i < e; ++i)
                {
                    float *const r = &list[i * wide];
                    double s = 0.;
                    for (int d = 0; d < 3; ++d)
                    {
                        PosReal y = x[3 * i + size_t( d )];
                        P.badPos += std::isfinite( y ) ? 0 : 1;
                        if ( scale ) y /= unit;
                        r[d] = float( y );
                        double const g = double( r[d] ) - cells.lo[d];
                        P.good = P.good and g >= -side[d] and g <= 2. * side[d];
                        if ( not v ) continue;
                        r[3 + d] = f != Real(1.) ? v[3 * i + size_t( d )] * f : v[3 * i + size_t( d )];
                        double const l = std::fabs( double( r[3 + d] ) );
                        P.vmax = std::max( P.vmax, l );
                        s += l;
                    }
                    P.fastest = std::max( P.fastest, s );
                    P.good = P.good and std::isfinite( s );
                    if ( oneMass ) continue;
                    float const q = r[wide - 1] = w ? w[i] : mass;
                    P.good = P.good and q > 0.f and std::isfinite( q );
                }
                if ( not P.good ) return;
                cells.of( reinterpret_cast<char const *>( &list[a * wide] ), record, e - a, &cell[a] );
                for (size_t i = a; i < e; ++i)
                {
                    ++P.to[cell[i] / inGroup];
                    __atomic_fetch_add( &S.start[size_t( cell[i] ) + 1], 1u, __ATOMIC_RELAXED );
                }
            } );
            for (Part const &P : part) { good = good and P.good; badPos += P.badPos; }
            if ( badPos > 0 ) continue;                      // (all of them are counted for the message)
            if ( not good ) break;
            std::vector<uint64_t> piece( groups + 1 );
            uint64_t to = 0;
            for (size_t g = 0; g < groups; ++g)
            {
                piece[g] = at + to * record;
                for (Part &P : part) { uint64_t const k = P.to[g]; P.to[g] = to; to += k; }
            }
            piece[groups] = at + to * record;
            S.pieces.push_back( std::move( piece ) );
            threads( [&](Part &P, size_t const a, size_t const e)
            {
                for (size_t i = a; i < e; ++i) std::memcpy( &sorted[P.to[cell[i] / inGroup]++ * wide], &list[i * wide], record );
            } );
            // (in the snapshot's order, as ParticleFacts sums the list)
            if ( not oneMass )
                for (size_t i = 0; i < m; ++i) totalMass += double( list[i * wide + wide - 1] );
            if ( int const e = writing.valid() ? writing.get() : 0 ) { bad = std::strerror( e ); break; }
            written.swap( sorted );
            writing = std::async( std::launch::async, [&S, &written, at]()
            {
                bool const ok = particlestore::writeAt( S.fd, reinterpret_cast<char const *>( written.data() ), written.size() * sizeof(float), at );
                return ok ? 0 : errno ? errno : EIO;
            } );
            at += uint64_t( m ) * record;
        }
        if ( int const e = writing.valid() ? writing.get() : 0 ) bad = std::strerror( e );
        in.stop();
    }
    nonFinitePositions( badPos, N, "position", u.inputFilename );
    if ( not bad.empty() ) return diskFails( "a write to '" + dir + "' failed: " + bad );
    if ( not good ) return giveUp( "a particle without mass, outside the box or with a velocity that is no number is not for a sweep" );
    if ( at != uint64_t( N ) * record ) return giveUp( "the snapshot holds another number of particles than its header" );
    for (size_t k = 0; k < cells.count(); ++k) S.start[k + 1] += S.start[k];
    S.facts.n = N;
    S.facts.totalMass = S.mass = oneMass ? sumOfEqual( double( S.weight ), N ) : totalMass;
    for (Part const &P : part) { S.facts.vmax = std::max( S.facts.vmax, P.vmax ); S.fastest = std::max( S.fastest, P.fastest ); }
    char rate[96];
    double const sec = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
    std::snprintf( rate, sizeof rate, "%.3g s, %.3g million particles a second", sec, double( N ) / 1e6 / std::max( sec, 1e-9 ) );
    message << label << "read and written in " << rate << ".\n" << MESSAGE::Flush;
    return adopt();
}

#else
StdParticleStore::~StdParticleStore() {}
void StdParticleStore::read(size_t, char *) const {}
bool stdOpenParticleStore(User_options *) { return false; }
#endif

#endif
