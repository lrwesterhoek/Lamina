/* The particle store of standard DTFE (std_particle_store.h): opened from the snapshot and written (stdOpenParticleStore), read back a group
   of layers at a time (read). Part of input_output.cc. */

#if !defined(PHASE_SPACE) && NO_DIM==3

#ifdef HDF5

#include "../output_planes.h"
#include "../output_plan.h"
#include "../std_particle_store.h"
#include "store_files.h"

#include <array>
#include <atomic>

StdParticleStore::~StdParticleStore() { if ( fd >= 0 ) ::close( fd ); }

void StdParticleStore::read(size_t const group, char *records) const
{
    for (std::vector<uint64_t> const &b : pieces)
    {
        size_t const n = size_t( b[group + 1] - b[group] );
        if ( inMemory )
        {
            std::memcpy( records, held.data() + b[group], n );
            records += n;
            continue;
        }
        errno = 0;                                   // (a file that ends too early sets none)
        if ( not particlestore::readAt( fd, records, n, b[group] ) )
            throw stdSweep::SourceLost{ "The particles cannot be read back from the particle store in '" + dir + "' (" + ( errno ? std::strerror( errno ) : "its file is too short" )
                                        + "): start the run again, with '--particle-store' in a folder of another disk." };
        records += n;
    }
}

// why a run cannot keep its particles on disk ("": it can)
static std::string stdStoreRefusal(User_options const &u)
{
    if ( not u.sweepRefuses().empty() ) return "only an Exact run in one sweep on the CPU works on a part of them at a time";
    if ( u.poisson != 0 ) return "the particles are drawn, not read";
    if ( u.randomSample >= Real(0.) ) return "'--particle-fraction' draws from the list in memory";
    if ( u.inputFileType != 105 ) return "the input is no Gadget HDF5 snapshot";
    if ( u.interlace ) return "'--interlace' takes the particles twice";
    if ( not snapshotStraight( u ) ) return "it holds no scalar field";
    return "";
}

// The particles near a part of the box, from a first pass over the positions: which cells' (stdSweep::near), and among which rows of the
// snapshot they are, by so many together. For each of these it holds in which of 8^3 blocks of the box its particles lie
class NearRegion
{
public:
    stdSweep::Near near;
    size_t kept = 0;                    // how many they are
    double mass = 0.;                   // ... of all particles, where they have their own

    NearRegion(size_t const n, stdSweep::Cells const &c) : cells( c ), blocks( ( n + together - 1 ) / together ) {}

    // "", or what is wrong with a particle
    std::string read(User_options const &u, std::vector<SnapshotSegment> const &segs, stdSweep::Input const &box, bool const weights, float const weight)
    {
        SnapshotColumns c;
        c.pos = c.add( { "Coordinates" }, 3, h5PosReal() );
        if ( weights ) c.addMasses();
        SnapshotReader in( segs, c.list );
        PosReal const unit = PosReal( u.MpcValue );
        std::vector<uint32_t> start( cells.count() + 1, 0u );
        std::vector<float> x, w;
        std::vector<uint32_t> cell;
        std::vector<std::string> bad( size_t( box.threads ) );
        std::atomic<long long> badPos{ 0 };
        while ( SnapshotReader::Block const *const b = in.next() )
        {
            x.resize( 3 * b->n );
            w.assign( b->n, weights ? float( b->seg->mass ) : weight );
            cell.resize( b->n );
            PosReal const *const from = b->col<PosReal>( size_t( c.pos ) );
            Real const *const own = c.mass >= 0 and b->has( size_t( c.mass ) ) ? b->col<Real>( size_t( c.mass ) ) : nullptr;
            parallelRanges( size_t( box.threads ), box.threads, [&](size_t const t0, size_t const t1)
            {
                for (size_t t = t0; t < t1; ++t)
                {
                    size_t const a = b->n * t / size_t( box.threads ), e = b->n * ( t + 1 ) / size_t( box.threads );
                    for (size_t i = a; i < e; ++i)
                    {
                        bool good = true;
                        for (size_t d = 0; d < 3; ++d)
                        {
                            PosReal const p = from[3 * i + d];
                            if ( not std::isfinite( p ) ) ++badPos;
                            x[3 * i + d] = float( u.MpcValue != Real(1.) ? p / unit : p );
                            double const y = double( x[3 * i + d] ) - box.lo[d];
                            good = good and y >= -box.length[d] and y <= 2. * box.length[d];
                        }
                        if ( own ) w[i] = own[i];
                        if ( not ( good and w[i] > 0.f and std::isfinite( w[i] ) ) and bad[t].empty() )
                            bad[t] = stdSweep::faultOf( b->at + i, &x[3 * i], box.lo, box.length, w[i], nullptr, 0 );
                    }
                    if ( not bad[t].empty() ) continue;
                    cells.of( reinterpret_cast<char const *>( &x[3 * a] ), 3 * sizeof(float), e - a, &cell[a] );
                    for (size_t i = a; i < e; ++i)
                    {
                        __atomic_fetch_add( &start[size_t( cell[i] ) + 1], 1u, __ATOMIC_RELAXED );
                        long const k = long( cell[i] ), jk = k % long( cells.layer() ),
                                   at = block( k / long( cells.layer() ), 0 ) * 64 + block( jk / cells.n[2], 1 ) * 8 + block( jk % cells.n[2], 2 );
                        uint64_t &word = blocks[( b->at + i ) / together][size_t( at / 64 )], bit = uint64_t( 1 ) << ( at % 64 );
                        if ( not ( __atomic_load_n( &word, __ATOMIC_RELAXED ) & bit ) ) __atomic_fetch_or( &word, bit, __ATOMIC_RELAXED );
                    }
                }
            } );
            if ( badPos > 0 ) continue;                    // (all of them are counted for the message)
            for (std::string const &one : bad) if ( not one.empty() ) return one;
            if ( weights ) for (float const one : w) mass += double( one );
        }
        nonFinitePositions( badPos, box.inBox, "position", u.inputFilename );
        for (size_t k = 0; k < cells.count(); ++k) start[k + 1] += start[k];
        near = stdSweep::near( box, start.data() );
        for (long i = 0; i < cells.n[0]; ++i)
            for (long j = 0; j < cells.n[1]; ++j)
                for (long k = 0; k < cells.n[2]; ++k)
                    if ( near.holds( i, j, k ) ) kept += start[cells.cell( i, j, k ) + 1] - start[cells.cell( i, j, k )];
        char along[3][8] = {};
        for (int d = 0; d < 3; ++d) for (long i = 0; i < cells.n[d]; ++i) along[d][block( i, d )] |= near.along[d][size_t( i )];
        wanted.assign( blocks.size(), 0 );
        for (size_t k = 0; k < blocks.size(); ++k)
            for (size_t at = 0; at < 512; ++at)
                if ( ( blocks[k][at / 64] >> ( at % 64 ) & 1 ) and along[0][at / 64] and along[1][at / 8 % 8] and along[2][at % 8] ) wanted[k] = 1;
        return "";
    }
    bool holds(uint32_t const cell) const
    {
        long const k = long( cell ), jk = k % long( cells.layer() );
        return near.holds( k / long( cells.layer() ), jk / cells.n[2], jk % cells.n[2] );
    }
    // the rows to read them from (SnapshotReader::Some), and their share of all
    std::pair<size_t, size_t> some(size_t const at, size_t const m) const
    {
        auto const same = [&](size_t a, char const what) { while ( a < at + m and wanted[a / together] == what ) a = std::min( at + m, ( a / together + 1 ) * together ); return a; };
        size_t const a = same( at, 0 );
        return { a - at, same( a, 1 ) - a };
    }
    double share() const { return double( std::count( wanted.begin(), wanted.end(), 1 ) ) / double( std::max<size_t>( 1, wanted.size() ) ); }

private:
    static constexpr size_t together = size_t( 1 ) << 14;
    stdSweep::Cells const &cells;
    std::vector<std::array<uint64_t, 8>> blocks;
    std::vector<char> wanted;           // by the same stretches of rows
    long block(long const i, int const d) const { return i * 8 / cells.n[d]; }
};

bool stdOpenParticleStore(User_options *userOptions)
{
    std::string const &mode = userOptions->psParticleStoreMode;
    bool const off = mode == "off", named = not off and mode != "auto";
    if ( off and not userOptions->regionOn ) return false;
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
    S.velocities = u.readParticleData[2] and u.needsVelocities();
    if ( u.readParticleData[1] )
    {
        for (SnapshotSegment const &s : segs) S.weights = S.weights or s.mass == 0. or Real( s.mass ) != Real( segs[0].mass );
        if ( not S.weights ) S.weight = float( segs[0].mass );
    }
    size_t const record = S.record();
    StdMemoryPlan plan;
    if ( not ( S.weight > 0.f ) ) return refused( "the particles have no mass" );
    if ( not stdMemoryPlan( u, N, record, N, plan ) ) return refused( "a sweep takes 1 to " + std::to_string( stdSweep::mostParticles ) + " particles" );
    stdSweep::Input box;
    stdSweepBox( u, box );
    stdSweep::Cells const cells( box.lo, box.length, double( N ) );
    NearRegion near( N, cells );
    S.kept = N;
    double share = 1.;             // of the box, with 10 spacings around the grid's part (a guess of what is near it)
    for (int d = 0; d < 3; ++d)
        if ( u.regionOn ) share *= std::min( 1., ( box.side[d] + 20. * std::cbrt( box.length[0] * box.length[1] * box.length[2] / double( N ) ) ) / box.length[d] );
    bool const window = u.regionOn and share < 0.5;
    if ( window and u.autoTuneReport ) S.kept = size_t( double( N ) * std::min( 1., 3. * share ) );     // (some parts are denser than others)
    else if ( window )
    {
        box.inBox = N;
        box.threads = std::max( 1, dtfeOmpMax() );
        std::string const bad = near.read( u, segs, box, S.weights, S.weight );
        if ( not bad.empty() ) return refused( bad );
        S.kept = near.kept;
    }
    if ( window ) stdMemoryPlan( u, N, record, S.kept, plan );
    // (over the budget from the disk too: only where partitions would take still more)
    bool const passes = plan.inMemory > plan.budget, slow = not passes and plan.gain > 1.1;
    bool onDisk = named or ( not off and ( slow or ( passes and ( plan.onDisk <= plan.budget or plan.onDisk < plan.partitions ) ) ) );
    if ( not onDisk and not window ) return false;

    // the folder: the one named, else '--scratch-dir', the output's folder or $TMPDIR, the first with room beside the output files
    double const bytes = double( S.kept ) * double( record );
    std::vector<particlestore::Claim> claims;
    double outputs = 0.;
    {
        User_options run = u;
        run.autoTuneReport = false;                  // (the run that is reported on: a report writes none)
        for (OutputPlanFile const &f : outputPlan( run )) outputs += double( f.bytes );
    }
    if ( not u.outputFilename.empty() ) claims.push_back( { outputStageDirOf( u.outputFilename ), outputs, true } );
    std::vector<std::string> folders;
    if ( not onDisk ) folders.clear();
    else if ( named ) folders.push_back( mode );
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
    if ( onDisk and ( dir.empty() or capped ) )
    {
        std::string const need = capped ? "LAMINA_PARTICLE_STORE_GB allows the particle store " + particlestore::gb( particlestore::mostBytes() ) + ", where it needs "
              + particlestore::gb( bytes ) : "the particle store needs a folder with " + particlestore::gb( bytes ) + " beyond the "
              + particlestore::gb( particlestore::keepFree() ) + " it leaves free (LAMINA_PARTICLE_STORE_KEEP_GB): " + tried;
        if ( named ) throwError( "'--particle-store': " + need + "." );
        if ( slow and not window ) return false;
        onDisk = false;
        MESSAGE::Warning warning( slow ? 0 : userOptions->verboseLevel );
        warning << "The run with its list of " << S.kept << " particles in memory would peak at ~" << particlestore::ram( plan.inMemory ) << ", above the budget of "
                << particlestore::ram( plan.budget ) << ", and " << need << ". The particles are read into memory after all: expect swapping. "
                << ( capped ? "A larger setting keeps them on disk." : "'--particle-store DIR' names another folder." ) << MESSAGE::EndWarning;
        if ( not window ) return false;
    }
    S.inMemory = not onDisk;

    double const *const side = box.length;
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
    S.start.assign( cells.count() + 1, 0u );
    for (long l = 0; l < cells.n[0]; l += stdSweep::groupLayers) S.layers.push_back( l );
    S.layers.push_back( cells.n[0] );
    size_t const groups = S.layers.size() - 1, inGroup = size_t( stdSweep::groupLayers ) * cells.layer();
    if ( window )
    {
        char b[200];
        std::snprintf( b, sizeof b, "the region needs %.3g of the %.3g particles, those up to %.3g Mpc from it; %.0f%% of the snapshot's rows are read for them", double( S.kept ), double( N ),
                       near.near.reach, 100. * near.share() );
        MESSAGE::Message( userOptions->verboseLevel ) << MESSAGE::cBold() << "DTFE:" << MESSAGE::cReset() << " " << b << ".\n" << MESSAGE::Flush;
    }
    if ( S.inMemory ) S.held.resize( S.kept * record );
    else
    {
        S.dir = dir;
        S.fd = particlestore::makeFile( dir );
        shortLog << label << "the list of " << S.kept << " particles (" << particlestore::gb( bytes ) << ") stays on disk, in '" << dir << "'"       // (the app reads the count)
             << ( named ? std::string() : slow ? ": with it in memory the budget of " + particlestore::ram( plan.budget ) + " would hold fewer threads or planes"
                  : ": with it in memory the run would peak at ~" + particlestore::ram( plan.inMemory ) + ", above the budget of "
                  + particlestore::ram( plan.budget ) + " ('--particle-store off' reads it all the same)" ) << ".\n" << MESSAGE::Flush;
    }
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
    if ( onDisk and particlestore::preallocate( S.fd, 0., bytes ) == particlestore::Taken::full ) return diskFails( "'" + dir + "' is full" );

    SnapshotColumns c;
    c.pos = c.add( { "Coordinates" }, 3, h5PosReal() );
    if ( S.weights ) c.addMasses();
    if ( S.velocities ) c.vel = c.add( { "Velocities" }, 3, h5Real() );
    MESSAGE::Message message( userOptions->verboseLevel );
    size_t const wide = record / sizeof(float), T = size_t( std::max( 1, dtfeOmpMax() ) );
    PosReal const unit = PosReal( u.MpcValue );
    bool const scale = u.MpcValue != Real(1.), oneMass = not S.weights;
    struct Part { std::vector<uint64_t> to; double vmax = 0., fastest = 0.; long long badPos = 0; std::string bad; };       // (bad: its first particle that is not for a sweep)
    std::vector<Part> part( T );
    std::vector<float> list, sorted, written;
    std::vector<uint32_t> cell;
    uint32_t const left = ~uint32_t( 0 );      // (the cell of one that is not near)
    uint64_t at = 0;
    double totalMass = 0.;
    long long badPos = 0;
    std::future<int> writing;      // (its errno, 0: written)
    std::string bad, notForIt;
    {
        SnapshotReader in( segs, c.list, window ? SnapshotReader::Some( [&near](size_t const row, size_t const m) { return near.some( row, m ); } ) : SnapshotReader::Some() );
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
                    bool good = true;
                    for (int d = 0; d < 3; ++d)
                    {
                        PosReal y = x[3 * i + size_t( d )];
                        P.badPos += std::isfinite( y ) ? 0 : 1;
                        if ( scale ) y /= unit;
                        r[d] = float( y );
                        double const g = double( r[d] ) - cells.lo[d];
                        good = good and g >= -side[d] and g <= 2. * side[d];
                        if ( not v ) continue;
                        r[3 + d] = f != Real(1.) ? v[3 * i + size_t( d )] * f : v[3 * i + size_t( d )];
                        double const l = std::fabs( double( r[3 + d] ) );
                        P.vmax = std::max( P.vmax, l );
                        s += l;
                    }
                    P.fastest = std::max( P.fastest, s );
                    float const q = oneMass ? S.weight : w ? w[i] : mass;
                    if ( not oneMass ) r[wide - 1] = q;
                    if ( not ( good and std::isfinite( s ) and q > 0.f and std::isfinite( q ) ) and P.bad.empty() )
                        P.bad = stdSweep::faultOf( b->at + i, r, cells.lo, box.length, q, r + 3, v ? 3 : 0 );
                }
                if ( not P.bad.empty() ) return;
                cells.of( reinterpret_cast<char const *>( &list[a * wide] ), record, e - a, &cell[a] );
                for (size_t i = a; i < e; ++i)
                {
                    if ( window and not near.holds( cell[i] ) ) { cell[i] = left; continue; }
                    ++P.to[cell[i] / inGroup];
                    __atomic_fetch_add( &S.start[size_t( cell[i] ) + 1], 1u, __ATOMIC_RELAXED );
                }
            } );
            for (Part const &P : part) { if ( notForIt.empty() ) notForIt = P.bad; badPos += P.badPos; }
            if ( badPos > 0 ) continue;                      // (all of them are counted for the message)
            if ( not notForIt.empty() ) break;
            std::vector<uint64_t> piece( groups + 1 );
            uint64_t to = 0;
            for (size_t g = 0; g < groups; ++g)
            {
                piece[g] = at + to * record;
                for (Part &P : part) { uint64_t const k = P.to[g]; P.to[g] = to; to += k; }
            }
            piece[groups] = at + to * record;
            S.pieces.push_back( std::move( piece ) );
            sorted.resize( size_t( to ) * wide );
            threads( [&](Part &P, size_t const a, size_t const e)
            {
                for (size_t i = a; i < e; ++i) if ( cell[i] != left ) std::memcpy( &sorted[P.to[cell[i] / inGroup]++ * wide], &list[i * wide], record );
            } );
            // (in the snapshot's order, as ParticleFacts sums the list)
            if ( not oneMass )
                for (size_t i = 0; i < m; ++i) if ( cell[i] != left ) totalMass += double( list[i * wide + wide - 1] );
            if ( S.inMemory )
            {
                std::memcpy( S.held.data() + at, sorted.data(), sorted.size() * sizeof(float) );
                at += to * record;
                continue;
            }
            if ( int const e = writing.valid() ? writing.get() : 0 ) { bad = std::strerror( e ); break; }
            written.swap( sorted );
            writing = std::async( std::launch::async, [&S, &written, at]()
            {
                bool const ok = particlestore::writeAt( S.fd, reinterpret_cast<char const *>( written.data() ), written.size() * sizeof(float), at );
                return ok ? 0 : errno ? errno : EIO;
            } );
            at += to * record;
        }
        if ( int const e = writing.valid() ? writing.get() : 0 ) bad = std::strerror( e );
    }
    nonFinitePositions( badPos, N, "position", u.inputFilename );
    if ( not bad.empty() ) return diskFails( "a write to '" + dir + "' failed: " + bad );
    if ( not notForIt.empty() ) return giveUp( notForIt );
    if ( at != uint64_t( S.kept ) * record ) return giveUp( "the snapshot holds another number of particles than its header" );
    for (size_t k = 0; k < cells.count(); ++k) S.start[k + 1] += S.start[k];
    S.facts.n = N;
    S.mass = oneMass ? sumOfEqual( double( S.weight ), S.kept ) : totalMass;
    S.facts.totalMass = not window ? S.mass : oneMass ? sumOfEqual( double( S.weight ), N ) : near.mass;
    for (Part const &P : part) { S.facts.vmax = std::max( S.facts.vmax, P.vmax ); S.fastest = std::max( S.fastest, P.fastest ); }
    char rate[96];
    double const sec = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
    std::snprintf( rate, sizeof rate, "%.3g s, %.3g million particles a second", sec, double( N ) / 1e6 / std::max( sec, 1e-9 ) );
    message << ( S.inMemory ? "DTFE: the particles near the region: read in " : label + "read and written in " ) << rate << ".\n" << MESSAGE::Flush;
    std::string const damage = Env::text( "LAMINA_TEST_STORE_DAMAGE" );
    if ( damage == "short" and onDisk and ::ftruncate( S.fd, off_t( at / 2 ) ) != 0 ) throwError( "LAMINA_TEST_STORE_DAMAGE: ", std::strerror( errno ) );
    if ( damage == "count" ) ++S.start[cells.count() / 2];
    return adopt();
}

#else
StdParticleStore::~StdParticleStore() {}
void StdParticleStore::read(size_t, char *) const {}
bool stdOpenParticleStore(User_options *) { return false; }
#endif

#endif
