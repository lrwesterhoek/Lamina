/* The particle store of ps_particle_store.h: opened from the snapshot (psOpenParticleStore), written by partition (begin),
   read back a partition at a time (load). Part of input_output.cc. */

#ifdef PHASE_SPACE

#ifdef HDF5

#include "../auto_tune.h"
#include "../ps_merge_spill.h"
#include "../ps_particle_store.h"
#include "../scratch_alloc.h"

#include <condition_variable>
#include <mutex>
#include <thread>

namespace particlestore
{

// the whole buffer at a place in the file; false on any error
inline bool writeAt(int const fd, char const *p, size_t n, uint64_t at)
{
    while ( n > 0 )
    {
        ssize_t const w = ::pwrite( fd, p, std::min( n, size_t( 1 ) << 30 ), off_t( at ) );
        if ( w < 0 and errno == EINTR ) continue;
        if ( w <= 0 ) return false;
        p += w; n -= size_t( w ); at += uint64_t( w );
    }
    return true;
}
inline bool readAt(int const fd, char *p, size_t n, uint64_t at)
{
    while ( n > 0 )
    {
        ssize_t const r = ::pread( fd, p, std::min( n, size_t( 1 ) << 30 ), off_t( at ) );
        if ( r < 0 and errno == EINTR ) continue;
        if ( r <= 0 ) return false;
        p += r; n -= size_t( r ); at += uint64_t( r );
    }
    return true;
}

// a file of the store, gone from its folder at once: the descriptor keeps it
inline int makeFile(std::string const &dir)
{
    std::string const path = dir + "/lamina_particles_" + std::to_string( long( ::getpid() ) ) + "_XXXXXX";
    std::vector<char> name( path.begin(), path.end() );
    name.push_back( '\0' );
    int const fd = lamina_mkstemp_unlinked( name.data() );
    if ( fd < 0 ) throwError( "The particle store cannot create a file in '" + dir + "': " + std::strerror( errno ) + "." );
    return fd;
}

// bytes as the run log writes them, GB to three digits: on disk, and in memory
inline std::string gb(double const bytes, double const unit = ::gb::kDisk)
{
    char b[32];
    std::snprintf( b, sizeof(b), "%.3g GB", bytes / unit );
    return b;
}
inline std::string ram(double const bytes) { return gb( bytes, ::gb::kMemory ); }
// ... and seconds
inline std::string seconds(std::chrono::steady_clock::time_point const t0)
{
    char b[32];
    std::snprintf( b, sizeof(b), "%.3g s", std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count() );
    return b;
}

// the free space the store leaves on its volume, and the most its partitions may take there at a time (a round)
inline double keepFree() { return 1.e9 * std::max( 0., Env::real( "LAMINA_PARTICLE_STORE_KEEP_GB", 20. ) ); }
inline double mostBytes()
{
    double const cap = Env::real( "LAMINA_PARTICLE_STORE_GB", 0. );
    return cap > 0. ? cap * 1.e9 : HUGE_VAL;
}
inline std::string mostText(double const needed)
{
    return "LAMINA_PARTICLE_STORE_GB allows the particle store " + gb( mostBytes() ) + " at a time, where the partitions need at least " + gb( needed );
}

inline bool sameVolume(std::string const &a, std::string const &b)
{
    struct stat x, y;
    return ::stat( a.c_str(), &x ) == 0 and ::stat( b.c_str(), &y ) == 0 and x.st_dev == y.st_dev;
}

// the bytes the store may still take in 'dir': the volume's free space less what the run's other files must have there and
// keepFree(), or what they should have where that is more ('polite')
inline double room(std::string const &dir, std::vector<PSParticleStore::Claim> const &claims, bool const polite)
{
    double const f = PSMergeSpill::diskFree( dir );
    if ( f < 0. ) return 0.;
    double must = 0., should = 0.;
    for (auto const &c : claims)
        if ( sameVolume( c.dir, dir ) ) ( c.must ? must : should ) += c.bytes;
    return std::max( 0., f - must - std::max( keepFree(), polite ? should : 0. ) );
}

// takes the blocks of a file from byte 'have' to byte 'want', where the file system can, so that nothing else written
// meanwhile (a checkpoint, a spilled partition) finds them free
enum class Taken { yes, full, cannot };   // (full: the disk does not hold them)
inline Taken preallocate(int const fd, double const have, double const want)
{
    if ( want <= have ) return Taken::yes;
#if defined(__APPLE__)
    fstore_t s = {};
    s.fst_flags = F_ALLOCATEALL;
    s.fst_posmode = F_PEOFPOSMODE;
    s.fst_length = off_t( want - have );
    if ( ::fcntl( fd, F_PREALLOCATE, &s ) != -1 ) return Taken::yes;
    return errno == ENOSPC or errno == EDQUOT ? Taken::full : Taken::cannot;
#elif defined(__linux__)
    if ( ::fallocate( fd, FALLOC_FL_KEEP_SIZE, off_t( have ), off_t( want - have ) ) == 0 ) return Taken::yes;
    return errno == ENOSPC or errno == EDQUOT ? Taken::full : Taken::cannot;
#else
    (void)fd;
    return Taken::cannot;
#endif
}

// which particle of the k-th 'step' of them the sample takes: any, so that a snapshot in the order of a lattice gives
// more than a few of its planes
inline size_t pick(size_t const k, size_t const step)
{
    uint64_t z = ( uint64_t( k ) + 1 ) * 0x9E3779B97F4A7C15ull;
    z = ( z ^ ( z >> 30 ) ) * 0xBF58476D1CE4E5B9ull;
    z = ( z ^ ( z >> 27 ) ) * 0x94D049BB133111EBull;
    return size_t( ( z ^ ( z >> 31 ) ) % uint64_t( step ) );
}

/* Which slabs of partitions along one axis select an initial position x, a bit a slab: those whose padded interval holds
   fl(x + off) for one of the three periodic offsets, the test of findParticlesInBoxLagrangianPeriodic with its own float
   sums (an image is selected when every axis agrees, so a particle's partitions are the product of its slabs). The axis is
   cut into cells that lie wholly inside or outside most intervals (the sums are monotonic in x): only the rest are tested. */
struct Axis
{
    static constexpr int CELLS = 4096;
    std::vector<Real> lo, hi;
    Real off[3] = {};
    double x0 = 0., perCell = 0.;
    std::vector<uint64_t> in, test;

    bool selects(int const i, Real const x) const
    {
        for (Real const o : off)
        {
            Real const y = x + o;
            if ( not ( y < lo[size_t(i)] or y > hi[size_t(i)] ) ) return true;
        }
        return false;
    }
    void build(std::vector<Real> const &l, std::vector<Real> const &h, Real const period, Real const xMin, Real const xMax)
    {
        lo = l; hi = h;
        for (int s = 0; s < 3; ++s) off[s] = Real( s - 1 ) * period;
        x0 = double( xMin );
        double const w = std::max( ( double( xMax ) - x0 ) / double( CELLS ), 1.e-30 );
        perCell = 1. / w;
        in.assign( CELLS, 0 );
        test.assign( CELLS, 0 );
        for (int c = 0; c < CELLS; ++c)
        {
            Real const a = Real( x0 + double( c - 1 ) * w ), b = Real( x0 + double( c + 2 ) * w );   // (a cell's width to spare on each side)
            for (size_t i = 0; i < lo.size(); ++i)
            {
                bool all = false, some = false;
                for (Real const o : off)
                {
                    Real const ya = a + o, yb = b + o;
                    all = all or ( ya >= lo[i] and yb <= hi[i] );
                    some = some or not ( yb < lo[i] or ya > hi[i] );
                }
                if ( all ) in[size_t(c)] |= uint64_t( 1 ) << i;
                else if ( some ) test[size_t(c)] |= uint64_t( 1 ) << i;
            }
        }
    }
    uint64_t slabs(Real const x) const
    {
        int const c = std::max( 0, std::min( CELLS - 1, int( ( double( x ) - x0 ) * perCell ) ) );
        uint64_t m = in[size_t(c)];
        for (uint64_t t = test[size_t(c)]; t; t &= t - 1)
        {
            int const i = __builtin_ctzll( t );
            if ( selects( i, x ) ) m |= uint64_t( 1 ) << i;
        }
        return m;
    }
};

} // namespace particlestore


struct PSParticleStore::Impl
{
    // the snapshot, and what a copy of a particle holds of it (record(): the bytes, in this order)
    std::vector<SnapshotSegment> segs;
    bool velocities = true, initialInSnapshot = false;
    bool wide = true;                 // position: float64 as in the file, or its float32
    bool masses = false;              // a mass each (else 'mass')
    bool longIDs = false;             // ID - minID in 8 bytes (else 4)
    bool numbered = false;            // 1 .. N instead (PSParticleStore::numbered)
    Real mass = Real(1.);
    uint64_t minID = 0;
    PosReal unit = PosReal(1.);
    Real lagUnit = Real(1.);
    size_t record() const
    {
        return NO_DIM * ( ( wide ? 8 : 4 ) + sizeof(Real) * ( velocities ? 2 : 1 ) ) + ( masses ? sizeof(Real) : 0 ) + ( longIDs ? 8 : 4 );
    }

    std::vector<std::string> folders;    // where the copies may go, in this order; 'named': the one '--particle-store' names
    bool named = false;
    std::vector<Claim> claims;        // what else the run writes, and whether the copies leave room for all of it
    bool polite = true;
    std::string dir;                  // where they go
    int lagFile = -1;                 // the initial positions (Real, Mpc), in the snapshot's order (-1: the snapshot has them)

    // the split
    int slabs[NO_DIM] = {}, total = 0;
    particlestore::Axis axis[NO_DIM];
    std::vector<double> copies;       // [partition] the particles it will hold, estimated

    // the loop: the partitions in loading order, of which [.., written) are or were on file; 'waiting' of them not loaded yet
    std::vector<int> order;
    std::vector<size_t> place;        // [partition] its place in 'order'
    size_t written = 0, waiting = 0;
    bool filling = false;
    std::mutex m;
    std::condition_variable cv;
    int file = -1;                    // one file, written again each round
    double held = 0.;                 // ... and the bytes it has taken of the disk
    int error = 0;                    // ... and the errno of the last write the disk refused
    double needed = 0.;               // chooseFolder: the least the partitions take at a time
    bool roomy = false;               // ... and whether a folder has that
    bool capped = false;              // LAMINA_PARTICLE_STORE_GB, not the disk, ends the round
    struct Block { uint64_t at; std::vector<uint64_t> start; };   // a block of rows: its place, and each partition's first copy in it
    std::vector<Block> blocks;
    size_t first = 0;                 // the first partition (in 'order') of the round on file
    int threads = 1, verbose = 0, round = 0;

    ~Impl() { closeAll(); }
    void closeAll()
    {
        if ( file >= 0 ) ::close( file );
        if ( lagFile >= 0 ) ::close( lagFile );
        file = lagFile = -1;
        std::vector<Block>().swap( blocks );
    }

    // calls take( partition ) for every partition that selects the initial position q; 'a' and 'b' are the thread's own
    template <class Take>
    void forPartitions(Real const *q, std::vector<int> &a, std::vector<int> &b, Take &&take) const
    {
        a.assign( 1, 0 );
        for (int d = 0; d < NO_DIM; ++d)
        {
            uint64_t const s = axis[d].slabs( q[d] );
            b.clear();
            for (int const p : a)
                for (uint64_t t = s; t; t &= t - 1) b.push_back( p * slabs[d] + __builtin_ctzll( t ) );
            a.swap( b );
        }
        for (int const p : a) take( p );
    }

    SnapshotColumns columns() const
    {
        SnapshotColumns c;
        c.pos = c.add( { "Coordinates" }, NO_DIM, h5PosReal() );
        c.id = c.add( { "ParticleIDs" }, 0, H5T_NATIVE_UINT64 );
        if ( velocities ) c.vel = c.add( { "Velocities" }, NO_DIM, h5Real() );
        if ( masses ) c.addMasses();
        if ( initialInSnapshot ) c.lag = c.add( { "InitialCoordinates" }, NO_DIM, h5Real() );
        return c;
    }
    double bytesOf(int const pi) const { return copies[size_t( pi )] * double( record() ); }
    bool chooseFolder();
    bool fill();
    bool writeRound(size_t from, size_t to);
};


PSParticleStore::PSParticleStore() : impl( new Impl ) {}
PSParticleStore::~PSParticleStore() = default;
void PSParticleStore::close() { impl->closeAll(); }


// why a run cannot use the store ("": it can)
static std::string particleStoreRefusal(User_options const &u)
{
    if ( not u.periodic ) return "the box is not periodic ('--periodic')";
    if ( u.inputFileType != 105 ) return "the input is no Gadget HDF5 snapshot";
    if ( u.psElements != "delaunay" or u.psLatticeIds ) return "a lattice run reads its particles onto their sites";
    if ( u.psServe ) return "a server keeps its tessellation";
    if ( not u.psStackFile.empty() or u.psPointValues ) return "a sweep of the box needs them all at hand";
    if ( u.psAnnihilation ) return "a sweep for the annihilation signal needs them all at hand";
    if ( u.interlace ) return "'--interlace' takes the particles twice";
    if ( u.regionOn or u.poisson != 0 or u.randomSample >= Real(0.) or u.transformToRedshiftSpaceOn or u.redshiftConeOn )
        return "the particles are selected or changed after they are read";
    if ( not u.readParticleData[0] ) return "no positions are read";
    bool scalars = not u.scalarDataset.empty();
    for (size_t i = 3; i < u.readParticleData.size(); ++i) scalars = scalars or u.readParticleData[i];
    if ( scalars ) return "it holds no scalar field";
    if ( u.partNo >= 0 ) return "one partition alone is computed";
    if ( u.partitionGiven and u.partition.size() == size_t(NO_DIM) )
    {
        size_t n = 1, most = 0;
        for (size_t const k : u.partition) { n *= k; most = std::max( most, k ); }
        if ( n == 1 ) return "one triangulation ('--partition 1 1 1') needs every particle at once";
        if ( most > 64 ) return "it takes at most 64 partitions per axis";
    }
    return "";
}


bool psOpenParticleStore(User_options *userOptions, double const planned, double const listNow)
{
    std::string const &mode = userOptions->psParticleStoreMode;
    if ( mode == "off" ) return false;
    bool const named = mode != "auto";
    MESSAGE::Message message( userOptions->verboseLevel );
    auto label = [&]() -> MESSAGE::Message & { message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << " particle store: "; return message; };
    // (what the user asked for and does not get belongs in the short log)
    auto refused = [&](std::string const &why)
    {
        MESSAGE::Message( MESSAGE::brief( userOptions->verboseLevel ) ) << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset()
                << " particle store: not used, the particles are read into memory: " << why << ".\n" << MESSAGE::Flush;
        return false;
    };
    if ( std::string const why = particleStoreRefusal( *userOptions ); not why.empty() )
        return named ? refused( why ) : false;

    // the headers, on a copy: a run the store does not take is left as it was
    User_options u = *userOptions;
    u.verboseLevel = 0;
    auto store = std::make_shared<PSParticleStore>();
    PSParticleStore::Impl &I = *store->impl;
    Gadget_header header;
    if ( not snapshotSegments( u.inputFilename, u, header, I.segs ) or I.segs.empty() ) return false;
    size_t N = 0;
    HDF5_gadgetCounts( u.inputFilename, &u, &header, &N );
    HDF5_checkGadgetSelection( &u, N );
    if ( u.MpcValue != Real(1.) )
        for (size_t i = 0; i < u.boxCoordinates.size(); ++i) u.boxCoordinates[i] /= u.MpcValue;
    I.initialInSnapshot = snapshotHas( I.segs, "InitialCoordinates" );
    // (what is missing here the general reader says)
    if ( not I.initialInSnapshot and u.lagrangianInputFilename.empty() ) return false;

    // Is it wanted? 'auto': where the run with its list in memory passes the budget. The plan from the headers alone guesses
    // the partitions' sub-grids, so where only that plan is over ('unsure') it is made again with the sample below.
    double const listBytes = double( N ) * double( sizeof(Particle_data) );
    PSMemoryPlan plan;
    bool unsure = false;
    {
        std::string why;
        plan.budget = autoTuneBudget( autoTunePhysicalRAM(), why );
        bool const known = psInMemoryPlan( u, N, plan );
        if ( named and known and plan.partitions == 1 ) return refused( "the run is one triangulation of all of them" );
        if ( planned > 0. ) plan.predicted = planned + listBytes;   // (planned already, without them)
        double const loadBytes = listBytes + ( I.initialInSnapshot ? 0. : double( N ) * 4. * NO_DIM );   // (the IC table)
        if ( not named and not ( known and std::max( plan.predicted, loadBytes ) > plan.budget ) ) return false;
        // (a list this small is not what fills the memory, unless the run fits without it)
        if ( not named and listBytes < 0.1 * plan.budget and plan.predicted - listBytes > plan.budget ) return false;
        unsure = not named and planned <= 0. and loadBytes <= plan.budget and not u.planFromHeader;
        // (the streams of sample points are estimated on all the particles only: psMoveToStore, once they are read)
        if ( unsure and plan.pts > 0. ) return false;
        plan.predicted = std::max( plan.predicted, loadBytes );
    }

    // what a copy holds
    I.unit = PosReal( u.MpcValue );
    I.lagUnit = u.MpcValue;
#ifdef VELOCITY
    I.velocities = u.readParticleData[2];
#else
    I.velocities = false;
#endif
    I.wide = false;
    for (auto const &s : I.segs)
    {
        H5Handle const f( H5Fopen( s.file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT ), H5Fclose );
        H5Handle const d( f.id < 0 ? -1 : H5Dopen2( f.id, ( s.group + "/Coordinates" ).c_str(), H5P_DEFAULT ), H5Dclose );
        H5Handle const t( d.id < 0 ? -1 : H5Dget_type( d.id ), H5Tclose );
        I.wide = I.wide or t.id < 0 or H5Tget_size( t.id ) > sizeof(float);
        if ( u.readParticleData[1] ) I.masses = I.masses or s.mass == 0. or Real( s.mass ) != Real( I.segs[0].mass );
    }
    if ( u.readParticleData[1] and not I.masses ) I.mass = Real( I.segs[0].mass );

    // the folder: the one named, else '--scratch-dir', the output's folder or $TMPDIR, the first with room for the initial
    // positions and an eighth of the copies (~1.4 a particle in all) or, of a coarser split, one partition's. The copies'
    // own is chosen when they are written (chooseFolder), beside the grids, which here a '--scratch-dir' has yet to take
    double const lagBytes = I.initialInSnapshot ? 0. : double( N ) * double( NO_DIM * sizeof(Real) );
    double share = plan.given.empty() ? 0. : 1.;
    for (size_t const k : plan.given) share /= double( std::max<size_t>( k, 1 ) );
    share = std::max( share, 1. / 8. );
    double const copies = 1.4 * double( N ) * double( I.record() ) * share, least = lagBytes + copies;
    bool const tooMany = particlestore::mostBytes() < copies;
    bool onlyCap = false;   // (a folder has the room, and LAMINA_PARTICLE_STORE_GB does not let the store take it)
    I.named = named;
    if ( not u.scratchDir.empty() )
        I.claims.push_back( { u.scratchDir, ScratchAlloc::scratchLiveBytes() > 0 ? double( ScratchAlloc::scratchUnwrittenBytes() ) : plan.fullGrids, true } );
    std::string tried;
    std::vector<std::string> folders;
    if ( named ) folders.push_back( mode );
    else
    {
        if ( not u.scratchDir.empty() ) folders.push_back( u.scratchDir );
        bfs::path const out = bfs::path( u.outputFilename ).parent_path();
        folders.push_back( out.empty() ? std::string( "." ) : out.string() );
        folders.push_back( "" );   // $TMPDIR or /tmp (not a tmpfs, which is memory)
    }
    for (std::string const &f : folders)
    {
        std::string why;
        std::string const dir = PSMergeSpill::folder( f, why );
        if ( why.empty() and ( dir.find( "Mobile Documents" ) != std::string::npos or dir.find( "com~apple~CloudDocs" ) != std::string::npos ) )
            why = "'" + dir + "' is in iCloud Drive";
        if ( why.empty() )
        {
            I.folders.push_back( dir );
            double const r = particlestore::room( dir, I.claims, false );
            if ( r >= least ) { if ( tooMany ) onlyCap = true; else if ( I.dir.empty() ) I.dir = dir; }
            else why = "'" + dir + "' has " + particlestore::gb( r ) + " to spare";
        }
        if ( not why.empty() ) tried += ( tried.empty() ? "" : "; " ) + why;
    }
    if ( I.dir.empty() )
    {
        if ( unsure ) return false;   // (over by the headers only: psMoveToStore, which measures the run once the list is read)
        std::string const need = onlyCap ? particlestore::mostText( copies ) : "the particle store needs a folder with at least " + particlestore::gb( least ) + " beyond the "
              + particlestore::gb( particlestore::keepFree() ) + " it leaves free (LAMINA_PARTICLE_STORE_KEEP_GB): " + tried;
        if ( named ) throwError( "'--particle-store': " + need + "." );
        MESSAGE::Warning warning( userOptions->verboseLevel );
        warning << "The run with its " << particlestore::ram( listBytes ) << " list of particles in memory would peak at ~"
                << particlestore::ram( plan.predicted ) << ", above the budget of " << particlestore::ram( plan.budget ) << ", and " << need << ". The particles are read into memory "
                << "after all: expect swapping. " << ( onlyCap ? "A larger setting keeps them on disk." : "'--particle-store DIR' names another folder." ) << MESSAGE::EndWarning;
        userOptions->psStoreNoRoom = true;
        return false;
    }

    // the pass over the snapshot
    auto const t0 = std::chrono::steady_clock::now();
    store->N = N;
    size_t const most = size_t( std::max( 1L, Env::integer( "LAMINA_PARTICLE_STORE_SAMPLE", 16000000 ) ) );
    size_t const step = store->sampleStep = ( N - 1 ) / most + 1;
    if ( u.planFromHeader )   // (planned only: no pass, no sample, and the table of initial positions by its usual size)
    {
        store->openPeak = ( I.initialInSnapshot ? 0. : 12.125 * double( N ) ) + double( N / step ) * double( sizeof(Particle_data) )
                          + 2. * std::min( double( snapshotBlockRows() ), double( N ) ) * double( I.record() );
        userOptions->boxCoordinates = u.boxCoordinates;
        if ( u.averageDensity < Real(0.) ) userOptions->averageDensity = Real(1.);   // (not the plan's)
        userOptions->psPresetN = N;
        userOptions->psParticlesDeferred = userOptions->psParticlesOnDisk = userOptions->tunePlanOnly = true;
        userOptions->psParticleStore = store;
        return true;
    }
    InitialPositions initial;
    userOptions->sayInitialPositions( I.initialInSnapshot );
    if ( not I.initialInSnapshot )
    {
        initial.load( *userOptions, N, message );
        if ( not u.autoTuneReport ) I.lagFile = particlestore::makeFile( I.dir );   // (a report plans and ends)
    }
    double const table = initial.bytes();
    store->openPeak = listNow + table + double( N / step ) * double( sizeof(Particle_data) )
                      + 2. * std::min( double( snapshotBlockRows() ), double( N ) ) * double( I.record() );
    { SnapshotReader const shapes( I.segs, I.columns().list ); }   // (all 'begin' will read, checked before the work)
    SnapshotColumns c;
    c.pos = c.add( { "Coordinates" }, NO_DIM, h5PosReal() );
    c.id = c.add( { "ParticleIDs" }, 0, H5T_NATIVE_UINT64 );
    if ( I.masses ) c.addMasses();
    if ( I.initialInSnapshot ) c.lag = c.add( { "InitialCoordinates" }, NO_DIM, h5Real() );
    bool const scale = u.MpcValue != Real(1.);
    store->sample.reserve( ( N - 1 ) / step + 1 );
    long long badPos = 0, badLag = 0;
    std::ptrdiff_t missing = std::numeric_limits<std::ptrdiff_t>::max();
    uint64_t missingID = 0, minID = ~uint64_t( 0 ), maxID = 0;
    Real lagMin[NO_DIM], lagMax[NO_DIM];
    for (int d = 0; d < NO_DIM; ++d) { lagMin[d] = std::numeric_limits<Real>::max(); lagMax[d] = std::numeric_limits<Real>::lowest(); }
    std::vector<Real> lag;
    {
        SnapshotReader in( I.segs, c.list );
        std::string open;
        while ( SnapshotReader::Block const *b = in.next() )
        {
            if ( b->seg->file != open )
            {
                open = b->seg->file;
                message << "Reading GADGET snapshot file '" << MESSAGE::cBlue() << open << MESSAGE::cReset() << "' ...\n" << MESSAGE::Flush;
            }
            PosReal const *const x = b->col<PosReal>( size_t( c.pos ) );
            uint64_t const *const id = b->col<uint64_t>( size_t( c.id ) );
            Real const *const q = c.lag >= 0 ? b->col<Real>( size_t( c.lag ) ) : nullptr;
            Real const *const w = c.mass >= 0 and b->has( size_t( c.mass ) ) ? b->col<Real>( size_t( c.mass ) ) : nullptr;
            Real const mass = u.readParticleData[1] ? Real( b->seg->mass ) : Real(1.);
            lag.resize( b->n * NO_DIM );
            std::ptrdiff_t const n = std::ptrdiff_t( b->n );
            std::ptrdiff_t firstMissing = missing;
            uint64_t idLo = minID, idHi = maxID;
            #pragma omp parallel
            {
                Real lo[NO_DIM], hi[NO_DIM];
                for (int d = 0; d < NO_DIM; ++d) { lo[d] = std::numeric_limits<Real>::max(); hi[d] = std::numeric_limits<Real>::lowest(); }
                #pragma omp for schedule(static) reduction(+:badPos) reduction(+:badLag) reduction(min:firstMissing) reduction(min:idLo) reduction(max:idHi)
                for (std::ptrdiff_t i = 0; i < n; ++i)
                {
                    idLo = std::min( idLo, id[i] );
                    idHi = std::max( idHi, id[i] );
                    Real *const l = lag.data() + i * NO_DIM;
                    if ( q )
                        for (int d = 0; d < NO_DIM; ++d) l[d] = scale ? q[i * NO_DIM + d] / I.lagUnit : q[i * NO_DIM + d];
                    else if ( not initial.find( id[i], l ) ) { firstMissing = std::min( firstMissing, std::ptrdiff_t( b->at ) + i ); continue; }
                    for (int d = 0; d < NO_DIM; ++d)
                    {
                        badPos += std::isfinite( x[i * NO_DIM + d] ) ? 0 : 1;
                        badLag += std::isfinite( l[d] ) ? 0 : 1;
                        lo[d] = std::min( lo[d], l[d] );
                        hi[d] = std::max( hi[d], l[d] );
                    }
                }
                #pragma omp critical(particle_store_extent)
                for (int d = 0; d < NO_DIM; ++d) { lagMin[d] = std::min( lagMin[d], lo[d] ); lagMax[d] = std::max( lagMax[d], hi[d] ); }
            }
            minID = idLo;
            maxID = idHi;
            if ( firstMissing < missing ) { missing = firstMissing; missingID = id[size_t( missing ) - b->at]; break; }
            // the mass in the snapshot's order, as averageDensity (subpartition.h) sums the list
            if ( w ) for (std::ptrdiff_t i = 0; i < n; ++i) store->totalMass += double( w[i] );
            else     for (std::ptrdiff_t i = 0; i < n; ++i) store->totalMass += double( mass );
            for (size_t k = b->at / step; k * step < b->at + b->n; ++k)
            {
                size_t const row = k * step + particlestore::pick( k, step ), i = row - b->at;
                if ( row < b->at or i >= b->n ) continue;
                Particle_data o;
                for (int d = 0; d < NO_DIM; ++d)
                {
                    PosReal y = x[i * NO_DIM + size_t( d )];
                    if ( scale ) y /= I.unit;
                    o.position( d ) = y;
                    o.lagrangianPosition( d ) = lag[i * NO_DIM + size_t( d )];
                }
                o.weight() = w ? w[i] : mass;
                o.particleID() = id[i];
                store->sample.push_back( o );
            }
            if ( I.lagFile >= 0 and not particlestore::writeAt( I.lagFile, reinterpret_cast<char const *>( lag.data() ), lag.size() * sizeof(Real), uint64_t( b->at ) * NO_DIM * sizeof(Real) ) )
            {
                std::string const why = "The particle store cannot write to '" + I.dir + "': " + std::strerror( errno ) + ".";
                in.stop();
                if ( named ) throwError( why );
                MESSAGE::Warning warning( userOptions->verboseLevel );
                warning << why << " The particles are read into memory after all: expect swapping. '--particle-store DIR' names another folder." << MESSAGE::EndWarning;
                userOptions->psStoreNoRoom = true;
                return false;
            }
        }
    }
    if ( missing < std::numeric_limits<std::ptrdiff_t>::max() )
        throwError( "Particle ID ", missingID, " from main file not found in Lagrangian file." );
    nonFinitePositions( badPos, N, "position", u.inputFilename );
    nonFinitePositions( badLag, N, "Lagrangian (initial) position", I.initialInSnapshot ? u.inputFilename : u.lagrangianInputFilename );
    I.minID = minID;
    store->anyID = maxID > 0;
    I.longIDs = maxID - minID > uint64_t( UINT32_MAX );

    if ( unsure )   // (the plan of the run in memory, now with the partitions' sub-grids measured)
    {
        PSMemoryPlan measured;
        if ( psInMemoryPlan( u, N, measured, &store->sample ) )
        {
            if ( measured.predicted <= measured.budget )
            {
                label() << "not needed, the particles are read into memory: measured on them, the run's peak of ~"
                        << particlestore::ram( measured.predicted ) << " is within the budget of " << particlestore::ram( measured.budget ) << ".\n" << MESSAGE::Flush;
                return false;
            }
            plan.predicted = measured.predicted;
        }
    }
    MESSAGE::Message( MESSAGE::brief( userOptions->verboseLevel ) )
            << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << " particle store: the list of " << N << " particles ("
            << particlestore::ram( listBytes ) << ") stays on disk, in '" << I.dir << "'" << MESSAGE::Flush;
    MESSAGE::Message( MESSAGE::shortOnly( userOptions->verboseLevel ) ) << ".\n" << MESSAGE::Flush;
    if ( not named )
        message << ": with it in memory the run would peak at ~" << particlestore::ram( plan.predicted ) << ", above the budget of "
                << particlestore::ram( plan.budget ) << " ('--particle-store off' reads it all the same)";
    message << ".\n" << MESSAGE::Flush;
    if ( store->openPeak > plan.budget )
    {
        MESSAGE::Warning warning( userOptions->verboseLevel );
        warning << "The pass over the snapshot for the particle store took ~" << particlestore::ram( store->openPeak );
        if ( table > 0. ) warning << ", of which " << particlestore::ram( table ) << " for the initial positions by ParticleID";
        if ( listNow > 0. ) warning << ( table > 0. ? " and " : ", of which " ) << particlestore::ram( listNow ) << " for the list it replaces";
        warning << ": above the memory budget of " << particlestore::ram( plan.budget ) << "." << MESSAGE::EndWarning;
    }

    HDF5_checkGadgetSelection( userOptions, N );   // (its warnings)

    // the globals the setup takes from the list (DTFE_setup, computeLagrangianBoundingBox), bit for bit
    for (int d = 0; d < NO_DIM; ++d)
    {
        store->lagExtent[2*d] = u.psPresetLagBox[2*d] = lagMin[d];
        store->lagExtent[2*d+1] = u.psPresetLagBox[2*d+1] = lagMax[d];
    }
    psLagrangianBoxMargin( u.psPresetLagBox );
    if ( u.averageDensity < Real(0.) )
    {
        u.averageDensity = store->totalMass / u.boxCoordinates.volume();
        double volume = 1.;
        for (int d = 0; d < NO_DIM; ++d) volume *= double( u.boxCoordinates.coords[2*d+1] ) - double( u.boxCoordinates.coords[2*d] );
        u.averageDensityExact = volume > 0. && store->totalMass > 0. ? store->totalMass / volume : -1.;
        u.psAverageDensityFromParticles = true;
        message << "Average density in the box: " << u.averageDensity << "\n" << MESSAGE::Flush;
    }
    userOptions->boxCoordinates = u.boxCoordinates;
    userOptions->hubbleParam = u.hubbleParam;
    userOptions->scaleFactor = u.scaleFactor;
    userOptions->averageDensity = u.averageDensity;
    userOptions->averageDensityExact = u.averageDensityExact;
    userOptions->psAverageDensityFromParticles = u.psAverageDensityFromParticles;
    userOptions->psPresetN = N;
    userOptions->psPresetLagBox = u.psPresetLagBox;
    userOptions->psParticlesDeferred = true;
    userOptions->psParticlesOnDisk = true;
    userOptions->psParticleStore = store;
    label() << "the snapshot's globals and " << store->sample.size() << " sampled particles in "
            << particlestore::seconds( t0 );
    if ( I.lagFile >= 0 ) message << "; the initial positions in a file of " << particlestore::gb( lagBytes );
    message << ".\n" << MESSAGE::Flush;
    return true;
}


bool psMoveToStore(User_options *const userOptions, std::vector<Particle_data> *const particles)
{
    double const listBytes = double( particles->size() ) * double( sizeof(Particle_data) );
    if ( userOptions->psParticleStoreMode != "auto" or userOptions->psStoreNoRoom or particles->empty()
         or not particleStoreRefusal( *userOptions ).empty() ) return false;
    std::string why;
    PSMemoryPlan plan;
    // (a small list, as in psOpenParticleStore; measured only where the plan from the headers is over)
    bool const small = listBytes < 0.1 * autoTuneBudget( autoTunePhysicalRAM(), why );
    if ( small and ( not psInMemoryPlan( *userOptions, particles->size(), plan ) or plan.predicted <= plan.budget ) ) return false;
    if ( not psInMemoryPlan( *userOptions, particles->size(), plan, particles ) or plan.predicted <= plan.budget ) return false;
    if ( small and plan.predicted - listBytes > plan.budget ) return false;
    User_options u = *userOptions;
    u.boxCoordinates = userOptions->psBoxAsGiven;   // (as before the read, which changes its units)
    u.psPlannedStreams = plan.streams;
    if ( not psOpenParticleStore( &u, plan.predicted - listBytes, listBytes ) ) return false;
    *userOptions = u;
    std::vector<Particle_data>().swap( *particles );
    return true;
}


void PSParticleStore::split(std::vector<Real> const (&lo)[NO_DIM], std::vector<Real> const (&hi)[NO_DIM], Real const eulerLen[])
{
    Impl &I = *impl;
    I.total = 1;
    for (int d = 0; d < NO_DIM; ++d)
    {
        if ( lo[d].size() > 64 ) throwError( "The particle store takes at most 64 partitions per axis ('--particle-store off' reads the particles into memory)." );
        I.slabs[d] = int( lo[d].size() );
        I.total *= I.slabs[d];
        I.axis[d].build( lo[d], hi[d], eulerLen[d], lagExtent[2*d], lagExtent[2*d+1] );
    }
    I.copies.assign( size_t( I.total ), 0. );
    std::vector<int> a, b;
    for (Particle_data &p : sample)
        I.forPartitions( &p.lagPos[0], a, b, [&](int const pi) { I.copies[size_t(pi)] += 1.; } );
    for (double &n : I.copies)   // the count of a sample, and what it may miss
        n = sampleStep == 1 ? n : ( n + 5. * std::sqrt( n ) + 5. ) * double( sampleStep );
    std::vector<Particle_data>().swap( sample );
}


bool PSParticleStore::begin(std::vector<int> const &partitions, std::vector<Claim> const &claims, int const verboseLevel)
{
    Impl &I = *impl;
    I.order = partitions;
    I.place.assign( size_t( I.total ), partitions.size() );
    for (size_t i = 0; i < partitions.size(); ++i) I.place[size_t( partitions[i] )] = i;
#ifdef OPEN_MP
    I.threads = std::max( 1, omp_get_max_threads() );
#endif
    I.verbose = verboseLevel;
    I.claims = claims;
    if ( numbered ) { I.numbered = true; I.longIDs = N > size_t( UINT32_MAX ); }
    if ( partitions.empty() ) { I.closeAll(); return true; }
    while ( I.chooseFolder() )
    {
        if ( I.fill() ) return true;
        if ( I.error ) refusal = "'" + I.dir + "': " + std::strerror( I.error );
        if ( I.file >= 0 ) ::close( I.file );
        I.file = -1;
        I.held = 0.;
        I.folders.erase( std::remove( I.folders.begin(), I.folders.end(), I.dir ), I.folders.end() );   // (it takes less than it says: the next one)
    }
    I.closeAll();
    capped = I.roomy and not I.error;
    if ( capped ) refusal = particlestore::mostText( I.needed );
    if ( I.named and capped ) throwError( "'--particle-store': " + refusal + "." );
    if ( I.named )
        throwError( "'--particle-store': '" + I.dir + "' has too little room for the partitions' particles, even a few partitions at a time, beyond the "
                    + particlestore::gb( particlestore::keepFree() ) + " the store leaves free (LAMINA_PARTICLE_STORE_KEEP_GB)"
                    + ( I.error ? std::string( "; a write there ended with: " ) + std::strerror( I.error ) : "" ) + ". Free some space or name another folder." );
    return false;
}


// Where the copies go: the first folder with room for all of them, beside a checkpoint if one has it; else, in rounds, the
// one with the most: in at most ~8 rounds beside a checkpoint, else ~32 without its room (each reads the snapshot again).
bool PSParticleStore::Impl::chooseFolder()
{
    double all = 0., largest = 0.;
    for (int const pi : order) { all += bytesOf( pi ); largest = std::max( largest, bytesOf( pi ) ); }
    needed = std::max( largest, all / 32. );
    roomy = false;
    for (int const pass : { 0, 1 })
    {
        polite = pass == 0;
        double most = 0.;
        for (std::string const &f : folders)
        {
            double const free = particlestore::room( f, claims, polite ), r = std::min( free, particlestore::mostBytes() );
            roomy = roomy or free >= needed;
            if ( r > most ) { most = r; dir = f; }
            if ( r >= all ) { dir = f; return true; }
        }
        if ( most > 0. and most >= ( polite ? std::max( largest, all / 8. ) : needed ) ) return true;
    }
    return false;
}


// The next round: as many of the partitions to come as the disk holds, fewer when something else fills it meanwhile. The
// room of the largest partition to come is taken with the first and kept, so that no later round is without.
// False: not even one.
bool PSParticleStore::Impl::fill()
{
    size_t const from = written;
    error = 0;
    double largest = 0., cap = particlestore::mostBytes();
    for (size_t i = from; i < order.size(); ++i) largest = std::max( largest, bytesOf( order[i] ) );
    if ( file < 0 ) file = particlestore::makeFile( dir );
    while ( true )
    {
        double const disk = held + particlestore::room( dir, claims, polite ), space = std::min( cap, disk );
        capped = cap < disk and cap >= particlestore::mostBytes();   // (not halved below)
        double expected = 0.;
        size_t to = from;
        while ( to < order.size() and expected + bytesOf( order[to] ) <= space ) expected += bytesOf( order[to++] );
        if ( to == from )
        {
            if ( not polite ) return false;
            polite = false;   // (rather no more checkpoints than no more partitions)
            continue;
        }
        double const take = std::max( expected, std::min( largest, space ) );
        particlestore::Taken const taken = particlestore::preallocate( file, held, take );
        if ( taken == particlestore::Taken::yes ) held = std::max( held, take );
        if ( taken == particlestore::Taken::full ) error = errno;
        else if ( writeRound( from, to ) ) return true;
        if ( expected <= bytesOf( order[from] ) ) return false;   // (nothing after the first but empty partitions)
        cap = std::max( expected / 2., bytesOf( order[from] ) );
        held = std::min( held, std::max( cap, largest ) );
#ifndef _WIN32
        if ( ::ftruncate( file, off_t( held ) ) != 0 ) return false;   // (gives back what the round had taken beyond it)
#endif
    }
}


// The partitions 'order'[from, to), every particle copied to those that select it. False: the disk is full.
bool PSParticleStore::Impl::writeRound(size_t const from, size_t const to)
{
    auto const t0 = std::chrono::steady_clock::now();
    size_t const rec = record();
    size_t const n = to - from;
    std::vector<int> slot( size_t( total ), -1 );
    for (size_t i = from; i < to; ++i) slot[size_t( order[i] )] = int( i - from );
    blocks.clear();

    // a block of rows in 'pieces', each counted, then written behind the pieces before it: the copies of a partition stay
    // in the snapshot's order whatever the threads
    int const pieces = 64;
    std::vector<std::vector<uint64_t>> at( static_cast<size_t>( pieces ), std::vector<uint64_t>( n ) );
    std::vector<Real> lag;
    std::vector<char> out[2];
    std::future<int> writing;   // (its errno, 0: written)
    int now = 0;
    uint64_t end = 0;
    SnapshotColumns const c = columns();
    SnapshotReader in( segs, c.list );
    auto wrote = [&]()   // the write under way is over, and was not refused
    {
        int const e = writing.valid() ? writing.get() : 0;
        if ( e ) error = e;
        return e == 0;
    };
    auto full = [&]()   // (nothing under way when this returns)
    {
        in.stop();
        wrote();
        held = std::max( held, double( end ) );
        return false;
    };
    while ( SnapshotReader::Block const *b = in.next() )
    {
        PosReal const *const x = b->col<PosReal>( size_t( c.pos ) );
        uint64_t const *const id = b->col<uint64_t>( size_t( c.id ) );
        Real const *const v = c.vel >= 0 ? b->col<Real>( size_t( c.vel ) ) : nullptr;
        Real const *const w = c.mass >= 0 and b->has( size_t( c.mass ) ) ? b->col<Real>( size_t( c.mass ) ) : nullptr;
        Real const f = b->seg->velocityFactor(), segMass = Real( b->seg->mass );
        lag.resize( b->n * NO_DIM );
        if ( c.lag >= 0 )
        {
            Real const *const q = b->col<Real>( size_t( c.lag ) );
            bool const scale = lagUnit != Real(1.);
            for (size_t i = 0; i < lag.size(); ++i) lag[i] = scale ? q[i] / lagUnit : q[i];
        }
        else if ( not particlestore::readAt( lagFile, reinterpret_cast<char *>( lag.data() ), lag.size() * sizeof(Real), uint64_t( b->at ) * NO_DIM * sizeof(Real) ) )
        {
            std::string const why = std::strerror( errno );
            full();
            throwError( "The particle store cannot read its initial positions back: " + why + "." );
        }

        auto rowsOf = [&](int const k) { return size_t( uint64_t( b->n ) * uint64_t( k ) / uint64_t( pieces ) ); };
        #pragma omp parallel num_threads(threads)
        {
            std::vector<int> s1, s2;
            #pragma omp for schedule(dynamic, 1)
            for (int k = 0; k < pieces; ++k)
            {
                std::vector<uint64_t> &count = at[size_t(k)];
                std::fill( count.begin(), count.end(), 0 );
                for (size_t i = rowsOf( k ); i < rowsOf( k + 1 ); ++i)
                    forPartitions( &lag[i * NO_DIM], s1, s2, [&](int const pi) { if ( slot[size_t(pi)] >= 0 ) ++count[size_t( slot[size_t(pi)] )]; } );
            }
        }
        Block block;
        block.at = end;
        block.start.resize( n + 1 );
        uint64_t sum = 0;
        for (size_t s = 0; s < n; ++s)
        {
            block.start[s] = sum;
            for (int k = 0; k < pieces; ++k) { uint64_t const m1 = at[size_t(k)][s]; at[size_t(k)][s] = sum; sum += m1; }
        }
        block.start[n] = sum;
        std::vector<char> &o = out[now];
        o.resize( size_t( sum ) * rec );
        #pragma omp parallel num_threads(threads)
        {
            std::vector<int> s1, s2;
            std::vector<char> one( rec );
            #pragma omp for schedule(dynamic, 1)
            for (int k = 0; k < pieces; ++k)
                for (size_t i = rowsOf( k ); i < rowsOf( k + 1 ); ++i)
                {
                    bool made = false;
                    forPartitions( &lag[i * NO_DIM], s1, s2, [&](int const pi)
                    {
                        int const s = slot[size_t(pi)];
                        if ( s < 0 ) return;
                        if ( not made )
                        {
                            char *p = one.data();
                            auto put = [&p](void const *q, size_t const m1) { std::memcpy( p, q, m1 ); p += m1; };
                            if ( wide ) put( x + i * NO_DIM, 8 * NO_DIM );   // (PosReal is double in PS-DTFE)
                            else for (int d = 0; d < NO_DIM; ++d) { float const y = float( x[i * NO_DIM + size_t( d )] ); put( &y, 4 ); }
                            put( &lag[i * NO_DIM], NO_DIM * sizeof(Real) );
                            if ( v )
                                for (int d = 0; d < NO_DIM; ++d)
                                {
                                    Real const y = f != Real(1.) ? v[i * NO_DIM + size_t( d )] * f : v[i * NO_DIM + size_t( d )];
                                    put( &y, sizeof(Real) );
                                }
                            if ( masses ) put( w ? &w[i] : &segMass, sizeof(Real) );
                            uint64_t const wideID = numbered ? uint64_t( b->at + i ) + 1 : id[i] - minID;
                            uint32_t const shortID = uint32_t( wideID );
                            if ( longIDs ) put( &wideID, 8 ); else put( &shortID, 4 );
                            made = true;
                        }
                        std::memcpy( o.data() + size_t( at[size_t(k)][size_t(s)]++ ) * rec, one.data(), rec );
                    } );
                }
        }
        if ( not wrote() ) return full();
        writing = std::async( std::launch::async, [this, &o, end]() { return particlestore::writeAt( file, o.data(), o.size(), end ) ? 0 : errno ? errno : EIO; } );
        end += o.size();
        blocks.push_back( std::move( block ) );
        now ^= 1;
    }
    if ( not wrote() ) return full();
    held = std::max( held, double( end ) );
    first = from;
    ++round;
    {
        std::lock_guard<std::mutex> lock( m );
        written = to;
        waiting = n;
    }
    MESSAGE::Message message( verbose );
    message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << " particle store: " << end / rec << " particle copies of "
            << ( n == order.size() ? "the" : "partitions " + std::to_string( from + 1 ) + "-" + std::to_string( to ) + " of the" ) << " "
            << order.size() << " partitions to compute, " << particlestore::gb( double( end ) ) << " in '" << dir << "', in " << particlestore::seconds( t0 )
            << ( to == order.size() ? "" : capped ? " (LAMINA_PARTICLE_STORE_GB allows no more at once; the next ones once these are loaded)"
                                                  : " (the disk holds no more at once; the next ones once these are loaded)" ) << ".\n" << MESSAGE::Flush;
    return true;
}


void PSParticleStore::load(int const pi, std::vector<Particle_data> *const wanted)
{
    Impl &I = *impl;
    size_t const place = I.place[size_t( pi )];
    if ( place >= I.order.size() )
    {
        if ( wanted == nullptr ) return;   // (cached when the store was written, and still)
        throwError( "Partition ", pi, "'s tessellation was in '--tessellation-cache' when the run started and is not any more, and its "
                    "particles were left out of the particle store for that. '--resume' continues the run." );
    }
    std::vector<Particle_data> none, &out = wanted ? *wanted : none;
    {
        std::unique_lock<std::mutex> lock( I.m );
        while ( place >= I.written )
        {   // its round is not on file yet: written by the first partition of it that asks once the round before has been
            // loaded (the partitions start in index order, so none of those waits for this one)
            if ( I.filling or I.waiting > 0 ) { I.cv.wait( lock ); continue; }
            I.filling = true;
            lock.unlock();
            // on a thread of its own: a loop thread is inside a parallel region and would copy alone
            bool room = false;
            std::thread( [&I, &room]() { dtfeAdoptCoreBudget(); room = I.fill(); } ).join();
            if ( not room )
                throwError( "The particle store has no room left in '" + I.dir + "' for partition ", pi, "'s particles ("
                            + particlestore::gb( I.bytesOf( pi ) ) + ( I.error ? std::string( "; " ) + std::strerror( I.error ) : "" ) + "). Free some space and continue the run with '--resume'." );
            lock.lock();
            I.filling = false;
            I.cv.notify_all();
        }
        if ( place < I.first ) throwError( "internal: partition ", pi, "'s particles were taken from the store before." );
    }
    size_t const s = place - I.first, rec = I.record();
    uint64_t n = 0;
    if ( wanted )
        for (Impl::Block const &b : I.blocks) n += b.start[s + 1] - b.start[s];
    out.clear();
    out.resize( size_t( n ) );
    std::vector<char> raw;
    size_t k = 0;
    bool const scale = I.unit != PosReal(1.);
    for (Impl::Block const &b : I.blocks)
    {
        size_t const m = size_t( b.start[s + 1] - b.start[s] );
        if ( m == 0 or not wanted ) continue;
        raw.resize( m * rec );
        if ( not particlestore::readAt( I.file, raw.data(), raw.size(), b.at + b.start[s] * rec ) )
            throwError( "The particle store cannot read partition ", pi, " back from '" + I.dir + "': ", std::strerror( errno ), "." );
        for (size_t i = 0; i < m; ++i, ++k)
        {
            Particle_data &o = out[k];
            char const *p = raw.data() + i * rec;
            auto get = [&p](void *q, size_t const bytes) { std::memcpy( q, p, bytes ); p += bytes; };
            for (int d = 0; d < NO_DIM; ++d)
            {
                PosReal y;
                if ( I.wide ) get( &y, 8 );
                else { float z; get( &z, 4 ); y = PosReal( z ); }
                if ( scale ) y /= I.unit;
                o.position( d ) = y;
            }
            for (int d = 0; d < NO_DIM; ++d) get( &o.lagrangianPosition( d ), sizeof(Real) );
#ifdef VELOCITY
            if ( I.velocities )
                for (int d = 0; d < NO_DIM; ++d) get( &o.velocity( d ), sizeof(Real) );
#endif
            if ( I.masses ) get( &o.weight(), sizeof(Real) );
            else o.weight() = I.mass;
            if ( I.longIDs ) { uint64_t id; get( &id, 8 ); o.particleID() = I.minID + id; }
            else { uint32_t id; get( &id, 4 ); o.particleID() = I.minID + id; }
        }
    }
    {
        std::lock_guard<std::mutex> lock( I.m );
        if ( --I.waiting == 0 )
        {
            if ( I.written == I.order.size() ) I.closeAll();
            else I.blocks.clear();
        }
    }
    I.cv.notify_all();
}

#else   // no HDF5: no snapshot the store reads

#include "../ps_particle_store.h"
struct PSParticleStore::Impl {};
PSParticleStore::PSParticleStore() {}
PSParticleStore::~PSParticleStore() = default;
void PSParticleStore::split(std::vector<Real> const (&)[NO_DIM], std::vector<Real> const (&)[NO_DIM], Real const []) {}
bool PSParticleStore::begin(std::vector<int> const &, std::vector<Claim> const &, int) { return false; }
void PSParticleStore::load(int, std::vector<Particle_data> *) {}
void PSParticleStore::close() {}
bool psOpenParticleStore(User_options *, double, double) { return false; }
bool psMoveToStore(User_options *, std::vector<Particle_data> *) { return false; }

#endif
#endif
