/* The particle store of ps_particle_store.h: opened from the snapshot (psOpenParticleStore), written by partition (begin),
   read back a partition at a time (load). Part of input_output.cc. */

#ifdef PHASE_SPACE

#ifdef HDF5

#include "../auto_tune.h"
#include "../ps_merge_spill.h"
#include "store_files.h"
#include "../ps_particle_store.h"
#include "../scratch_alloc.h"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace particlestore
{

inline std::string mostText(double const needed)
{
    return "LAMINA_PARTICLE_STORE_GB allows the particle store " + gb( mostBytes() ) + " at a time, where the partitions need at least " + gb( needed );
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


// (the snapshot is read by one thread at a time: HDF5 takes no more)
static std::recursive_mutex snapshotTurn;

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
    int lagFile = -1;                 // the initial positions (Real, Mpc), in the snapshot's order (-1: the snapshot or 'initial' has them)
    std::unique_ptr<InitialPositions> initial;   // ... or their table by ParticleID, kept until the first round is written
    double lagBytes = 0.;             // what that file takes, where a table is kept and more than one round would need it

    // the split
    int slabs[NO_DIM] = {}, total = 0;
    particlestore::Axis axis[NO_DIM];
    // the partitions with a box of their own: which they are, and those that a cell of the initial positions' extent may lie in
    std::vector<Own> own;
    std::vector<char> isOwn;
    static constexpr int NEAR = 32;
    std::vector<std::vector<int>> nearOwn;     // (NEAR cells an axis; empty: there are no such partitions)
    Real extent[2*NO_DIM] = {}, period[NO_DIM] = {};
    std::vector<double> copies;       // [partition] the particles it will hold, estimated

    // the loop: the partitions in loading order, of which [.., written) are or were on file; 'waiting' of them not loaded yet
    std::vector<int> order;
    std::vector<std::vector<size_t>> places;   // [partition] its places in 'order'
    std::vector<int> slots;           // [partition] its copies' place in each block of the round on file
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
    double most = 0.;                 // the largest velocity component (first round)
    ParticleFault fault;              // ... and the first particle that cannot be used

    ~Impl() { closeAll(); }
    void closeAll()
    {
        if ( file >= 0 ) ::close( file );
        if ( lagFile >= 0 ) ::close( lagFile );
        file = lagFile = -1;
        initial.reset();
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
        for (int const p : a) if ( nearOwn.empty() or not isOwn[size_t(p)] ) take( p );
        if ( nearOwn.empty() ) return;
        size_t cell = 0;
        for (int d = 0; d < NO_DIM; ++d)
            cell = cell * size_t( NEAR ) + size_t( std::max( 0, std::min( NEAR - 1, int( ( double( q[d] ) - double( extent[2*d] ) ) / perNear( d ) ) ) ) );
        for (int const k : nearOwn[cell]) if ( covers( own[size_t(k)].box, q, q ) ) take( own[size_t(k)].partition );
    }
    double perNear(int const d) const { return std::max( 1e-30, ( double( extent[2*d+1] ) - double( extent[2*d] ) ) / double( NEAR ) ); }
    // whether a periodic image of a part of [lo, hi] lies in the box
    bool covers(Box const &box, Real const *lo, Real const *hi) const
    {
        for (int d = 0; d < NO_DIM; ++d)
        {
            bool in = false;
            for (int s = -1; s <= 1; ++s) in = in or ( double( hi[d] ) + s * double( period[d] ) >= double( box.coords[2*d] ) and double( lo[d] ) + s * double( period[d] ) <= double( box.coords[2*d+1] ) );
            if ( not in ) return false;
        }
        return true;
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
    // the bytes that place i of the order adds to a round from place 'from' on: none for a partition that is there already
    double bytesAt(size_t const i, size_t const from) const
    {
        std::vector<size_t> const &p = places[size_t( order[i] )];     // (in rising order)
        auto const it = std::lower_bound( p.begin(), p.end(), from );
        return it != p.end() and *it < i ? 0. : bytesOf( order[i] );
    }
    bool chooseFolder();
    bool fill();
    bool writeRound(size_t from, size_t to);
};


PSParticleStore::PSParticleStore() : impl( new Impl ) {}
PSParticleStore::~PSParticleStore() = default;
void PSParticleStore::close() { impl->closeAll(); }


// why a run cannot use the store ("": it can)
std::string psParticleStoreRefusal(User_options const &u)
{
    if ( not u.periodic ) return "the box is not periodic ('--periodic')";
    if ( u.inputFileType != 105 ) return "the input is no Gadget HDF5 snapshot";
    if ( u.psElements != "delaunay" or u.psLatticeIds ) return "a lattice run reads its particles onto their sites";
    if ( u.psServe ) return "a server keeps its tessellation";
    if ( u.psAnnihilation ) return "a sweep for the annihilation signal needs them all at hand";
    if ( u.interlace or u.psNoCheckpoint ) return "'--interlace' takes the particles twice";      // (moved, the second time)
    if ( u.massScheme() ) return "'" + u.gridMethodOption() + "' goes through the whole list of them, not from partition to partition";
    if ( u.regionOn or u.poisson != 0 or u.randomSample >= Real(0.) or u.redshiftConeOn )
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
    bool const named = mode != "auto", must = std::isinf( planned );
    MESSAGE::Message message( userOptions->verboseLevel );
    auto label = [&]() -> MESSAGE::Message & { message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << " particle store: "; return message; };
    // (what the user asked for and does not get belongs in the short log)
    auto refused = [&](std::string const &why)
    {
        MESSAGE::Message( MESSAGE::brief( userOptions->verboseLevel ) ) << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset()
                << " particle store: not used, the particles are read into memory: " << why << ".\n" << MESSAGE::Flush;
        return false;
    };
    if ( std::string const why = psParticleStoreRefusal( *userOptions ); not why.empty() )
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
        if ( planned > 0. and not must ) plan.predicted = planned + listBytes;   // (planned already, without them)
        double const loadBytes = listBytes + ( I.initialInSnapshot ? 0. : double( N ) * 4. * NO_DIM );   // (the IC table)
        if ( not named and not must and not ( known and std::max( plan.predicted, loadBytes ) > plan.budget ) ) return false;
        // (a list this small is not what fills the memory, unless the run fits without it)
        if ( not named and not must and listBytes < 0.1 * plan.budget and plan.predicted - listBytes > plan.budget ) return false;
        unsure = not named and planned <= 0. and loadBytes <= plan.budget and not u.planFromHeader;
        // (the streams of sample points are estimated on all the particles only: psMoveToStore, once they are read)
        if ( unsure and plan.pts > 0. ) return false;
        plan.predicted = std::max( plan.predicted, loadBytes );
    }

    // what a copy holds
    I.unit = PosReal( u.MpcValue );
    I.lagUnit = u.MpcValue;
    I.velocities = u.readParticleData[2];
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
        if ( unsure or must ) return false;   // (over by the headers only: psMoveToStore, which measures the run once the list is read)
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
    auto initialTable = std::make_unique<InitialPositions>();
    InitialPositions &initial = *initialTable;
    userOptions->sayInitialPositions( I.initialInSnapshot );
    if ( not I.initialInSnapshot ) initial.load( *userOptions, N, message );
    double const table = initial.bytes(), rows = std::min( double( snapshotBlockRows() ), double( N ) );
    store->openPeak = listNow + table + double( N / step ) * double( sizeof(Particle_data) ) + 2. * rows * double( I.record() );
    // The table stays in memory until the copies are written, where it has its place beside the full grids; else each
    // particle's initial position goes to a file now, in the snapshot's order (not for a report, which plans and ends)
    double const beside = plan.fullGrids + table + 8. * rows * double( I.record() );
    bool const keepTable = not I.initialInSnapshot and beside <= plan.budget;
    if ( keepTable ) { store->openPeak = std::max( store->openPeak, beside ); I.lagBytes = lagBytes; }
    else if ( not I.initialInSnapshot and not u.autoTuneReport ) I.lagFile = particlestore::makeFile( I.dir );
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
    bool const oneMass = not I.masses;   // (every segment's the same)
#if NO_DIM==3
    // (one map for all threads, whose particles seldom meet in a cell: a map of its own for each took more than the partitions at work)
    int const axes = u.psWindowOn or not u.psStackFile.empty() ? 3 : 1;
    size_t const cells = size_t( PSParticleStore::COARSE ) * PSParticleStore::COARSE * PSParticleStore::COARSE;
    store->coarseCount.assign( cells, 0u );
    for (int d = 0; d < axes; ++d) { store->coarseLow[d].assign( cells, 1e30f ); store->coarseHigh[d].assign( cells, -1e30f ); }
    auto const farther = [](float &most, float x, auto const beyond)
    {
        float was;
        __atomic_load( &most, &was, __ATOMIC_RELAXED );
        while ( beyond( x, was ) and not __atomic_compare_exchange( &most, &was, &x, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED ) ) {}
    };
    double base[3], length[3];
    for (int d = 0; d < 3; ++d) { base[d] = double( u.boxCoordinates[2*d] ); length[d] = double( u.boxCoordinates[2*d+1] ) - base[d]; }
    PSStartMarks &marks = store->marks;
    marks.empty( N );
    std::vector<std::atomic<uint64_t>> marked( marks.bits.size() );
#endif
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
                    if ( not q and i + InitialPositions::AHEAD < n ) initial.soon( id[i + InitialPositions::AHEAD] );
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
#if NO_DIM==3
                    size_t cell = 0;
                    double at[3];
                    double const start[3] = { double( l[0] ), double( l[1] ), double( l[2] ) };
                    for (int d = 0; d < 3; ++d)
                    {
                        double t = ( double( l[d] ) - base[d] ) / length[d];
                        t -= std::floor( t );
                        at[d] = base[d] + t * length[d];
                        cell = cell * size_t( PSParticleStore::COARSE ) + size_t( std::max( 0, std::min( PSParticleStore::COARSE - 1, int( t * PSParticleStore::COARSE ) ) ) );
                    }
                    __atomic_fetch_add( &store->coarseCount[cell], 1u, __ATOMIC_RELAXED );
                    marks.mark( start, base, length, marked );
                    for (int d = 0; d < axes; ++d)
                    {
                        double moved = double( scale ? x[i * 3 + d] / I.unit : x[i * 3 + d] ) - double( l[d] );
                        moved -= length[d] * std::nearbyint( moved / length[d] );
                        farther( store->coarseLow[d][cell], float( at[d] + moved ), std::less<float>() );
                        farther( store->coarseHigh[d][cell], float( at[d] + moved ), std::greater<float>() );
                    }
#endif
                }
                #pragma omp critical(particle_store_extent)
                for (int d = 0; d < NO_DIM; ++d) { lagMin[d] = std::min( lagMin[d], lo[d] ); lagMax[d] = std::max( lagMax[d], hi[d] ); }
            }
            minID = idLo;
            maxID = idHi;
            if ( firstMissing < missing ) { missing = firstMissing; missingID = id[size_t( missing ) - b->at]; break; }
            // the mass in the snapshot's order, as averageDensity (subpartition.h) sums the list
            if ( w ) for (std::ptrdiff_t i = 0; i < n; ++i) store->totalMass += double( w[i] );
            else if ( oneMass ) store->totalMass = sumOfEqual( double( mass ), b->at + b->n );
            else for (std::ptrdiff_t i = 0; i < n; ++i) store->totalMass += double( mass );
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
                if ( named ) throwError( why );
                MESSAGE::Warning warning( userOptions->verboseLevel );
                warning << why << " The particles are read into memory after all: expect swapping. '--particle-store DIR' names another folder." << MESSAGE::EndWarning;
                userOptions->psStoreNoRoom = true;
                return false;
            }
        }
    }
#if NO_DIM==3
    for (size_t k = 0; k < marks.bits.size(); ++k) marks.bits[k] = marked[k];
#endif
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
    if ( keepTable )
    {
        message << "; the initial positions stay in memory (" << particlestore::ram( table ) << ") until each partition's particles are written";
        store->tableBytes = table;
        I.initial = std::move( initialTable );
    }
    message << ".\n" << MESSAGE::Flush;
    return true;
}


bool psMoveToStore(User_options *const userOptions, std::vector<Particle_data> *const particles)
{
    double const listBytes = double( particles->size() ) * double( sizeof(Particle_data) );
    if ( userOptions->psParticleStoreMode != "auto" or userOptions->psStoreNoRoom or particles->empty()
         or not psParticleStoreRefusal( *userOptions ).empty() ) return false;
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


void PSParticleStore::split(std::vector<Real> const (&lo)[NO_DIM], std::vector<Real> const (&hi)[NO_DIM], Real const eulerLen[], std::vector<Own> const &own)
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
    I.own = own;
    I.nearOwn.clear();
    for (Own const &o : own) I.total = std::max( I.total, o.partition + 1 );
    if ( not own.empty() )
    {
        I.isOwn.assign( size_t( I.total ), 0 );
        size_t cells = 1;
        for (int d = 0; d < NO_DIM; ++d)
        {
            I.extent[2*d] = lagExtent[2*d]; I.extent[2*d+1] = lagExtent[2*d+1]; I.period[d] = eulerLen[d];
            cells *= size_t( Impl::NEAR );
        }
        I.nearOwn.resize( cells );
        for (size_t k = 0; k < own.size(); ++k)
        {
            I.isOwn[size_t( own[k].partition )] = 1;
            for (size_t c = 0; c < cells; ++c)
            {
                Real a[NO_DIM], b[NO_DIM];
                size_t r = c;
                for (int d = NO_DIM - 1; d >= 0; --d, r /= size_t( Impl::NEAR ))       // (with room for rounding)
                {
                    double const w = I.perNear( d ), x = double( I.extent[2*d] ) + double( r % size_t( Impl::NEAR ) ) * w, room = 0.01 * w + 1e-6 * std::fabs( x );
                    a[d] = Real( x - room ); b[d] = Real( x + w + room );
                }
                if ( I.covers( own[k].box, a, b ) ) I.nearOwn[c].push_back( int( k ) );
            }
        }
    }
    I.copies.assign( size_t( I.total ), 0. );
    std::vector<int> a, b;
    for (Particle_data &p : sample)
        I.forPartitions( &p.lagPos[0], a, b, [&](int const pi) { I.copies[size_t(pi)] += 1.; } );
    for (double &n : I.copies)   // the count of a sample, and what it may miss
        n = sampleStep == 1 ? n : ( n + 5. * std::sqrt( n ) + 5. ) * double( sampleStep );
    std::vector<Particle_data>().swap( sample );
}


bool PSParticleStore::begin(std::vector<int> const &partitions, std::vector<Claim> const &claims, int const verboseLevel, bool const otherWay)
{
    Impl &I = *impl;
    I.order = partitions;
    I.places.assign( size_t( I.total ), {} );
    for (size_t i = 0; i < partitions.size(); ++i) I.places[size_t( partitions[i] )].push_back( i );
#ifdef OPEN_MP
    I.threads = std::max( 1, omp_get_max_threads() );
#endif
    I.verbose = verboseLevel;
    I.claims = claims;
    if ( numbered ) { I.numbered = true; I.longIDs = N > size_t( UINT32_MAX ); }
    if ( partitions.empty() ) { I.closeAll(); return true; }
    while ( I.chooseFolder() )
    {
        if ( I.fill() ) { fastest = I.most; bad = I.fault.text( anyID ); return true; }
        if ( I.error ) refusal = "'" + I.dir + "': " + std::strerror( I.error );
        if ( I.file >= 0 ) ::close( I.file );
        I.file = -1;
        I.held = 0.;
        I.folders.erase( std::remove( I.folders.begin(), I.folders.end(), I.dir ), I.folders.end() );   // (it takes less than it says: the next one)
    }
    I.closeAll();
    capped = I.roomy and not I.error;
    if ( capped ) refusal = particlestore::mostText( I.needed );
    if ( otherWay ) return false;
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
    for (size_t i = 0; i < order.size(); ++i) { all += bytesAt( i, 0 ); largest = std::max( largest, bytesOf( order[i] ) ); }
    needed = std::max( largest, all / 32. );
    roomy = false;
    for (int const pass : { 0, 1 })
    {
        polite = pass == 0;
        double most = 0.;
        for (std::string const &f : folders)
        {
            double const room = particlestore::room( f, claims, polite ), free = std::max( 0., room - lagBytes ), r = std::min( free, particlestore::mostBytes() );
            roomy = roomy or free >= needed;
            if ( r > most ) { most = r; dir = f; }
            if ( std::min( room, particlestore::mostBytes() ) >= all ) { dir = f; return true; }   // (one round needs no file of the initial positions)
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
        double disk = held + particlestore::room( dir, claims, polite ), space = std::min( cap, disk ), expected = 0.;
        size_t to = from;
        auto const choose = [&]() { expected = 0.; for (to = from; to < order.size() and expected + bytesAt( to, from ) <= space; ++to) expected += bytesAt( to, from ); };
        choose();
        if ( to < order.size() and lagBytes > 0. )   // (a later round reads the initial positions from a file, written with this one)
        {
            disk = std::max( 0., disk - lagBytes );
            space = std::min( cap, disk );
            choose();
        }
        capped = cap < disk and cap >= particlestore::mostBytes();   // (not halved below)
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
    std::lock_guard<std::recursive_mutex> const turn( snapshotTurn );
    auto const t0 = std::chrono::steady_clock::now();
    size_t const rec = record();
    size_t n = 0;
    std::vector<int> slot( size_t( total ), -1 );
    for (size_t i = from; i < to; ++i)
        if ( slot[size_t( order[i] )] < 0 ) slot[size_t( order[i] )] = int( n++ );
    blocks.clear();

    // a block of rows in 'pieces', each counted, then written behind the pieces before it: the copies of a partition stay
    // in the snapshot's order whatever the threads
    int const pieces = 64;
    std::vector<double> speed( static_cast<size_t>( pieces ), 0. );   // (each one's largest velocity component)
    std::vector<ParticleFault> faults( static_cast<size_t>( pieces ) );
    std::vector<std::vector<uint64_t>> at( static_cast<size_t>( pieces ), std::vector<uint64_t>( n ) );
    std::vector<Real> lag;
    bool const keepLag = initial and to < order.size();   // (the rounds to come read them back)
    if ( keepLag and lagFile < 0 ) lagFile = particlestore::makeFile( dir );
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
        wrote();
        held = std::max( held, double( end ) );
        if ( keepLag ) { ::close( lagFile ); lagFile = -1; }   // (gives its room back: the next try writes it anew)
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
            #pragma omp parallel for schedule(static) num_threads(threads)
            for (std::ptrdiff_t i = 0; i < std::ptrdiff_t( lag.size() ); ++i) lag[size_t(i)] = scale ? q[i] / lagUnit : q[i];
        }
        else if ( initial )
        {
            std::ptrdiff_t const rows = std::ptrdiff_t( b->n );
            bool all = true;   // (as the first pass found; the snapshot may have changed since)
            #pragma omp parallel for schedule(static) num_threads(threads) reduction(&&:all)
            for (std::ptrdiff_t i = 0; i < rows; ++i)
            {
                if ( i + InitialPositions::AHEAD < rows ) initial->soon( id[i + InitialPositions::AHEAD] );
                all = initial->find( id[i], &lag[size_t(i) * NO_DIM] ) and all;
            }
            if ( not all )
            {
                full();
                throwError( "The snapshot's ParticleIDs are not those of its first reading: the file was changed during the run." );
            }
            if ( keepLag and not particlestore::writeAt( lagFile, reinterpret_cast<char const *>( lag.data() ), lag.size() * sizeof(Real), uint64_t( b->at ) * NO_DIM * sizeof(Real) ) )
            {
                int const e = errno ? errno : EIO;
                full();
                error = e;
                return false;
            }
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
                    if ( round == 0 )
                    {
                        bool finite = true;
                        for (int d = 0; v and d < NO_DIM; ++d)
                        {
                            double const y = std::fabs( double( v[i * NO_DIM + size_t( d )] ) * double( f ) );
                            if ( not ( y <= speed[size_t(k)] ) ) { if ( std::isfinite( y ) ) speed[size_t(k)] = y; else finite = false; }
                        }
                        double const mass = masses ? double( w ? w[i] : segMass ) : 1.;
                        faults[size_t(k)].add( not finite ? "velocity" : not std::isfinite( mass ) ? "mass" : nullptr, mass <= 0., size_t( b->at ) + i, id[i] );
                    }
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
    initial.reset();   // (no round to come, or they are on file)
    lagBytes = 0.;
    first = from;
    if ( round == 0 )
    {
        most = *std::max_element( speed.begin(), speed.end() );
        for (ParticleFault const &one : faults) fault.add( one );
    }
    ++round;
    slots.swap( slot );
    {
        std::lock_guard<std::mutex> lock( m );
        written = to;
        waiting = to - from;
    }
    MESSAGE::Message message( verbose );
    message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << " particle store: " << end / rec << " particle copies of "
            << ( to - from == order.size() ? "the" : "partitions " + std::to_string( from + 1 ) + "-" + std::to_string( to ) + " of the" ) << " "
            << order.size() << " partitions to compute, " << particlestore::gb( double( end ) ) << " in '" << dir << "', in " << particlestore::seconds( t0 )
            << ( to == order.size() ? "" : capped ? " (LAMINA_PARTICLE_STORE_GB allows no more at once; the next ones once these are loaded)"
                                                  : " (the disk holds no more at once; the next ones once these are loaded)" ) << ".\n" << MESSAGE::Flush;
    return true;
}


void PSParticleStore::load(int const pi, std::vector<Particle_data> *const wanted, int const time)
{
    Impl &I = *impl;
    std::vector<size_t> const &places = I.places[size_t( pi )];
    size_t const place = size_t( time ) < places.size() ? places[size_t( time )] : I.order.size();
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
    size_t const s = size_t( I.slots[size_t( pi )] ), rec = I.record();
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
            if ( I.velocities )
                for (int d = 0; d < NO_DIM; ++d) get( &o.velocity( d ), sizeof(Real) );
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


void PSParticleStore::loadWide(User_options const &userOptions, Box const &box, Real const eulerLen[], std::vector<Particle_data> &out)
{
    std::lock_guard<std::recursive_mutex> const turn( snapshotTurn );
    User_options u = userOptions;                      // (as before the read, for a store of its own beside this one)
    u.verboseLevel = 0;
    u.boxCoordinates = u.psBoxAsGiven;
    u.psParticleStore.reset();
    u.psParticleStoreMode = impl->dir;
    u.psParticlesDeferred = u.psParticlesOnDisk = u.psGridSweep = u.partitionOn = u.partitionGiven = u.autoTuneReport = false;
    u.partition.clear();
    std::vector<Real> lo[NO_DIM], hi[NO_DIM];
    for (int d = 0; d < NO_DIM; ++d) { lo[d].push_back( box.coords[2*d] ); hi[d].push_back( box.coords[2*d+1] ); }
    if ( not psOpenParticleStore( &u ) ) throwError( "internal: the particle store cannot be opened a second time (please report this run's command)." );
    PSParticleStore &again = *u.psParticleStore;
    again.numbered = numbered;
    again.split( lo, hi, eulerLen );
    again.begin( { 0 }, {}, 0 );
    again.load( 0, &out );
}

#else   // no HDF5: no snapshot the store reads

#include "../ps_particle_store.h"
struct PSParticleStore::Impl {};
PSParticleStore::PSParticleStore() {}
PSParticleStore::~PSParticleStore() = default;
void PSParticleStore::split(std::vector<Real> const (&)[NO_DIM], std::vector<Real> const (&)[NO_DIM], Real const [], std::vector<Own> const &) {}
void PSParticleStore::loadWide(User_options const &, Box const &, Real const [], std::vector<Particle_data> &) {}
bool PSParticleStore::begin(std::vector<int> const &, std::vector<Claim> const &, int, bool) { return false; }
void PSParticleStore::load(int, std::vector<Particle_data> *, int) {}
void PSParticleStore::close() {}
bool psOpenParticleStore(User_options *, double, double) { return false; }
std::string psParticleStoreRefusal(User_options const &) { return ""; }
bool psMoveToStore(User_options *, std::vector<Particle_data> *) { return false; }

#endif
#endif
