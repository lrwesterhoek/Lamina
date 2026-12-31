// Part of src/auto_tune.cc, included once by that file (never compiled alone): the partitions of a '--serve' server, and which of them the
// tessellation cache holds.

namespace {

/* Whether a descriptor of the tessellation cache is a partition of THIS snapshot for this run, and of which split: compares the
   format line and the lines that name the snapshot and the build, exactly the text tessellation_cache.h writes (FORMAT_VERSION and
   CHUNK_MARKER there, KEEP IN STEP; cache_key_lines.h), plus periodicity and length unit. */
struct CachedSplitKey
{
    std::string input, build, other, scalar, blocks, paddingTest;
#ifdef PHASE_SPACE
    std::string lagrange, lagPadding;
#endif
    explicit CachedSplitKey(User_options const &u)
    {
        input = cacheFileLine( "input", u.inputFilename ) + '\n';
#ifdef PHASE_SPACE
        lagrange = cacheFileLine( "lagrange", u.lagrangianInputFilename ) + '\n';
        // tessellation_cache.h's 'lagPadding=<k>' line, written by every partition of a k > 0 run
        if ( u.psLagPadding > Real(0.) )
        {
            std::ostringstream pad;
            pad << "\nlagPadding=" << u.psLagPadding << '\n';
            lagPadding = pad.str();
        }
#endif
        build = cacheBuildLines();
        std::ostringstream o;
        o << "MpcUnit=" << u.MpcValue << '\n' << "periodic=" << (u.periodicInput ? 1 : 0) << '\n';
        other = o.str();
        if ( not u.scalarDataset.empty() ) scalar = "\nscalarDataset=" + u.scalarDataset + '\n';
        blocks = cacheBlocksLine( u );
        paddingTest = cachePaddingTestLine( u );
    }
    // the split's numbers in 'split', 0 for one tessellation of the box (false: another snapshot's, another build's)
    bool matches(std::string const &desc, std::array<int,3> &split) const
    {
        // the descriptor's first line (tessellation_cache.h makeDescriptor)
        // (PS-DTFE: 4 since 17 Dec, its format-3 files read as twins: cache_key_lines.h cacheMatchKey)
        static char const FORMAT[] = "format=3\n";
        static char const FORMAT4[] = "format=4\n";
        if ( desc.compare( 0, sizeof(FORMAT) - 1, FORMAT ) != 0 and desc.compare( 0, sizeof(FORMAT4) - 1, FORMAT4 ) != 0 ) return false;
#ifdef PHASE_SPACE
        // a single-precision build's format 3 is built again, not read (cacheMatchKey keeps only a double build's as a twin)
        if ( cacheMatchKey( desc ).compare( 0, sizeof(FORMAT) - 1, FORMAT ) == 0 ) return false;
#endif
        if ( desc.find( build ) == std::string::npos or desc.find( input ) == std::string::npos or desc.find( other ) == std::string::npos )
            return false;
        // (the particle value of another run, or none: such a file would miss)
        if ( scalar.empty() ? desc.find( "\nscalarDataset=" ) != std::string::npos : desc.find( scalar ) == std::string::npos ) return false;
        if ( blocks.empty() ? desc.find( "\nblocks=" ) != std::string::npos : desc.find( '\n' + blocks ) == std::string::npos ) return false;
        if ( ( desc.find( "\npaddingTest=0\n" ) != std::string::npos ) != ( not paddingTest.empty() ) ) return false;
#ifdef PHASE_SPACE
        if ( desc.find( lagrange ) == std::string::npos ) return false;
        // the partition padding: a split cached under another padding (the Eulerian rule writes no line)
        // would miss in the run, so it must not steer the split either
        bool const whole = desc.find( "\npartition=0 " ) != std::string::npos;
        if ( lagPadding.empty() or whole ? desc.find( "\nlagPadding=" ) != std::string::npos : desc.find( lagPadding ) == std::string::npos )
            return false;
        if ( whole ) { split = { { 0, 0, 0 } }; return true; }
#endif
        static char const SPLIT[] = "\npartition=1 ";
        size_t const p = desc.find( SPLIT );
        if ( p == std::string::npos ) return false;
        split = { { 0, 0, 0 } };
        return std::sscanf( desc.c_str() + p + sizeof(SPLIT) - 1, "%d,%d,%d", &split[0], &split[1], &split[2] ) == 3;
    }
};

// f(descriptor, split) for the cache folder's files of this snapshot's partitions whose names end in 'suffix' and whose first
// bytes are 'magic' ('.tess': the chunked body's marker after the descriptor). Reads each file's uncompressed header only.
template <class F>
inline void forCachedPartitions(User_options const &u, std::string const &suffix, F const &f)
{
    if ( u.tessellationCacheDir.empty() ) return;
    bool const flat = suffix != ".tess";
    CachedSplitKey const key( u );
    DIR *dir = ::opendir( u.tessellationCacheDir.c_str() );
    if ( dir == nullptr ) return;
    while ( struct dirent *e = ::readdir( dir ) )
    {
        std::string const name = e->d_name;
        if ( name.size() < 6 + suffix.size() or name.compare( 0, 5, "tess_" ) != 0
             or name.compare( name.size() - suffix.size(), suffix.size(), suffix ) != 0 ) continue;
        std::ifstream is( ( u.tessellationCacheDir + "/" + name ).c_str(), std::ios::binary );
        char magic[8], marker[8];
        uint32_t len = 0, fmt = 0;
        if ( not is.read( magic, 8 ) or std::string( magic, 8 ) != ( flat ? "DTFEFLAT" : "DTFETESS" ) ) continue;
        if ( flat and ( not is.read( reinterpret_cast<char*>(&fmt), 4 ) or ( fmt != 2 and fmt != 3 ) ) ) continue;   // (ps_flat_mesh.h FORMAT)
        if ( not is.read( reinterpret_cast<char*>(&len), 4 ) or len == 0 or len > (1u << 20) ) continue;
        std::string desc( len, '\0' );
        if ( not is.read( &desc[0], len ) ) continue;
        if ( not flat and ( not is.read( marker, 8 ) or std::string( marker, 8 ) != "DTFECHK1" ) ) continue;
        std::array<int,3> split;
        if ( key.matches( desc, split ) ) f( desc, split );
    }
    ::closedir( dir );
}

/* The partition splits of THIS snapshot already in the tessellation cache folder: n -> the number of cached n^3 partition
   files; twins of one partition (cacheMatchKey) count once. A file of another format misses in the run, so it does
   not steer the split either. Read-only. */
inline std::map<int,int> cachedServeSplits(User_options const &u)
{
    std::map<int,int> out;
    std::map<int, std::set<std::string>> seen;     // a partition cached twice (twins of another padding) counts once
    forCachedPartitions( u, ".tess", [&](std::string const &desc, std::array<int,3> const &s)
    {
        if ( s[0] == s[1] and ( NO_DIM == 2 or s[1] == s[2] ) and s[0] > 1 and seen[s[0]].insert( cacheMatchKey( desc ) ).second ) ++out[s[0]];
    } );
    return out;
}

/* The split whose flat meshes the cache holds ('--flat-mesh': a grid run leaves those of its own split, cubic or not), and how many of
   its partitions: the one with the largest share of them, the finer of two. No partition of any: 0. */
inline int cachedFlatSplit(User_options const &u, std::array<int,3> &split)
{
    std::map<std::array<int,3>, std::set<std::string>> seen;
    forCachedPartitions( u, ".tess.flat", [&](std::string const &desc, std::array<int,3> const &s) { seen[s].insert( cacheMatchKey( desc ) ); } );
    double best = 0.;
    int have = 0;
    for (auto const &kv : seen)
    {
        double const parts = double( kv.first[0] ) * double( kv.first[1] ) * double( NO_DIM == 3 ? kv.first[2] : 1 );
        double const share = std::min( 1., double( kv.second.size() ) / std::max( 1., parts ) );
        if ( parts < 1. or share < best or ( share == best and int( kv.second.size() ) <= have ) ) continue;
        best = share;
        have = int( kv.second.size() );
        split = kv.first;
    }
    return have;
}

}  // namespace

#ifdef PHASE_SPACE
int autoTuneKeptSplit(User_options const &u, std::array<int, 3> &split)
{
    split = std::array<int, 3>{};
    int const have = cachedFlatSplit( u, split );
    return 2 * have >= split[0] * split[1] * ( NO_DIM == 3 ? split[2] : 1 ) ? have : 0;
}

bool autoTuneKeptTessellation(User_options const &u, std::array<int, 3> &split)
{
    std::map<std::array<int,3>, std::set<std::string>> seen;
    forCachedPartitions( u, ".tess", [&](std::string const &desc, std::array<int,3> const &s) { seen[s].insert( cacheMatchKey( desc ) ); } );
    for (auto const &kv : seen)                                 // (one of the whole box first)
    {
        split = kv.first;
        if ( split[0] != split[1] or ( NO_DIM == 3 and split[1] != split[2] ) ) continue;
        if ( kv.second.size() >= size_t( split[0] ) * size_t( split[1] ) * size_t( NO_DIM == 3 ? split[2] : 1 ) ) return true;
    }
    return false;
}
#endif

#if defined(PHASE_SPACE) && NO_DIM==3
// What a server without a cache keeps of its flat partitions: per particle the tetrahedra and the search tree over them, and per point
// of the padded box its numbers (ps_serve.cc holdFlatMesh)
constexpr double kFlatServeCellBytes = 330., kFlatServePointBytes = 92.;

/* The split of a server of flat partitions (ps_flat_partition.h), in memory or as compact copies in the cache, which are made on every core at once.
   Of the splits that fit, the one whose rounds of partitions tessellate the fewest points one after another; as many at a time as fit beside
   the particles and the meshes already made */
static void flatServeSplit(User_options &u, double const N, double const budget, std::string const &budgetWhy)
{
    double const partBytes = double(sizeof(Particle_data));
    int const cores = u.maxConcurrentOn and u.maxConcurrent > 0 ? std::min( u.maxConcurrent, autoTuneCores() ) : autoTuneCores();
    struct Split { int n = 0, conc = 1; double time = 0., bytes = 0.; } best;
    auto const cut = [&](int const n)
    {
        double const parts = double( n * n * n ), padded = std::pow( 1. + 2. * std::min( kFlatKeepPadding, double(u.psLagPadding) ) * double(n) / std::cbrt( N ), 3 ),
                     made = N / parts * padded * ( kFlatBuildBytes + kFlatKeepBytes ),
                     beside = N * partBytes + ( u.tessellationCacheDir.empty() ? N * ( kFlatServeCellBytes + kFlatServePointBytes * padded ) : 0. );
        Split k;
        k.n = n;
        k.conc = std::min( { cores, int( parts ), int( std::floor( ( budget - beside ) / made ) ) } );
        k.time = std::ceil( parts / double( std::max( 1, k.conc ) ) ) * padded / parts;
        k.bytes = beside + double( std::max( 1, k.conc ) ) * made;
        return k;
    };
    for (int n = 2; n <= 8; ++n)
        if ( Split const k = cut( n ); k.conc >= 1 and ( best.n == 0 or k.time < 0.9 * best.time ) ) best = k;
    if ( best.n == 0 )                                      // (none fits: the one that takes least)
    {
        best = cut( 8 );
        best.conc = 1;
        char text[600];
        std::snprintf( text, sizeof text, "The server needs about %.3g GB, more than the memory budget (%s): expect swapping.%s", best.bytes / gb::kMemory, budgetWhy.c_str(),
                       u.tessellationCacheDir.empty() ? " With '--tessellation-cache DIR' (a folder on a local disk) it keeps its partitions there." : "" );
        MESSAGE::Warning warning( u.verboseLevel );
        warning << text << MESSAGE::EndWarning;
    }
    u.partition = std::vector<size_t>( 3, size_t( best.n ) );
    u.partitionOn = true;
    if ( not u.maxConcurrentOn ) u.maxConcurrent = best.conc;
    char text[400];
    std::snprintf( text, sizeof text, "AUTO-TUNE (serve): a composite of %d x %d x %d partitions %s, %d made at a time; about %.3g GB at its peak.\n", best.n, best.n, best.n,
                   u.tessellationCacheDir.empty() ? "held in memory" : "kept as compact copies in the tessellation cache", best.conc, best.bytes / gb::kMemory );
    MESSAGE::Message message( u.verboseLevel );
    message << text << MESSAGE::Flush;
}
#endif

void autoTuneServe(User_options &u, size_t const nParticles)
{
#if defined(PHASE_SPACE) && NO_DIM==3
    // (CGAL's tessellations of this snapshot, where the cache holds all of them, are read as they are)
    std::array<int,3> split{};
    bool const kept = autoTuneKeptTessellation( u, split ), flat = psFlatServeWanted( u ) and not kept;
    if ( flat and u.partitionGiven and u.partNo < 0 ) u.partitionOn = true;        // ('--partition 1 1 1': one of them)
#endif
    if ( u.partitionOn or u.partitionGiven or u.partNo >= 0 )
        return;
    double const N = double(nParticles);
#if defined(PHASE_SPACE) && NO_DIM==3
    // '--flat-mesh': the split whose flat meshes are kept, all or most of them (a grid run writes its own split's), whatever this
    // rule would choose: they are mapped, not held in memory, and only the missing ones are built, one at a time
    if ( u.psServeFlat )
    {
        int const have = autoTuneKeptSplit( u, split ), all = split[0] * split[1] * split[2];
        if ( have > 0 )
        {
            u.partition = std::vector<size_t>( split.begin(), split.end() );
            u.partitionOn = true;
            if ( not u.maxConcurrentOn ) u.maxConcurrent = 1;
            MESSAGE::Message message( u.verboseLevel );
            message << "AUTO-TUNE (serve): serving a composite of " << split[0] << " x " << split[1] << " x " << split[2] << " partitions, "
                    << std::min( have, all ) << " of them kept as compact copies in the tessellation cache.\n" << MESSAGE::Flush;
            return;
        }
    }
#endif
    std::string budgetWhy;
    double const budget = autoTuneBudget( autoTunePhysicalRAM(), budgetWhy );
    double const partBytes = double(sizeof(Particle_data));
#if defined(PHASE_SPACE) && NO_DIM==3
    if ( flat ) { flatServeSplit( u, N, budget, budgetWhy ); return; }
#endif
    // transient of the build: the particle copy that coexists with the growing tessellation, or
    // (TBB parallel insertion, PS-DTFE) the sorted point+payload copy plus CGAL's own copy of it
    // while the particles are already freed -- triangulation.cpp
#if defined(PARALLEL_TRIANGULATION) && NO_DIM==3
    double const kBuild = memory_budget::kParallelBuildBytes;
#else
    double const kBuild = memory_budget::kBuildBytes;
#endif
#ifdef PHASE_SPACE
    double const kDT = kPSVertexBytes + kBuild;
    double const singlePadFloor = 0.10;             // PS: Lagrangian padding floor (DTFE.cpp)
#else
    double const kDT = kStdVertexBytes + kBuild;
    double const singlePadFloor = 0.;
#endif
    double padFrac = 0.;
    for (int d=0; d<NO_DIM; ++d)
    {
        double const boxLen = double(u.boxCoordinates[2*d+1] - u.boxCoordinates[2*d]);
        if ( boxLen > 0. )
            padFrac = std::max( padFrac, double(u.paddingLength[2*d] + u.paddingLength[2*d+1]) / (2.*boxLen) );
    }
    double padAxes[NO_DIM];                         // the widest axis's padding, on every axis
    for (int d=0; d<NO_DIM; ++d) padAxes[d] = padFrac;
    auto tessBytes = [&](int n) -> double
    {
        double const f = autoTunePadFactor( u, padAxes, n, N, (n == 1) ? singlePadFloor : kPartitionPadFloor );
        return N / std::pow( double(n), NO_DIM ) * f * kDT;
    };
    double const single = N*partBytes + tessBytes(1);
#if defined(PHASE_SPACE) && NO_DIM==3
    bool const fits = single <= budget and not ( kept and split[0] > 0 );
#else
    bool const fits = single <= budget;
#endif
    if ( fits )
        return;

    MESSAGE::Message message( u.verboseLevel );
    char buf[640];
    if ( u.tessellationCacheDir.empty() )
    {
        MESSAGE::Warning warning( u.verboseLevel );
        warning << "AUTO-TUNE (serve): one tessellation of these " << nParticles << " particles needs ~"
                << single/gb::kMemory << " GB, over the memory budget of " << budget/gb::kMemory << " GB (" << budgetWhy
                << "). Pass '--tessellation-cache DIR' (a local directory) and the server becomes a composite of "
                << "partition tessellations of which only a few are held in memory at once; continuing with "
                << "one tessellation.\n" << MESSAGE::EndWarning;
        return;
    }
    // the coarsest split that leaves room for two partitions next to the particles while they are built
    int nMin = 2;
    while ( nMin < 8 and 2.*tessBytes(nMin) > budget - N*partBytes ) ++nMin;
    /* Which split. A split this snapshot already has in the cache is reused -- the finest complete one, else
       the one with the most cached partitions -- since any other means building (and storing) every
       partition again. With nothing cached, the split that holds ~8 partitions in memory at once, the number a
       zoom touches. */
    std::map<int,int> const cached = cachedServeSplits( u );
    int n = -1;
    char const *why = "";
    for (auto it = cached.rbegin(); it != cached.rend() and n < 0; ++it)
        if ( it->first >= nMin and it->second >= int( std::pow( double(it->first), NO_DIM ) ) )
        { n = it->first; why = "the finest split fully in the tessellation cache"; }
#if defined(PHASE_SPACE) && NO_DIM==3
    if ( n < 0 )                                                // (kept, but too coarse: compact copies of another split)
    {
        bool const given = u.psServeFlat;
        u.psServeFlat = true;
        if ( psFlatServeWanted( u ) ) { flatServeSplit( u, N, budget, budgetWhy ); return; }
        u.psServeFlat = given;
    }
#endif
    if ( n < 0 )
    {
        int best = 0;
        for (auto const &kv : cached)
            if ( kv.first >= nMin and kv.second > best ) { best = kv.second; n = kv.first; why = "the split with the most cached partitions"; }
    }
    if ( n < 0 )
    {
        // once built the particles are gone, so the budget holds partitions only; stop where a finer split
        // no longer shrinks them (on a small set the padding shells dominate, and 8^3 would only cost)
        n = nMin;
        while ( n < 8 and 8.*tessBytes(n) > budget and tessBytes(n+1) < 0.75 * tessBytes(n) ) ++n;
        why = cached.empty() ? "nothing cached yet: about 8 partitions held in memory, as many as a zoom touches"
                             : "the cached splits are too coarse for the memory budget: about 8 partitions held in memory";
    }
    double const room = std::max( 0., budget - N*partBytes );
    int conc = int( std::floor( room / std::max( tessBytes(n), 1. ) ) );
    conc = std::max( 1, std::min( conc, autoTuneCores() ) );
    u.partition = std::vector<size_t>( NO_DIM, size_t(n) );
    u.partitionOn = true;
    if ( not u.maxConcurrentOn )
        u.maxConcurrent = conc;
    snprintf( buf, sizeof(buf),
              "AUTO-TUNE (serve): one tessellation would need ~%.1f GB of the %.1f GB budget -> serving a "
              "composite of %d^3 partitions (%s; ~%.1f GB each, %d built at a time); the resident set is sized "
              "once they are built\n", single/gb::kMemory, budget/gb::kMemory, n, why, tessBytes(n)/gb::kMemory,
              u.maxConcurrentOn ? u.maxConcurrent : conc );
    message << buf << MESSAGE::Flush;
}

