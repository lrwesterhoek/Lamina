/* On-disk cache of the Delaunay tessellation and its per-vertex payload ('--tessellation-cache'). Written after the
   vertex densities are computed; a later run with identical inputs loads it instead of rebuilding. Every input that can
   change the result is a plain-text DESCRIPTOR stored in the file and compared on load (makeDescriptor), verbatim but
   for the one line that changes no tessellation (cache_key_lines.h cacheMatchKey). */

#ifndef TESSELLATION_CACHE_HEADER
#define TESSELLATION_CACHE_HEADER

#include <CGAL/IO/io.h>
#include <CGAL/Unique_hash_map.h>

#include <zlib.h>
#ifdef DTFE_HAVE_LIBDEFLATE
#include <libdeflate.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <future>
#include <memory>
#include <new>
#include <thread>
#include <sstream>
#include <system_error>
#include <string>
#include <unordered_map>
#include <vector>
#include <cmath>
#include <mutex>
#include <type_traits>

#include "../posix_compat.h"
#include <cerrno>
#include <signal.h>

#include "../canonical_path.h"
#include "../cache_key_lines.h"
#include "../define.h"
#include "../env_knobs.h"
#include "../message.h"
#include "../run_mode.h"
#include "../thread_count.h"
#include "../user_options.h"


namespace TessellationCache
{

// bumped whenever the on-disk layout changes, so old files miss instead of misreading: the descriptor's first line
// names it, and the file's name is the descriptor's hash (cachePath). PS-DTFE's 4 (17 Dec) stores the Eulerian positions
// in PosReal (double); its format-3 files are still read, as twins (cache_key_lines.h cacheMatchKey), with Real positions.
#ifdef PHASE_SPACE
static const uint32_t FORMAT_VERSION = 4;
#else
static const uint32_t FORMAT_VERSION = 3;
#endif
// a stored descriptor of a PS format-3 file: its payload holds the Eulerian positions in Real (readPayload)
inline bool legacyEulerDescriptor(std::string const &stored)
{
#ifdef PHASE_SPACE
    return stored.compare( 0, 9, "format=3\n" ) == 0;
#else
    (void)stored;
    return false;
#endif
}
static const char     MAGIC[8]       = { 'D','T','F','E','T','E','S','S' };

/* Bytes per tessellation vertex for the free-space check (the deflated body; fitted on a 1.5e6-vertex
   tessellation). Rounded up: over-estimating only declines a marginal write, under-estimating fills the volume. */
static const double BYTES_PER_VERTEX = 176.;

/* zlib level 1, chosen on the WRITE cost: level 6 buys a few percent of file size for a write more than twice as
   long, which would make the first run several times the uncached one; level 1 reads just as fast. */
static const int    DEFLATE_LEVEL    = 1;


/* The CHUNKED body: after the uncompressed header (magic, length, descriptor: a staleness check is one small read),
   independent gzip members of CHUNK_BYTES each, compressed in parallel on write and inflated ahead on load:
       CHUNK_MARKER (8 bytes)   member_0 ... member_{n-1}
       index: uint64 n, then n x (uint64 compressed size, uint64 uncompressed size)
       footer: uint64 index offset (from the file start), CHUNK_FOOTER (8 bytes) */
static const char   CHUNK_MARKER[8] = { 'D','T','F','E','C','H','K','1' };
static const char   CHUNK_FOOTER[8] = { 'D','T','F','E','C','H','K','E' };
static const size_t CHUNK_BYTES     = size_t(16) << 20;

inline std::atomic<int> &activeLoads() { static std::atomic<int> n{ 0 }; return n; }

// threads for one save's chunks: a few (at most 4, half the hardware threads), fewer while loads run
inline size_t chunkThreads()
{
    unsigned const hw = unsigned( dtfeHardwareThreads() );
    int const others = std::max( 0, activeLoads().load() - 1 );
    return std::max<size_t>( 1, std::min<size_t>( 4, size_t(hw) / size_t(1 + others) / 2 ) );
}

// ... and for one load's chunks: at most 4, the run mode's budget shared among the loads in flight (the composite server
// loads up to 8 partitions at once). A load's chunk threads and its parse threads (parseThreads) take turns more than
// they compete: the parse waits for the next chunk, the inflation for room ahead of the parse.
inline size_t loadChunkThreads()
{
    unsigned const hw = unsigned( dtfeHardwareThreads() );
    int const loads = std::max( 1, activeLoads().load() );
    return std::max<size_t>( 1, std::min<size_t>( 4, size_t(hw) / size_t(loads) ) );
}

/* libdeflate (compiled in when installed, LIBDEFLATE=0 forces zlib): the chunks are whole buffers of known size, what
   its one-shot API wants. The members stay plain gzip, so every build reads every cache.
   LAMINA_TESSELLATION_CACHE_ZLIB=1 uses zlib for both directions. */
inline bool useLibdeflate()
{
#ifdef DTFE_HAVE_LIBDEFLATE
    static bool const v = not Env::flag( "LAMINA_TESSELLATION_CACHE_ZLIB" );
    return v;
#else
    return false;
#endif
}

inline char const *chunkCodecName() { return useLibdeflate() ? "libdeflate" : "zlib"; }

#ifdef DTFE_HAVE_LIBDEFLATE
// one (de)compressor per thread: they are not thread-safe, and cheap to keep
struct LibdeflateFree
{
    void operator()(libdeflate_compressor *c) const { libdeflate_free_compressor( c ); }
    void operator()(libdeflate_decompressor *d) const { libdeflate_free_decompressor( d ); }
};
inline libdeflate_compressor *threadCompressor()
{
    thread_local std::unique_ptr<libdeflate_compressor, LibdeflateFree> c( libdeflate_alloc_compressor( DEFLATE_LEVEL ) );
    return c.get();
}
inline libdeflate_decompressor *threadDecompressor()
{
    thread_local std::unique_ptr<libdeflate_decompressor, LibdeflateFree> d( libdeflate_alloc_decompressor() );
    return d.get();
}
#endif

inline std::vector<char> deflateChunk(std::vector<char> const &in)
{
#ifdef DTFE_HAVE_LIBDEFLATE
    if ( useLibdeflate() )
    {
        std::vector<char> out;
        libdeflate_compressor *c = threadCompressor();
        if ( c == nullptr ) return out;
        out.resize( libdeflate_gzip_compress_bound( c, in.size() ) );
        size_t const n = libdeflate_gzip_compress( c, in.data(), in.size(), out.data(), out.size() );
        if ( n == 0 ) { out.clear(); return out; }
        out.resize( n );
        return out;
    }
#endif
    z_stream z;
    std::memset( &z, 0, sizeof z );
    std::vector<char> out;
    if ( deflateInit2( &z, DEFLATE_LEVEL, Z_DEFLATED, 15 + 16, 8, Z_DEFAULT_STRATEGY ) != Z_OK ) return out;
    out.resize( deflateBound( &z, uLong( in.size() ) ) + 64 );
    z.next_in   = reinterpret_cast<Bytef*>( const_cast<char*>( in.data() ) );
    z.avail_in  = uInt( in.size() );
    z.next_out  = reinterpret_cast<Bytef*>( out.data() );
    z.avail_out = uInt( out.size() );
    int const rc = deflate( &z, Z_FINISH );
    size_t const n = out.size() - z.avail_out;
    deflateEnd( &z );
    if ( rc != Z_STREAM_END ) { out.clear(); return out; }
    out.resize( n );
    return out;
}

// One member, read through its own stream (no shared file position, no pread: the Docker gate is Linux).
inline std::vector<char> inflateChunk(std::string const &path, uint64_t const off, uint64_t const csize,
                                      uint64_t const usize, bool &ok)
{
    ok = false;
    std::vector<char> out;
    std::ifstream f( path.c_str(), std::ios::binary );
    if ( not f ) return out;
    f.seekg( std::streamoff( off ) );
    std::vector<char> in( static_cast<size_t>( csize ) );
    f.read( in.data(), std::streamsize( csize ) );
    if ( not f ) return out;
#ifdef DTFE_HAVE_LIBDEFLATE
    if ( useLibdeflate() )
    {
        libdeflate_decompressor *d = threadDecompressor();
        if ( d == nullptr ) return out;
        out.resize( size_t( usize ) );
        size_t got = 0;
        ok = libdeflate_gzip_decompress( d, in.data(), in.size(), out.data(), out.size(), &got ) == LIBDEFLATE_SUCCESS
             and got == size_t( usize );
        return out;
    }
#endif
    z_stream z;
    std::memset( &z, 0, sizeof z );
    if ( inflateInit2( &z, 15 + 16 ) != Z_OK ) return out;
    out.resize( size_t( usize ) );
    z.next_in   = reinterpret_cast<Bytef*>( in.data() );
    z.avail_in  = uInt( in.size() );
    z.next_out  = reinterpret_cast<Bytef*>( out.data() );
    z.avail_out = uInt( out.size() );
    int const rc = inflate( &z, Z_FINISH );
    ok = ( rc == Z_STREAM_END and z.total_out == usize );
    inflateEnd( &z );
    return out;
}

// The writer: fills CHUNK_BYTES, hands each full chunk to a compressing task (a bounded number in
// flight) and writes the finished members IN ORDER; finish() writes the last one, the index and the footer.
class ChunkDeflateBuf : public std::streambuf
{
public:
    explicit ChunkDeflateBuf(std::ostream &sink) : sink_(sink), cur_(CHUNK_BYTES)
    {
        start_ = uint64_t( sink_.tellp() );
        threads_ = chunkThreads();
        setp( cur_.data(), cur_.data() + cur_.size() );
    }
    ~ChunkDeflateBuf() override { finish(); }
    bool good() const { return ok_; }

    bool finish()
    {
        if ( done_ ) return ok_;
        done_ = true;
        submit();
        while ( not pending_.empty() ) writeFront();
        if ( not ok_ ) return false;
        uint64_t const indexOffset = start_ + written_;
        uint64_t const n = uint64_t( sizes_.size() );
        sink_.write( reinterpret_cast<char const*>(&n), sizeof n );
        for (auto const &cu : sizes_)
        {
            sink_.write( reinterpret_cast<char const*>(&cu.first), sizeof cu.first );
            sink_.write( reinterpret_cast<char const*>(&cu.second), sizeof cu.second );
        }
        sink_.write( reinterpret_cast<char const*>(&indexOffset), sizeof indexOffset );
        sink_.write( CHUNK_FOOTER, 8 );
        if ( not sink_ ) ok_ = false;
        return ok_;
    }

protected:
    int overflow(int c) override
    {
        submit();
        if ( not ok_ ) return traits_type::eof();
        if ( c != traits_type::eof() )
        {
            *pptr() = traits_type::to_char_type( c );
            pbump( 1 );
        }
        return c;
    }
    int sync() override { return ok_ ? 0 : -1; }      // members are whole chunks: a flush emits nothing

private:
    void submit()
    {
        size_t const n = size_t( pptr() - pbase() );
        if ( n == 0 ) return;
        std::vector<char> chunk( cur_.begin(), cur_.begin() + std::ptrdiff_t( n ) );
        size_t const usize = n;
        pending_.push_back( { usize, std::async( std::launch::async, [](std::vector<char> in) { return deflateChunk( in ); },
                                                 std::move( chunk ) ) } );
        while ( pending_.size() > 2 * threads_ ) writeFront();
        setp( cur_.data(), cur_.data() + cur_.size() );
    }
    void writeFront()
    {
        auto item = std::move( pending_.front() );
        pending_.pop_front();
        std::vector<char> const out = item.second.get();
        if ( out.empty() ) { ok_ = false; return; }
        sink_.write( out.data(), std::streamsize( out.size() ) );
        if ( not sink_ ) { ok_ = false; return; }
        sizes_.push_back( { uint64_t( out.size() ), uint64_t( item.first ) } );
        written_ += uint64_t( out.size() );
    }

    std::ostream &sink_;
    std::vector<char> cur_;
    std::deque<std::pair<size_t, std::future<std::vector<char>>>> pending_;
    std::vector<std::pair<uint64_t, uint64_t>> sizes_;       // (compressed, uncompressed) per member
    uint64_t start_ = 0, written_ = 0;
    size_t threads_ = 1;
    bool ok_ = true, done_ = false;
};

// The reader: members inflated ahead (a bounded window of tasks), drained in order.
class ChunkInflateBuf : public std::streambuf
{
public:
    ChunkInflateBuf(std::string path, std::vector<uint64_t> off, std::vector<uint64_t> csize, std::vector<uint64_t> usize)
        : path_(std::move(path)), off_(std::move(off)), csize_(std::move(csize)), usize_(std::move(usize))
    {
        threads_ = loadChunkThreads();
        setg( nullptr, nullptr, nullptr );
    }
    bool good() const { return ok_; }

protected:
    int underflow() override
    {
        if ( not ok_ ) return traits_type::eof();
        while ( pending_.size() < 2 * threads_ and next_ < off_.size() )
        {
            size_t const i = next_++;
            pending_.push_back( std::async( std::launch::async, [this, i]() -> std::pair<bool, std::vector<char>>
            {
                bool ok = false;
                std::vector<char> v = inflateChunk( path_, off_[i], csize_[i], usize_[i], ok );
                return { ok, std::move( v ) };
            } ) );
        }
        if ( pending_.empty() ) return traits_type::eof();
        auto r = pending_.front().get();
        pending_.pop_front();
        if ( not r.first ) { ok_ = false; return traits_type::eof(); }
        cur_ = std::move( r.second );
        if ( cur_.empty() ) return underflow();
        setg( cur_.data(), cur_.data(), cur_.data() + cur_.size() );
        return traits_type::to_int_type( *gptr() );
    }

private:
    std::string path_;
    std::vector<uint64_t> off_, csize_, usize_;
    std::deque<std::future<std::pair<bool, std::vector<char>>>> pending_;
    std::vector<char> cur_;
    size_t next_ = 0, threads_ = 1;
    bool ok_ = true;
};

// After the descriptor: the chunked body's member table (offsets from the file start), or false for a body without
// the chunk marker or with a broken footer or index (a damaged file).
inline bool readChunkIndex(std::istream &is, std::vector<uint64_t> &off, std::vector<uint64_t> &csize,
                           std::vector<uint64_t> &usize)
{
    std::streampos const body = is.tellg();
    char marker[8] = {0};
    is.read( marker, 8 );
    if ( not is or std::memcmp( marker, CHUNK_MARKER, 8 ) != 0 ) return false;
    uint64_t const dataStart = uint64_t( body ) + 8;
    is.seekg( -16, std::ios::end );
    uint64_t indexOffset = 0;
    char footer[8] = {0};
    is.read( reinterpret_cast<char*>(&indexOffset), sizeof indexOffset );
    is.read( footer, 8 );
    if ( not is or std::memcmp( footer, CHUNK_FOOTER, 8 ) != 0 ) return false;
    is.seekg( std::streamoff( indexOffset ) );
    uint64_t n = 0;
    is.read( reinterpret_cast<char*>(&n), sizeof n );
    if ( not is or n > (uint64_t(1) << 32) ) return false;
    off.resize( size_t(n) ); csize.resize( size_t(n) ); usize.resize( size_t(n) );
    uint64_t pos = dataStart;
    for (uint64_t i = 0; i < n; ++i)
    {
        is.read( reinterpret_cast<char*>(&csize[size_t(i)]), sizeof(uint64_t) );
        is.read( reinterpret_cast<char*>(&usize[size_t(i)]), sizeof(uint64_t) );
        off[size_t(i)] = pos;
        pos += csize[size_t(i)];
    }
    return bool( is ) and pos == indexOffset;
}


// "<size>:<mtime>" for a file, or "absent" -- cheap identity that changes whenever the input does
inline std::string fileStamp(std::string const &path) { return cacheFileStamp( path ); }


/* The cache identity. EVERYTHING that can change the tessellation or the per-vertex payload must
   appear here -- a value that is missing is a silently stale cache. Compared verbatim on load, but for the Eulerian
   padding of a Lagrangian-padded partition (cacheDescriptorMatches). */
inline std::string makeDescriptor(User_options const &userOptions)
{
    std::ostringstream d;
    d << "format="   << FORMAT_VERSION << '\n';
#if NO_DIM == 2
    d << "tds2d=ascii17\n";   // 2D triangulations are stored in CGAL's ASCII mode (see tryLoad)
#endif
    // compile-time configuration: changes the payload layout and/or the triangulated coordinates
    // (cache_key_lines.h, shared with the server tuner's scan of this folder)
    d << cacheBuildLines();
    // the inputs themselves
    // canonical paths (canonical_path.h): a relative, symlinked or other-case name of the same file
    // is the same key
    d << "input="    << canonicalPath(userOptions.inputFilename) << ' ' << fileStamp(userOptions.inputFilename) << '\n';
    d << "type="     << userOptions.inputFileType << '\n';
    // the per-vertex scalar payload comes from this dataset. Written only when set, so the
    // descriptors -- and the caches -- of runs without it do not depend on the option.
    if ( not userOptions.scalarDataset.empty() )
        d << "scalarDataset=" << userOptions.scalarDataset << '\n';
    // the blocks that are read and the padding test's points, written only where they are not the default for the same reason
    d << cacheBlocksLine( userOptions ) << cachePaddingTestLine( userOptions );
#ifdef PHASE_SPACE
    d << "lagrange=" << canonicalPath(userOptions.lagrangianInputFilename) << ' '
      << fileStamp(userOptions.lagrangianInputFilename) << '\n';
#endif
    // geometry: box, region and padding all decide which particles enter this triangulation
    d << "MpcUnit="  << userOptions.MpcValue << '\n';
    // periodic data gets image copies in its padding (standard: Eulerian, PS: Lagrangian), so the
    // same input with and without '--periodic' is a DIFFERENT tessellation: without this line a
    // cache written by one mode would be loaded by the other.
    d << "periodic=" << (userOptions.periodicInput?1:0) << '\n';
    d << "box=";
    for (size_t i=0; i<userOptions.boxCoordinates.coords.size(); ++i) d << userOptions.boxCoordinates.coords[i] << ',';
    d << '\n';
    d << "region=" << (userOptions.regionOn?1:0) << (userOptions.regionMpcOn?1:0) << ' ';
    for (size_t i=0; i<userOptions.region.coords.size(); ++i) d << userOptions.region.coords[i] << ',';
    d << '\n';
    d << "padding=";
    for (size_t i=0; i<userOptions.paddingLength.coords.size(); ++i) d << userOptions.paddingLength.coords[i] << ',';
    d << '\n';
    // which partition this file holds
    d << "partition=" << (userOptions.partitionOn?1:0) << ' ';
#ifdef PHASE_SPACE
    if ( userOptions.partitionOn )       // (one that is not split is the same with '--partition 1 1 1' and without)
#endif
    for (size_t i=0; i<userOptions.partition.size(); ++i) d << userOptions.partition[i] << ',';
    d << " partNo=" << userOptions.partNo << '\n';
#ifdef PHASE_SPACE
    /* THE per-partition identity in the PS path. 'partNo' stays -1 for every partition of a Lagrangian split
       (DTFE.cpp psPartitioned), so without this line all partitions would share one descriptor and load the FIRST
       partition's tessellation. The unpadded Lagrangian region plus the globals determine the vertex set; the two
       switches change how the per-tet quantities are normalized before they reach the cached vertices. */
    d << "lagRegion=";
    for (size_t i=0; i<userOptions.lagrangianRegion.coords.size(); ++i)
        d << userOptions.lagrangianRegion.coords[i] << ',';
    d << " subgrid=" << (userOptions.psUseSubgrid?1:0)
      << " deferNorm=" << (userOptions.psDeferNormalization?1:0) << '\n';
    // --ps-lagrangian-padding sets the padded box instead of the Eulerian fraction. Written only when in force (k > 0 on
    // a Lagrangian-partitioned run), so the caches of runs without it keep their descriptor
    if ( userOptions.psLagPadding > Real(0.) and userOptions.partitionOn and userOptions.partNo < 0 )
        d << "lagPadding=" << userOptions.psLagPadding << '\n';
#endif
    /* (The standard binary's per-partition identity needs no line of its own.) A partitioned standard run caches one
       file per thread sub-domain ('partNo' = the thread, 'region' = its sub-box, 'partition' = the thread grid, 'box' =
       its partition's region), or one per partition ('partNo' = the partition, 'region' = its box). The lines above
       name the partition already; a 'partitionRegion' line repeating 'box' would only make every cache miss. */
    // anything that changes WHICH particles are triangulated, or their coordinates. The random SEED belongs here only
    // with '--particle-fraction' (it then decides which particles enter, random.cc); otherwise it only seeds the later
    // method-2 Monte-Carlo, and an unspecified '--seed' is std::rand() per run, so including it would always miss.
    d << "randomSample=" << userOptions.randomSample << '\n';
    if ( userOptions.randomSample >= Real(0.) )
        d << "sampleSeed=" << userOptions.randomSeed << '\n';
    d << "poisson="  << userOptions.poisson << '\n';
    d << "redshiftSpace=" << (userOptions.transformToRedshiftSpaceOn?1:0) << ' ';
    for (size_t i=0; i<userOptions.transformToRedshiftSpace.size(); ++i)
        d << userOptions.transformToRedshiftSpace[i] << ',';
    d << '\n';
    // vertex densities live in the file, and they are normalized by this
    d << "density0=" << userOptions.averageDensity << '\n';
#ifndef PHASE_SPACE
    // ... and summed exactly (triangulation.cpp vertexDensityStarSums, in the run-wide unit 2^-K) or in double, which
    // can differ in the last bit. Written only for the exact sums, so the double sums' caches (the double build) keep
    // the descriptor they have without it
    if ( userOptions.runUnits.starSums( double( userOptions.averageDensity ) ) )
        d << "starSums=run-wide K=" << userOptions.runUnits.K[RU_VERTEX_VOLUME] << '\n';
#endif
    return d.str();
}


/* '<dir>/tess_<descriptor hash>_p<partNo>.tess': the file this run writes. The name derives from the DESCRIPTOR (the
   inputs), never from the output name, so a run with different outputs reuses the tessellation. The descriptor inside
   is still compared on load (cacheDescriptorMatches), so a hash collision cannot produce a wrong load. */
inline std::string ownCachePath(User_options const &userOptions, std::string const &desc)
{
    uint64_t h = 1469598103934665603ull;                  // FNV-1a
    for (size_t i=0; i<desc.size(); ++i)
    {
        h ^= static_cast<unsigned char>( desc[i] );
        h *= 1099511628211ull;
    }
    char hex[17];
    std::snprintf( hex, sizeof hex, "%016llx", (unsigned long long)h );
    std::ostringstream os;
    os << userOptions.tessellationCacheDir << "/tess_" << hex << "_p" << userOptions.partNo << ".tess";
    return os.str();
}
inline std::string ownCachePath(User_options const &userOptions)
{
    return ownCachePath( userOptions, makeDescriptor( userOptions ) );
}

/* The cache file in 'dir' of another name whose descriptor matches 'key' (cacheMatchKey: a twin written with another
   Eulerian '--padding', or a double PS-DTFE build's format 3), '' when there is none; the first by name when there are several. The folder's descriptors
   are read once and again only after it changed (its modification time), so the lookups of a run's partitions cost
   one pass over the folder. */
inline std::string twinCachePath(std::string const &dir, std::string const &key)
{
    struct Scan
    {
        long long mtime = -1;
        std::unordered_map<std::string, std::string> byKey;     // cacheMatchKey -> the first file by name
    };
    static std::mutex mutex;
    static std::unordered_map<std::string, Scan> scans;
    struct stat ds;
    if ( ::stat( dir.c_str(), &ds ) != 0 ) return std::string();
    std::lock_guard<std::mutex> lock( mutex );
    Scan &s = scans[dir];
    if ( s.mtime != (long long)ds.st_mtime )
    {
        s.mtime = (long long)ds.st_mtime;
        s.byKey.clear();
        std::vector<std::string> names;
        if ( DIR *d = ::opendir( dir.c_str() ) )
        {
            while ( struct dirent *e = ::readdir( d ) )
            {
                std::string const name = e->d_name;
                if ( name.size() > 10 and name.compare( 0, 5, "tess_" ) == 0
                     and name.compare( name.size() - 5, 5, ".tess" ) == 0 )
                    names.push_back( name );
            }
            ::closedir( d );
        }
        std::sort( names.begin(), names.end() );
        for (std::string const &name : names)
        {
            std::string const path = dir + "/" + name;
            std::ifstream is( path.c_str(), std::ios::binary );
            char magic[8] = {0};
            uint32_t len = 0;
            if ( not is.read( magic, 8 ) or std::memcmp( magic, MAGIC, 8 ) != 0 ) continue;
            if ( not is.read( reinterpret_cast<char*>(&len), sizeof len ) or len == 0 or len > (1u<<20) ) continue;
            std::string stored( size_t(len), '\0' );
            if ( not is.read( &stored[0], std::streamsize(len) ) ) continue;
            std::string const k = cacheMatchKey( stored );
            if ( k != stored ) s.byKey.emplace( k, path );       // (only a descriptor a twin can stand in for)
        }
    }
    auto const it = s.byKey.find( key );
    return it == s.byKey.end() ? std::string() : it->second;
}

/* The cache file this run reads: its own (ownCachePath) when it is there, else a twin that holds the same tessellation
   (twinCachePath; cache_key_lines.h cacheMatchKey), else its own name. Its occupancy map and flat mesh are the file's
   '.occ' and '.flat'. A rebuild is saved under its own name (save). */
inline std::string cachePath(User_options const &userOptions)
{
    std::string const desc = makeDescriptor( userOptions );
    std::string const own = ownCachePath( userOptions, desc );
    struct stat st;
    if ( ::stat( own.c_str(), &st ) == 0 ) return own;
    std::string const key = cacheMatchKey( desc );
#ifndef PHASE_SPACE
    if ( key == desc ) return own;      // (PS-DTFE looks on: a double build's format-3 file is a twin of its format 4)
#endif
    std::string const twin = twinCachePath( userOptions.tessellationCacheDir, key );
    return twin.empty() ? own : twin;
}


/* Is the cache usable for this run at all? Multi-partition runs ARE cached, one file per partition (PS: keyed by the
 * unpadded Lagrangian region, as 'partNo' stays -1 in a Lagrangian split; standard: per partition or thread
 * sub-domain). The refusal below is for a split with no part named (partitionOn with partNo < 0), which never
 * reaches a build (tests/ps_tessellation_cache_check.sh G2). Checked HERE, not only at option parsing: the
 * auto-tuner turns partitioning on at RUNTIME (auto_tune.h). */
inline bool usable(User_options const &userOptions)
{
#ifdef PHASE_SPACE
    (void)userOptions;
    return true;
#else
    return not ( userOptions.partitionOn and userOptions.partNo < 0 );
#endif
}


// warn once per run that the flag is inert, so a partitioned run does not look like it cached
inline void warnUnusable(User_options const &userOptions)
{
    static bool warned = false;
    if ( warned ) return;
    warned = true;
    MESSAGE::Warning warning( userOptions.verboseLevel );
    warning << "--tessellation-cache is ignored for this tessellation: its options name a partition split "
               "(--partition) but not which part it is; the results are unaffected.\n" << MESSAGE::EndWarning;
}


// free bytes on the volume holding 'dir' (0 when it cannot be determined). LAMINA_TEST_CACHE_FREE: this many (tests/ps_flat_mesh_check.sh)
inline double freeBytes(std::string const &dir)
{
    if ( double const test = Env::real( "LAMINA_TEST_CACHE_FREE", 0. ); test > 0. ) return test;
    struct statvfs vfs;
    if ( ::statvfs( dir.c_str(), &vfs ) != 0 ) return 0.;
    return double(vfs.f_bavail) * double(vfs.f_frsize);
}


// The temp files '<path>.part.<pid>' of writers of THIS cache file that no longer run (a crash or a
// SIGKILL mid-write): removed before a new write, so a killed run does not strand GBs beside the cache.
// A running writer's file is left alone (the per-writer temp names: save()).
inline void removeStaleParts(std::string const &path)
{
    std::string::size_type const slash = path.find_last_of( '/' );
    std::string const dir  = slash == std::string::npos ? std::string( "." ) : path.substr( 0, slash );
    std::string const stem = ( slash == std::string::npos ? path : path.substr( slash + 1 ) ) + ".part.";
    DIR *d = ::opendir( dir.c_str() );
    if ( d == nullptr ) return;
    while ( struct dirent *e = ::readdir( d ) )
    {
        std::string const name = e->d_name;
        if ( name.size() <= stem.size() or name.compare( 0, stem.size(), stem ) != 0 ) continue;
        char *end = nullptr;
        long const pid = std::strtol( name.c_str() + stem.size(), &end, 10 );
        if ( pid <= 0 or end == nullptr or *end != '\0' or pid == long( ::getpid() ) ) continue;
        if ( ::kill( pid_t( pid ), 0 ) == 0 or errno != ESRCH ) continue;   // alive, or not ours to judge
        ::remove( ( dir + "/" + name ).c_str() );
    }
    ::closedir( d );
}


/* ---------------------------------------------------------------- the triangulation, read in blocks
   CGAL's 3D binary format: dimension, n, n points (3 doubles), m, each cell's 4 vertex then 4 neighbour indices
   (size_t, 0 = infinite vertex). This reads the same bytes in blocks (CGAL's reader pays a sentry per number) and
   builds through CGAL's calls in file order (a vertex's cell = the LAST cell naming it), so the loaded triangulation,
   iteration order included, is CGAL's. Only dimension 3 (else a miss); LAMINA_TESSELLATION_CACHE_CGAL_IO=1 uses CGAL's. */

template <class Tr> using Tds_of = typename Tr::Triangulation_data_structure;

inline bool useCgalIO()
{
    static bool const v = Env::flag( "LAMINA_TESSELLATION_CACHE_CGAL_IO" );
    return v;
}

/* Pointer -> ordinal in a CGAL container's iteration order, for the save's index arrays (a CGAL::Unique_hash_map costs most
   of the walk's time and some 24 bytes per cell). The iteration visits each block of a compact container in rising address
   order, so the elements come in runs of consecutive slots: a run is (first address, first ordinal), and a pointer's run is
   the last one starting at or below it. That holds while no two runs interleave in memory: build() answers false when they
   do (the caller then uses the maps), or when the count differs from 'expect'. Read-only once built: any thread may ask. */
template <class T>
class OrdinalRuns
{
public:
    template <class It>
    bool build(It it, It const end, std::size_t const expect)
    {
        struct Run { uintptr_t lo, hi; std::size_t base; };
        std::vector<Run> runs;
        std::size_t i = 0;
        uintptr_t prev = 0;
        for (; it != end; ++it, ++i)
        {
            uintptr_t const a = reinterpret_cast<uintptr_t>( &*it );
            if ( i == 0 or a != prev + sizeof(T) ) runs.push_back( Run{ a, a, i } );
            runs.back().hi = a + sizeof(T);
            prev = a;
        }
        if ( i != expect or runs.empty() ) return false;
        std::sort( runs.begin(), runs.end(), [](Run const &x, Run const &y) { return x.lo < y.lo; } );
        for (std::size_t k = 1; k < runs.size(); ++k)
            if ( runs[k-1].hi > runs[k].lo ) return false;
        lo_.resize( runs.size() );
        base_.resize( runs.size() );
        for (std::size_t k = 0; k < runs.size(); ++k) { lo_[k] = runs[k].lo; base_[k] = runs[k].base; }
        return true;
    }
    // the last run starting at or below p: a branchless search (the halving below compiles to a conditional move, so a
    // lookup costs no mispredicted branches; std::upper_bound's took about twice as long per cell), the same run
    std::size_t operator()(void const *p) const
    {
        uintptr_t const a = reinterpret_cast<uintptr_t>( p );
        uintptr_t const *b = lo_.data();
        std::size_t n = lo_.size();
        while ( n > 1 )
        {
            std::size_t const half = n / 2;
            b = ( b[half] <= a ) ? b + half : b;
            n -= half;
        }
        std::size_t const k = std::size_t( b - lo_.data() );
        return base_[k] + std::size_t( a - lo_[k] ) / sizeof(T);
    }
    std::size_t runs() const { return lo_.size(); }
private:
    std::vector<uintptr_t>   lo_;
    std::vector<std::size_t> base_;
};

// What CGAL's binary operator<< writes for a 3D triangulation (see above), byte for byte, through
// an 8 MB buffer instead of one ostream::write per number. 1 = written, 0 = not a 3D triangulation
// (nothing written: the caller uses CGAL's writer), -1 = the stream refused bytes. The cells' index arrays are formed a
// chunk of cells at a time on the free cores (thread_count.h poolRanges) from OrdinalRuns; the same bytes at any split.
template <class Tr>
inline int writeTriangulationBlocks(std::streambuf &sb, Tr const &dt)
{
    typedef typename Tr::Vertex_handle Vertex_handle;
    typedef typename Tr::Cell_handle   Cell_handle;
    typedef typename Tds_of<Tr>::Vertex VertexT;
    typedef typename Tds_of<Tr>::Cell   CellT;
    static_assert( sizeof(std::size_t) == 8, "the cache format stores size_t as 8 bytes" );
    if ( dt.dimension() != 3 ) return 0;

    std::vector<char> buf;
    buf.reserve( size_t(8) << 20 );
    bool good = true;
    auto flush = [&]()
    {
        if ( not buf.empty() and sb.sputn( buf.data(), std::streamsize( buf.size() ) ) != std::streamsize( buf.size() ) ) good = false;
        buf.clear();
    };
    auto put = [&](void const *p, size_t n)
    {
        if ( buf.size() + n > buf.capacity() ) flush();
        char const *c = static_cast<char const*>( p );
        buf.insert( buf.end(), c, c + n );
    };

    Tds_of<Tr> const &tds = dt.tds();
    int const d = dt.dimension();
    std::size_t const n = dt.number_of_vertices();
    std::size_t const m = tds.number_of_cells();
    put( &d, sizeof d );
    put( &n, sizeof n );
    std::size_t i = 0;
    for (auto it = tds.vertices_begin(); it != tds.vertices_end(); ++it, ++i)
    {
        if ( i == 0 ) continue;                           // the infinite vertex: index 0, no point
        double const xyz[3] = { double( it->point().x() ), double( it->point().y() ), double( it->point().z() ) };
        put( xyz, sizeof xyz );
    }
    if ( i != n + 1 or not dt.is_infinite( tds.vertices_begin() ) ) return -1;
    put( &m, sizeof m );

    // LAMINA_TESSELLATION_CACHE_SAVE_MAPS=1: the maps always (a test aid: tests/ps_tessellation_cache_check.sh (I))
    static bool const forceMaps = Env::flag( "LAMINA_TESSELLATION_CACHE_SAVE_MAPS" );
    OrdinalRuns<VertexT> vRuns;
    OrdinalRuns<CellT>   cRuns;
    bool const runs = not forceMaps
                      and vRuns.build( tds.vertices_begin(), tds.vertices_end(), n + 1 )
                      and cRuns.build( tds.cells_begin(), tds.cells_end(), m );
    if ( Env::flag( "LAMINA_TESSELLATION_CACHE_FINGERPRINT" ) )     // (which numbering a test's save used)
        std::fprintf( stderr, "\nTESS_SAVE_NUMBERING %s %zu %zu\n", runs ? "runs" : "maps", runs ? vRuns.runs() : size_t(0),
                      runs ? cRuns.runs() : size_t(0) );
    if ( not runs )
    {   // the maps (a container whose runs interleave)
        CGAL::Unique_hash_map<Vertex_handle, std::size_t> V;
        i = 0;
        for (auto it = tds.vertices_begin(); it != tds.vertices_end(); ++it, ++i) V[it] = i;
        CGAL::Unique_hash_map<Cell_handle, std::size_t> C( 0, m );
        std::size_t j = 0;
        for (auto it = tds.cells_begin(); it != tds.cells_end(); ++it, ++j)
        {
            C[it] = j;
            std::size_t const v4[4] = { V[it->vertex(0)], V[it->vertex(1)], V[it->vertex(2)], V[it->vertex(3)] };
            put( v4, sizeof v4 );
        }
        for (auto it = tds.cells_begin(); it != tds.cells_end(); ++it)
        {
            std::size_t const n4[4] = { C[it->neighbor(0)], C[it->neighbor(1)], C[it->neighbor(2)], C[it->neighbor(3)] };
            put( n4, sizeof n4 );
        }
        flush();
        return good ? 1 : -1;
    }

    // the cells' vertex indices, then their neighbour indices
    flush();
    std::size_t const chunkCells = std::size_t(1) << 18;
    std::vector<CellT const*> chunk;
    chunk.reserve( chunkCells );
    std::vector<std::size_t> out;
    for (int pass = 0; pass < 2 and good; ++pass)
    {
        bool const neighbours = pass == 1;
        auto emit = [&]()
        {
            out.resize( 4 * chunk.size() );
            poolRanges( chunk.size(), std::size_t(1) << 14, 16, [&](std::size_t const lo, std::size_t const hi)
            {
                for (std::size_t c = lo; c < hi; ++c)
                    for (int k = 0; k < 4; ++k)
                        out[4*c + std::size_t(k)] = neighbours ? cRuns( &*chunk[c]->neighbor( k ) ) : vRuns( &*chunk[c]->vertex( k ) );
            } );
            std::streamsize const bytes = std::streamsize( out.size() * sizeof(std::size_t) );
            if ( sb.sputn( reinterpret_cast<char const*>( out.data() ), bytes ) != bytes ) good = false;
            chunk.clear();
        };
        for (auto it = tds.cells_begin(); it != tds.cells_end() and good; ++it)
        {
            chunk.push_back( &*it );
            if ( chunk.size() == chunkCells ) emit();
        }
        if ( not chunk.empty() and good ) emit();
    }
    return good ? 1 : -1;
}

/* The parse's threads (LAMINA_TESSELLATION_LOAD_THREADS=N sets them; 1 = the one-thread parse): the run mode's budget,
   shared among the loads in flight, at most 8. The structure is the same at every count: the cells are CREATED in file
   order on the calling thread (the containers' iteration order is CGAL's reader's), only the handles they store are set
   on the others, each cell and each vertex by one thread. */
inline size_t parseThreads()
{
    static long const env = Env::integer( "LAMINA_TESSELLATION_LOAD_THREADS", 0 );
    if ( env > 0 ) return size_t( env );
    unsigned const hw = unsigned( dtfeHardwareThreads() );
    int const loads = std::max( 1, activeLoads().load() );
    return std::max<size_t>( 1, std::min<size_t>( 8, size_t(hw) / size_t(loads) ) );
}

// f(begin, end) over [0, n) in contiguous slices, one per thread (the calling thread takes the first)
template <class F>
inline void parallelSlices(size_t const n, size_t threads, F const &f)
{
    threads = std::min( threads, n / 16384 );
    if ( threads <= 1 ) { f( size_t(0), n ); return; }
    std::vector<std::thread> pool;
    pool.reserve( threads - 1 );
    for (size_t t = 1; t < threads; ++t)
        pool.emplace_back( [&f, n, t, threads]() { f( n * t / threads, n * (t + 1) / threads ); } );
    f( size_t(0), n / threads );
    for (std::thread &th : pool) th.join();
}

template <class Tr>
inline bool readTriangulationBlocks(std::streambuf &sb, Tr &dt)
{
    typedef typename Tr::Triangulation_data_structure Tds;
    typedef typename Tr::Vertex_handle                Vertex_handle;
    typedef typename Tr::Cell_handle                  Cell_handle;
    typedef typename Tr::Point                        TrPoint;
    static_assert( sizeof(std::size_t) == 8, "the cache format stores size_t as 8 bytes" );

    auto get = [&sb](void *dst, size_t bytes) -> bool
    {
        char *p = static_cast<char*>( dst );
        while ( bytes > 0 )
        {
            std::streamsize const want = std::streamsize( std::min<size_t>( bytes, size_t(1) << 30 ) );
            std::streamsize const got = sb.sgetn( p, want );
            if ( got <= 0 ) return false;
            p += got;
            bytes -= size_t( got );
        }
        return true;
    };

    int d = 0;
    std::size_t n = 0, m = 0;
    if ( not get( &d, sizeof d ) or not get( &n, sizeof n ) ) return false;
    if ( d != 3 or n == 0 or n > ( size_t(1) << 40 ) ) return false;

    Tds &tds = dt.tds();
    tds.clear();                                       // as CGAL's operator>>: the infinite vertex first
    dt.set_infinite_vertex( tds.create_vertex() );
    tds.set_dimension( 3 );

    std::size_t const BLOCK = size_t(1) << 18;         // vertices per block read
    std::vector<Vertex_handle> V( n + 1 );
    V[0] = dt.infinite_vertex();
    {
        std::vector<double> xyz( 3 * std::min( BLOCK, n ) );
        for (std::size_t i = 1; i <= n; )
        {
            std::size_t const k = std::min( BLOCK, n + 1 - i );
            if ( not get( xyz.data(), k * 3 * sizeof(double) ) ) return false;
            for (std::size_t j = 0; j < k; ++j)
            {
                Vertex_handle const v = tds.create_vertex();
                v->set_point( TrPoint( xyz[3*j], xyz[3*j+1], xyz[3*j+2] ) );
                V[i + j] = v;
            }
            i += k;
        }
    }

    if ( not get( &m, sizeof m ) or m == 0 or m > ( size_t(1) << 42 ) ) return false;
    size_t const T = parseThreads();
    std::size_t const CELLS_PER_BLOCK = size_t(1) << 20;        // cells per block read (32 MB of indices)
    std::vector<Cell_handle> C( m );
    std::vector<std::size_t> idx( 4 * std::min( CELLS_PER_BLOCK, m ) );
    // a vertex's cell is the LAST cell naming it (CGAL's reader sets it at every naming): 1 + that cell's index, the
    // largest one any thread saw, set once all cells are read
    std::unique_ptr<std::atomic<uint64_t>[]> last( new std::atomic<uint64_t>[ n + 1 ] );
    parallelSlices( n + 1, T, [&last](size_t a, size_t b)
    { for (size_t v = a; v < b; ++v) last[v].store( 0, std::memory_order_relaxed ); } );
    std::atomic<bool> bad{ false };
    for (std::size_t i = 0; i < m; )                   // the cells, by their vertices
    {
        std::size_t const k = std::min( CELLS_PER_BLOCK, m - i );
        if ( not get( idx.data(), k * 4 * sizeof(std::size_t) ) ) return false;
        for (std::size_t j = 0; j < k; ++j) C[i + j] = tds.create_cell();      // (in file order: CGAL's iteration order)
        parallelSlices( k, T, [&, i](size_t a, size_t b)
        {
            for (std::size_t j = a; j < b; ++j)
            {
                Cell_handle const c = C[i + j];
                uint64_t const me = uint64_t( i + j ) + 1;
                for (int q = 0; q < 4; ++q)
                {
                    std::size_t const ik = idx[4*j + q];
                    if ( ik > n ) { bad.store( true, std::memory_order_relaxed ); continue; }
                    c->set_vertex( q, V[ik] );
                    uint64_t cur = last[ik].load( std::memory_order_relaxed );
                    while ( cur < me and not last[ik].compare_exchange_weak( cur, me, std::memory_order_relaxed ) ) {}
                }
            }
        } );
        if ( bad.load() ) return false;
        i += k;
    }
    for (std::size_t i = 0; i < m; )                   // their neighbours
    {
        std::size_t const k = std::min( CELLS_PER_BLOCK, m - i );
        if ( not get( idx.data(), k * 4 * sizeof(std::size_t) ) ) return false;
        parallelSlices( k, T, [&, i](size_t a, size_t b)
        {
            for (std::size_t j = a; j < b; ++j)
            {
                Cell_handle const c = C[i + j];
                for (int q = 0; q < 4; ++q)
                {
                    std::size_t const ik = idx[4*j + q];
                    if ( ik >= m ) { bad.store( true, std::memory_order_relaxed ); continue; }
                    c->set_neighbor( q, C[ik] );
                }
            }
        } );
        if ( bad.load() ) return false;
        i += k;
    }
    parallelSlices( n + 1, T, [&](size_t a, size_t b)
    {
        for (size_t v = a; v < b; ++v)
        {
            uint64_t const l = last[v].load( std::memory_order_relaxed );
            if ( l != 0 ) V[v]->set_cell( C[size_t( l - 1 )] );
        }
    } );
    return true;                                       // the cells carry nothing more in this format
}


// LAMINA_TESSELLATION_CACHE_FINGERPRINT=1: after a load, print a hash of the loaded STRUCTURE (every point, the cell it
// stores, every cell's vertex and neighbour indices, in iteration order), so the tests can show that the block reader
// builds exactly what CGAL's reader builds.
template <class Tr>
inline void printStructureFingerprint(Tr const &dt)
{
    typedef typename Tr::Vertex_handle Vertex_handle;
    typedef typename Tr::Cell_handle   Cell_handle;
    std::unordered_map<Vertex_handle, uint64_t, CGAL::Handle_hash_function> vi;
    std::unordered_map<Cell_handle, uint64_t, CGAL::Handle_hash_function>   ci;
    uint64_t k = 0;
    for (auto v = dt.all_vertices_begin(); v != dt.all_vertices_end(); ++v) vi[v] = k++;
    k = 0;
    for (auto c = dt.all_cells_begin(); c != dt.all_cells_end(); ++c) ci[c] = k++;
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](void const *p, size_t n)
    {
        unsigned char const *b = static_cast<unsigned char const*>( p );
        for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    };
    for (auto v = dt.all_vertices_begin(); v != dt.all_vertices_end(); ++v)
    {
        if ( not dt.is_infinite( v ) )
        {
            double const xyz[3] = { v->point().x(), v->point().y(), v->point().z() };
            mix( xyz, sizeof xyz );
        }
        uint64_t const c = ci.at( v->cell() );
        mix( &c, sizeof c );
    }
    for (auto c = dt.all_cells_begin(); c != dt.all_cells_end(); ++c)
        for (int q = 0; q < 4; ++q)
        {
            uint64_t const a[2] = { vi.at( c->vertex( q ) ), ci.at( c->neighbor( q ) ) };
            mix( a, sizeof a );
        }
    // On a line of its own, in ONE write: other threads' progress output may have left the current line open, and
    // the line-buffered stderr would flush the leading newline alone, letting another thread's figure land between.
    char line[96];
    int const n = std::snprintf( line, sizeof line, "\nTESS_FINGERPRINT %zu %zu %016llx\n",
                                 size_t( dt.number_of_vertices() ), size_t( dt.tds().number_of_cells() ),
                                 (unsigned long long)h );
    std::fflush( stderr );
    if ( n > 0 and size_t( n ) < sizeof line and ::write( STDERR_FILENO, line, size_t( n ) ) < 0 ) {}   // a test aid
}


/* ---------------------------------------------------------------- payload (de)serialization
   vertexData is written through its public accessors as flat per-field arrays in finite-vertex-iteration order,
   identical on write and read (CGAL's stream round-trip preserves it; the count check on load asserts it). */

inline void writePayload(std::ostream &os, DT &dt)
{
    size_t const n = dt.number_of_vertices();

    std::vector<Real>     reals;   // weight, density [, velocity][, scalar][, eulerianPos]
    std::vector<uint8_t>  flags;   // bit0 = dummy, bit1 = dummyNeighbor
    size_t perVertex = 2;
#ifdef VELOCITY
    perVertex += noVelComp;
#endif
#ifdef SCALAR
    perVertex += noScalarComp;
#endif
#ifdef PHASE_SPACE
    std::vector<PosReal>  euler;   // format 4: the Eulerian positions in their own PosReal block, after the degrees
    std::vector<uint64_t> ids;
    std::vector<int32_t>  degs;
    euler.reserve( n * NO_DIM );
    ids.reserve( n );
    degs.reserve( n );
#endif
    reals.reserve( n * perVertex );
    flags.reserve( n );

    for (DT::Finite_vertices_iterator v = dt.finite_vertices_begin(); v != dt.finite_vertices_end(); ++v)
    {
        vertexData &info = v->info();
        reals.push_back( info.weight() );
        reals.push_back( info.density() );
#ifdef VELOCITY
        for (size_t c=0; c<noVelComp; ++c) reals.push_back( info.velocity(int(c)) );
#endif
#ifdef SCALAR
        for (size_t c=0; c<noScalarComp; ++c) reals.push_back( info.scalar()[c] );
#endif
#ifdef PHASE_SPACE
        for (int c=0; c<NO_DIM; ++c) euler.push_back( info.eulerianPosition(c) );
        ids.push_back( info.particleID() );
        degs.push_back( info.psDegree() );
#endif
        flags.push_back( uint8_t( (info.isDummy()?1:0) | (info.hasDummyNeighbor()?2:0) ) );
    }

    uint64_t const count = uint64_t( n );
    os.write( reinterpret_cast<char const*>(&count), sizeof count );
    os.write( reinterpret_cast<char const*>(reals.data()), std::streamsize( reals.size()*sizeof(Real) ) );
    os.write( reinterpret_cast<char const*>(flags.data()), std::streamsize( flags.size()*sizeof(uint8_t) ) );
#ifdef PHASE_SPACE
    os.write( reinterpret_cast<char const*>(ids.data()),  std::streamsize( ids.size()*sizeof(uint64_t) ) );
    os.write( reinterpret_cast<char const*>(degs.data()), std::streamsize( degs.size()*sizeof(int32_t) ) );
    os.write( reinterpret_cast<char const*>(euler.data()), std::streamsize( euler.size()*sizeof(PosReal) ) );
#endif
}


// returns false when the payload does not match the loaded structure (treated as a cache miss)
// legacyEuler: a PS format-3 file (legacyEulerDescriptor), its Eulerian positions among the Real values
inline bool readPayload(std::istream &is, DT &dt, bool const legacyEuler = false)
{
    uint64_t count = 0;
    is.read( reinterpret_cast<char*>(&count), sizeof count );
    if ( !is or count != uint64_t(dt.number_of_vertices()) ) return false;

    size_t perVertex = 2;
#ifdef VELOCITY
    perVertex += noVelComp;
#endif
#ifdef SCALAR
    perVertex += noScalarComp;
#endif
#ifdef PHASE_SPACE
    if ( legacyEuler ) perVertex += NO_DIM;
#endif
    size_t const nVert = static_cast<size_t>( count );
    std::vector<Real>    reals( nVert * perVertex );
    std::vector<uint8_t> flags( nVert );
    is.read( reinterpret_cast<char*>(reals.data()), std::streamsize( reals.size()*sizeof(Real) ) );
    is.read( reinterpret_cast<char*>(flags.data()), std::streamsize( flags.size()*sizeof(uint8_t) ) );
#ifdef PHASE_SPACE
    std::vector<uint64_t> ids( nVert );
    std::vector<int32_t>  degs( nVert );
    is.read( reinterpret_cast<char*>(ids.data()),  std::streamsize( ids.size()*sizeof(uint64_t) ) );
    is.read( reinterpret_cast<char*>(degs.data()), std::streamsize( degs.size()*sizeof(int32_t) ) );
    std::vector<PosReal> euler( legacyEuler ? 0 : nVert * NO_DIM );
    if ( not legacyEuler )
        is.read( reinterpret_cast<char*>(euler.data()), std::streamsize( euler.size()*sizeof(PosReal) ) );
#endif
    if ( !is ) return false;

    size_t k = 0, r = 0;
    for (DT::Finite_vertices_iterator v = dt.finite_vertices_begin(); v != dt.finite_vertices_end(); ++v, ++k)
    {
        vertexData &info = v->info();
        // restore the dummy flags FIRST: setDummy() zeroes the density, so it must not run after it
        if ( flags[k] & 1 )      info.setDummy();
        else if ( flags[k] & 2 ) info.setDummyNeighbor();

        info.weight()  = reals[r++];
        info.density() = reals[r++];
#ifdef VELOCITY
        for (size_t c=0; c<noVelComp; ++c) info.velocity(int(c)) = reals[r++];
#endif
#ifdef SCALAR
        for (size_t c=0; c<noScalarComp; ++c) info.scalar()[c] = reals[r++];
#endif
#ifdef PHASE_SPACE
        for (int c=0; c<NO_DIM; ++c)
            info.eulerianPosition(c) = legacyEuler ? PosReal( reals[r++] ) : euler[k*NO_DIM + size_t(c)];
        info.setParticleID( ids[k] );
        info.psDegree() = degs[k];
#endif
    }
    return k == nVert;
}


/* ---------------------------------------------------------------- the window-only load (--grid-window)
   A CPU --grid-window run deposits from the cells that reach its window, and reads beyond them only the stars of their
   vertices (the lazy vertex degrees) and their face neighbours. The window load builds just that part of a cached
   partition: EVERY vertex with its point and payload (the vertex loops, the mass unit and the payload stay the full
   load's), but only the cells within reach -- K0, the finite cells whose Eulerian bounding box, wrapped as psFilterCell
   wraps it and widened by four cells, meets the window (a superset of every cell the deposit's early cull keeps), and L,
   every cell holding a vertex of a K0 cell: such a vertex keeps its whole star, and its cell (the last one naming it) is
   the full load's. The L cells are created in file order, so the finite cells iterate in the full load's order with the
   others left out; a neighbour outside L is one stub cell of four infinite vertices. The file's finite-cell ordinal of
   each loaded cell is kept (windowLoaded), so the deposit groups the cells into the full load's blocks (the bound walk's
   sums, the static thread rule): the window's grids are the full load's bit for bit. LAMINA_WINDOW_LOAD=0: the full load. */

struct WindowLoad
{
    size_t nVertices = 0;          // dt.number_of_vertices() (the record's check)
    size_t nCellsLoaded = 0;       // every cell of the loaded structure, the stub included (tds().number_of_cells())
    uint64_t cellsInFile = 0;      // the file's cells, infinite ones included
    uint64_t finiteInFile = 0;     // ... its finite cells
    std::vector<uint64_t> ord;     // the file's finite-cell ordinal of each loaded finite cell, in iteration order
    bool   degrees = false;        // from a flat mesh (ps_flat_window.h): the vertices hold their degrees, their stars are not here
    double massBound = 0.;         // ... and the bound of the whole tessellation's mass sum, with it
};

inline std::mutex &windowLoadMutex() { static std::mutex m; return m; }
inline std::unordered_map<void const*, std::shared_ptr<WindowLoad const>> &windowLoadTable()
{
    static std::unordered_map<void const*, std::shared_ptr<WindowLoad const>> t;
    return t;
}

// the tessellation is loaded again, cleared or about to go: its window-load record goes
inline void forgetWindowLoad(DT const &dt)
{
    std::lock_guard<std::mutex> lock( windowLoadMutex() );
    windowLoadTable().erase( static_cast<void const*>( &dt ) );
}

// the window-load record of 'dt', or null (a full load, a build, or a record that does not fit it any more)
inline std::shared_ptr<WindowLoad const> windowLoaded(DT const &dt)
{
    std::shared_ptr<WindowLoad const> w;
    {
        std::lock_guard<std::mutex> lock( windowLoadMutex() );
        auto const it = windowLoadTable().find( static_cast<void const*>( &dt ) );
        if ( it == windowLoadTable().end() ) return w;
        w = it->second;
    }
#if NO_DIM == 3
    size_t const nCells = size_t( dt.tds().number_of_cells() );
#else
    size_t const nCells = size_t( dt.tds().number_of_faces() );   // 2D: the cells are faces (no window load is made there)
#endif
    if ( w->nVertices != size_t( dt.number_of_vertices() ) or w->nCellsLoaded != nCells )
        return std::shared_ptr<WindowLoad const>();
    return w;
}

// Whether this partition's load may be the window load: a CPU --grid-window deposit whose loop keeps the window's cells
// (the kept list: no mass audit, halo release or cusp stencil), not the
// server, not on the GPU (the caller rules out point evaluation and the composite server's own loads).
inline bool windowLoadWanted(User_options const &o)
{
#if defined(PHASE_SPACE) && NO_DIM == 3
    static bool const on = Env::integer( "LAMINA_WINDOW_LOAD", 1 ) != 0;
    if ( not on or useCgalIO() or not o.psWindowOn or o.psServe or o.psUseMetal or o.psCausticCusps ) return false;
    if ( o.psHaloRelease > Real(0.) ) return false;
    if ( Env::integer( "LAMINA_MASS_AUDIT", 0 ) != 0 ) return false;
    if ( o.gridSize.size() < size_t(NO_DIM) or o.region.coords.size() < size_t(2*NO_DIM) ) return false;
    for (int d = 0; d < NO_DIM; ++d)
        if ( o.gridSize[d] == 0 or o.psWindowDims[d] == 0
             or not ( double( o.region.coords[2*d+1] ) > double( o.region.coords[2*d] ) ) ) return false;
    return true;
#else
    (void)o;
    return false;
#endif
}

// The chunked body as random-access ranges: chunk i holds the body's bytes [ustart[i], ustart[i+1]).
struct BodyChunks
{
    std::string path;
    std::vector<uint64_t> off, csize, usize, ustart;
    mutable std::vector<char> first;   // chunk 0, once inflated (forChunks serves it from here)
    BodyChunks(std::string p, std::vector<uint64_t> const &o, std::vector<uint64_t> const &c, std::vector<uint64_t> const &u)
        : path( std::move( p ) ), off( o ), csize( c ), usize( u ), ustart( u.size() + 1, 0 )
    {
        for (size_t i = 0; i < u.size(); ++i) ustart[i+1] = ustart[i] + u[i];
    }
    uint64_t total() const { return ustart.back(); }
    size_t chunkAt(uint64_t const pos) const   // the chunk holding body byte pos (< total())
    { return size_t( std::upper_bound( ustart.begin(), ustart.end(), pos ) - ustart.begin() ) - 1; }
};

// One member into the caller's buffers (kept across calls: no allocation, no zeroing per chunk).
inline bool inflateChunkInto(std::string const &path, uint64_t const off, uint64_t const csize, uint64_t const usize,
                             std::vector<char> &in, std::vector<char> &out)
{
    std::ifstream f( path.c_str(), std::ios::binary );
    if ( not f ) return false;
    f.seekg( std::streamoff( off ) );
    if ( in.size() < csize ) in.resize( size_t( csize ) );
    f.read( in.data(), std::streamsize( csize ) );
    if ( not f ) return false;
    if ( out.size() < usize ) out.resize( size_t( usize ) );
#ifdef DTFE_HAVE_LIBDEFLATE
    if ( useLibdeflate() )
    {
        libdeflate_decompressor *d = threadDecompressor();
        if ( d == nullptr ) return false;
        size_t got = 0;
        return libdeflate_gzip_decompress( d, in.data(), size_t( csize ), out.data(), size_t( usize ), &got )
               == LIBDEFLATE_SUCCESS and got == size_t( usize );
    }
#endif
    z_stream z;
    std::memset( &z, 0, sizeof z );
    if ( inflateInit2( &z, 15 + 16 ) != Z_OK ) return false;
    z.next_in   = reinterpret_cast<Bytef*>( in.data() );
    z.avail_in  = uInt( csize );
    z.next_out  = reinterpret_cast<Bytef*>( out.data() );
    z.avail_out = uInt( usize );
    int const rc = inflate( &z, Z_FINISH );
    bool const ok = ( rc == Z_STREAM_END and z.total_out == usize );
    inflateEnd( &z );
    return ok;
}

// f(i, bytes) for every chunk i in [c0, c1] with want(i), inflated on up to T threads (each its own buffers); false
// when a chunk does not inflate. f runs concurrently on different chunks and must not throw.
template <class W, class F>
inline bool forChunks(BodyChunks const &B, size_t const c0, size_t const c1, size_t T, W const &want, F const &f)
{
    if ( c1 < c0 ) return true;
    std::atomic<size_t> next{ c0 };
    std::atomic<bool> bad{ false };
    auto run = [&]()
    {
        std::vector<char> in, out;
        for (size_t i = next++; i <= c1 and not bad.load( std::memory_order_relaxed ); i = next++)
        {
            if ( not want( i ) ) continue;
            if ( i == 0 and B.first.size() >= B.usize[0] ) { f( i, static_cast<char const*>( B.first.data() ) ); continue; }
            bool ok = false;
            try { ok = inflateChunkInto( B.path, B.off[i], B.csize[i], B.usize[i], in, out ); }
            catch ( ... ) { ok = false; }
            if ( not ok ) { bad.store( true ); break; }
            f( i, static_cast<char const*>( out.data() ) );
        }
    };
    T = std::max<size_t>( 1, std::min( T, c1 - c0 + 1 ) );
    std::vector<std::thread> pool;
    for (size_t t = 1; t < T; ++t)
    {
        try { pool.emplace_back( run ); }
        catch ( ... ) { break; }   // (fewer threads)
    }
    run();
    for (std::thread &th : pool) th.join();
    return not bad.load();
}

// The body's bytes [a, b) into dst.
inline bool readRange(BodyChunks const &B, uint64_t const a, uint64_t const b, char *dst, size_t const T)
{
    if ( b <= a ) return true;
    if ( b > B.total() ) return false;
    return forChunks( B, B.chunkAt( a ), B.chunkAt( b - 1 ), T, [](size_t) { return true; },
                      [&](size_t const i, char const *p)
                      {
                          uint64_t const s = std::max( a, B.ustart[i] ), e = std::min( b, B.ustart[i+1] );
                          std::memcpy( dst + ( s - a ), p + ( s - B.ustart[i] ), size_t( e - s ) );
                      } );
}

// f(k, bytes) for every element k of the section [s, e) of E-byte elements that lies in a chunk with want(chunk); an
// element across two chunks (both wanted) is put together first. f runs concurrently on different elements.
template <class W, class F>
inline bool forElements(BodyChunks const &B, uint64_t const s, uint64_t const e, uint64_t const E, size_t const T,
                        W const &want, F const &f)
{
    if ( e <= s ) return true;
    if ( e > B.total() or ( e - s ) % E != 0 or E > 64 ) return false;
    size_t const c0 = B.chunkAt( s ), c1 = B.chunkAt( e - 1 );
    for (size_t i = c0; i < c1; ++i)
        if ( B.usize[i] < 2 * E ) return false;          // (so an element meets at most two chunks)
    size_t const nb = c1 - c0;                           // the chunk boundaries inside the section
    std::vector< std::array<char, 64> > strad( nb );     // the element across boundary b, from both sides
    bool const ok = forChunks( B, c0, c1, T, want, [&](size_t const i, char const *p)
    {
        uint64_t const cs = B.ustart[i], ce = B.ustart[i+1];
        uint64_t const a = std::max( s, cs ), z = std::min( e, ce );
        for (uint64_t k = ( a - s + E - 1 ) / E, kEnd = ( z - s ) / E; k < kEnd; ++k)
            f( size_t( k ), p + ( s + k * E - cs ) );
        if ( i > c0 )                                    // the end of the element across this chunk's start
        {
            uint64_t const es = s + ( ( cs - s ) / E ) * E;
            if ( es < cs ) std::memcpy( strad[i-1-c0].data() + ( cs - es ), p, size_t( es + E - cs ) );
        }
        if ( i < c1 )                                    // the start of the element across its end
        {
            uint64_t const ee = s + ( ( ce - s ) / E ) * E;
            if ( ee < ce ) std::memcpy( strad[i-c0].data(), p + ( ee - cs ), size_t( ce - ee ) );
        }
    } );
    if ( not ok ) return false;
    for (size_t b = 0; b < nb; ++b)
    {
        uint64_t const ce = B.ustart[c0 + b + 1];
        uint64_t const k = ( ce - s ) / E;
        if ( s + k * E < ce and want( c0 + b ) and want( c0 + b + 1 ) ) f( size_t( k ), strad[b].data() );
    }
    return true;
}

// f(t, a, b) on thread t of S over the slice [a, b) of [0, n) (the calling thread takes slice 0)
template <class F>
inline void forSlices(size_t const n, size_t const S, F const &f)
{
    if ( S <= 1 ) { f( size_t(0), size_t(0), n ); return; }
    std::vector<std::thread> pool;
    pool.reserve( S - 1 );
    for (size_t t = 1; t < S; ++t) pool.emplace_back( [&f, n, S, t]() { f( t, n * t / S, n * (t + 1) / S ); } );
    f( size_t(0), size_t(0), n / S );
    for (std::thread &th : pool) th.join();
}

// --grid-window's span test (psSpanTouches, ps_interpolation.cc): does the cell span [lo, hi) meet the window
// [w0, w0 + wN) on an axis of n cells (both may wrap a periodic axis)?
inline bool windowSpanTouches(long lo, long hi, long const n, bool const periodic, long const w0, long const wN)
{
    if ( hi <= lo ) return false;
    if ( not periodic )
    {
        lo = std::max( lo, 0L ); hi = std::min( hi, n );
        if ( hi <= lo ) return false;
    }
    else if ( hi - lo >= n ) return true;
    long A[2][2], Bw[2][2];
    auto pieces = [n](long a, long b, long (&out)[2][2]) -> int
    {
        long const len = b - a;
        a = ( ( a % n ) + n ) % n; b = a + len;
        if ( b <= n ) { out[0][0] = a; out[0][1] = b; return 1; }
        out[0][0] = a; out[0][1] = n; out[1][0] = 0; out[1][1] = b - n; return 2;
    };
    int const na = pieces( lo, hi, A ), nw = pieces( w0, w0 + wN, Bw );
    for (int i = 0; i < na; ++i)
        for (int j = 0; j < nw; ++j)
            if ( A[i][0] < Bw[j][1] and Bw[j][0] < A[i][1] ) return true;
    return false;
}

// a read-only stream over a buffer (the payload, for readPayload)
struct MemReadBuf : std::streambuf
{
    MemReadBuf(char *p, size_t const n) { setg( p, p, p + n ); }
};

/* The window load of a partition (see above): 1 = loaded (the record in 'info'), 0 = not here (the caller clears dt and
   runs the full load, which also judges a damaged file). The body's layout is the block writer's: int d, size_t n, n
   points, size_t m, m x 4 vertex indices, m x 4 neighbour indices, then the payload (writePayload). */
template <class Tr>
inline int readTriangulationWindow(BodyChunks const &B, Tr &dt, User_options const &o, WindowLoad &info,
                                   bool const legacyEuler = false)
{
    typedef typename Tr::Triangulation_data_structure Tds;
    typedef typename Tr::Vertex_handle                Vertex_handle;
    typedef typename Tr::Cell_handle                  Cell_handle;
    typedef typename Tr::Point                        TrPoint;
    static_assert( sizeof(std::size_t) == 8, "the cache format stores size_t as 8 bytes" );
    size_t const T = parseThreads();
    // LAMINA_WINDOW_LOAD_PROFILE=1: the stages' wall times on stderr
    static bool const prof = Env::flag( "LAMINA_WINDOW_LOAD_PROFILE" );
    auto const tStart = std::chrono::steady_clock::now();
    auto tLap = tStart;
    char profLine[512];
    int profLen = 0;
    auto lap = [&](char const *what)
    {
        if ( not prof ) return;
        auto const now = std::chrono::steady_clock::now();
        double const sec = std::chrono::duration<double>( now - tLap ).count();
        tLap = now;
        if ( profLen >= 0 and size_t( profLen ) < sizeof profLine )
            profLen += std::snprintf( profLine + profLen, sizeof profLine - size_t( profLen ), " %s %.3f", what, sec );
    };

    // the counts: n from chunk 0 (inflated once: its points are read again below), m from the body's length (checked
    // against the stored one when the points are read)
    int d = 0;
    uint64_t n = 0, m = 0;
    if ( B.usize.empty() or B.total() < 20 ) return 0;
    {
        std::vector<char> in;
        if ( not inflateChunkInto( B.path, B.off[0], B.csize[0], B.usize[0], in, B.first ) ) return 0;
        if ( B.usize[0] < 12 ) return 0;
        std::memcpy( &d, B.first.data(), 4 );
        std::memcpy( &n, B.first.data() + 4, 8 );
        if ( d != 3 or n == 0 or n > ( uint64_t(1) << 40 ) or 20 + 24 * n > B.total() ) return 0;
    }
    size_t perVertex = 2, eulOff = 2;
#ifdef VELOCITY
    perVertex += noVelComp; eulOff += noVelComp;
#endif
#ifdef SCALAR
    perVertex += noScalarComp; eulOff += noScalarComp;
#endif
    if ( legacyEuler ) perVertex += NO_DIM;   // format 3: the Eulerian positions among the Real values (readPayload)
    uint64_t const eulBlock = 8 + n * ( uint64_t( perVertex * sizeof(Real) ) + 1 + 8 + 4 );   // format 4: PosReal block here
    uint64_t const payBytes = eulBlock + ( legacyEuler ? 0 : n * uint64_t( NO_DIM * sizeof(PosReal) ) );
    if ( B.total() < 20 + 24 * n + payBytes or ( B.total() - 20 - 24 * n - payBytes ) % 64 != 0 ) return 0;
    m = ( B.total() - 20 - 24 * n - payBytes ) / 64;
    if ( m == 0 or m > ( uint64_t(1) << 42 ) ) return 0;
    if ( n + 1 >= uint64_t( UINT32_MAX ) or m >= uint64_t( UINT32_MAX ) ) return 0;   // (32-bit indices below)
    uint64_t const sV = 12, sC = 20 + 24 * n, sN = sC + 32 * m, sP = sN + 32 * m;
    (void)sN;

    Tds &tds = dt.tds();
    tds.clear();                                       // as CGAL's operator>>: the infinite vertex first
    dt.set_infinite_vertex( tds.create_vertex() );
    tds.set_dimension( 3 );
    std::vector<Vertex_handle> V( size_t( n + 1 ) );
    V[0] = dt.infinite_vertex();
    // every vertex, on a thread of its own beside the cells' pass (created in file order: CGAL's iteration order)
    std::atomic<bool> vertsOk{ true };
    std::thread vertexThread( [&]()
    {
        try
        {
            std::vector<double> xyz( size_t( 3 * n + 1 ) );   // the points, then the stored cell count
            if ( not readRange( B, sV, sV + 24 * n + 8, reinterpret_cast<char*>( xyz.data() ), 2 ) ) { vertsOk = false; return; }
            uint64_t mStored = 0;
            std::memcpy( &mStored, &xyz[3 * n], 8 );
            if ( mStored != m ) { vertsOk = false; return; }
            for (size_t i = 1; i <= size_t( n ); ++i)
            {
                Vertex_handle const v = tds.create_vertex();
                v->set_point( TrPoint( xyz[3*(i-1)], xyz[3*(i-1)+1], xyz[3*(i-1)+2] ) );
                V[i] = v;
            }
        }
        catch ( ... ) { vertsOk = false; }
    } );
    struct Join { std::thread &t; ~Join() { if ( t.joinable() ) t.join(); } } joinVertices{ vertexThread };

    // the payload first: its Eulerian positions say which cells are within reach
    std::vector<char> payload( static_cast<size_t>( payBytes ) );
    if ( not readRange( B, sP, sP + payBytes, payload.data(), T ) ) return 0;
    {
        uint64_t count = 0;
        std::memcpy( &count, payload.data(), 8 );
        if ( count != n ) return 0;
    }
    Real const *const reals = reinterpret_cast<Real const*>( payload.data() + 8 );
    char const *const eulerBytes = payload.data() + eulBlock;
    auto const storedEuler = [&](size_t const v, int const k) -> double
    {
        if ( legacyEuler ) return double( reals[v * perVertex + eulOff + size_t(k)] );
        PosReal x;
        std::memcpy( &x, eulerBytes + ( v * NO_DIM + size_t(k) ) * sizeof(PosReal), sizeof x );   // (not aligned)
        return double( x );
    };
    lap( "payload" );

    // each vertex's window-grid cell (floor of its position in cells; 16 bits: a cache-friendly table), INT16_MIN where not
    // finite or more than 30000 cells off (such a cell counts as within reach)
    long ng[NO_DIM], w0[NO_DIM], wN[NO_DIM];
    double lo[NO_DIM], dxd[NO_DIM];
    for (int a = 0; a < NO_DIM; ++a)
    {
        ng[a] = long( o.gridSize[a] );
        w0[a] = long( o.psWindowLo[a] );
        wN[a] = long( o.psWindowDims[a] );
        lo[a] = double( o.region.coords[2*a] );
        dxd[a] = ( double( o.region.coords[2*a+1] ) - lo[a] ) / double( ng[a] );
        if ( ng[a] > 15000 ) return 0;   // (beyond the 16-bit table: the full load)
    }
    std::vector<int16_t> ix( size_t( 3 * ( n + 1 ) ), INT16_MIN );
    forSlices( size_t( n ), std::max<size_t>( 1, std::min<size_t>( T, size_t( n ) / 65536 ) ),
               [&](size_t, size_t const a, size_t const b)
    {
        for (size_t v = a; v < b; ++v)
            for (int k = 0; k < NO_DIM; ++k)
            {
                double const q = ( storedEuler( v, k ) - lo[k] ) / dxd[k];
                if ( q > -30000. and q < 30000. ) ix[3 * ( v + 1 ) + size_t(k)] = int16_t( std::floor( q ) );
            }
    } );
    // within reach (K0): on every axis the cell span, widened by 4 cells, meets the window, unwrapped or wrapped to the
    // nearest image of vertex 0 (the deposit wraps when periodic, in Real: within 4 cells of half the box either image
    // counts), so the test holds whichever rule the deposit applies. The span tests are windowSpanTouches' by tables:
    // pre1 counts the window's cells (as residues) below each cell of the grid, pre2 the same over two box lengths, so a span
    // meets the window when its count is not zero. The thinnest axis of the window goes first (most cells end there).
    std::vector<int32_t> pre1[NO_DIM], pre2[NO_DIM];
    int axisOrder[NO_DIM];
    for (int a = 0; a < NO_DIM; ++a)
    {
        std::vector<char> in( size_t( ng[a] ), 0 );
        if ( wN[a] >= ng[a] ) std::fill( in.begin(), in.end(), char(1) );
        else for (long k = 0; k < wN[a]; ++k) in[size_t( ( ( w0[a] + k ) % ng[a] + ng[a] ) % ng[a] )] = 1;
        pre1[a].assign( size_t( ng[a] ) + 1, 0 );
        pre2[a].assign( 2 * size_t( ng[a] ) + 1, 0 );
        for (long r = 0; r < ng[a]; ++r) pre1[a][size_t(r) + 1] = pre1[a][size_t(r)] + in[size_t(r)];
        for (long r = 0; r < 2 * ng[a]; ++r) pre2[a][size_t(r) + 1] = pre2[a][size_t(r)] + in[size_t( r % ng[a] )];
        axisOrder[a] = a;
    }
    std::sort( axisOrder, axisOrder + NO_DIM, [&](int const x, int const y)
    { return double( wN[x] ) / double( ng[x] ) < double( wN[y] ) / double( ng[y] ); } );
    auto reach = [&](uint32_t const (&vi)[4]) -> bool
    {
        int16_t const *const px[4] = { &ix[3 * size_t( vi[0] )], &ix[3 * size_t( vi[1] )], &ix[3 * size_t( vi[2] )],
                                       &ix[3 * size_t( vi[3] )] };
        for (int ai = 0; ai < NO_DIM; ++ai)
        {
            int const a = axisOrder[ai];
            long const n_ = ng[a];
            long c[4];
            for (int q = 0; q < 4; ++q)
            {
                int16_t const x = px[q][a];
                if ( x == INT16_MIN ) return true;
                c[q] = long( x );
            }
            long rMin = c[0], rMax = c[0], pMin = c[0], pMax = c[0];
            for (int q = 1; q < 4; ++q)
            {
                rMin = std::min( rMin, c[q] ); rMax = std::max( rMax, c[q] );
                long const dd = c[q] - c[0];
                long const e = 2 * ( dd < 0 ? -dd : dd ) - n_;
                if ( e >= -8 and e <= 8 ) return true;
                long const w = 2 * dd > n_ ? c[q] - n_ : 2 * dd < -n_ ? c[q] + n_ : c[q];
                pMin = std::min( pMin, w ); pMax = std::max( pMax, w );
            }
            {   // unwrapped: the span clamped to the grid
                long const lo_ = std::max( rMin - 4, 0L ), hi_ = std::min( rMax + 5, n_ );
                if ( hi_ > lo_ and pre1[a][size_t( hi_ )] != pre1[a][size_t( lo_ )] ) continue;
            }
            {   // wrapped: the span's residues
                long const len = pMax + 9 - pMin;
                if ( len >= n_ ) continue;
                long r = pMin - 4;
                if ( r < 0 or r >= n_ ) r = ( ( r % n_ ) + n_ ) % n_;
                if ( pre2[a][size_t( r + len )] != pre2[a][size_t( r )] ) continue;
            }
            return false;
        }
        return true;
    };

    // the cells' vertices (as 32-bit indices) and the vertices of the cells within reach (S0)
    std::vector<uint32_t> cv( size_t( 4 * m ) );
    std::vector<uint8_t> s0( size_t( n + 1 ), 0 );
    std::atomic<bool> bad{ false };
    bool const cellsOk = forElements( B, sC, sN, 32, T, [](size_t) { return true; }, [&](size_t const k, char const *p)
    {
        uint64_t x[4];
        std::memcpy( x, p, 32 );
        uint32_t vi[4];
        bool finite = true;
        for (int q = 0; q < 4; ++q)
        {
            if ( x[q] > n ) { bad.store( true, std::memory_order_relaxed ); return; }
            vi[q] = uint32_t( x[q] );
            cv[4 * k + size_t(q)] = vi[q];
            finite = finite and vi[q] != 0;
        }
        if ( finite and reach( vi ) )
            for (int q = 0; q < 4; ++q) __atomic_store_n( &s0[vi[q]], uint8_t(1), __ATOMIC_RELAXED );
    } );
    lap( "cells" );
    vertexThread.join();
    lap( "vertices(wait)" );
    if ( not cellsOk or bad.load() or not vertsOk.load() ) return 0;
    std::vector<int16_t>().swap( ix );

    // L: the cells holding a vertex of S0, numbered in file order; the finite ones' file ordinals
    uint32_t const kNoL = UINT32_MAX;
    size_t const mm = size_t( m );
    size_t const S = std::max<size_t>( 1, std::min<size_t>( T, mm / 65536 ) );
    std::vector<uint64_t> nL( S, 0 ), nF( S, 0 ), nLF( S, 0 );
    std::vector<uint32_t> lmap( mm );
    forSlices( mm, S, [&](size_t const t, size_t const a, size_t const b)
    {
        uint64_t l = 0, f = 0, lf = 0;
        for (size_t k = a; k < b; ++k)
        {
            uint32_t const *c = &cv[4 * k];
            bool const finite = c[0] != 0 and c[1] != 0 and c[2] != 0 and c[3] != 0;
            bool const inL = s0[c[0]] or s0[c[1]] or s0[c[2]] or s0[c[3]];
            lmap[k] = inL ? 1u : 0u;
            l += inL; f += finite; lf += inL and finite;
        }
        nL[t] = l; nF[t] = f; nLF[t] = lf;
    } );
    uint64_t totL = 0, totF = 0, totLF = 0;
    std::vector<uint64_t> l0( S ), f0( S ), lf0( S );
    for (size_t t = 0; t < S; ++t)
    {
        l0[t] = totL; f0[t] = totF; lf0[t] = totLF;
        totL += nL[t]; totF += nF[t]; totLF += nLF[t];
    }
    info.ord.assign( size_t( totLF ), 0 );
    forSlices( mm, S, [&](size_t const t, size_t const a, size_t const b)
    {
        uint64_t l = l0[t], f = f0[t], lf = lf0[t];
        for (size_t k = a; k < b; ++k)
        {
            uint32_t const *c = &cv[4 * k];
            bool const finite = c[0] != 0 and c[1] != 0 and c[2] != 0 and c[3] != 0;
            if ( lmap[k] )
            {
                lmap[k] = uint32_t( l++ );
                if ( finite ) info.ord[size_t( lf++ )] = f;
            }
            else lmap[k] = kNoL;
            f += finite;
        }
    } );

    lap( "select" );
    // the L cells, created in file order, then the stub; their vertices (a vertex's cell: the last L cell naming it)
    std::vector<Cell_handle> cellsL( static_cast<size_t>( totL ) );
    for (size_t j = 0; j < cellsL.size(); ++j) cellsL[j] = tds.create_cell();
    Cell_handle const stub = tds.create_cell();
    Vertex_handle const inf = dt.infinite_vertex();
    stub->set_vertices( inf, inf, inf, inf );
    stub->set_neighbors( stub, stub, stub, stub );
    std::unique_ptr<std::atomic<uint32_t>[]> last( new std::atomic<uint32_t>[ size_t( n + 1 ) ] );
    forSlices( size_t( n + 1 ), S, [&](size_t, size_t const a, size_t const b)
    { for (size_t v = a; v < b; ++v) last[v].store( 0, std::memory_order_relaxed ); } );
    std::vector<uint32_t> cvL( 4 * cellsL.size() );          // the L cells' vertex indices, for their faces below
    forSlices( mm, S, [&](size_t, size_t const a, size_t const b)
    {
        for (size_t k = a; k < b; ++k)
        {
            uint32_t const j = lmap[k];
            if ( j == kNoL ) continue;
            Cell_handle const c = cellsL[j];
            for (int q = 0; q < 4; ++q)
            {
                uint32_t const iv = cv[4 * k + size_t(q)];
                cvL[4 * size_t(j) + size_t(q)] = iv;
                c->set_vertex( q, V[iv] );
                uint32_t cur = last[iv].load( std::memory_order_relaxed );
                while ( cur < j + 1 and not last[iv].compare_exchange_weak( cur, j + 1, std::memory_order_relaxed ) ) {}
            }
        }
    } );
    std::vector<uint32_t>().swap( cv );
    std::vector<uint32_t>().swap( lmap );
    lap( "build" );

    // their neighbours, from the faces (the file's neighbour records are not read): in a triangulation a face is shared by
    // exactly two cells, so the cell across face q of an L cell is the other L cell holding the face's three vertices, or,
    // where no L cell does, a cell outside L: the stub. Only faces with a vertex of S0 are paired (both their cells hold it,
    // so both are in L); the deposit crosses no other face (a vertex's star walk crosses the faces holding the vertex), and
    // those keep the stub. Each face goes to the group of its least vertex (a counting sort), and a group's faces are
    // paired by their other two vertices.
    {
        struct FaceRec { uint64_t bc; uint32_t slot; uint32_t pad; };
        size_t const nV1 = size_t( n ) + 1;
        std::unique_ptr<uint32_t[]> cnt( new uint32_t[ nV1 + 1 ] );
        forSlices( nV1 + 1, S, [&](size_t, size_t const a, size_t const b) { std::fill( &cnt[0] + a, &cnt[0] + b, 0u ); } );
        // face q of L cell j: its vertices sorted (a < b < c), or false where none is in S0 (the stub, set here)
        auto faceOf = [&](size_t const j, int const q, uint32_t &a, uint32_t &b, uint32_t &c) -> bool
        {
            uint32_t w[3];
            int k = 0;
            for (int r = 0; r < 4; ++r)
                if ( r != q ) w[k++] = cvL[4 * j + size_t(r)];
            if ( not ( s0[w[0]] or s0[w[1]] or s0[w[2]] ) ) return false;
            if ( w[0] > w[1] ) std::swap( w[0], w[1] );
            if ( w[1] > w[2] ) std::swap( w[1], w[2] );
            if ( w[0] > w[1] ) std::swap( w[0], w[1] );
            a = w[0]; b = w[1]; c = w[2];
            return true;
        };
        // the cell across each face, as an L index (kNoL: the stub), set on the cells in one pass at the end
        std::vector<uint32_t> nbj( 4 * cellsL.size(), kNoL );
        forSlices( cellsL.size(), S, [&](size_t, size_t const lo_, size_t const hi_)
        {
            for (size_t j = lo_; j < hi_; ++j)
                for (int q = 0; q < 4; ++q)
                {
                    uint32_t a, b, c;
                    if ( not faceOf( j, q, a, b, c ) ) continue;
                    if ( S > 1 ) __atomic_fetch_add( &cnt[a + 1], 1u, __ATOMIC_RELAXED );
                    else ++cnt[a + 1];
                }
        } );
        for (size_t v = 0; v < nV1; ++v) cnt[v + 1] += cnt[v];     // cnt[v]: group v's first face
        std::vector<FaceRec> faces( static_cast<size_t>( cnt[nV1] ) );
        std::unique_ptr<uint32_t[]> cur( new uint32_t[ nV1 ] );
        forSlices( nV1, S, [&](size_t, size_t const a, size_t const b) { std::copy( &cnt[0] + a, &cnt[0] + b, &cur[0] + a ); } );
        forSlices( cellsL.size(), S, [&](size_t, size_t const lo_, size_t const hi_)
        {
            for (size_t j = lo_; j < hi_; ++j)
                for (int q = 0; q < 4; ++q)
                {
                    uint32_t a, b, c;
                    if ( not faceOf( j, q, a, b, c ) ) continue;
                    uint32_t const at = S > 1 ? __atomic_fetch_add( &cur[a], 1u, __ATOMIC_RELAXED ) : cur[a]++;
                    faces[at] = FaceRec{ ( uint64_t( b ) << 32 ) | c, uint32_t( 4 * j + size_t(q) ), 0u };
                }
        } );
        cur.reset();
        // each group in order of (b, c), then paired (a group is a few dozen faces: an insertion sort)
        forSlices( nV1, S, [&](size_t, size_t const a, size_t const b)
        {
            for (size_t v = a; v < b and not bad.load( std::memory_order_relaxed ); ++v)
            {
                FaceRec *const g = faces.data() + cnt[v];
                size_t const len = cnt[v + 1] - cnt[v];
                for (size_t i = 1; i < len; ++i)
                {
                    FaceRec const x = g[i];
                    size_t k = i;
                    while ( k > 0 and ( g[k-1].bc > x.bc or ( g[k-1].bc == x.bc and g[k-1].slot > x.slot ) ) ) { g[k] = g[k-1]; --k; }
                    g[k] = x;
                }
                for (size_t i = 0; i < len; )
                {
                    size_t e = i + 1;
                    while ( e < len and g[e].bc == g[i].bc ) ++e;
                    if ( e - i > 2 ) { bad.store( true, std::memory_order_relaxed ); break; }   // (not a triangulation)
                    if ( e - i == 2 )
                    {
                        uint32_t const sx = g[i].slot, sy = g[i + 1].slot;
                        nbj[sx] = sy / 4;
                        nbj[sy] = sx / 4;
                    }
                    i = e;
                }
            }
        } );
        std::vector<FaceRec>().swap( faces );
        forSlices( cellsL.size(), S, [&](size_t, size_t const lo_, size_t const hi_)
        {
            for (size_t j = lo_; j < hi_; ++j)
                for (int q = 0; q < 4; ++q)
                {
                    uint32_t const jn = nbj[4 * j + size_t(q)];
                    cellsL[j]->set_neighbor( q, jn == kNoL ? stub : cellsL[jn] );
                }
        } );
    }
    if ( bad.load() ) return 0;
    lap( "neighbours" );
    forSlices( size_t( n + 1 ), S, [&](size_t, size_t const a, size_t const b)
    {
        for (size_t v = a; v < b; ++v)
        {
            uint32_t const l = last[v].load( std::memory_order_relaxed );
            if ( l != 0 ) V[v]->set_cell( cellsL[l - 1] );
            else if ( v == 0 ) V[v]->set_cell( stub );
        }
    } );

    // the payload, as the full load reads it
    {
        MemReadBuf mb( payload.data(), payload.size() );
        std::istream pin( &mb );
        if ( not readPayload( pin, dt, legacyEuler ) ) return 0;
    }
    lap( "payload-apply" );
    if ( prof )
    {
        std::fprintf( stderr, "LAMINA_WINDOW_LOAD_PROFILE: %zu thread(s), %zu of %zu cells;%s; total %.3f s\n", T,
                      cellsL.size(), size_t( m ), profLine,
                      std::chrono::duration<double>( std::chrono::steady_clock::now() - tStart ).count() );
    }
    info.nVertices = size_t( dt.number_of_vertices() );
    info.nCellsLoaded = cellsL.size() + 1;
    info.cellsInFile = m;
    info.finiteInFile = totF;
    return 1;
}


/* ---------------------------------------------------------------- the two entry points */

// True when this partition's cache file exists and was written for exactly these inputs in this format (the header
// check of tryLoad, without inflating the body; the tests of auto_tune.cc cachedServeSplits). The composite '--serve'
// startup uses it to register a partition without loading its tessellation.
inline bool headerMatches(User_options const &userOptions)
{
    if ( userOptions.tessellationCacheDir.empty() or not usable( userOptions ) ) return false;
    std::ifstream is( cachePath( userOptions ).c_str(), std::ios::binary );
    if ( !is ) return false;
    char magic[8] = {0};
    is.read( magic, 8 );
    if ( !is or std::memcmp( magic, MAGIC, 8 ) != 0 ) return false;
    uint32_t len = 0;
    is.read( reinterpret_cast<char*>(&len), sizeof len );
    if ( !is or len == 0 or len > (1u<<20) ) return false;
    std::string stored( static_cast<size_t>(len), '\0' );
    is.read( &stored[0], std::streamsize(len) );
    if ( !is or not cacheDescriptorMatches( stored, makeDescriptor( userOptions ) ) ) return false;
    char marker[8] = {0};
    is.read( marker, 8 );
    return is and std::memcmp( marker, CHUNK_MARKER, 8 ) == 0;
}


// Loads the tessellation for this partition into 'dt'. Returns false (a miss) when the file is absent, unreadable or
// written for different inputs. The cells keep the file's vertex numbering; a PS-DTFE file holds the canonical vertex
// order (ps_vertex_order.h), so a loaded tessellation needs no pass.
// windowAllowed: the caller's deposit may take the window load (windowLoadWanted decides the rest; windowLoaded tells).
inline bool tryLoad(DT &dt, User_options const &userOptions, bool const windowAllowed = false)
{
    forgetWindowLoad( dt );
    if ( userOptions.tessellationCacheDir.empty() ) return false;
    if ( not usable( userOptions ) ) { warnUnusable( userOptions ); return false; }

    std::string const path = cachePath( userOptions );
    std::ifstream is( path.c_str(), std::ios::binary );
    if ( !is ) return false;

    char magic[8] = {0};
    is.read( magic, 8 );
    if ( !is or std::memcmp( magic, MAGIC, 8 ) != 0 ) return false;

    uint32_t len = 0;
    is.read( reinterpret_cast<char*>(&len), sizeof len );
    if ( !is or len == 0 or len > (1u<<20) ) return false;
    std::string stored( static_cast<size_t>(len), '\0' );
    is.read( &stored[0], std::streamsize(len) );
    if ( !is ) return false;
    std::string const current = makeDescriptor( userOptions );
    if ( not cacheDescriptorMatches( stored, current ) )
    {
        // A miss is normal (different inputs), but "why does my cache never hit?" is otherwise
        // impossible to answer, so name the first line that differs at the highest verbosity.
        MESSAGE::Message message( userOptions.verboseLevel );
        std::istringstream a( stored ), b( current );
        std::string la, lb;
        while ( std::getline( a, la ) )
        {
            if ( not std::getline( b, lb ) or la != lb )
            {
                message << "\t --tessellation-cache MISS: cached '" << la << "' vs current '" << lb << "'\n"
                        << MESSAGE::Flush;
                break;
            }
        }
        return false;   // stale: rebuild
    }

    // Everything past the header is the chunked body (inflated ahead on a few threads); the tessellation and payload
    // are parsed from its stream.
    struct LoadCount { LoadCount() { ++activeLoads(); } ~LoadCount() { --activeLoads(); } } loadCount;
    std::vector<uint64_t> off, csize, usize;
    if ( not readChunkIndex( is, off, csize, usize ) ) return false;   // no chunk marker, or a broken footer/index
    is.close();
#if NO_DIM == 3 && defined(PHASE_SPACE)
    // --grid-window: only the cells within reach of the window (readTriangulationWindow); else, or where it declines, the
    // full load below
    if ( windowAllowed and windowLoadWanted( userOptions ) )
    {
        BodyChunks const body( path, off, csize, usize );
        std::shared_ptr<WindowLoad> info( new WindowLoad );
        int r = 0;
        dt.clear();
        try { r = readTriangulationWindow( body, dt, userOptions, *info, legacyEulerDescriptor( stored ) ); }
        catch ( std::bad_alloc const & ) { r = 0; }
        catch ( std::system_error const & ) { r = 0; }   // (no thread)
        if ( r > 0 )
        {
            std::lock_guard<std::mutex> lock( windowLoadMutex() );
            windowLoadTable()[ static_cast<void const*>( &dt ) ] = info;
            return true;
        }
        dt.clear();
    }
#endif
    std::unique_ptr<std::streambuf> zbufp( new ChunkInflateBuf( path, std::move( off ), std::move( csize ),
                                                                std::move( usize ) ) );
    std::istream zin( zbufp.get() );
    CGAL::IO::set_binary_mode( zin );
    dt.clear();
    bool structureOk = false;
#if NO_DIM == 3     // the block reader is 3D (cells); a 2D build reads through CGAL's own operator
    if ( useCgalIO() )
    {
        zin >> dt;
        structureOk = bool( zin );
    }
    else
    {
        try { structureOk = readTriangulationBlocks( *zbufp, dt ); }
        catch ( std::bad_alloc const & ) { structureOk = false; }
    }
#else
    // 2D: CGAL's Triangulation_data_structure_2 writes its counts with a formatted '<<' even in binary mode, so its
    // binary files never read back; the 2D cache uses CGAL's ASCII mode at 17 significant digits instead (an exact
    // round trip for doubles). The descriptor's 'tds2d=ascii17' line keeps any 2D file without it a miss.
    CGAL::IO::set_ascii_mode( zin );
    zin >> dt;
    // the ASCII text ends before its own trailing whitespace: read through the end marker the
    // writer put there, and exactly one '\n' after it, so the binary payload starts in place
    {
        std::string tok;
        zin >> tok;
        structureOk = bool( zin ) and tok == "DTFE2DEND" and zin.get() == '\n';
    }
    CGAL::IO::set_binary_mode( zin );
#endif
    if ( not structureOk or dt.number_of_vertices() == 0 ) { dt.clear(); return false; }
#if NO_DIM == 3
    if ( Env::flag( "LAMINA_TESSELLATION_CACHE_FINGERPRINT" ) ) printStructureFingerprint( dt );
#endif
    if ( not readPayload( zin, dt, legacyEulerDescriptor( stored ) ) ) { dt.clear(); return false; }
    return true;
}


// the triangulation part of a cache body: in blocks, or through CGAL (LAMINA_TESSELLATION_CACHE_CGAL_IO=1, or
// a triangulation that is not 3D); a refused write leaves the stream bad, which save() reports
template <class Tr>
inline void writeTriangulation(std::ostream &zout, Tr const &dt)
{
#if NO_DIM == 3
    int const r = useCgalIO() ? 0 : writeTriangulationBlocks( *zout.rdbuf(), dt );
#else
    int const r = 0;    // 2D: CGAL's own operator<<, in ASCII mode (see tryLoad)
#endif
    if ( r == 0 )
    {
#if NO_DIM == 2
        CGAL::IO::set_ascii_mode( zout );
        std::streamsize const prec = zout.precision( 17 );
        zout << dt;
        zout << "\nDTFE2DEND\n";       // where the binary payload begins (tryLoad reads through it)
        zout.precision( prec );
        CGAL::IO::set_binary_mode( zout );
#else
        zout << dt;
#endif
    }
    else if ( r < 0 ) zout.setstate( std::ios::badbit );
}


// Writes the tessellation for this partition. Never fatal: on any problem it warns and the run
// continues (the cache is an optimization, not a result).
inline void save(DT &dt, User_options const &userOptions)
{
    if ( userOptions.tessellationCacheDir.empty() ) return;
    if ( not usable( userOptions ) ) { warnUnusable( userOptions ); return; }

    static const double GB = 1024.*1024.*1024.;
    MESSAGE::Warning warning( userOptions.verboseLevel );
    double const need = double(dt.number_of_vertices()) * BYTES_PER_VERTEX;
    double const have = freeBytes( userOptions.tessellationCacheDir );
    if ( have > 0. and need > 0.95*have )
    {
        warning << "--tessellation-cache: not writing ~" << need/GB << " GB for "
                << dt.number_of_vertices() << " vertices -- only " << have/GB
                << " GB free in '" << userOptions.tessellationCacheDir
                << "'. The run is unaffected; free space or drop the flag.\n" << MESSAGE::EndWarning;
        return;
    }

    std::string const path = ownCachePath( userOptions );    // (never a twin's name: cachePath)
    // write aside, rename: a crash leaves no half file. The temp name is this writer's own: two processes saving one
    // partition at once (a batch run beside the composite server) would otherwise truncate one shared '<path>.part'.
    std::string const tmp  = path + ".part." + std::to_string( long( ::getpid() ) );
    removeStaleParts( path );
    {
        std::ofstream os( tmp.c_str(), std::ios::binary | std::ios::trunc );
        if ( !os )
        {
            warning << "--tessellation-cache: cannot write '" << tmp << "'; continuing without caching.\n"
                    << MESSAGE::EndWarning;
            return;
        }
        std::string const desc = makeDescriptor( userOptions );
        uint32_t const len = uint32_t( desc.size() );
        os.write( MAGIC, 8 );
        os.write( reinterpret_cast<char const*>(&len), sizeof len );
        os.write( desc.data(), std::streamsize(desc.size()) );

        // The header above stays uncompressed so a staleness check costs one small read; the
        // tessellation and payload go through zlib in independent chunks (ChunkDeflateBuf, in a scope of its
        // own: the buffer is gone before the file's state is checked below)
        os.write( CHUNK_MARKER, 8 );
        {
            ChunkDeflateBuf zbuf( os );
            std::ostream zout( &zbuf );
            CGAL::IO::set_binary_mode( zout );
            writeTriangulation( zout, dt );
            writePayload( zout, dt );
            zout.flush();
            if ( not zbuf.finish() or not zout )
            {
                warning << "--tessellation-cache: compressing '" << tmp << "' failed; continuing.\n"
                        << MESSAGE::EndWarning;
                os.close();
                ::remove( tmp.c_str() );
                return;
            }
        }
        if ( !os )
        {
            warning << "--tessellation-cache: write of '" << tmp << "' failed (out of space?); continuing.\n"
                    << MESSAGE::EndWarning;
            os.close();
            ::remove( tmp.c_str() );
            return;
        }
    }
    if ( lamina_rename( tmp.c_str(), path.c_str() ) != 0 )
    {
        ::remove( tmp.c_str() );
        warning << "--tessellation-cache: could not finalize '" << path << "'; continuing.\n"
                << MESSAGE::EndWarning;
    }
}

}   // namespace TessellationCache

#endif
