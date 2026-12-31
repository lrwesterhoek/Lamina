/* '--ps-cell-streams K' on the Delaunay path: each grid cell's streams, from the exact deposit's pieces.

   Every piece (one tetrahedron's share of one cell) is a record with labels, and at the end each cell's records join
   into streams (union-find) where their labels match. LAMINA_CELL_STREAMS_JOIN picks the labels:
   - faces (default): the tetrahedron's 4 faces, from their particle IDs (periodic copies keep the original's ID) and
     the orientation (Eulerian Jacobian sign against the Lagrangian one). Pieces of tetrahedra that share a face and
     have one orientation join: a stream is a fold-free patch of the sheet that stays connected inside the cell.
   - vertices: the 4 vertices and the orientation (any shared vertex joins; merges too much, kept as a check).
   - cubes: the Lagrangian cube of the tetrahedron's centroid (LAMINA_CELL_STREAMS_LAG mean particle spacings, default
     0.5) and the orientation, joined across neighbouring cubes (LAMINA_CELL_STREAMS_ADJ: 1 faces, 2 also edges (the
     default), 3 all 26). The threads combine a cell's pieces per cube as they deposit (a small cache each).
   On test boxes against a 64x finer reference, faces found the streams covering at least 10% of a cell in 63% (smooth)
   and 37% (rough) of the multi-stream cells, cubes in 58% and 32%; on crossed sine waves faces split 0.01% of the
   single-stream cells, cubes 0.9%. Both leave small fragments (faces more, in the densest cells): weigh a stream by
   its volume fraction or mass share when counting.

   Memory: the records (40 B each) are kept per x slab of the output grid. Past LAMINA_CELL_STREAMS_GB (default a
   quarter of RAM) the slabs spill to files in '--scratch-dir' (else beside the output); at the end each slab is read
   in groups of cells that fit the budget. A partition keeps its records apart from the others', so that a checkpoint can save
   those of the merged ones ('streams.<i>', below). The mass of each stream is scaled so the streams add up to the cell's own
   '.a_den' (the deposit's normalization), and their volume fractions add up to '.a_streams'. Written as the lattice
   path writes them: '<root>.a_stream_n' (uint32 per cell, x slowest) and '<root>.a_stream_rec' (per kept stream,
   cell by cell, heaviest first: float32 rho_s/rho_bar, the cell volume fraction it covers, mass-weighted vx vy vz). */
#ifndef PS_CELL_STREAMS_H
#define PS_CELL_STREAMS_H

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../output_staging.h"

namespace psCellStreams {

#pragma pack(push, 4)
struct Rec
{
    uint32_t cell;      // in its slab (x slowest)
    uint32_t k[4];      // faces: the tetrahedron's 4 face labels; cubes: the cube key in k[0], k[1] (k[2] = k[3] = 0)
    float mass, vol, mv[3];
};
#pragma pack(pop)
static_assert( sizeof(Rec) == 40, "Rec packs to 40 B" );

struct Slot { uint64_t cell = ~uint64_t(0); uint32_t k[4] = { 0, 0, 0, 0 }; double mass = 0., vol = 0., mv[3] = { 0., 0., 0. }; };

inline bool sameKey(uint32_t const *a, uint32_t const *b) { return a[0] == b[0] && a[1] == b[1] && a[2] == b[2] && a[3] == b[3]; }
inline bool lessKey(uint32_t const *a, uint32_t const *b)
{
    for (int i = 0; i < 4; ++i) if ( a[i] != b[i] ) return a[i] < b[i];
    return false;
}

struct Collector
{
    static constexpr size_t CACHE = size_t(1) << 13;
    int const part;                         // the partition whose pieces it holds (0 without a split)
    std::vector<Slot> cache;                // cubes: made with the first piece
    std::vector<std::vector<Rec>> slab;    // per output slab
    unsigned long long pieces = 0;
    size_t held = 0;                        // records in 'slab'
    explicit Collector(int const p) : part( p ) {}
};

// a partition's records in a checkpoint's 'streams.<i>': slab by slab from byte 'start'
struct Saved { std::string path; long long start = 0; std::vector<size_t> count; unsigned long long pieces = 0; };

struct State
{
    bool on = false;
    std::mutex mutex, fileMutex;
    std::vector<std::unique_ptr<Collector>> collectors;
    bool faces = true;                      // join by shared labels (LAMINA_CELL_STREAMS_JOIN faces or vertices), else cubes
    bool vertices = false;                  // the labels are the 4 vertices (any shared vertex joins), else the 4 faces
    size_t nc = 1;                          // Lagrangian cubes per axis (cubes)
    double lo[3] = { 0., 0., 0. }, L[3] = { 1., 1., 1. };
    // the output grid (a window's cells, else the whole grid) and its slabs of 'layers' x layers
    size_t full[3] = { 1, 1, 1 }, G[3] = { 1, 1, 1 }, wlo[3] = { 0, 0, 0 }, layers = 1, nSlabs = 1;
    std::atomic<size_t> held{ 0 };          // records held in memory, every thread
    size_t budget = 0;                      // records that may be held before the slabs spill
    std::string spillRoot;                  // '<dir>/<name>.<partition>.slab<k>'
    std::map<int, std::vector<size_t>> spilled;   // records written per slab file, by partition
    std::map<int, Saved> saved;             // the partitions whose records a checkpoint has
    // a spill file that could not be written: the records are dropped from then on (a throw inside the
    // deposit's OpenMP loop would end the program) and psCellStreamsFinish reports the error
    std::atomic<bool> failed{ false };
    std::string failure;
};

inline State &state() { static State s; return s; }

// the partition that this thread deposits (the partition loop sets it; the deposit's team takes it from there)
inline int &partition() { thread_local int p = 0; return p; }

inline Collector &collector(int const part)
{
    thread_local Collector *mine = nullptr;
    thread_local State *owner = nullptr;
    State &S = state();
    if ( mine == nullptr || owner != &S || mine->part != part )
    {
        std::lock_guard<std::mutex> lk( S.mutex );
        S.collectors.emplace_back( new Collector( part ) );
        mine = S.collectors.back().get();
        mine->slab.resize( S.nSlabs );
        owner = &S;
    }
    return *mine;
}

inline std::string slabFile(State const &S, int const part, size_t const k)
{
    return S.spillRoot + "." + std::to_string( part ) + ".slab" + std::to_string( k );
}

// every spill file of this output, those of an earlier run that was stopped too
inline void removeSpills(State const &S)
{
    std::string const dir = outputStageDirOf( S.spillRoot ), head = outputStageBaseOf( S.spillRoot ) + ".";
    DIR *d = ::opendir( dir.c_str() );
    if ( !d ) return;
    std::vector<std::string> files;
    while ( dirent *e = ::readdir( d ) )
        if ( std::strncmp( e->d_name, head.c_str(), head.size() ) == 0 ) files.push_back( dir + "/" + e->d_name );
    ::closedir( d );
    for (auto const &f : files) std::remove( f.c_str() );
}

// one thread's held records to the slab files
inline void spill(Collector &C)
{
    State &S = state();
    std::lock_guard<std::mutex> lk( S.fileMutex );
    std::vector<size_t> &spilled = S.spilled[C.part];
    spilled.resize( S.nSlabs, 0 );
    for (size_t k = 0; k < S.nSlabs; ++k)
    {
        std::vector<Rec> &v = C.slab[k];
        if ( v.empty() ) continue;
        std::FILE *f = std::fopen( slabFile( S, C.part, k ).c_str(), "ab" );
        if ( !f || std::fwrite( v.data(), sizeof(Rec), v.size(), f ) != v.size() )
        {
            if ( f ) std::fclose( f );
            if ( !S.failed.exchange( true ) )
                S.failure = "'--ps-cell-streams': cannot write the spill file '" + slabFile( S, C.part, k )
                          + "' (disk full? '--scratch-dir' picks where the spill files go)";
            for (std::vector<Rec> &u : C.slab) std::vector<Rec>().swap( u );
            break;
        }
        std::fclose( f );
        spilled[k] += v.size();
        std::vector<Rec>().swap( v );
    }
    S.held -= C.held;
    C.held = 0;
}

inline void push(Collector &C, Slot const &e)
{
    State &S = state();
    if ( S.failed.load( std::memory_order_relaxed ) ) return;
    uint64_t g = e.cell;
    size_t idx[3];
    for (int d = 2; d >= 0; --d) { idx[d] = size_t( g % S.full[d] ); g /= S.full[d]; }
    size_t w[3];
    for (int d = 0; d < 3; ++d)
    {
        w[d] = ( idx[d] + S.full[d] - S.wlo[d] ) % S.full[d];
        if ( w[d] >= S.G[d] ) return;   // outside the window
    }
    size_t const k = w[0] / S.layers;
    uint32_t const c = uint32_t( ( ( w[0] - k * S.layers ) * S.G[1] + w[1] ) * S.G[2] + w[2] );
    C.slab[k].push_back( Rec{ c, { e.k[0], e.k[1], e.k[2], e.k[3] }, float( e.mass ), float( e.vol ),
                              { float( e.mv[0] ), float( e.mv[1] ), float( e.mv[2] ) } } );
    ++C.held;
    if ( ++S.held > S.budget && C.held > ( size_t(1) << 16 ) ) spill( C );
}

// the cache's pieces to the records (cubes)
inline void flush(Collector &C)
{
    for (Slot const &e : C.cache) if ( e.cell != ~uint64_t(0) ) push( C, e );
    std::vector<Slot>().swap( C.cache );
}

inline bool on() { return state().on; }

inline std::vector<Collector *> collectorsOf(int const part)
{
    State &S = state();
    std::vector<Collector *> out;
    std::lock_guard<std::mutex> lk( S.mutex );
    for (auto const &c : S.collectors) if ( c->part == part ) out.push_back( c.get() );
    return out;
}

// a partition is deposited: past the budget none of its records stay in memory
inline void partitionDone(int const part)
{
    State &S = state();
    if ( !S.on ) return;
    for (Collector *c : collectorsOf( part ))
    {
        flush( *c );
        if ( S.held > S.budget && !S.failed ) spill( *c );
    }
}

inline uint64_t mix64(uint64_t x)
{
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 27; x *= 0x94D049BB133111EBull; x ^= x >> 31;
    return x;
}

// a tetrahedron's key. faces: a label per face from its 3 particle IDs (periodic copies keep their original's ID)
// and the orientation, so two tetrahedra of one orientation that share a face share a label (32 bits: a false match
// needs two of a cell's faces to collide, ~1e-9 a pair). cubes: the Lagrangian cube of the centroid (any periodic
// image) and the orientation.
inline void key(uint64_t const *ids, double const *centroid, bool const sameOrientation, uint32_t *k)
{
    State const &S = state();
    if ( S.faces && S.vertices )
    {
        for (int v = 0; v < 4; ++v)
            k[v] = uint32_t( mix64( mix64( ids[v] + 0x9E3779B97F4A7C15ull ) ^ ( sameOrientation ? 0x5851F42D4C957F2Dull : 0ull ) ) >> 32 );
        std::sort( k, k + 4 );
        return;
    }
    if ( S.faces )
    {
        for (int f = 0; f < 4; ++f)
        {
            uint64_t a[3]; int n = 0;
            for (int v = 0; v < 4; ++v) if ( v != f ) a[n++] = ids[v];
            if ( a[0] > a[1] ) std::swap( a[0], a[1] );
            if ( a[1] > a[2] ) std::swap( a[1], a[2] );
            if ( a[0] > a[1] ) std::swap( a[0], a[1] );
            uint64_t h = mix64( a[0] + 0x9E3779B97F4A7C15ull );
            h = mix64( h ^ ( a[1] + 0x632BE59BD9B4E019ull ) );
            h = mix64( h ^ ( a[2] + 0x8CB92BA72F3D8DD7ull ) ^ ( sameOrientation ? 0x5851F42D4C957F2Dull : 0ull ) );
            k[f] = uint32_t( h >> 32 );
        }
        std::sort( k, k + 4 );
        return;
    }
    uint64_t ix[3];
    for (int d = 0; d < 3; ++d)
    {
        double f = ( centroid[d] - S.lo[d] ) / S.L[d];
        f -= std::floor( f );
        uint64_t c = uint64_t( f * double( S.nc ) );
        if ( c >= S.nc ) c = S.nc - 1;
        ix[d] = c;
    }
    uint64_t const key = ( ( ( ix[0] * S.nc + ix[1] ) * S.nc + ix[2] ) << 1 ) | ( sameOrientation ? 1u : 0u );
    k[0] = uint32_t( key >> 32 ); k[1] = uint32_t( key ); k[2] = k[3] = 0;
}

// one piece (the full grid's flat cell index). cubes: combined in the thread's cache per (cell, key); faces: each
// tetrahedron leaves one piece in a cell, so the piece is a record at once
inline void add(int const part, uint64_t const cell, uint32_t const *k, double const mass, double const vol, double const *v)
{
    Collector &C = collector( part );
    ++C.pieces;
    if ( state().faces )
    {
        Slot e;
        e.cell = cell;
        for (int i = 0; i < 4; ++i) e.k[i] = k[i];
        e.mass = mass; e.vol = vol;
        for (int j = 0; j < 3; ++j) e.mv[j] = mass * v[j];
        push( C, e );
        return;
    }
    uint64_t const k64 = ( uint64_t( k[0] ) << 32 ) | k[1];
    if ( C.cache.empty() ) C.cache.resize( Collector::CACHE );
    uint64_t h = cell * 0x9E3779B97F4A7C15ull ^ ( k64 + 0x632BE59BD9B4E019ull + ( cell << 6 ) );
    h ^= h >> 29;
    Slot &e = C.cache[ h & ( Collector::CACHE - 1 ) ];
    if ( e.cell != cell || !sameKey( e.k, k ) )
    {
        if ( e.cell != ~uint64_t(0) ) push( C, e );
        e = Slot();
        e.cell = cell;
        for (int i = 0; i < 4; ++i) e.k[i] = k[i];
    }
    e.mass += mass;
    e.vol += vol;
    for (int j = 0; j < 3; ++j) e.mv[j] += mass * v[j];
}

// One cell's records joined into its streams, by what the thread keeps for it from cell to cell
struct Joiner
{
    size_t cap = 0;                         // the streams kept: the last of them holds the lighter rest
    int adjacent = 2;                       // cubes: which neighbours join (LAMINA_CELL_STREAMS_ADJ)
    size_t capped = 0, most = 0, kept = 0;  // the cells over the cap, the most streams of a cell, all streams kept
    std::vector<int> parent, order;
    std::vector<uint64_t> faceList;
    std::vector<double> acc;

    // The k records at r (they lose their order) as streams, heaviest first, at the end of 'out': 5 numbers each, the masses scaled to add up to
    // 'density', the volumes per 'cellVol'. How many streams the cell has
    size_t cell(Rec *const r, int k, double const density, double const cellVol, std::vector<float> &out)
    {
        State const &S = state();
        uint64_t const nc = S.nc;
        std::sort( r, r + k, [](Rec const &a, Rec const &b) { return lessKey( a.k, b.k ); } );
        int w = 0;   // (one key from several threads, partitions or cache evictions: summed)
        for (int i = 1; i < k; ++i)
        {
            if ( sameKey( r[i].k, r[w].k ) )
            {
                r[w].mass += r[i].mass; r[w].vol += r[i].vol;
                for (int j = 0; j < 3; ++j) r[w].mv[j] += r[i].mv[j];
            }
            else r[++w] = r[i];
        }
        k = w + 1;
        parent.resize( size_t( k ) );
        for (int i = 0; i < k; ++i) parent[i] = i;
        auto find = [&](int i) { while ( parent[i] != i ) { parent[i] = parent[ parent[i] ]; i = parent[i]; } return i; };
        auto unite = [&](int const i, int const j)
        {
            int const a = find( i ), b = find( j );
            if ( a != b ) parent[ std::max( a, b ) ] = std::min( a, b );
        };
        if ( S.faces )
        {
            // tetrahedra of one orientation that share a face (the labels carry the orientation)
            faceList.clear();
            for (int i = 0; i < k; ++i)
                for (int f = 0; f < 4; ++f) faceList.push_back( ( uint64_t( r[i].k[f] ) << 32 ) | uint32_t( i ) );
            std::sort( faceList.begin(), faceList.end() );
            for (size_t q = 1; q < faceList.size(); ++q)
                if ( ( faceList[q] >> 32 ) == ( faceList[q-1] >> 32 ) )
                    unite( int( uint32_t( faceList[q] ) ), int( uint32_t( faceList[q-1] ) ) );
        }
        else
            for (int i = 0; i < k; ++i)
            {
                uint64_t const key = ( uint64_t( r[i].k[0] ) << 32 ) | r[i].k[1];
                uint64_t const st = key >> 1, sg = key & 1;
                long const ix = long( st / ( nc * nc ) ), iy = long( ( st / nc ) % nc ), iz = long( st % nc );
                auto wrap = [&](long v) { v %= long( nc ); return uint64_t( v < 0 ? v + long( nc ) : v ); };
                for (int dx = -1; dx <= 1; ++dx)
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dz = -1; dz <= 1; ++dz)
                        {
                            int const off = std::abs( dx ) + std::abs( dy ) + std::abs( dz );
                            if ( off == 0 || off > adjacent ) continue;
                            uint64_t const nk = ( ( ( wrap( ix + dx ) * nc + wrap( iy + dy ) ) * nc + wrap( iz + dz ) ) << 1 ) | sg;
                            if ( nk < key ) continue;   // each pair once, from its lower key
                            uint32_t const want[4] = { uint32_t( nk >> 32 ), uint32_t( nk ), 0u, 0u };
                            Rec const *f = std::lower_bound( r, r + k, want, [](Rec const &a, uint32_t const *v) { return lessKey( a.k, v ); } );
                            if ( f != r + k && sameKey( f->k, want ) ) unite( i, int( f - r ) );
                        }
            }
        acc.assign( size_t(k) * 5, 0. );
        double massSum = 0.;
        for (int i = 0; i < k; ++i)
        {
            double *const s = &acc[ size_t( find( i ) ) * 5 ];
            s[0] += r[i].mass; s[1] += r[i].vol; massSum += r[i].mass;
            for (int j = 0; j < 3; ++j) s[2+j] += r[i].mv[j];
        }
        order.clear();
        for (int i = 0; i < k; ++i) if ( parent[i] == i ) order.push_back( i );
        std::sort( order.begin(), order.end(), [&](int const a, int const b)
                   { return acc[5*a] != acc[5*b] ? acc[5*a] > acc[5*b] : a < b; } );
        size_t const ns = order.size(), keep = std::min( ns, cap );
        most = std::max( most, ns );
        kept += keep;
        if ( ns > keep )
        {
            ++capped;
            double *const last = &acc[ size_t( order[keep-1] ) * 5 ];
            for (size_t q = keep; q < ns; ++q)
                for (int j = 0; j < 5; ++j) last[j] += acc[ size_t( order[q] ) * 5 + j ];
        }
        // the cell's own density, shared by the streams' masses (the deposit's normalization)
        double const scale = massSum > 0. ? density / massSum : 0.;
        for (size_t q = 0; q < keep; ++q)
        {
            double const *const s = &acc[ size_t( order[q] ) * 5 ];
            out.push_back( float( s[0] * scale ) );
            out.push_back( float( s[1] / cellVol ) );
            for (int j = 0; j < 3; ++j) out.push_back( float( s[0] > 0. ? s[2+j] / s[0] : 0. ) );
        }
        return ns;
    }
};

/* ---- '--resume': a checkpoint (partition_checkpoint.h) writes, BEFORE its manifest, the records of each merged partition not
   saved yet to '<checkpoint dir>/streams.<i>' (a text header, then the records slab by slab; temp file, fsync, rename), and
   the run's end reads them there. The reduction sorts each cell's records, so the outputs are those of an uninterrupted run. ---- */
static char const *const STREAMS_MAGIC = "LAMINA-PS-STREAMS 1";

// what a record's labels were made with
inline std::string labels(State const &S)
{
    return std::string( S.vertices ? "vertices " : S.faces ? "faces " : "cubes " ) + std::to_string( S.nc );
}

inline double unsavedBytes(std::vector<char> const &merged)
{
    State &S = state();
    if ( !S.on ) return 0.;
    size_t n = 0;
    for (size_t i = 0; i < merged.size(); ++i)
        if ( merged[i] && !S.saved.count( int(i) ) )
            for (Collector const *c : collectorsOf( int(i) )) n += c->held;
    std::lock_guard<std::mutex> lk( S.fileMutex );
    for (auto const &kv : S.spilled)
        if ( size_t( kv.first ) < merged.size() && merged[size_t( kv.first )] ) for (size_t const m : kv.second) n += m;
    return double( n ) * double( sizeof(Rec) );
}

inline bool save(std::string const &dir, std::string const &hash, std::vector<char> const &merged, std::string &why)
{
    State &S = state();
    if ( !S.on ) return true;
    for (size_t i = 0; i < merged.size(); ++i)
    {
        int const part = int(i);
        if ( !merged[i] || S.saved.count( part ) ) continue;
        std::vector<Collector *> const mine = collectorsOf( part );
        Saved out;
        for (Collector *c : mine) { flush( *c ); out.pieces += c->pieces; }
        std::vector<size_t> spilled;
        {
            std::lock_guard<std::mutex> lk( S.fileMutex );
            if ( S.failed ) { why = S.failure; return false; }
            if ( S.spilled.count( part ) ) spilled = S.spilled[part];
        }
        spilled.resize( S.nSlabs, 0 );
        out.count = spilled;
        for (Collector const *c : mine) for (size_t k = 0; k < S.nSlabs; ++k) out.count[k] += c->slab[k].size();
        std::ostringstream h;
        h << STREAMS_MAGIC << "\nhash " << hash << "\npartition " << part << "\nlabels " << labels( S ) << "\nlayers " << S.layers
          << "\npieces " << out.pieces << "\nrecords";
        for (size_t const n : out.count) h << ' ' << n;
        h << "\nheader-end\n";
        std::string const header = h.str();
        out.start = (long long)header.size();
        out.path = dir + "/streams." + std::to_string( part );
        std::string const tmp = out.path + ".tmp." + std::to_string( long( ::getpid() ) );
        std::FILE *f = std::fopen( tmp.c_str(), "wb" );
        if ( !f ) { why = "cannot write '" + tmp + "': " + std::strerror( errno ); return false; }
        bool ok = std::fwrite( header.data(), 1, header.size(), f ) == header.size();
        std::vector<Rec> buf;
        for (size_t k = 0; k < S.nSlabs && ok; ++k)
        {
            if ( spilled[k] > 0 )
            {
                std::FILE *in = std::fopen( slabFile( S, part, k ).c_str(), "rb" );
                ok = in != nullptr;
                buf.resize( size_t(1) << 18 );
                for (size_t left = spilled[k]; ok && left > 0; )
                {
                    size_t const n = std::min( left, buf.size() );
                    ok = std::fread( buf.data(), sizeof(Rec), n, in ) == n && std::fwrite( buf.data(), sizeof(Rec), n, f ) == n;
                    left -= n;
                }
                if ( in ) std::fclose( in );
            }
            for (Collector const *c : mine)
                if ( ok ) ok = std::fwrite( c->slab[k].data(), sizeof(Rec), c->slab[k].size(), f ) == c->slab[k].size();
        }
        ok = ok && std::fflush( f ) == 0 && ::fsync( ::fileno( f ) ) == 0;
        int const err = errno;
        ok = ( std::fclose( f ) == 0 ) && ok;
        if ( !ok || lamina_rename( tmp.c_str(), out.path.c_str() ) != 0 )
        {
            why = "writing the stream records '" + tmp + "' failed: " + std::strerror( ok ? errno : err );
            std::remove( tmp.c_str() );
            return false;
        }
        for (Collector *c : mine)
        {
            for (std::vector<Rec> &v : c->slab) std::vector<Rec>().swap( v );
            S.held -= c->held;
            c->held = 0;
            c->pieces = 0;
        }
        for (size_t k = 0; k < S.nSlabs; ++k) if ( spilled[k] > 0 ) std::remove( slabFile( S, part, k ).c_str() );
        std::lock_guard<std::mutex> lk( S.fileMutex );
        S.spilled.erase( part );
        S.saved[part] = out;
    }
    return true;
}

// before the first piece: the checkpoint's slabs are this run's too
inline bool load(std::string const &dir, std::string const &hash, std::vector<char> const &merged, std::string &why)
{
    State &S = state();
    if ( !S.on ) return true;
    for (size_t i = 0; i < merged.size(); ++i)
    {
        if ( !merged[i] ) continue;
        Saved in;
        in.path = dir + "/streams." + std::to_string( i );
        std::ifstream f( in.path, std::ios::binary );
        std::string line, head, madeWith;
        size_t layers = 0;
        long long part = -1;
        bool ended = false;
        if ( !f ) { why = "the stream records of partition " + std::to_string( i ) + " ('" + in.path + "') are missing"; return false; }
        if ( !std::getline( f, line ) || line != STREAMS_MAGIC ) { why = "'" + in.path + "' is not a stream-record file"; return false; }
        while ( !ended && std::getline( f, line ) )
        {
            std::istringstream ls( line );
            std::string tag;
            ls >> tag;
            if ( tag == "header-end" ) ended = true;
            else if ( tag == "hash" ) ls >> head;
            else if ( tag == "partition" ) ls >> part;
            else if ( tag == "labels" ) madeWith = line.substr( std::min( line.size(), size_t(7) ) );
            else if ( tag == "layers" ) ls >> layers;
            else if ( tag == "pieces" ) ls >> in.pieces;
            else if ( tag == "records" ) { size_t n; while ( ls >> n ) in.count.push_back( n ); }
        }
        if ( !ended || head != hash || part != (long long)i )
        { why = "'" + in.path + "' belongs to another run or partition"; return false; }
        if ( madeWith != labels( S ) )
        {
            why = "the stream records were joined by '" + madeWith + "', this run joins them by '" + labels( S )
                + "' (LAMINA_CELL_STREAMS_JOIN, LAMINA_CELL_STREAMS_LAG)";
            return false;
        }
        if ( S.saved.empty() && layers > 0 ) { S.layers = layers; S.nSlabs = ( S.G[0] + layers - 1 ) / layers; }
        size_t n = 0;
        for (size_t const m : in.count) n += m;
        in.start = (long long)f.tellg();
        struct stat st;
        if ( layers != S.layers || in.count.size() != S.nSlabs || ::stat( in.path.c_str(), &st ) != 0
             || (long long)st.st_size != in.start + (long long)( n * sizeof(Rec) ) )
        { why = "'" + in.path + "' does not hold the records its header lists (cut or damaged)"; return false; }
        S.saved[int(i)] = in;
    }
    return true;
}

} // namespace psCellStreams

#endif
