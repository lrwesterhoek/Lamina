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
   in groups of cells that fit the budget. The mass of each stream is scaled so the streams add up to the cell's own
   '.a_den' (the deposit's normalization), and their volume fractions add up to '.a_streams'. Written as the lattice
   path writes them: '<root>.a_stream_n' (uint32 per cell, x slowest) and '<root>.a_stream_rec' (per kept stream,
   cell by cell, heaviest first: float32 rho_s/rho_bar, the cell volume fraction it covers, mass-weighted vx vy vz). */
#ifndef PS_CELL_STREAMS_H
#define PS_CELL_STREAMS_H

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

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
    std::vector<Slot> cache = std::vector<Slot>( CACHE );
    std::vector<std::vector<Rec>> slab;    // per output slab
    unsigned long long pieces = 0;
    size_t held = 0;                        // records in 'slab'
};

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
    std::string spillRoot;                  // '<dir>/<name>.slab<k>'
    std::vector<size_t> spilled;            // records written per slab file
    // a spill file that could not be written: the records are dropped from then on (a throw inside the
    // deposit's OpenMP loop would end the program) and psCellStreamsFinish reports the error
    std::atomic<bool> failed{ false };
    std::string failure;
};

inline State &state() { static State s; return s; }

inline Collector &collector()
{
    thread_local Collector *mine = nullptr;
    thread_local State *owner = nullptr;
    State &S = state();
    if ( mine == nullptr || owner != &S )
    {
        std::lock_guard<std::mutex> lk( S.mutex );
        S.collectors.emplace_back( new Collector );
        mine = S.collectors.back().get();
        mine->slab.resize( S.nSlabs );
        owner = &S;
    }
    return *mine;
}

inline std::string slabFile(State const &S, size_t const k) { return S.spillRoot + ".slab" + std::to_string( k ); }

// one thread's held records to the slab files
inline void spill(Collector &C)
{
    State &S = state();
    std::lock_guard<std::mutex> lk( S.fileMutex );
    for (size_t k = 0; k < S.nSlabs; ++k)
    {
        std::vector<Rec> &v = C.slab[k];
        if ( v.empty() ) continue;
        std::FILE *f = std::fopen( slabFile( S, k ).c_str(), "ab" );
        if ( !f || std::fwrite( v.data(), sizeof(Rec), v.size(), f ) != v.size() )
        {
            if ( f ) std::fclose( f );
            if ( !S.failed.exchange( true ) )
                S.failure = "'--ps-cell-streams': cannot write the spill file '" + slabFile( S, k )
                          + "' (disk full? '--scratch-dir' picks where the spill files go)";
            for (std::vector<Rec> &u : C.slab) std::vector<Rec>().swap( u );
            break;
        }
        std::fclose( f );
        S.spilled[k] += v.size();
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

inline bool on() { return state().on; }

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
inline void add(uint64_t const cell, uint32_t const *k, double const mass, double const vol, double const *v)
{
    Collector &C = collector();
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

} // namespace psCellStreams

#endif
