/* The shared-face deposit's driver (mesh_deposit.h): blocks of neighbouring tetrahedra, their faces matched and cut once each
   (mesh_faces.h), each block's sums added to the pass's words cell by cell. */

#include "mesh_deposit.h"
#include "mesh_faces.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#include "../thread_count.h"

namespace meshDeposit
{
namespace
{
using meshFaces::Block;
using meshFaces::CellSums;
using meshFaces::Cut;
using meshFaces::Edge;
using meshFaces::Jump;
using meshFaces::Slopes;
using meshFaces::Sweep;
using meshFaces::Vec;
using meshFaces::Weighted;
using meshFaces::WeightedSums;
using meshFaces::Whole;

double now() { return std::chrono::duration<double>( std::chrono::steady_clock::now().time_since_epoch() ).count(); }

// the outward faces of a positively oriented tetrahedron, opposite its vertices 0 .. 3
int const FACE[4][3] = { { 1, 2, 3 }, { 0, 3, 2 }, { 0, 1, 3 }, { 0, 2, 1 } };

// one tetrahedron's field, times its orientation in the grid's space (mesh_faces.h, SIGNS)
struct Field
{
    double r, o, g[3], p[3];
};
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wignored-attributes"   // (a vector's elements have the type's natural alignment: more than asked)
// ... and what the sums weighted by the density take from it: rho, rho dv/dz and rho dv/dz dv/dz (mesh_faces.h, Weighted). All 0 for a
// tetrahedron whose own sums went to their cells without the faces (Whole)
struct Dense
{
    double r;
    Vec p;
    meshFaces::Pair h;
};
#pragma GCC diagnostic pop

// One lock per column of the sub-box (shared by hash): a column's words are added under it, so the adds are plain ones
struct ColumnLocks
{
    static constexpr size_t N = size_t( 1 ) << 14;
    std::vector<std::atomic<unsigned char>> flag = std::vector<std::atomic<unsigned char>>( N );
    static size_t slot(size_t const col) { return ( uint64_t( col ) * 0x9E3779B97F4A7C15ull ) >> 50; }
    struct Guard
    {
        std::atomic<unsigned char> &f;
        Guard(ColumnLocks &l, size_t const col) : f( l.flag[slot( col )] )
        {
            for (int spins = 0; f.exchange( 1, std::memory_order_acquire ) != 0; )
                while ( f.load( std::memory_order_relaxed ) != 0 )
                    if ( ++spins > 200 ) std::this_thread::yield();
        }
        ~Guard() { f.store( 0, std::memory_order_release ); }
        Guard(Guard const&) = delete;
        Guard& operator=(Guard const&) = delete;
    };
};

// A block's size: its box holds at most 'cells', and above half of that no more than 'crowd' times its tetrahedra (else it is mostly
// empty: a block stretched by a filament or torn by a fold). Halving a block costs faces on its new boundary, so not before that:
// timed on cosmological boxes at 1.6, 2.2, 4.5 and 9 cells per particle spacing. And its vertices' numbers fit 16 bits
struct Limits
{
    static constexpr int FACES = meshFaces::SUM_FACES, WEIGHTED = meshFaces::SUM_MOMENTUM;
    static size_t cells(int const S)
    {   // (at most 32 MB a thread, one tetrahedron alone four times that)
        size_t n = S & FACES ? size_t( 1 ) << 16 : size_t( 1 ) << 18;
        while ( S & WEIGHTED && n * size_t( meshFaces::stride( S ) ) > size_t( 1 ) << 22 ) n /= 2;
        return n;
    }
    static size_t crowd(int const S) { return S & FACES ? 1000 : 8000; }
    // (the sums over faces keep 200 bytes an edge: a block's fit in the second cache. Timed at 1500 to 16000)
    static size_t tets(int const S) { return S & FACES ? 3000 : 16000; }
};

// The box of tetrahedra t[0 .. n), in cells
void boxOf(Mesh const &mesh, uint32_t const *const t, size_t const n, long (&first)[3], long (&cells)[3])
{
    double lo[3] = { 1e300, 1e300, 1e300 }, hi[3] = { -1e300, -1e300, -1e300 };
    for (size_t i = 0; i < n; ++i)
        for (int c = 0; c < 4; ++c)
        {
            double const *const p = &mesh.x[3 * size_t( mesh.tet[4 * size_t( t[i] ) + c] )];
            for (int d = 0; d < 3; ++d) { lo[d] = std::min( lo[d], p[d] ); hi[d] = std::max( hi[d], p[d] ); }
        }
    for (int d = 0; d < 3; ++d)
    {
        first[d] = long( std::ceil( lo[d] ) ) - 1;   // (what lies in a grid plane belongs to the cell below it)
        cells[d] = long( std::floor( hi[d] ) ) - first[d] + 1;
    }
}

/* The tetrahedra t[0 .. n) as blocks: block(t, n, first, cells) once their box fits (Limits; along 'axis', if one is given, at most
   'tall' cells), else each part of them, halved by the tetrahedra's centres. One tetrahedron alone is a block whatever its box. */
struct Splitter
{
    struct Box { int32_t first[4], last[4]; };       // a tetrahedron's box in cells: 3 lanes in use, 'last' negated (all minima)
    std::vector<Box> box;
    std::vector<float> centre;                       // 3 a tetrahedron: the sums of its vertices' coordinates
    std::vector<uint32_t> own, at, high;             // the tetrahedra as they came, their places in that list, and room for a part
    std::vector<float> sample;

    static MESH_INLINE void add(Box &b, Box const &a)
    {
        for (int d = 0; d < 4; ++d) { b.first[d] = std::min( b.first[d], a.first[d] ); b.last[d] = std::min( b.last[d], a.last[d] ); }
    }
    static Box none()
    {
        int32_t const m = std::numeric_limits<int32_t>::max();
        return Box{ { m, m, m, m }, { m, m, m, m } };
    }

    template <class F>
    void operator()(Mesh const &mesh, int const S, int const axis, long const tall, uint32_t *const t, size_t const n, F const &block)
    {
        long first[3], cells[3];
        boxOf( mesh, t, n, first, cells );
        if ( fits( S, axis, tall, n, cells ) ) { block( t, n, first, cells ); return; }
        own.assign( t, t + n );
        at.resize( n ); high.resize( n ); box.resize( n ); centre.resize( 3 * n );
        for (size_t i = 0; i < n; ++i)
        {
            uint32_t const *const v = &mesh.tet[4 * size_t( own[i] )];
            double const *const a = &mesh.x[3 * size_t( v[0] )], *const b = &mesh.x[3 * size_t( v[1] )];
            double const *const c = &mesh.x[3 * size_t( v[2] )], *const e = &mesh.x[3 * size_t( v[3] )];
            Box &B = box[i];
            for (int d = 0; d < 3; ++d)
            {   // (as boxOf)
                double const lo = std::min( std::min( a[d], b[d] ), std::min( c[d], e[d] ) ), hi = std::max( std::max( a[d], b[d] ), std::max( c[d], e[d] ) );
                B.first[d] = int32_t( std::ceil( lo ) ) - 1;
                B.last[d] = -int32_t( std::floor( hi ) );
                centre[3 * i + size_t( d )] = float( a[d] + b[d] + c[d] + e[d] );
            }
            B.first[3] = B.last[3] = 0;
            at[i] = uint32_t( i );
        }
        Box all = none();
        for (size_t i = 0; i < n; ++i) add( all, box[i] );
        part( S, axis, tall, t, 0, n, all, block );
    }

    static bool fits(int const S, int const axis, long const tall, size_t const n, long const (&cells)[3])
    {
        if ( n == 1 ) return true;
        if ( n > Limits::tets( S ) || ( axis >= 0 && cells[axis] > tall ) ) return false;
        size_t const all = size_t( cells[0] ) * size_t( cells[1] ) * size_t( cells[2] ), limit = Limits::cells( S );
        return !( all > limit || ( all > limit / 2 && all > Limits::crowd( S ) * n ) );
    }

    // the places at[a .. a + n), whose box is B
    template <class F>
    void part(int const S, int const axis, long const tall, uint32_t *const t, size_t const a, size_t const n, Box const &B, F const &block)
    {
        long first[3], cells[3];
        for (int d = 0; d < 3; ++d) { first[d] = B.first[d]; cells[d] = -long( B.last[d] ) - first[d] + 1; }
        if ( fits( S, axis, tall, n, cells ) )
        {
            for (size_t i = a; i < a + n; ++i) t[i] = own[at[i]];
            block( t + a, n, first, cells );
            return;
        }
        // across the longest side, at the middle one of the centres (of some thousand of them)
        int ax = 0;
        for (int d = 1; d < 3; ++d) if ( cells[d] > cells[ax] ) ax = d;
        if ( axis >= 0 && cells[axis] > tall ) ax = axis;
        size_t const step = std::max( size_t( 1 ), n / 1024 );
        sample.clear();
        for (size_t i = step / 2; i < n; i += step) sample.push_back( centre[3 * size_t( at[a + i] ) + size_t( ax )] );
        std::nth_element( sample.begin(), sample.begin() + long( sample.size() / 2 ), sample.end() );
        float const middle = sample[sample.size() / 2];
        Box side[2] = { none(), none() };
        size_t low = 0, up = 0;
        for (size_t i = 0; i < n; ++i)
        {   // (both parts in the order they had)
            uint32_t const p = at[a + i];
            bool const h = centre[3 * size_t( p ) + size_t( ax )] >= middle;
            at[a + low] = p;
            high[up] = p;
            low += !h;
            up += h;
            add( side[h], box[p] );
        }
        if ( low == 0 )
        {   // none is below the middle one: halves of the list
            low = n / 2; up = n - low;
            side[0] = side[1] = none();
            for (size_t i = 0; i < n; ++i) add( side[i >= low], box[high[i]] );
            std::copy( high.begin(), high.begin() + long( low ), at.begin() + long( a ) );
            std::copy( high.begin() + long( low ), high.begin() + long( n ), at.begin() + long( a + low ) );
        }
        else std::copy( high.begin(), high.begin() + long( up ), at.begin() + long( a + low ) );
        Box const upper = side[1];
        part( S, axis, tall, t, a, low, side[0], block );
        part( S, axis, tall, t, a + low, up, upper, block );
    }
};

// The planes of a sweep that are held in memory (StackDeposit): plane k of the grid at k mod 'held' of the sub-box's axis
struct Ring
{
    int axis = -1;
    long held = 0, lo = 0, hi = 0;      // (the planes the sweep makes: lo .. hi - 1)
};

// The sums a pass with density-weighted ones makes: its cells' own, the faces' of the velocity and its mass flux, or of the whole momentum
constexpr int MOMENTS = meshFaces::SUM_VELOCITY | meshFaces::SUM_MOMENTUM, SECONDS = MOMENTS | meshFaces::SUM_SECOND,
              FLUXES = meshFaces::SUM_FACES | meshFaces::SUM_FLUX, PLANES = meshFaces::SUM_FACES | meshFaces::SUM_FACE_MOMENTUM;

struct Worker
{
    Mesh const *mesh;
    Grid const &grid;
    Target const &target;
    int S;
    ColumnLocks &locks;
    Report rep;
    std::vector<uint32_t> far;

    Block block;
    std::vector<Field> field;
    Splitter splitter;
    std::vector<uint32_t> verts, order;           // the block's vertices, and its faces that wait for their second tetrahedron
    struct Slot { uint32_t stamp, value; };       // of a hash table (open addressing): in use where the stamp is the block's
    std::vector<Slot> table;                      // the faces'
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wignored-attributes"   // (a vector's elements have the type's natural alignment: more than asked)
    std::vector<Vec> x, v;                        // the block's vertices, in cells of its box, and their velocities
    std::vector<Dense> dense;                     // (SUM_MOMENTUM: beside 'field')
    std::vector<Weighted> weightedEdges;          // (... beside 'edges')
#pragma GCC diagnostic pop
    std::vector<Edge> edges;
    std::vector<Slot> edgeTable;
    std::vector<Slot> slotV;                      // vertex -> its number in the block
    std::vector<uint16_t> local;                  // 4 per tetrahedron: the vertices' numbers in the block
    std::vector<unsigned char> one;               // (inOneCell)
    uint32_t tick = 0;
    // room for a block's 'want' slots: the mask of their numbers
    static uint32_t slots(std::vector<Slot> &of, size_t const atLeast)
    {
        size_t want = 64;
        while ( want < atLeast ) want *= 2;
        if ( of.size() < want ) of.assign( want, Slot{ 0, 0 } );
        return uint32_t( want - 1 );
    }
    std::vector<long> map[3];                     // the block box's cells -> the sub-box's (< 0: outside)
    Ring ring;
    std::vector<uint32_t> own;                    // (a sweep's block: its tetrahedra)
    long shift = 0;                               // (a sweep's: whole grids between the block's planes and the ring's)
    uint64_t top = 0;                             // (a sweep's: every sum so far, or-ed: one near its word's end shows in bits 62, 63)
    Planes const *planes = nullptr;               // (standard DTFE's sums: where they go ...
    long lowest = 0;                              // ... and the first plane that is this mesh's to write)

    Worker(Mesh const *m, Grid const &g, Target const &t, int const s, ColumnLocks &l) : mesh( m ), grid( g ), target( t ), S( s ), locks( l ) {}

    // the tetrahedra t[0 .. n) as one block, or halved until their box fits
    void deposit(uint32_t *t, size_t const n)
    {
        splitter( *mesh, S, -1, 0, t, n, [&](uint32_t *const p, size_t const m, long const (&first)[3], long const (&cells)[3])
        {
            if ( size_t( cells[0] ) * size_t( cells[1] ) * size_t( cells[2] ) > Limits::cells( S ) * 4 ) far.push_back( p[0] );
            else deposit( p, m, first, cells );
        } );
    }
    void deposit(uint32_t const *t, size_t const n, long const (&first)[3], long const (&cells)[3])
    {
        switch ( S )
        {
            case 0: depositBlock<0>( t, n, first, cells ); break;
            case 1: depositBlock<1>( t, n, first, cells ); break;
            case 3: depositBlock<3>( t, n, first, cells ); break;
            case 9: depositBlock<9>( t, n, first, cells ); break;
            case 11: depositBlock<11>( t, n, first, cells ); break;
            case MOMENTS: depositBlock<MOMENTS>( t, n, first, cells ); break;
            case MOMENTS | FLUXES: depositBlock<MOMENTS | FLUXES>( t, n, first, cells ); break;
            case MOMENTS | PLANES: depositBlock<MOMENTS | PLANES>( t, n, first, cells ); break;
            case SECONDS: depositBlock<SECONDS>( t, n, first, cells ); break;
            case SECONDS | FLUXES: depositBlock<SECONDS | FLUXES>( t, n, first, cells ); break;
            case SECONDS | PLANES: depositBlock<SECONDS | PLANES>( t, n, first, cells ); break;
            default: depositBlock<7>( t, n, first, cells );
        }
    }

    template <int SS> void depositBlock(uint32_t const *t, size_t n, long const (&first)[3], long const (&cells)[3])
    {
        constexpr bool LINEAR = ( SS & meshFaces::SUM_LINEAR ) != 0, MOM = ( SS & meshFaces::SUM_MOMENTUM ) != 0;
        double const t0 = now();
        // the vertices, numbered in the order the tetrahedra name them
        uint32_t const vMask = slots( slotV, 8 * n );
        ++tick;
        verts.clear();
        local.resize( 4 * n );
        for (size_t i = 0; i < n; ++i)
            for (int c = 0; c < 4; ++c)
            {
                uint32_t const v = mesh->tet[4 * size_t( t[i] ) + c];
                uint32_t h = ( v * 2654435761u >> 13 ) & vMask;
                for (;; h = ( h + 1 ) & vMask)
                {
                    if ( slotV[h].stamp != tick )
                    {
                        slotV[h] = Slot{ tick, uint32_t( verts.size() ) };
                        verts.push_back( v );
                        break;
                    }
                    if ( verts[slotV[h].value] == v ) break;
                }
                local[4 * i + c] = uint16_t( slotV[h].value );
            }
        x.resize( verts.size() );
        v.resize( verts.size() );
        for (size_t i = 0; i < verts.size(); ++i)
        {
            double const *const p = &mesh->x[3 * size_t( verts[i] )];
            x[i] = Vec{ p[0] - double( first[0] ), p[1] - double( first[1] ), p[2] - double( first[2] ), 0. };
            if constexpr ( ( SS & meshFaces::SUM_VELOCITY ) != 0 )
            {
                float const *const u = &mesh->v[3 * size_t( verts[i] )];
                v[i] = Vec{ double( u[0] ), double( u[1] ), double( u[2] ), LINEAR ? mesh->rho[verts[i]] : 0. };
            }
            else v[i] = Vec{ 0., 0., 0., 0. };
        }

        block.start( SS, int( cells[0] ), int( cells[1] ), int( cells[2] ) );
        bool const folds = ( SS & meshFaces::SUM_FACES ) != 0 && target.openFaces[0].w;
        if ( folds ) block.startFolds();
        if constexpr ( LINEAR ) n = inOneCell<SS>( n );
        double spread = 0.;                       // the velocities' mean square from their mean
        if constexpr ( MOM ) spread = ownVelocity();

        // each tetrahedron's field
        field.resize( n );
        for (size_t i = 0; i < n; ++i)
        {
            uint16_t const *const l = &local[4 * i];
            Vec const A = x[l[1]] - x[l[0]], B = x[l[2]] - x[l[0]], C = x[l[3]] - x[l[0]];
            double const ax = A[0], ay = A[1], az = A[2], bx = B[0], by = B[1], bz = B[2], cx = C[0], cy = C[1], cz = C[2];
            double const bc = bx * cy - by * cx, ca = cx * ay - cy * ax, ab = ax * by - ay * bx;
            double const det = az * bc + bz * ca + cz * ab, inv = 1. / det;
            Field &F = field[i];
            if constexpr ( LINEAR )
            {
                Vec const g = ( bc * inv ) * ( v[l[1]] - v[l[0]] ) + ( ca * inv ) * ( v[l[2]] - v[l[0]] ) + ( ab * inv ) * ( v[l[3]] - v[l[0]] );
                F.r = 0.; F.o = 1.;
                for (int j = 0; j < 3; ++j) { F.g[j] = g[j]; F.p[j] = g[3]; }
                continue;
            }
            F.r = 6. * mesh->mass[t[i]] * inv;
            F.o = det > 0. ? 1. : -1.;
            if constexpr ( ( SS & meshFaces::SUM_VELOCITY ) != 0 )
            {
                Vec const g = ( bc * inv ) * ( v[l[1]] - v[l[0]] ) + ( ca * inv ) * ( v[l[2]] - v[l[0]] ) + ( ab * inv ) * ( v[l[3]] - v[l[0]] );
                for (int j = 0; j < 3; ++j) { F.g[j] = F.o * g[j]; F.p[j] = F.r * g[j]; }
            }
        }
        if constexpr ( MOM ) weigh<SS>( t, n, spread );

        // the block's faces: each one either meets its second tetrahedron here or lies on the block's boundary
        uint32_t const fMask = slots( table, 6 * n );
        double const t1 = now();
        rep.gatherSec += t1 - t0;
        uint32_t const DONE = 0xffffffffu;
        Sweep<SS> sweep( block );
        double const heavy = LINEAR ? 1e4 : 1e5 * grid.mean;   // (the linear density is in units of the mean)
        uint32_t const eMask = slots( edgeTable, 8 * n ), eTick = tick;   // (six edges to a tetrahedron that shares none)
        edges.clear();
        weightedEdges.clear();
        auto const cut = [&](uint32_t const face, Field const *const other, uint16_t const otherBits)
        {
            size_t const i = face >> 2;
            uint16_t const *const l = &local[4 * i];
            int const *const f = FACE[face & 3u];
            uint32_t const at[3] = { l[f[0]], l[f[1]], l[f[2]] };
            Vec const P[3] = { x[at[0]], x[at[1]], x[at[2]] }, V[3] = { v[at[0]], v[at[1]], v[at[2]] };
            Field const &F = field[i];
            Jump J;
            J.mask = uint16_t( ( mesh->bits.empty() ? 0 : mesh->bits[t[i]] ) | otherBits );
            J.r = F.r; J.w = F.o;
            if constexpr ( ( SS & meshFaces::SUM_VELOCITY ) != 0 )
                for (int j = 0; j < 3; ++j) { J.g[j] = F.g[j]; J.p[j] = F.p[j]; }
            if ( other )
            {
                J.r -= other->r; J.w -= other->o;
                if constexpr ( ( SS & meshFaces::SUM_VELOCITY ) != 0 )
                    for (int j = 0; j < 3; ++j) { J.g[j] -= other->g[j]; J.p[j] -= other->p[j]; }
            }
            ++rep.faces;
            rep.open += J.w != 0.;
            if ( folds && J.w != 0. ) meshFaces::OpenFace::face( block, P, V, J.w );
            Slopes slopes;
            bool swept = Sweep<SS>::slopes( P, V, J, heavy, slopes );
            Weighted W;
            W.on = false;
            if constexpr ( MOM )
            {
                Dense const &D = dense[i];
                Dense const *const E = other ? &dense[size_t( other - field.data() )] : nullptr;
                W.on = D.r != 0. || ( E && E->r != 0. );
                if ( W.on )
                {
                    W.r = D.r - ( E ? E->r : 0. );
                    W.p = E ? D.p - E->p : D.p;
                    W.h = D.h;
                    if ( E ) W.h.add( -1., E->h );
                    if ( swept )
                    {
                        meshFaces::weigh<SS>( W, slopes.a, slopes.b );
                        swept = meshFaces::light<SS>( W, P, LARGE * grid.mean * typical<SS>( spread ) );
                    }
                }
            }
            if ( swept ) sweep.face( P, V, J, slopes, W );
            else
            {
                ++rep.steep;
                if ( J.w == 0. ) Cut<SS, false>::face( block, P, V, J, W );
                else Cut<SS, true>::face( block, P, V, J, W );
            }
            for (int e = 0; e < 3; ++e)
            {
                uint32_t a = at[e], b = at[e == 2 ? 0 : e + 1];
                double sign = 1.;
                if ( a > b ) { std::swap( a, b ); sign = -1.; }
                uint32_t h = ( ( a << 16 | b ) * 2654435761u >> 12 ) & eMask;
                while ( edgeTable[h].stamp == eTick && ( edges[edgeTable[h].value].from != a || edges[edgeTable[h].value].to != b ) ) h = ( h + 1 ) & eMask;
                if ( edgeTable[h].stamp != eTick )
                {
                    edgeTable[h] = Slot{ eTick, uint32_t( edges.size() ) };
                    edges.push_back( Edge() );
                    edges.back().from = a;
                    edges.back().to = b;
                    if constexpr ( MOM ) weightedEdges.push_back( Weighted() );
                }
                Edge &E = edges[edgeTable[h].value];
                if ( swept ) Sweep<SS>::join( E, sign, J, slopes );
                else E.open = true;   // (what the other faces around it add up to does not vanish)
                if constexpr ( MOM )
                    if ( swept ) Sweep<SS>::join( weightedEdges[edgeTable[h].value], sign, W );
            }
        };
        order.clear();
        ++tick;
        for (size_t i = 0; i < n; ++i)
            for (int f = 0; f < 4; ++f)
            {
                uint16_t const *const l = &local[4 * i];
                uint32_t a = l[FACE[f][0]], b = l[FACE[f][1]], c = l[FACE[f][2]];
                if ( a > b ) std::swap( a, b );
                if ( b > c ) std::swap( b, c );
                if ( a > b ) std::swap( a, b );
                uint32_t h = uint32_t( ( ( uint64_t( a ) << 32 | uint64_t( b ) << 16 | c ) * 0x9E3779B97F4A7C15ull ) >> 40 ) & fMask;
                for (;; h = ( h + 1 ) & fMask)
                {
                    if ( table[h].stamp != tick )
                    {
                        table[h] = Slot{ tick, uint32_t( order.size() ) };
                        order.push_back( uint32_t( i << 2 ) | uint32_t( f ) );
                        break;
                    }
                    uint32_t const e = order[table[h].value];
                    if ( e == DONE ) continue;
                    uint16_t const *const m = &local[4 * size_t( e >> 2 )];
                    int const *const g = FACE[e & 3u];
                    uint32_t const u0 = m[g[0]], u1 = m[g[1]], u2 = m[g[2]];
                    if ( u0 + u1 + u2 != a + b + c || std::min( u0, std::min( u1, u2 ) ) != a || std::max( u0, std::max( u1, u2 ) ) != c ) continue;
                    order[table[h].value] = DONE;
                    cut( e, &field[i], mesh->bits.empty() ? uint16_t( 0 ) : mesh->bits[t[i]] );
                    break;
                }
            }
        for (uint32_t const e : order)
            if ( e != DONE ) cut( e, nullptr, 0 );
        Weighted const none = {};
        for (size_t e = 0; e < edges.size(); ++e)
        {
            Edge const &E = edges[e];
            Weighted const &W = MOM ? weightedEdges[e] : none;
            if ( E.open ) sweep.template edge<true>( x[E.from], x[E.to], v[E.from], v[E.to], E, W );
            else sweep.template edge<false>( x[E.from], x[E.to], v[E.from], v[E.to], E, W );
        }
        rep.edges += edges.size();
        if ( !mesh->bits.empty() )
            for (size_t i = 0; i < n; ++i) insideCells( i, mesh->bits[t[i]] );
        double const t2 = now();
        rep.cutSec += t2 - t1;
        flush<SS>( first );
        if ( folds ) flushFolds();
        rep.flushSec += now() - t2;
        ++rep.blocks;
    }

    // The velocity the block's density-weighted sums are taken from (Block::base), and its vertices' mean square from it
    double ownVelocity()
    {
        Vec sum = {}, square = {};
        for (Vec const &u : v) sum += u;
        sum *= 1. / double( v.size() );
        for (Vec const &u : v) square += ( u - sum ) * ( u - sum );
        for (int d = 0; d < 3; ++d) block.base[d] = sum[d];
        return ( square[0] + square[1] + square[2] ) / double( v.size() );
    }

    // The largest term that may go by the shared faces, in the mean mass of a cell times the block's mean square velocity (the second
    // moments; its root for the momentum): some 1e-12 of that is left of it in the cells around, by the arithmetic
    static constexpr double LARGE = 1e4;
    template <int SS> static double typical(double const spread) { return ( SS & meshFaces::SUM_SECOND ) != 0 ? spread : std::sqrt( spread ); }

    // The tetrahedra's part in the sums weighted by the density: those that lie in one cell give it here, and so do those too thin
    // for the faces (LARGE: a halo core's tetrahedra, or one drawn out of it); the others by their faces
    template <int SS> void weigh(uint32_t const *const t, size_t const n, double const spread)
    {
        constexpr bool SEC = ( SS & meshFaces::SUM_SECOND ) != 0;
        dense.resize( n );
        Vec const base = { block.base[0], block.base[1], block.base[2], -1. };
        for (size_t i = 0; i < n; ++i)
        {
            uint16_t const *const l = &local[4 * i];
            Vec const a = x[l[0]], b = x[l[1]], c = x[l[2]], d = x[l[3]];
            int at[3];
            double reach[3];
            bool in = true;
            for (int e = 0; e < 3; ++e)
            {
                double const lo = std::min( std::min( a[e], b[e] ), std::min( c[e], d[e] ) ), hi = std::max( std::max( a[e], b[e] ), std::max( c[e], d[e] ) );
                at[e] = int( std::floor( lo ) );
                reach[e] = hi - lo;
                in = in && hi <= std::floor( lo ) + 1.;
            }
            Field const &F = field[i];
            Dense &D = dense[i];
            D = Dense();
            bool thin = false;
            if ( !in )
            {
                Vec const A = b - a, B = c - a, C = d - a, u1 = v[l[1]] - v[l[0]], u2 = v[l[2]] - v[l[0]], u3 = v[l[3]] - v[l[0]];
                double const o = F.o * F.r / ( 6. * mesh->mass[t[i]] );   // 1 / |det|
                double slope = 0.;
                for (int e = 0; e < 2; ++e)
                {   // (the velocity's slopes along x and y; that along z is the field's)
                    int const f = ( e + 1 ) % 3, g = ( e + 2 ) % 3;
                    Vec const s = o * ( ( B[f] * C[g] - B[g] * C[f] ) * u1 + ( C[f] * A[g] - C[g] * A[f] ) * u2
                                        + ( A[f] * B[g] - A[g] * B[f] ) * u3 );
                    slope += s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
                }
                slope += F.g[0] * F.g[0] + F.g[1] * F.g[1] + F.g[2] * F.g[2];
                thin = !( std::fabs( F.r ) * ( SEC ? slope : std::sqrt( slope ) ) * reach[1] <= LARGE * grid.mean * typical<SS>( spread ) );
            }
            if ( in || thin )
            {
                Whole<SS> W{ block, std::fabs( F.r ) };
                Vec const w[4] = { v[l[0]] - base, v[l[1]] - base, v[l[2]] - base, v[l[3]] - base };
                if ( in ) W.inCell( at, w, mesh->mass[t[i]] );
                else W.template cut<0>( at, { a, b, c, d }, w, mesh->mass[t[i]] );
                ++( in ? rep.whole : rep.pieces );
                continue;
            }
            D.r = F.r;
            D.p = Vec{ F.p[0], F.p[1], F.p[2], 0. };
            if constexpr ( SEC )
            {
                Vec const g = { F.o * F.g[0], F.o * F.g[1], F.o * F.g[2], 0. };
                D.h = meshFaces::Pair{ D.p * g, D.p * meshFaces::next( g ) };
            }
        }
    }

    // Of a block's n tetrahedra those that lie in one cell: they go straight into the cell's own sums, volume times the vertices' mean,
    // where they are most of the block (their neighbours' faces are then cut as the open ones they become). Returns how many are left,
    // moved to the front of 'local'
    template <int SS> size_t inOneCell(size_t const n)
    {
        if ( one.size() < n ) one.resize( n );
        size_t k = 0;
        for (size_t i = 0; i < n; ++i)
        {
            uint16_t const *const l = &local[4 * i];
            Vec const a = x[l[0]], b = x[l[1]], c = x[l[2]], d = x[l[3]];
            bool in = true;
            for (int e = 0; e < 3; ++e)
            {
                double const lo = std::min( std::min( a[e], b[e] ), std::min( c[e], d[e] ) ), hi = std::max( std::max( a[e], b[e] ), std::max( c[e], d[e] ) );
                in = in && hi <= std::floor( lo ) + 1.;
            }
            one[i] = in;
            k += in;
        }
        if ( 5 * k < 2 * n ) return n;
        size_t left = 0;
        for (size_t i = 0; i < n; ++i)
        {
            uint16_t const *const l = &local[4 * i];
            if ( !one[i] )
            {
                if ( left < i ) std::memcpy( &local[4 * left], l, 4 * sizeof( uint16_t ) );
                ++left;
                continue;
            }
            Vec const o = x[l[0]], A = x[l[1]] - o, B = x[l[2]] - o, C = x[l[3]] - o;
            double const det = A[2] * ( B[0] * C[1] - B[1] * C[0] ) + B[2] * ( C[0] * A[1] - C[1] * A[0] ) + C[2] * ( A[0] * B[1] - A[1] * B[0] );
            int at[3];
            for (int e = 0; e < 3; ++e) at[e] = int( std::floor( std::min( std::min( o[e], x[l[1]][e] ), std::min( x[l[2]][e], x[l[3]][e] ) ) ) );
            size_t const col = size_t( at[0] ) * size_t( block.dim[1] ) + size_t( at[1] );
            meshFaces::reach( block.ends.data(), long( col ), at[2], at[2] );
            Vec *const c = reinterpret_cast<Vec*>( block.cells() + ( col * size_t( block.dim[2] ) + size_t( at[2] ) ) * size_t( meshFaces::stride( SS ) ) );
            c[1] += ( det * ( 1. / 24. ) ) * ( v[l[0]] + v[l[1]] + v[l[2]] + v[l[3]] );
        }
        rep.inside += n - left;
        return left;
    }

    // The cells wholly inside tetrahedron i hold no piece of its faces: their caustic bits (only a tetrahedron wider than a
    // cell's diagonal extent on every side can have any)
    void insideCells(size_t const i, uint16_t const bits)
    {
        uint16_t const *const l = &local[4 * i];
        double const *p[4];
        for (int c = 0; c < 4; ++c) p[c] = reinterpret_cast<double const*>( &x[l[c]] );
        double lo[3], hi[3];
        for (int d = 0; d < 3; ++d)
        {
            lo[d] = std::min( std::min( p[0][d], p[1][d] ), std::min( p[2][d], p[3][d] ) );
            hi[d] = std::max( std::max( p[0][d], p[1][d] ), std::max( p[2][d], p[3][d] ) );
            if ( hi[d] - lo[d] < 1.5 ) return;
        }
        // the four planes, n . x <= c inside; a cell lies inside when its farthest corner does
        double const o = field[i].o;
        double N[4][3], C[4], reach[4];
        for (int f = 0; f < 4; ++f)
        {
            double const *const a = p[FACE[f][0]], *const b = p[FACE[f][1]], *const c = p[FACE[f][2]];
            double e[3], g[3];
            for (int d = 0; d < 3; ++d) { e[d] = b[d] - a[d]; g[d] = c[d] - a[d]; }
            for (int d = 0; d < 3; ++d) N[f][d] = o * ( e[( d + 1 ) % 3] * g[( d + 2 ) % 3] - e[( d + 2 ) % 3] * g[( d + 1 ) % 3] );
            C[f] = N[f][0] * a[0] + N[f][1] * a[1] + N[f][2] * a[2];
            reach[f] = std::max( N[f][0], 0. ) + std::max( N[f][1], 0. ) + std::max( N[f][2], 0. );
            double const *const q = p[f];
            double const depth = C[f] - ( N[f][0] * q[0] + N[f][1] * q[1] + N[f][2] * q[2] );
            if ( !( depth > std::fabs( N[f][0] ) + std::fabs( N[f][1] ) + std::fabs( N[f][2] ) ) ) return;   // (thinner than a cell, or flat)
        }
        for (int a = int( std::ceil( lo[0] ) ); double( a + 1 ) <= hi[0]; ++a)
            for (int b = int( std::ceil( lo[1] ) ); double( b + 1 ) <= hi[1]; ++b)
            {
                double zLo = lo[2], zHi = hi[2] - 1.;
                bool any = true;
                for (int f = 0; f < 4; ++f)
                {
                    double const rest = C[f] - reach[f] - N[f][0] * a - N[f][1] * b;   // N_z k <= rest
                    if ( N[f][2] > 0. ) zHi = std::min( zHi, rest / N[f][2] );
                    else if ( N[f][2] < 0. ) zLo = std::max( zLo, rest / N[f][2] );
                    else if ( rest < 0. ) any = false;
                }
                if ( !any || !( zLo <= zHi ) ) continue;   // (else both lie in the tetrahedron's box)
                uint16_t *const m = block.mask.data() + ( size_t( a ) * size_t( block.dim[1] ) + size_t( b ) ) * size_t( block.dim[2] );
                for (int k = int( std::ceil( zLo ) ); double( k ) <= zHi; ++k) m[k] |= bits;
            }
    }

    // one column's words: its numbers times the words' scale, to the nearest integer. The caller holds the column's lock
    static MESH_INLINE int64_t fixed(double const value, double const scale) { return int64_t( std::llrint( value * scale ) ); }

    // ... of the density-weighted sums over the lower face on axis f of cell c, the mass flux through it among them
    static MESH_INLINE void faceWeighted(Target const &T, int const f, size_t const c, WeightedSums const &q)
    {
        Words const R = T.faceDensity[f], M = T.faceMomentum[f], F = T.faceFlux[f];
        if ( R.w ) R.w[3 * c + size_t( f )] += fixed( q.face[f][3], R.scale );
        if ( M.w )
            for (int m = 0; m < 3; ++m) M.w[9 * c + size_t( 3 * f + m )] += fixed( q.face[f][m], M.scale );
        if ( F.w ) F.w[3 * c + size_t( f )] += fixed( q.face[f][f], F.scale );
    }

    // the open faces' sums (after 'flush', whose maps they use)
    void flushFolds()
    {
        size_t const ny = size_t( grid.dims[1] ), nz = size_t( grid.dims[2] );
        for (int i = 0; i < block.dim[0]; ++i)
            for (int j = 0; j < block.dim[1]; ++j)
            {
                size_t const from = size_t( i ) * size_t( block.dim[1] ) + size_t( j );
                int const k0 = block.foldLo[from], k1 = block.foldHi[from];
                if ( k1 < k0 ) continue;
                long const a = map[0][size_t( i )], b = map[1][size_t( j )];
                if ( ( a | b ) >= 0 )
                {
                    size_t const col = size_t( a ) * ny + size_t( b );
                    ColumnLocks::Guard const guard( locks, col );
                    double const *const s = block.foldColumn( from );
                    for (int k = k0; k <= k1; ++k)
                    {
                        if ( map[2][size_t( k )] < 0 ) continue;
                        size_t const c = 9 * ( col * nz + size_t( map[2][size_t( k )] ) );
                        for (size_t f = 0; f < 3; ++f)
                            for (size_t m = 0; m < 3; ++m) target.openFaces[f].w[c + 3 * m + f] += fixed( s[12 * size_t( k ) + 4 * f + m], target.openFaces[f].scale );
                    }
                }
                block.clearFolds( from );
            }
    }

    // standard DTFE's sums into its planes
    template <int SS> void flushPlanes(long const (&first)[3])
    {
        Planes const &P = *planes;
        for (int d = 1; d < 3; ++d)
        {
            map[d].resize( size_t( block.dim[d] ) );
            for (int i = 0; i < block.dim[d]; ++i) map[d][size_t( i )] = ( ( first[d] + i ) % P.n[d] + P.n[d] ) % P.n[d];
        }
        long const *const mapZ = map[2].data();
        size_t const F = size_t( P.fields ), nz = size_t( P.n[2] );
        double const sR = P.densityScale, sV = P.velocityScale;
        auto const plane = [&](int const i) { long const u = first[0] + i; return u >= lowest && u < long( P.at.size() ) ? P.at[size_t( u )] : nullptr; };
        auto const slot = [&](int const i, long const b) { return size_t( first[0] + i ) * size_t( P.n[1] ) + size_t( b ); };
        block.flush<SS>( [&](int const i, int const j, int const k0, int const k1, CellSums const *const s, uint16_t const *)
        {
            long const b = map[1][size_t( j )];
            if ( int64_t *const w0 = plane( i ) )
            {
                int64_t *const row = w0 + size_t( b ) * nz * F;
                ColumnLocks::Guard const guard( locks, slot( i, b ) );
                for (int k = k0; k <= k1; ++k)
                {
                    int64_t *const w = row + size_t( mapZ[k] ) * F;
                    w[0] += fixed( s[k].velocity[3], sR );
                    if ( F > 1 ) for (int m = 0; m < 3; ++m) w[1 + m] += fixed( s[k].velocity[m], sV );
                    if constexpr ( ( SS & meshFaces::SUM_FACES ) != 0 ) for (int m = 0; m < 3; ++m) w[10 + m] += fixed( s[k].face[2][m], sV );
                }
            }
            if constexpr ( ( SS & meshFaces::SUM_FACES ) != 0 )
            {   // the planes x and y above the cell: the lower faces of the next columns' cells
                auto const faces = [&](int64_t *const to, int const iTo, long const bTo, int const f)
                {
                    if ( !to ) return;
                    int64_t *const row = to + size_t( bTo ) * nz * F + size_t( 4 + 3 * f );
                    ColumnLocks::Guard const guard( locks, slot( iTo, bTo ) );
                    for (int k = k0; k <= k1; ++k)
                    {
                        int64_t *const w = row + size_t( mapZ[k] ) * F;
                        for (int m = 0; m < 3; ++m) w[m] += fixed( s[k].face[f][m], sV );
                    }
                };
                if ( i + 1 < block.dim[0] ) faces( plane( i + 1 ), i + 1, b, 0 );
                if ( j + 1 < block.dim[1] ) faces( plane( i ), i, map[1][size_t( j + 1 )], 1 );
            }
        } );
    }

    template <int SS> void flush(long const (&first)[3])
    {
        if constexpr ( ( SS & meshFaces::SUM_LINEAR ) != 0 ) { flushPlanes<SS>( first ); return; }
        for (int d = 0; d < 3; ++d)
        {
            map[d].resize( size_t( block.dim[d] ) );
            for (int i = 0; i < block.dim[d]; ++i)
            {
                long g = first[d] + i;
                if ( d == ring.axis )
                {
                    g += shift;
                    map[d][size_t( i )] = g >= ring.lo && g < ring.hi ? g % ring.held : -1;
                    continue;
                }
                if ( grid.periodic ) g = ( g % grid.n[d] + grid.n[d] ) % grid.n[d];
                else if ( g < 0 || g >= grid.n[d] ) { map[d][size_t( i )] = -1; continue; }
                long c = g - grid.origin[d];
                if ( c < 0 ) c += grid.n[d];
                map[d][size_t( i )] = c < grid.dims[d] ? c : -1;
            }
        }
        Target const T = target;
        long const *const mapZ = map[2].data();
        size_t const ny = size_t( grid.dims[1] ), nz = size_t( grid.dims[2] );
        // the planes x and y are the ones ABOVE the cell: the lower faces of the next column's cells
        auto const planes = [&](int const f, long const a, long const b, int const k0, int const k1, CellSums const *const s)
        {
            if ( ( a | b ) < 0 ) return;
            size_t const col = size_t( a ) * ny + size_t( b ), at = col * nz;
            ColumnLocks::Guard const guard( locks, col );
            Words const V = T.faceVelocity[f], A = T.faceArea[f], M = T.faceFlux[f];
            for (int k = k0; k <= k1; ++k)
            {
                if ( mapZ[k] < 0 ) continue;
                size_t const c = at + size_t( mapZ[k] );
                if ( V.w )
                    for (int m = 0; m < 3; ++m) V.w[9 * c + size_t( 3 * f + m )] += fixed( s[k].face[f][m], V.scale );
                if ( A.w ) A.w[3 * c + size_t( f )] += fixed( s[k].area[f], A.scale );
                if constexpr ( ( SS & meshFaces::SUM_FLUX ) != 0 )
                    if ( M.w ) M.w[3 * c + size_t( f )] += fixed( s[k].face[f][3], M.scale );
                if constexpr ( ( SS & meshFaces::SUM_FACE_MOMENTUM ) != 0 ) faceWeighted( T, f, c, block.weighted[size_t( k )] );
            }
        };
        if ( ring.axis >= 0 )
        {   // (a sweep's sums: the mass, the volume, the bits, the velocity)
            uint64_t seen = 0;
            uint64_t const bias = uint64_t( 1 ) << 40;   // (a sum of nothing but roundings may be a little below zero)
            block.flush<SS>( [&](int const i, int const j, int const k0, int const k1, CellSums const *const s, uint16_t const *const bits)
            {
                long const a = map[0][size_t( i )], b = map[1][size_t( j )];
                if ( ( a | b ) < 0 ) return;
                size_t const col = size_t( a ) * ny + size_t( b ), at = col * nz;
                ColumnLocks::Guard const guard( locks, col );
                for (int k = k0; k <= k1; ++k)
                {
                    if ( mapZ[k] < 0 ) continue;
                    size_t const c = at + size_t( mapZ[k] );
                    int64_t const m = T.mass.w[c] += fixed( s[k].mass, T.mass.scale );
                    int64_t const v = T.volume.w[c] += fixed( s[k].volume, T.volume.scale );
                    seen |= ( uint64_t( m ) + bias ) | ( uint64_t( v ) + bias );
                    if ( T.bits ) T.bits[c] |= bits[k];
                    if constexpr ( ( SS & meshFaces::SUM_VELOCITY ) != 0 )
                        for (int d = 0; d < 3; ++d)
                        {
                            int64_t const u = T.velocity.w[3 * c + size_t( d )] += fixed( s[k].velocity[d], T.velocity.scale );
                            seen |= uint64_t( u < 0 ? -u : u );
                        }
                }
            } );
            top |= seen;
            return;
        }
        block.flush<SS>( [&](int const i, int const j, int const k0, int const k1, CellSums const *const s, uint16_t const *const bits)
        {
            long const a = map[0][size_t( i )], b = map[1][size_t( j )];
            if ( ( a | b ) >= 0 )
            {
                size_t const col = size_t( a ) * ny + size_t( b ), at = col * nz;
                ColumnLocks::Guard const guard( locks, col );
                for (int k = k0; k <= k1; ++k)
                {
                    if ( mapZ[k] < 0 ) continue;
                    size_t const c = at + size_t( mapZ[k] );
                    if ( T.mass.w ) T.mass.w[c] += fixed( s[k].mass, T.mass.scale );
                    if ( T.volume.w ) T.volume.w[c] += fixed( s[k].volume, T.volume.scale );
                    if ( T.weight.w ) T.weight.w[c] += fixed( s[k].volume, T.weight.scale );
                    if constexpr ( ( SS & meshFaces::SUM_VELOCITY ) != 0 )
                        if ( T.velocity.w )
                            for (int m = 0; m < 3; ++m) T.velocity.w[3 * c + size_t( m )] += fixed( s[k].velocity[m], T.velocity.scale );
                    if constexpr ( ( SS & meshFaces::SUM_MOMENTUM ) != 0 )
                    {
                        WeightedSums const &q = block.weighted[size_t( k )];
                        if ( T.momentum.w )
                            for (int m = 0; m < 3; ++m) T.momentum.w[3 * c + size_t( m )] += fixed( q.momentum[m], T.momentum.scale );
                        if ( T.momentumWeight.w ) T.momentumWeight.w[c] += fixed( s[k].mass, T.momentumWeight.scale );
                        if constexpr ( ( SS & meshFaces::SUM_SECOND ) != 0 )
                        {
                            double const vv[6] = { q.second[0][0], q.second[1][0], q.second[1][2], q.second[0][1], q.second[1][1], q.second[0][2] };
                            for (int m = 0; m < 6; ++m) T.second.w[6 * c + size_t( m )] += fixed( vv[m], T.second.scale );
                        }
                    }
                    if ( T.covered && T.covered[c] == 0 && s[k].volume > 1e-9 ) T.covered[c] = 1;
                    if ( bits[k] )
                    {
                        if ( T.bits ) T.bits[c] |= bits[k];
                        if ( T.flipped && ( bits[k] & T.flippedBit ) ) T.flipped[c] = 1;
                    }
                }
                if constexpr ( ( SS & meshFaces::SUM_FACES ) != 0 )
                {
                    Words const V = T.faceVelocity[2], A = T.faceArea[2], M = T.faceFlux[2];
                    for (int k = k0; k <= k1; ++k)
                    {
                        if ( mapZ[k] < 0 ) continue;
                        size_t const c = at + size_t( mapZ[k] );
                        if ( V.w )
                            for (int m = 0; m < 3; ++m) V.w[9 * c + size_t( 6 + m )] += fixed( s[k].face[2][m], V.scale );
                        if ( A.w ) A.w[3 * c + 2] += fixed( s[k].area[2], A.scale );
                        if constexpr ( ( SS & meshFaces::SUM_FLUX ) != 0 )
                            if ( M.w ) M.w[3 * c + 2] += fixed( s[k].face[2][3], M.scale );
                        if constexpr ( ( SS & meshFaces::SUM_FACE_MOMENTUM ) != 0 ) faceWeighted( T, 2, c, block.weighted[size_t( k )] );
                    }
                }
            }
            if constexpr ( ( SS & meshFaces::SUM_FACES ) != 0 )
            {   // (at the box's end no face reaches the plane)
                if ( i + 1 < block.dim[0] ) planes( 0, map[0][size_t( i + 1 )], b, k0, k1, s );
                if ( j + 1 < block.dim[1] ) planes( 1, a, map[1][size_t( j + 1 )], k0, k1, s );
            }
        } );
    }
};

// the block's side, in particle spacings: a mean block's box is some twelve cells across, and holds enough tetrahedra that few faces
// are its boundary
double blockSide(int const S, double const spacing) { return std::min( 8., std::max( S & meshFaces::SUM_FACES ? 4. : 6., 12. / spacing ) ); }

void addReport(Report &all, Report const &r)
{
    all.blocks += r.blocks; all.faces += r.faces; all.open += r.open; all.edges += r.edges; all.steep += r.steep; all.inside += r.inside;
    all.whole += r.whole; all.pieces += r.pieces;
    all.threadSec += r.threadSec; all.gatherSec += r.gatherSec; all.cutSec += r.cutSec; all.flushSec += r.flushSec;
}

// The mesh's tetrahedra in blocks: cubes of 'side' spacings of Lagrangian space, by the tetrahedra's centres
void makeBlocks(Mesh const &mesh, double const side, int const threads, std::vector<uint32_t> &order, std::vector<size_t> &start)
{
    size_t const n = mesh.tets(), nV = mesh.q.size() / 3;
    float hi[3] = { 0.f, 0.f, 0.f };
    for (size_t i = 0; i < nV; ++i)
        for (int d = 0; d < 3; ++d) hi[d] = std::max( hi[d], mesh.q[3 * i + d] );
    size_t dim[3];
    for (int d = 0; d < 3; ++d) dim[d] = size_t( double( hi[d] ) / side ) + 1;
    size_t const nB = dim[0] * dim[1] * dim[2];
    std::vector<uint32_t> key( n );
    double const f = 0.25 / side;
    parallelRanges( n, threads, [&](size_t const a, size_t const b)
    {
        for (size_t t = a; t < b; ++t)
        {
            uint32_t const *const v = &mesh.tet[4 * t];
            size_t k = 0;
            for (int d = 0; d < 3; ++d)
            {
                double const c = double( mesh.q[3 * size_t( v[0] ) + d] ) + double( mesh.q[3 * size_t( v[1] ) + d] )
                                 + double( mesh.q[3 * size_t( v[2] ) + d] ) + double( mesh.q[3 * size_t( v[3] ) + d] );
                k = k * dim[d] + std::min( dim[d] - 1, size_t( std::max( 0., c * f ) ) );
            }
            key[t] = uint32_t( k );
        }
    } );
    start.assign( nB + 1, 0 );
    for (size_t t = 0; t < n; ++t) ++start[key[t] + 1];
    for (size_t b = 0; b < nB; ++b) start[b+1] += start[b];
    order.resize( n );
    std::vector<size_t> at( start.begin(), start.end() - 1 );
    for (size_t t = 0; t < n; ++t) order[at[key[t]]++] = uint32_t( t );
}
} // namespace

Report run(Mesh const &mesh, Grid const &grid, Target const &target, int const maxThreads, bool const grow, std::vector<uint32_t> &far)
{
    int S = 0;
    if ( target.velocity.w ) S |= meshFaces::SUM_VELOCITY;
    if ( target.faceVelocity[0].w ) S |= meshFaces::SUM_VELOCITY | meshFaces::SUM_FACES;
    if ( target.faceFlux[0].w ) S |= meshFaces::SUM_VELOCITY | meshFaces::SUM_FACES | meshFaces::SUM_FLUX;
    if ( target.momentum.w || target.second.w || target.faceDensity[0].w || target.faceMomentum[0].w )
    {
        bool const faces = ( S & meshFaces::SUM_FACES ) != 0;
        S = target.second.w ? SECONDS : MOMENTS;
        if ( target.faceDensity[0].w || target.faceMomentum[0].w ) S |= PLANES;   // (the momentum through a face has the mass flux in it)
        else if ( faces ) S |= FLUXES;
    }
    Report all;
    if ( mesh.tets() == 0 ) return all;

    double const side = blockSide( S, grid.spacing );
    int const helpers = std::max( 0, maxThreads - 1 );
    std::vector<uint32_t> order;
    std::vector<size_t> start;
    {
        int const got = grow ? CorePool::take( std::min( helpers, 7 ) ) : std::min( helpers, 7 );
        makeBlocks( mesh, side, 1 + got, order, start );
        if ( grow ) CorePool::give( got );
    }
    size_t const nB = start.size() - 1;

    // the team: blocks from one counter; the first thread adds a helper before each claim while a core is free (grow), or starts all
    std::atomic<size_t> next{ 0 };
    ColumnLocks locks;
    std::vector<Worker> workers;
    workers.reserve( size_t( helpers ) + 1 );
    for (int i = 0; i <= helpers; ++i) workers.emplace_back( &mesh, grid, target, S, locks );
    std::vector<std::exception_ptr> errors( size_t( helpers ) + 1 );
    std::vector<std::thread> team;
    size_t const CHUNK = 4;
    std::function<void(size_t)> const work = [&](size_t const w)
    {
        double const t0 = now();
        try
        {
            for (;;)
            {
                if ( w == 0 && grow && team.size() < size_t( helpers ) && next.load( std::memory_order_relaxed ) + 8 * CHUNK < nB
                     && CorePool::take( 1 ) == 1 )
                {
                    size_t const h = team.size() + 1;
                    try { team.emplace_back( [&work, h] { work( h ); CorePool::give( 1 ); } ); }
                    catch (...) { CorePool::give( 1 ); }
                }
                size_t const b = next.fetch_add( CHUNK, std::memory_order_relaxed );
                if ( b >= nB ) break;
                for (size_t k = b; k < std::min( nB, b + CHUNK ); ++k)
                    if ( start[k+1] > start[k] ) workers[w].deposit( order.data() + start[k], start[k+1] - start[k] );
            }
        }
        catch (...) { errors[w] = std::current_exception(); }
        workers[w].rep.threadSec += now() - t0;
    };
    {
        CorePool::Hold const hold( grow ? 0 : helpers );
        if ( !grow )
            for (int h = 1; h <= helpers; ++h) team.emplace_back( [&work, h] { work( size_t( h ) ); } );
        work( 0 );
        for (std::thread &t : team) t.join();
    }
    for (std::exception_ptr const &e : errors)
        if ( e ) std::rethrow_exception( e );
    all.threads = 1 + int( team.size() );
    for (Worker const &w : workers)
    {
        addReport( all, w.rep );
        far.insert( far.end(), w.far.begin(), w.far.end() );
    }
    std::sort( far.begin(), far.end() );
    return all;
}

void halveTall(Mesh &mesh, int const axis, long const tall)
{
    size_t const n = mesh.tets(), limit = Limits::cells( 0 );
    auto const over = [&](uint32_t const t)
    {
        long first[3], cells[3];
        boxOf( mesh, &t, 1, first, cells );
        return cells[axis] > tall ? axis : size_t( cells[0] ) * size_t( cells[1] ) * size_t( cells[2] ) <= limit ? -1
               : cells[0] >= cells[1] && cells[0] >= cells[2] ? 0 : cells[1] >= cells[2] ? 1 : 2;
    };
    std::unordered_map<uint64_t, uint32_t> middle;   // an edge's middle, once: the halves share their faces
    std::vector<uint32_t> todo;
    for (size_t t0 = 0; t0 < n; ++t0)
    {
        if ( over( uint32_t( t0 ) ) < 0 ) continue;
        todo.assign( 1, uint32_t( t0 ) );
        while ( !todo.empty() )
        {
            uint32_t const t = todo.back();
            int const d = over( t );
            if ( d < 0 ) { todo.pop_back(); continue; }
            // the edge that reaches farthest along d is halved (ties by the vertices' numbers)
            uint32_t v[4];
            for (int c = 0; c < 4; ++c) v[c] = mesh.tet[4 * size_t( t ) + c];
            int a = 0, b = 1;
            double reach = -1.;
            for (int i = 0; i < 4; ++i)
                for (int j = i + 1; j < 4; ++j)
                {
                    double const r = std::fabs( mesh.x[3 * size_t( v[i] ) + d] - mesh.x[3 * size_t( v[j] ) + d] );
                    if ( r > reach ) { reach = r; a = i; b = j; }
                }
            uint64_t const key = uint64_t( std::min( v[a], v[b] ) ) << 32 | std::max( v[a], v[b] );
            auto const made = middle.emplace( key, uint32_t( mesh.x.size() / 3 ) );
            if ( made.second )
                for (int k = 0; k < 3; ++k)
                {
                    mesh.x.push_back( 0.5 * ( mesh.x[3 * size_t( v[a] ) + k] + mesh.x[3 * size_t( v[b] ) + k] ) );
                    if ( !mesh.q.empty() ) mesh.q.push_back( 0.5f * ( mesh.q[3 * size_t( v[a] ) + k] + mesh.q[3 * size_t( v[b] ) + k] ) );
                    if ( !mesh.v.empty() ) mesh.v.push_back( 0.5f * ( mesh.v[3 * size_t( v[a] ) + k] + mesh.v[3 * size_t( v[b] ) + k] ) );
                }
            if ( made.second && !mesh.rho.empty() ) mesh.rho.push_back( 0.5 * ( mesh.rho[v[a]] + mesh.rho[v[b]] ) );
            uint32_t const m = made.first->second;
            mesh.tet[4 * size_t( t ) + b] = m;       // this one keeps a, the new one b
            for (int c = 0; c < 4; ++c) mesh.tet.push_back( c == a ? m : v[c] );
            if ( !mesh.mass.empty() ) { mesh.mass[t] *= 0.5; mesh.mass.push_back( mesh.mass[t] ); }
            if ( !mesh.bits.empty() ) mesh.bits.push_back( mesh.bits[t] );
            todo.push_back( uint32_t( mesh.tets() - 1 ) );
        }
    }
}

void sweepBlocks(Mesh &mesh, Grid const &grid, int const axis, long const tall, std::vector<SweepBlock> &blocks)
{
    std::vector<uint32_t> order;
    std::vector<size_t> start;
    makeBlocks( mesh, blockSide( 0, grid.spacing ), 1, order, start );
    blocks.clear();
    Splitter split;
    for (size_t b = 0; b + 1 < start.size(); ++b)
        if ( start[b+1] > start[b] )
            split( mesh, 0, axis, tall, order.data() + start[b], start[b+1] - start[b],
                   [&](uint32_t const *const t, size_t const n, long const (&first)[3], long const (&cells)[3])
            {
                SweepBlock B;
                B.at = size_t( t - order.data() );
                B.n = uint32_t( n );
                for (int d = 0; d < 3; ++d) { B.first[d] = first[d]; B.cells[d] = cells[d]; }
                blocks.push_back( B );
            } );
    // the tetrahedra in the blocks' order: no list of them to keep
    size_t const n = order.size();
    {
        std::vector<uint32_t> tet( 4 * n );
        for (size_t i = 0; i < n; ++i) std::memcpy( &tet[4 * i], &mesh.tet[4 * size_t( order[i] )], 4 * sizeof( uint32_t ) );
        mesh.tet.swap( tet );
    }
    if ( !mesh.mass.empty() )
    {
        std::vector<double> mass( n );
        for (size_t i = 0; i < n; ++i) mass[i] = mesh.mass[order[i]];
        mesh.mass.swap( mass );
    }
    if ( !mesh.bits.empty() )
    {
        std::vector<uint16_t> bits( n );
        for (size_t i = 0; i < n; ++i) bits[i] = mesh.bits[order[i]];
        mesh.bits.swap( bits );
    }
}

struct StackDeposit::Impl
{
    Grid grid;
    Target target;
    ColumnLocks locks;
    std::vector<std::unique_ptr<Worker>> workers;
};

StackDeposit::StackDeposit(Grid const &grid, Target const &target, int const axis, long const held, long const lo, long const hi, int const threads)
    : I( new Impl )
{
    I->grid = grid;
    I->target = target;
    for (int i = 0; i < threads; ++i)
    {
        I->workers.emplace_back( new Worker( nullptr, I->grid, I->target, target.velocity.w ? meshFaces::SUM_VELOCITY : 0, I->locks ) );
        Ring &r = I->workers.back()->ring;
        r.axis = axis; r.held = held; r.lo = lo; r.hi = hi;
    }
}
StackDeposit::~StackDeposit() {}

void StackDeposit::block(int const thread, Mesh const &mesh, SweepBlock const &b, long const shift)
{
    Worker &w = *I->workers[size_t( thread )];
    w.mesh = &mesh;
    w.shift = shift;
    w.own.resize( b.n );
    std::iota( w.own.begin(), w.own.end(), uint32_t( b.at ) );
    w.deposit( w.own.data(), b.n, b.first, b.cells );
}

struct LinearDeposit::Impl
{
    Grid grid;
    Target target;
    Planes const *planes;
    ColumnLocks locks;
    std::vector<std::unique_ptr<Worker>> workers;
};

LinearDeposit::LinearDeposit(Planes const &planes, int const threads) : I( new Impl )
{
    I->planes = &planes;
    for (int d = 0; d < 3; ++d) { I->grid.n[d] = I->grid.dims[d] = planes.n[d]; I->grid.origin[d] = 0; }
    int const S = meshFaces::SUM_VELOCITY | meshFaces::SUM_LINEAR | ( planes.fields > 4 ? meshFaces::SUM_FACES : 0 );
    for (int i = 0; i < threads; ++i)
    {
        I->workers.emplace_back( new Worker( nullptr, I->grid, I->target, S, I->locks ) );
        I->workers.back()->planes = I->planes;
    }
}
LinearDeposit::~LinearDeposit() {}

void LinearDeposit::mesh(int const thread, Mesh &mesh, long const lowest)
{
    Worker &w = *I->workers[size_t( thread )];
    w.lowest = lowest;
    halveTall( mesh, 0, std::numeric_limits<long>::max() );
    w.mesh = &mesh;
    w.own.resize( mesh.tets() );
    std::iota( w.own.begin(), w.own.end(), uint32_t( 0 ) );
    if ( !w.own.empty() ) w.deposit( w.own.data(), w.own.size() );
    if ( !w.far.empty() ) throw std::runtime_error( "internal: a tetrahedron too large for a block" );
}

Report LinearDeposit::report() const
{
    Report all;
    for (auto const &w : I->workers) addReport( all, w->rep );
    return all;
}

bool StackDeposit::full() const
{
    uint64_t top = 0;
    for (auto const &w : I->workers) top |= w->top;
    return top >> 62 != 0;
}

Report StackDeposit::report() const
{
    Report all;
    for (auto const &w : I->workers) addReport( all, w->rep );
    return all;
}

} // namespace meshDeposit
