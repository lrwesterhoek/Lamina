/* '--ps-map': the mass and the covered volume of every cell from the tetrahedra's edges alone (3D, on the CPU, in double).
   The exact deposit (exact_proj.h) visits every cell a tetrahedron covers. In a cluster's core tens of thousands of streams
   overlap, each made of tetrahedra as wide as the core, so on a fine map nearly all its time goes into cells inside them.
   This one gives the same numbers and visits only the cells under the tetrahedra's edges:
     - a tetrahedron's chord along z, seen as a function of (x, y), is linear between its projected edges. Along y its slope
       changes only at an edge, by an amount that is the same all along that edge: each face (z = g y + ...) adds g to the
       slope on one side of it, with the sign of its side of the tetrahedron;
     - so the second differences along y of the cells' volumes are 0 but in the three rows about an edge, where they are the
       change of slope times quadratic weights (their exact average over the piece of the edge in a cell: 'segment');
     - where a plane between two layers of cells cuts the tetrahedron, the cut's outline is an edge too, of the layer below
       and with the other sign of the layer above;
     - the pass sums the second differences twice along y at its end (Sums::finish).
   So the time goes with a tetrahedron's width in cells, not with their number, and layers it does not reach cost nothing. (A
   tetrahedron too thin for it, one in ten thousand, is left to the exact deposit: 'deposit' returns false.)
   The sums are integers of 128 bits (a light cell far from the cluster needs the fine unit), so they are the same for any
   number of threads. The doubled sum may wrap on its way, but not at its end, and modular arithmetic gives the same number.
   Each tetrahedron's integers are closed, per strip of cells and layer: past its last row they sum to 0 exactly. Its volume
   and its mass are the same integers times one factor each, so both are closed. */

#ifndef MAP_SWEEP_HEADER
#define MAP_SWEEP_HEADER

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "../thread_count.h"

namespace mapSweep {

// The pass's sums, [x][z][y]: the second differences along y of the cells' covered volume (in cells) and of their mass, with
// a few rows past the box's last for the words that an edge there leaves
struct Sums
{
    typedef unsigned __int128 Word;
    struct Cell { Word vol = 0, mass = 0; };
    std::vector<Cell> cells;
    static constexpr double volUnit = 0x1p90; // integers per cell's volume (a cell holds as many as the pass has tetrahedra)
    double massUnit = 0., massAll = 0.;       // integers per unit of mass, a power of two; at least the pass's mass
    size_t nx = 0, ny = 0, nz = 0, rows = 0;  // rows: ny and those past it
    // The threads write through buffers (Writer), one per block of x planes: a block's words fit a core's cache, and its lock
    // stands in for an atomic add per word
    size_t planes = 1, blocks = 0;            // x planes per block
    std::unique_ptr<std::mutex[]> lock;

    void start(size_t const (&dims)[3], double const massBound)
    {
        massAll = massBound;
        nx = dims[0]; ny = dims[1]; nz = dims[2]; rows = ny + 6;
        cells.assign( nx * nz * rows, Cell() );
        massUnit = std::exp2( 122. - std::ceil( std::log2( massBound ) ) );
        size_t const perPlane = nz * rows * sizeof(Cell);
        planes = std::max( std::max<size_t>( 1, ( size_t(1) << 20 ) / std::max<size_t>( 1, perPlane ) ), ( nx + 1023 ) / 1024 );
        blocks = ( nx + planes - 1 ) / planes;
        lock.reset( new std::mutex[blocks] );
    }
    // the words summed twice along y, over the free cores, to set(cell [x][y][z], volume, mass); the sums are
    // freed. (A cell that holds next to nothing of either is an empty one with the roundings of the tetrahedra beside it)
    template <class Set>
    void finish(Set const &set)
    {
        double const faint = 1e-9 * massAll / double( nx * ny * nz );
        poolRanges( nx, 1, CorePool::total(), [&](size_t const lo, size_t const hi)
        {
            for (size_t x = lo; x < hi; ++x)
                for (size_t z = 0; z < nz; ++z)
                {
                    Cell slope, sum;
                    Cell const *c = cells.data() + ( x * nz + z ) * rows;
                    for (size_t y = 0; y < ny; ++y, ++c)
                    {
                        slope.vol += c->vol;   sum.vol += slope.vol;
                        slope.mass += c->mass; sum.mass += slope.mass;
                        double const vol = double( __int128( sum.vol ) ) / volUnit, mass = double( __int128( sum.mass ) ) / massUnit;
                        bool const empty = vol < 1e-9 && mass < faint;
                        set( ( x * ny + y ) * nz + z, empty ? 0. : std::max( 0., vol ), empty ? 0. : std::max( 0., mass ) );
                    }
                }
        } );
        std::vector<Cell>().swap( cells );
    }
};

// A number as an integer below 2^bits times a power of two: whole << shift
struct Whole
{
    int64_t whole;
    int32_t shift;
    Whole(double const v, int const bits)
    {
        int e = 0;
        std::frexp( v, &e );
        shift = std::max( 0, e - bits );
        whole = std::llrint( std::ldexp( v, -shift ) );
    }
    Sums::Word times(int64_t const q) const { return Sums::Word( __int128( whole ) * q ) << shift; }
};

// One thread's words on their way to the sums
class Writer
{
    static constexpr size_t CAP = 512, TETS = 1 << 16;
    struct Entry { uint32_t at, tet; int64_t q[3]; };           // to a cell of the block and the two rows after it, q times each of
                                                                // the tetrahedron's factors
    struct Factors { Whole vol, mass; };
    Sums &S;
    size_t const perBlock;                                      // cells
    std::vector<Entry> buf;
    std::vector<uint32_t> n;
    std::vector<Factors> tets;
public:
    explicit Writer(Sums &sums) : S( sums ), perBlock( sums.planes * sums.nz * sums.rows ), buf( sums.blocks * CAP ), n( sums.blocks, 0 )
    { tets.reserve( TETS ); }
    // what the words added from here on are worth
    void tet(Whole const &vol, Whole const &mass)
    {
        if ( tets.size() == TETS ) close();
        tets.push_back( Factors{ vol, mass } );
    }
    void add(size_t const x, size_t const y, size_t const z, int64_t const q0, int64_t const q1, int64_t const q2)
    {
        size_t const b = x / S.planes;
        buf[b * CAP + n[b]] = Entry{ uint32_t( ( ( x - b * S.planes ) * S.nz + z ) * S.rows + y ), uint32_t( tets.size() - 1 ), { q0, q1, q2 } };
        if ( ++n[b] == CAP ) write( b );
    }
    void write(size_t const b)
    {
        std::lock_guard<std::mutex> hold( S.lock[b] );
        Sums::Cell *const cells = S.cells.data() + b * perBlock;
        for (Entry const *e = buf.data() + b * CAP, *const end = e + n[b]; e != end; ++e)
        {
            Factors const &f = tets[e->tet];
            Sums::Cell *const c = cells + e->at;
            for (int k = 0; k < 3; ++k) { c[k].vol += f.vol.times( e->q[k] ); c[k].mass += f.mass.times( e->q[k] ); }
        }
        n[b] = 0;
    }
    // (the thread's last act)
    void close()
    {
        for (size_t b = 0; b < S.blocks; ++b) if ( n[b] ) write( b );
        tets.clear();
    }
};

// The grid as a pass sees it: cell raw of axis d is [o[d] + raw dx[d], o[d] + (raw + 1) dx[d]] in the tetrahedron's frame
struct Grid
{
    double o[3], dx[3];
    long n[3], origin[3], dims[3];            // the whole grid's cells, the pass's box: its first cell and its size
    bool periodic;
};

// The cells of a tetrahedron's extent [lo, hi] along an axis that lie in the box: up to 3 runs of neighbours, each its first
// cell, that one's place in the box and its length (a box as long as a periodic axis may hold them in two). Cells count from
// raw cell 'base'
struct Runs
{
    int count = 0;
    long first[3], at[3], len[3];
    Runs(Grid const &g, int const d, long const base, double const lo, double const hi)
    {
        long r = long( std::floor( lo ) );
        long const end = long( std::floor( hi ) ) + 1;
        while ( r < end && count < 3 )
        {
            long off = base + r - g.origin[d];
            if ( g.periodic ) { off %= g.n[d]; if ( off < 0 ) off += g.n[d]; }
            if ( off < 0 ) { r -= off; continue; }
            if ( off >= g.dims[d] ) { if ( !g.periodic ) break; r += g.n[d] - off; continue; }
            first[count] = r; at[count] = off; len[count] = std::min( end - r, g.dims[d] - off );
            r += len[count++];
        }
    }
};

// one thread's state: its writer and the integers' sums of a tetrahedron's strips and layers
class Thread
{
    Sums const &S;
public:
    Writer writer;
    size_t done = 0, thin = 0;                // the tetrahedra taken from their edges, and those left to the exact deposit
    struct Rest { uint64_t v0, v1; long last; };   // sums of the words and of row times word; the last row touched
    std::vector<Rest> rest;
    explicit Thread(Sums &sums) : S( sums ), writer( sums ) {}
    // the own volume and mass of cell 'at' ([x][y][z]), as the second differences they are
    void cell(size_t const at, double const vol, double const mass)
    {
        size_t const x = at / ( S.ny * S.nz ), y = ( at / S.nz ) % S.ny, z = at % S.nz;
        writer.tet( Whole( vol * S.volUnit, 60 ), Whole( mass * S.massUnit, 60 ) );
        writer.add( x, y, z, 1, -2, 1 );
    }
};

// One tetrahedron in one run of the box along each axis: the cells [0, n) of its own frame, at 'at' in the box
struct Part
{
    static constexpr long FAR = LONG_MAX;     // a strip that the tetrahedron leaves through the run's last row
    Sums const &S;
    Thread &T;
    long n[3], at[3];
    long from;                                // the first strip of cells to write: a thread that owns some x planes alone
    double unit;                              // the tetrahedron's integers per cell's volume

    // The words of a change of slope 'slope' along the line from (xa, ya) to (xb, yb), to layer l (and negated to layer l2)
    void segment(double xa, double ya, double xb, double yb, double const slope, long const l, long const l2)
    {
        if ( xa > xb ) { std::swap( xa, xb ); std::swap( ya, yb ); }
        if ( !( xb > xa ) || !( xb > double( from ) ) || slope == 0. ) return;
        double const per = ( yb - ya ) / ( xb - xa ), end = double( n[1] );
        long const i1 = std::min( n[0], long( std::ceil( xb ) ) );
        for (long i = std::max( from, long( std::floor( xa ) ) ); i < i1; ++i)
        {
            double const x0 = std::max( xa, double( i ) ), x1 = std::min( xb, double( i + 1 ) );
            double q = slope * ( x1 - x0 );
            double const y0 = ya + ( x0 - xa ) * per, y1 = x1 == xb ? yb : ya + ( x1 - xa ) * per;
            double lo = std::min( y0, y1 ), hi = std::max( y0, y1 );
            // below the first row: its value and slope there
            if ( lo < 0. )
            {
                double const f = hi <= 0. ? 1. : -lo / ( hi - lo ), mean = hi <= 0. ? 0.5 * ( lo + hi ) : 0.5 * lo;
                put( i, l, l2, 0, q * f * ( 0.5 - mean ), q * f * ( 0.5 + mean ), 0. );
                if ( hi <= 0. ) continue;
                q *= 1. - f;
                lo = 0.;
            }
            if ( hi > end )
            {
                T.rest[size_t( i * n[2] + l )].last = FAR;
                if ( l2 >= 0 ) T.rest[size_t( i * n[2] + l2 )].last = FAR;
                if ( lo >= end ) continue;
                q *= ( end - lo ) / ( hi - lo );
                hi = end;
            }
            long a = std::min( long( lo ), n[1] - 1 );
            // the piece in row a: an edge at height u below the row's end gives it u^2/2 of a slope 1, the row after
            // u + 1/2, then 1 more a row, so second differences u^2/2, 1 - u^2/2 - v^2/2 and v^2/2 with v = 1 - u
            double const top = double( a + 1 );
            if ( hi <= top )
            {
                double const u0 = top - lo, u1 = top - hi, v0 = 1. - u0, v1 = 1. - u1;
                double const w0 = q * ( u0 * u0 + u0 * u1 + u1 * u1 ) * ( 1. / 6. ), w2 = q * ( v0 * v0 + v0 * v1 + v1 * v1 ) * ( 1. / 6. );
                put( i, l, l2, a, w0, q - w0 - w2, w2 );
                continue;
            }
            double const dens = q / ( hi - lo );
            double w[5] = { 0., 0., 0., 0., 0. };   // the words of rows a - k and on
            int k = 0;
            for (double from = lo; ; ++a)
            {
                double const to = std::min( hi, double( a + 1 ) ), t = dens * ( to - from );
                double const u0 = double( a + 1 ) - from, u1 = double( a + 1 ) - to, v0 = 1. - u0, v1 = 1. - u1;
                double const w0 = t * ( u0 * u0 + u0 * u1 + u1 * u1 ) * ( 1. / 6. ), w2 = t * ( v0 * v0 + v0 * v1 + v1 * v1 ) * ( 1. / 6. );
                w[k] += w0; w[k+1] += t - w0 - w2; w[k+2] += w2;
                if ( to >= hi ) break;
                from = to;
                if ( ++k == 3 )
                {
                    put( i, l, l2, a - 2, w[0], w[1], w[2] );
                    w[0] = w[3]; w[1] = w[4]; w[2] = w[3] = w[4] = 0.;
                    k = 0;
                }
            }
            put( i, l, l2, a - k, w[0], w[1], w[2] );
            if ( k > 0 ) put( i, l, l2, a - k + 3, w[3], w[4], 0. );
        }
    }
    // the words of row r of strip i and the two after it, to layer l (and negated to layer l2)
    void put(long const i, long const l, long const l2, long const r, double const q0, double const q1, double const q2)
    {
        int64_t const v[3] = { std::llrint( q0 * unit ), std::llrint( q1 * unit ), std::llrint( q2 * unit ) };
        one( i, l, r, v[0], v[1], v[2] );
        if ( l2 >= 0 ) one( i, l2, r, -v[0], -v[1], -v[2] );
    }
    void one(long const i, long const l, long const r, int64_t const v0, int64_t const v1, int64_t const v2)
    {
        Thread::Rest &e = T.rest[size_t( i * n[2] + l )];
        uint64_t const sum = uint64_t( v0 ) + uint64_t( v1 ) + uint64_t( v2 );
        e.v0 += sum;
        e.v1 += sum * uint64_t( r ) + uint64_t( v1 ) + 2 * uint64_t( v2 );
        if ( r + 2 > e.last ) e.last = r + 2;
        write( i, l, r, v0, v1, v2 );
    }
    void write(long const i, long const l, long const r, int64_t const v0, int64_t const v1, int64_t const v2)
    { T.writer.add( size_t( at[0] + i ), size_t( at[1] + r ), size_t( at[2] + l ), v0, v1, v2 ); }
    void begin() { T.rest.assign( size_t( n[0] * n[2] ), Thread::Rest{ 0, 0, -1 } ); }
    // past a strip's last row the words sum to 0: two more take off what their roundings leave
    void close()
    {
        for (long i = from; i < n[0]; ++i)
            for (long l = 0; l < n[2]; ++l)
            {
                Thread::Rest const &e = T.rest[size_t( i * n[2] + l )];
                if ( e.last < 0 || e.last == FAR ) continue;
                uint64_t const v = e.v0 * uint64_t( e.last ) - e.v1;
                if ( v == 0 && e.v0 == 0 ) continue;
                write( i, l, e.last, int64_t( uint64_t( 0 ) - e.v0 - v ), int64_t( v ), 0 );
            }
    }
};

// One tetrahedron (its corners p in its own frame, its mass) into the sums; only the box's x planes [xLo, xHi) are written.
// False: not done, one for the cell by cell way (Thread::cell)
inline bool deposit(double const (&p)[4][3], double const mass, Grid const &g, long const xLo, long const xHi, Thread &T, Sums const &S)
{
    // the corners in cells: r from the tetrahedron's own origin (its shape, free of the grid's rounding), c from the corner of
    // the cell that holds the origin
    double r[4][3], c[4][3], lo[3], hi[3];
    long base[3];
    for (int d = 0; d < 3; ++d)
    {
        double const origin = -g.o[d] / g.dx[d], cell = std::floor( origin );
        base[d] = long( cell );
        for (int v = 0; v < 4; ++v) { r[v][d] = p[v][d] / g.dx[d]; c[v][d] = r[v][d] + ( origin - cell ); }
        lo[d] = std::min( std::min( c[0][d], c[1][d] ), std::min( c[2][d], c[3][d] ) );
        hi[d] = std::max( std::max( c[0][d], c[1][d] ), std::max( c[2][d], c[3][d] ) );
    }
    Runs const rx( g, 0, base[0], lo[0], hi[0] ), ry( g, 1, base[1], lo[1], hi[1] ), rz( g, 2, base[2], lo[2], hi[2] );
    if ( rx.count == 0 || ry.count == 0 || rz.count == 0 ) return true;

    // the faces' outward normals (y and z), by the corner each lies opposite to
    static int const FACE[4][3] = { { 1, 2, 3 }, { 0, 2, 3 }, { 0, 1, 3 }, { 0, 1, 2 } };
    double ny[4], nz[4], volume = 0., sides = 0.;
    for (int f = 0; f < 4; ++f)
    {
        double const *const a = r[FACE[f][0]], *const b = r[FACE[f][1]], *const e = r[FACE[f][2]], *const w = r[f];
        double const u[3] = { b[0] - a[0], b[1] - a[1], b[2] - a[2] }, v[3] = { e[0] - a[0], e[1] - a[1], e[2] - a[2] };
        double const nx = u[1] * v[2] - u[2] * v[1];
        ny[f] = u[2] * v[0] - u[0] * v[2]; nz[f] = u[0] * v[1] - u[1] * v[0];
        double const out = nx * ( w[0] - a[0] ) + ny[f] * ( w[1] - a[1] ) + nz[f] * ( w[2] - a[2] );
        if ( out > 0. ) { ny[f] = -ny[f]; nz[f] = -nz[f]; }
        if ( f == 0 ) volume = std::fabs( out ) / 6.;
        sides += 0.25 * ( std::fabs( nx ) + std::fabs( ny[f] ) );
    }
    double g1[4], steepest = 0., area = 0.;   // each face's slope along y, times +1 on the tetrahedron's upper side and -1 below
    for (int f = 0; f < 4; ++f)
    {
        area += 0.25 * std::fabs( nz[f] );
        g1[f] = nz[f] != 0. ? -ny[f] / std::fabs( nz[f] ) : 0.;
        steepest = std::max( steepest, ny[f] != 0. ? std::fabs( ny[f] / nz[f] ) : 0. );   // (infinite for a side along z)
    }
    double const far = hi[1] - lo[1] + 1.;       // (rows from the first in the box to one that a word is of)
    // The unit of its integers: a word is at most twice the steepest slope, times the rows below the box. A light tetrahedron
    // of very many cells takes a coarser one, which leaves its mass per integer as many bits
    double const dens = mass / volume * S.massUnit, rows = std::min( far, double( g.dims[1] ) );
    double bits = std::min( 50., std::floor( 60. - std::log2( ( 1. + steepest ) * far ) ) );
    if ( dens > 0. ) bits = std::min( bits, std::floor( std::max( 0.5 * std::log2( dens * rows ), 30. + std::log2( rows ) ) ) );
    double const unit = std::exp2( bits );
    // Left to the caller, whose cell by cell way is more exact: a tetrahedron so thin that 1e-7 of its volume is not
    // safely above the roundings, of its steep sides (which cancel) and of the integers, in all the cells its sides cross (and
    // one with a side along z: no slope holds its step)
    double const cells = area + sides + ( hi[0] - lo[0] ) + ( hi[1] - lo[1] ) + 1.;
    if ( !( ( ( 1. + steepest ) * 1e-15 + 1. / unit ) * far * cells < 1e-7 * volume ) ) return false;
    // the edges from their lower to their higher end in z, with the change of slope along y across each: g1 of its two faces,
    // each with the side of the edge that the face lies on
    static int const EDGE[6][4] = { { 0, 1, 2, 3 }, { 0, 2, 1, 3 }, { 0, 3, 1, 2 }, { 1, 2, 0, 3 }, { 1, 3, 0, 2 }, { 2, 3, 0, 1 } };
    struct Edge { double const *a, *b; double slope; } edge[6];
    for (int e = 0; e < 6; ++e)
    {
        double const *const a = r[EDGE[e][0]], *const b = r[EDGE[e][1]];
        double slope = 0.;
        for (int k = 0; k < 2; ++k)           // the face with corner EDGE[e][2 + k], opposite to the other one
        {
            double const *const w = r[EDGE[e][2+k]];
            double const cross = ( b[0] - a[0] ) * ( w[1] - a[1] ) - ( b[1] - a[1] ) * ( w[0] - a[0] );
            bool const above = ( cross > 0. ) == ( b[0] > a[0] );
            slope += above ? g1[EDGE[e][3-k]] : -g1[EDGE[e][3-k]];
        }
        bool const up = a[2] <= b[2];
        edge[e] = { c[EDGE[e][up ? 0 : 1]], c[EDGE[e][up ? 1 : 0]], slope };
    }

    T.writer.tet( Whole( S.volUnit / unit, 50 ), Whole( mass / volume * S.massUnit / unit, 50 ) );
    for (int ix = 0; ix < rx.count; ++ix)
    {
        long const from = std::max( 0L, xLo - rx.at[ix] ), n0 = std::min( rx.len[ix], xHi - rx.at[ix] );
        if ( n0 <= from ) continue;
        for (int iy = 0; iy < ry.count; ++iy)
            for (int iz = 0; iz < rz.count; ++iz)
            {
                double const fx = double( rx.first[ix] ), fy = double( ry.first[iy] );
                long const z0 = rz.first[iz], z1 = z0 + rz.len[iz];
                Part P{ S, T, { n0, ry.len[iy], rz.len[iz] }, { rx.at[ix], ry.at[iy], rz.at[iz] }, from, unit };
                P.begin();
                // the point where edge e meets the plane between layers h - 1 and h
                auto const cut = [&](Edge const &E, long const h, double (&at)[2])
                {
                    double const t = ( double( h ) - E.a[2] ) / ( E.b[2] - E.a[2] );
                    at[0] = E.a[0] + t * ( E.b[0] - E.a[0] ) - fx;
                    at[1] = E.a[1] + t * ( E.b[1] - E.a[1] ) - fy;
                };
                for (Edge const &E : edge)
                {
                    long const l0 = std::max( z0, long( std::floor( E.a[2] ) ) ), l1 = std::min( z1 - 1, long( std::floor( E.b[2] ) ) );
                    for (long l = l0; l <= l1; ++l)
                    {
                        double a[2] = { E.a[0] - fx, E.a[1] - fy }, b[2] = { E.b[0] - fx, E.b[1] - fy };
                        if ( E.a[2] < double( l ) ) cut( E, l, a );
                        if ( E.b[2] >= double( l + 1 ) ) cut( E, l + 1, b );
                        P.segment( a[0], a[1], b[0], b[1], E.slope, l - z0, -1 );
                    }
                }
                // the outlines of the cuts between layers
                for (long h = std::max( z0, long( std::floor( lo[2] ) ) + 1 ); h <= std::min( z1, long( std::floor( hi[2] ) ) ); ++h)
                {
                    double at[6][2];
                    bool on[6];
                    for (int e = 0; e < 6; ++e)
                        if ( ( on[e] = edge[e].a[2] < double( h ) && edge[e].b[2] >= double( h ) ) ) cut( edge[e], h, at[e] );
                    // the edges of each face (EDGE)
                    static int const OF[4][3] = { { 3, 4, 5 }, { 1, 2, 5 }, { 0, 2, 4 }, { 0, 1, 3 } };
                    for (int f = 0; f < 4; ++f)
                    {
                        int k[2], m = 0;
                        for (int const e : OF[f]) if ( on[e] && m < 2 ) k[m++] = e;
                        if ( m != 2 ) continue;
                        double const slope = nz[f] > 0. ? -std::fabs( g1[f] ) : std::fabs( g1[f] );
                        bool const below = h > z0, above = h < z1;
                        P.segment( at[k[0]][0], at[k[0]][1], at[k[1]][0], at[k[1]][1], below ? slope : -slope,
                                   below ? h - 1 - z0 : h - z0, below && above ? h - z0 : -1 );
                    }
                }
                P.close();
            }
    }
    return true;
}

}   // namespace mapSweep

#endif
