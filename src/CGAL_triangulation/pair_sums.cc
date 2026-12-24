/* The density squared, pairs of streams and all (pair_sums.h): a layer's tetrahedra in blocks of cells, each cut to its cells once,
   then every cell where streams overlap on its own. */

#include "pair_sums.h"
#include "exact_proj.h"

extern "C" {
#include "../../third_party/r3d/r3d.h"
}

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>
#ifdef OPEN_MP
#include <omp.h>
#endif

namespace pairSums
{
namespace
{
// Eight floats, eight integers
typedef float F8 __attribute__(( vector_size( 32 ) ));
typedef int32_t I8 __attribute__(( vector_size( 32 ) ));
typedef uint32_t U8 __attribute__(( vector_size( 32 ) ));

inline F8 all(double const v) { float const x = float( v ); return F8{ x, x, x, x, x, x, x, x }; }
inline bool any(I8 const m) { uint64_t w[4]; std::memcpy( w, &m, 32 ); return ( w[0] | w[1] | w[2] | w[3] ) != 0; }
inline F8 pick(I8 const m, F8 const a, F8 const b) { return F8( ( I8( a ) & m ) | ( I8( b ) & ~m ) ); }

double now() { return std::chrono::duration<double>( std::chrono::steady_clock::now().time_since_epoch() ).count(); }

long const BLOCK = 8;                    // cells of a block along y and z (along x: the layer)
size_t const BLOCK_TETS = 60000;         // tetrahedra from which a block is halved
uint32_t const FEW_TETS = 128, SOME_TETS = 768;   // a cell with no more tetrahedra (the second: where the overlap is small) ...
size_t const FEW_PAIRS = 128, SOME_PAIRS = 1024;  // ... and overlapping pairs is made pair by pair
int const PILOT = 32, LEAST = 16, MOST = 4096;   // the points of the others: the first ones, and the fewest and the most after them

struct Tet
{
    double p[4][3], density;
    uint64_t key;
};

// What a cell asks of a tetrahedron, in the block's frame: its faces as heights a x + b y + c, the floors first
struct Shape
{
    double p[4][3], density, volume;     // positively oriented
    double a[4], b[4], c[4];
    double lo[3], hi[3];
    int floors;
};

struct Piece                             // a tetrahedron in a cell
{
    uint32_t cell, tet;
    double volume;
};

int const FACE[4][3] = { { 1, 2, 3 }, { 0, 3, 2 }, { 0, 1, 3 }, { 0, 2, 1 } };

// The shape of a tetrahedron moved by -o. False: no volume at all
bool shape(Tet const &t, double const o[3], Shape &s)
{
    double e[3][3];
    for (int v = 0; v < 4; ++v) for (int d = 0; d < 3; ++d) s.p[v][d] = t.p[v][d] - o[d];
    auto const det = [&]()
    {
        for (int v = 0; v < 3; ++v) for (int d = 0; d < 3; ++d) e[v][d] = s.p[v+1][d] - s.p[0][d];
        return e[0][0] * ( e[1][1] * e[2][2] - e[1][2] * e[2][1] ) - e[0][1] * ( e[1][0] * e[2][2] - e[1][2] * e[2][0] )
             + e[0][2] * ( e[1][0] * e[2][1] - e[1][1] * e[2][0] );
    };
    double D = det();
    if ( D < 0. ) { for (int d = 0; d < 3; ++d) std::swap( s.p[1][d], s.p[2][d] ); D = -D; }
    if ( not ( D > 0. ) ) return false;
    s.volume = D / 6.;
    s.density = t.density;
    int lo = 0, hi = 3;
    for (int f = 0; f < 4; ++f)
    {
        double const *A = s.p[FACE[f][0]], *B = s.p[FACE[f][1]], *C = s.p[FACE[f][2]];
        double const u[3] = { B[0] - A[0], B[1] - A[1], B[2] - A[2] }, v[3] = { C[0] - A[0], C[1] - A[1], C[2] - A[2] };
        double const n[3] = { u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0] };
        // (a face along z leans by 1e-7: its height is then a number, and wrong by less than a point's own rounding)
        double const least = 1e-7 * ( std::fabs( n[0] ) + std::fabs( n[1] ) + std::fabs( n[2] ) );
        if ( not ( least > 0. ) ) return false;
        double const nz = std::fabs( n[2] ) < least ? ( n[2] < 0. ? -least : least ) : n[2];
        int const at = nz < 0. ? lo++ : hi--;
        s.a[at] = -n[0] / nz; s.b[at] = -n[1] / nz;
        s.c[at] = A[2] - s.a[at] * A[0] - s.b[at] * A[1];
    }
    s.floors = lo;
    for (int d = 0; d < 3; ++d)
    {
        s.lo[d] = std::min( std::min( s.p[0][d], s.p[1][d] ), std::min( s.p[2][d], s.p[3][d] ) );
        s.hi[d] = std::max( std::max( s.p[0][d], s.p[1][d] ), std::max( s.p[2][d], s.p[3][d] ) );
    }
    return true;
}

uint64_t mix(uint64_t z)
{
    z += 0x9E3779B97F4A7C15ull;
    z = ( z ^ ( z >> 30 ) ) * 0xBF58476D1CE4E5B9ull;
    z = ( z ^ ( z >> 27 ) ) * 0x94D049BB133111EBull;
    return z ^ ( z >> 31 );
}

struct Random                            // eight xorshift32 streams
{
    U8 s;
    explicit Random(uint64_t const seed) { for (int l = 0; l < 8; ++l) s[l] = uint32_t( mix( seed * 8 + uint64_t( l ) ) >> 32 ) | 1u; }
    F8 operator()()                      // [0, 1)
    {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        U8 const one = ( s >> 9 ) | 0x3F800000u;
        F8 f; std::memcpy( &f, &one, 32 );
        return f - 1.f;
    }
    double number() { F8 const f = (*this)(); return double( f[0] ); }
};

// One thread's scratch
struct Worker
{
    Report R;
    // a block
    std::vector<uint32_t> refs;          // (into the block's shapes)
    std::vector<Shape> shapes;
    std::vector<Piece> cut, piece;
    std::vector<uint32_t> start;
    // a cell
    std::vector<double> weight, sum, dense;
    std::vector<uint64_t> order;
    std::vector<F8> at[3], S, C, P, box[6];
    std::vector<I8> own;

    // Few pairs: a tetrahedron's part in the cell
    struct Part
    {
        size_t at; int corners;          // its corners in 'corner' (as r3d's polyhedron), from the cell's own corner
        double lo[3], hi[3];
        r3d_plane face[4];               // the whole tetrahedron's, inwards
    };
    struct Pair { uint32_t a, b; };
    std::vector<Part> part;
    std::vector<r3d_vertex> corner;
    std::vector<Pair> pair;

    // Whether a face of tetrahedron t has all of u on its outer side: the two share no volume (nor do neighbours)
    bool apart(Part const &t, Part const &u) const
    {
        r3d_vertex const *const c = corner.data() + u.at;
        for (r3d_plane const &f : t.face)
        {
            bool out = true;
            for (int v = 0; v < u.corners and out; ++v)
                out = f.n.x * c[v].pos.x + f.n.y * c[v].pos.y + f.n.z * c[v].pos.z + f.d <= 1e-11;
            if ( out ) return true;
        }
        return false;
    }

    // The same sum pair by pair, exactly, where they are few. False: they are not
    bool each(Piece const *const p, uint32_t const n, double const o[3], double const overlap, double &value)
    {
        bool const little = overlap < .1;        // (here points would often miss the overlap)
        if ( n > ( little ? SOME_TETS : FEW_TETS ) ) return false;
        r3d_poly A;
        part.clear(); corner.clear(); pair.clear();
        for (uint32_t i = 0; i < n; ++i)
        {
            Shape const &t = shapes[p[i].tet];
            r3d_rvec3 v[4];
            for (int k = 0; k < 4; ++k) for (int d = 0; d < 3; ++d) v[k].xyz[d] = t.p[k][d] - o[d];
            r3d_init_tet( &A, v );
            r3d_plane side[6] = {};
            int sides = 0;
            for (int d = 0; d < 3; ++d)
            {
                if ( t.lo[d] < o[d] ) { side[sides].n.xyz[d] = 1.; side[sides++].d = 0.; }
                if ( t.hi[d] > o[d] + 1. ) { side[sides].n.xyz[d] = -1.; side[sides++].d = 1.; }
            }
            if ( sides ) r3d_clip( &A, side, sides );
            Part q;
            q.at = corner.size(); q.corners = A.nverts;
            corner.insert( corner.end(), A.verts, A.verts + std::max( A.nverts, 0 ) );
            for (int d = 0; d < 3; ++d)
            {
                q.lo[d] = 1.; q.hi[d] = 0.;
                for (int c = 0; c < A.nverts; ++c) { q.lo[d] = std::min( q.lo[d], A.verts[c].pos.xyz[d] ); q.hi[d] = std::max( q.hi[d], A.verts[c].pos.xyz[d] ); }
            }
            for (int f = 0; f < 4; ++f)
            {
                double const up = ( f < t.floors ? 1. : -1. ) / std::sqrt( 1. + t.a[f] * t.a[f] + t.b[f] * t.b[f] );
                q.face[f].n.x = -t.a[f] * up; q.face[f].n.y = -t.b[f] * up; q.face[f].n.z = up;
                q.face[f].d = ( o[2] - t.c[f] - t.a[f] * o[0] - t.b[f] * o[1] ) * up;
            }
            part.push_back( q );
        }
        for (uint32_t i = 0; i < n; ++i)
        {
            Part const &t = part[i];
            for (uint32_t j = i + 1; j < n; ++j)
            {
                Part const &u = part[j];
                if ( t.lo[0] >= u.hi[0] or u.lo[0] >= t.hi[0] or t.lo[1] >= u.hi[1] or u.lo[1] >= t.hi[1] or t.lo[2] >= u.hi[2] or u.lo[2] >= t.hi[2] ) continue;
                if ( apart( t, u ) or apart( u, t ) ) continue;
                if ( pair.size() == ( little ? SOME_PAIRS : FEW_PAIRS ) ) return false;
                pair.push_back( Pair{ i, j } );
            }
        }
        value = 0.;
        for (Pair const &q : pair)
        {
            Part const &t = part[q.a];
            std::memcpy( A.verts, corner.data() + t.at, size_t( t.corners ) * sizeof( r3d_vertex ) );
            A.nverts = t.corners;
            r3d_plane face[4];
            std::memcpy( face, part[q.b].face, sizeof( face ) );
            r3d_clip( &A, face, 4 );
            if ( A.nverts <= 0 ) continue;
            r3d_real V = 0.;
            r3d_reduce( &A, &V, 0 );
            if ( V > 0. ) value += 2. * shapes[p[q.a].tet].density * shapes[p[q.b].tet].density * V;
        }
        return true;
    }

    // A point of tetrahedron t in the cell at o, evenly: of eight tries the first that lies in both, until one does
    static void draw(Shape const &t, double const o[3], Random &R, float out[3])
    {
        double a[3], w[3], box = 1.;
        for (int d = 0; d < 3; ++d) { a[d] = std::max( t.lo[d], o[d] ); w[d] = std::min( t.hi[d], o[d] + 1. ) - a[d]; box *= w[d]; }
        F8 const zero = all( 0. ), one = all( 1. );
        F8 z[3];
        if ( t.volume < box )
        {   // ... of the tetrahedron, tried against the cell (Rocchini & Cignoni 2000)
            F8 q[3], e[3][3];
            for (int d = 0; d < 3; ++d)
            {
                q[d] = all( t.p[0][d] - o[d] );
                for (int v = 0; v < 3; ++v) e[v][d] = all( t.p[v+1][d] - t.p[0][d] );
            }
            for (int k = 0; k < 400; ++k)
            {
                F8 r = R(), s = R(), u = R();
                I8 const f = r + s > one;
                r = pick( f, one - r, r ); s = pick( f, one - s, s );
                I8 const g = s + u > one, h = ~g & ( r + s + u > one );
                F8 const u0 = u, s0 = s, r0 = r;
                u = pick( g, one - r0 - s0, pick( h, r0 + s0 + u0 - one, u0 ) );
                s = pick( g, one - u0, s0 );
                r = pick( h, one - s0 - u0, r0 );
                I8 in = one > zero;
                for (int d = 0; d < 3; ++d) { z[d] = q[d] + r * e[0][d] + s * e[1][d] + u * e[2][d]; in &= ( z[d] >= zero ) & ( z[d] <= one ); }
                if ( not any( in ) ) continue;
                int l = 0;
                while ( not in[l] ) ++l;
                for (int d = 0; d < 3; ++d) out[d] = z[d][l];
                return;
            }
        }
        else
        {   // ... of its box in the cell, tried against its faces
            F8 q[3], g[3], A[4], B[4], C[4];
            for (int d = 0; d < 3; ++d) { q[d] = all( a[d] - o[d] ); g[d] = all( w[d] ); }
            for (int f = 0; f < 4; ++f) { A[f] = all( t.a[f] ); B[f] = all( t.b[f] ); C[f] = all( t.c[f] + t.a[f] * o[0] + t.b[f] * o[1] - o[2] ); }
            for (int k = 0; k < 400; ++k)
            {
                for (int d = 0; d < 3; ++d) z[d] = q[d] + g[d] * R();
                I8 in = one > zero;
                for (int f = 0; f < 4; ++f) { F8 const h = A[f] * z[0] + B[f] * z[1] + C[f]; in &= f < t.floors ? I8( z[2] >= h ) : I8( z[2] <= h ); }
                if ( not any( in ) ) continue;
                int l = 0;
                while ( not in[l] ) ++l;
                for (int d = 0; d < 3; ++d) out[d] = z[d][l];
                return;
            }
        }
        // (its part in the cell is less than some 1e-4 of either: anywhere there will do)
        for (int d = 0; d < 3; ++d) out[d] = float( a[d] + 0.5 * w[d] - o[d] );
    }

    // 'count' (a multiple of 8) points drawn by 'weight': the cell's sum over pairs, and its variance
    double sample(Piece const *const p, uint32_t const n, double const o[3], int const count, Random &R, double &variance)
    {
        sum.resize( n + 1 );
        sum[0] = 0.;
        for (uint32_t i = 0; i < n; ++i) sum[i+1] = sum[i] + weight[uint32_t( order[i] )];
        double const Q = sum[n];
        size_t const groups = size_t( count ) / 8, rows = ( groups + 7 ) / 8;
        F8 const zero = all( 0. );
        for (auto &v : at) v.resize( groups );
        own.resize( groups );
        S.resize( groups ); C.assign( groups, zero ); P.resize( groups );
        for (int d = 0; d < 3; ++d) { box[2*d].assign( rows, all( 9. ) ); box[2*d+1].assign( rows, all( -9. ) ); }
        // the tetrahedra at even steps of the weight, neighbours after one another, so that eight points in a row lie close together
        double const step = Q / double( count ), begin = R.number() * step;
        uint32_t k = 0;
        for (int r = 0; r < count; ++r)
        {
            double const u = begin + double( r ) * step;
            while ( k + 1 < n and sum[k+1] <= u ) ++k;
            uint32_t const i = uint32_t( order[k] );
            Shape const &t = shapes[p[i].tet];
            float z[3];
            draw( t, o, R, z );
            size_t const g = size_t( r ) / 8;
            for (int d = 0; d < 3; ++d)
            {
                at[d][g][r % 8] = z[d];
                float lo = box[2*d][g/8][g%8], hi = box[2*d+1][g/8][g%8];
                box[2*d][g/8][g%8] = std::min( lo, z[d] );
                box[2*d+1][g/8][g%8] = std::max( hi, z[d] );
            }
            own[g][r % 8] = int32_t( i );
            // (a point lies in the tetrahedron it was drawn from, whatever the rounding says)
            S[g][r % 8] = float( t.density );
            P[g][r % 8] = float( weight[i] / p[i].volume );
        }
        for (uint32_t i = 0; i < n; ++i)
        {
            Shape const &t = shapes[p[i].tet];
            F8 lo[3], hi[3], A[4], B[4], H[4];
            for (int d = 0; d < 3; ++d) { lo[d] = all( t.lo[d] - o[d] - 1e-6 ); hi[d] = all( t.hi[d] - o[d] + 1e-6 ); }
            for (int f = 0; f < 4; ++f) { A[f] = all( t.a[f] ); B[f] = all( t.b[f] ); H[f] = all( t.c[f] + t.a[f] * o[0] + t.b[f] * o[1] - o[2] ); }
            F8 const density = all( t.density ), part = all( weight[i] / p[i].volume );
            int32_t const me = int32_t( i );
            I8 const mine = { me, me, me, me, me, me, me, me };
            for (size_t w = 0; w < rows; ++w)
            {
                I8 const near = ( box[0][w] <= hi[0] ) & ( box[1][w] >= lo[0] ) & ( box[2][w] <= hi[1] ) & ( box[3][w] >= lo[1] )
                                & ( box[4][w] <= hi[2] ) & ( box[5][w] >= lo[2] );
                if ( not any( near ) ) continue;
                for (size_t l = 0; l < 8; ++l)
                {
                    if ( not near[l] ) continue;
                    size_t const g = 8 * w + l;
                    I8 in = own[g] != mine;
                    for (int f = 0; f < 4; ++f)
                    {
                        F8 const h = A[f] * at[0][g] + B[f] * at[1][g] + H[f];
                        in &= f < t.floors ? I8( at[2][g] >= h ) : I8( at[2][g] <= h );
                    }
                    F8 const r = pick( in, density, zero );
                    C[g] += r * S[g];
                    S[g] += r;
                    P[g] += pick( in, part, zero );
                }
            }
        }
        double s1 = 0., s2 = 0.;
        for (int r = 0; r < count; ++r)
        {
            double const c = 2. * Q * double( C[r/8][r%8] ) / double( P[r/8][r%8] );
            s1 += c; s2 += c * c;
        }
        double const mean = s1 / double( count );
        variance = std::max( 0., s2 / double( count ) - mean * mean ) / double( count - 1 );
        return mean;
    }

    // The pairs' part of one cell, 'same' its other part
    double pairs(Piece const *const p, uint32_t const n, double const o[3], uint64_t const cell, double const same, double const error, double const cap)
    {
        weight.resize( n );
        order.resize( n );
        dense.assign( 512, 0. );
        double mass = 0.;
        for (uint32_t i = 0; i < n; ++i)
        {
            Shape const &t = shapes[p[i].tet];
            double const m = t.density * p[i].volume;
            weight[i] = m;
            mass += m;
            uint32_t z = 0;                     // where in the cell, along a Z curve of 256^3
            for (int d = 0; d < 3; ++d)
            {
                double const mid = 0.5 * ( std::max( t.lo[d], o[d] ) + std::min( t.hi[d], o[d] + 1. ) ) - o[d];
                uint32_t c = uint32_t( std::min( 255., std::max( 0., mid * 256. ) ) );
                c = ( c | c << 8 ) & 0x00F00Fu; c = ( c | c << 4 ) & 0x0C30C3u; c = ( c | c << 2 ) & 0x249249u;
                z |= c << d;
            }
            order[i] = uint64_t( z ) << 32 | i;
            dense[z >> 15] += m;                // the mass in eighths of the cell
        }
        std::sort( order.begin(), order.end() );
        double most = 0.;
        for (double const d : dense) most += d * d;
        // a third by mass, a third by mass times the mass nearby, a third by mass times the own density
        double const byMass = 1. / mass, byBoth = 1. / most, bySelf = 1. / same;
        for (uint64_t const k : order)
        {
            uint32_t const i = uint32_t( k );
            weight[i] *= byMass + byBoth * dense[k >> 47] + bySelf * std::min( shapes[p[i].tet].density, cap );
        }
        Random R( cell );
        double variance = 0.;
        double const first = sample( p, n, o, PILOT, R, variance );
        double const asked = error * ( first + same );
        double const wanted = variance * double( PILOT ) / ( asked * asked );
        int const count = int( std::min( double( MOST ), std::max( double( LEAST ), 8. * std::ceil( wanted / 8. ) ) ) );
        this->R.capped += wanted > double( MOST );
        this->R.points += size_t( PILOT + count );
        double const value = sample( p, n, o, count, R, variance );
        this->R.variance += variance;
        return value;
    }
};
} // namespace

struct Layers::Impl
{
    Grid G;
    double error, cap;
    long at = 0, count = 0;              // the layer: the window's planes at .. at + count - 1
    long blocks[2];                      // along y and z
    struct Ref { uint32_t block, tet; };
    std::vector< std::vector<Tet> > tets;            // per thread
    std::vector< std::vector<Ref> > refs;
    std::vector<Worker> worker;

    void block(Worker &W, long const lo[3], long const hi[3], std::vector<Tet const*> const &list, float *total, float *same);
    void cells(Worker &W, long const lo[3], long const hi[3], std::vector<Tet const*> const &list, float *total, float *same);
};

Layers::Layers(Grid const &grid, double const error, double const cap, int const threads) : I( new Impl )
{
    I->G = grid;
    I->error = error;
    I->cap = cap > 0. ? cap : 1e300;
    I->tets.resize( size_t( std::max( 1, threads ) ) );
    I->refs.resize( I->tets.size() );
    I->worker.resize( I->tets.size() );
    for (int k = 0; k < 2; ++k) I->blocks[k] = ( grid.dims[k+1] + BLOCK - 1 ) / BLOCK;
    if ( double( I->blocks[0] ) * double( I->blocks[1] ) > 4e9 ) throw std::runtime_error( "a plane with more than 5e5 cells a side" );
}
Layers::~Layers() {}

void Layers::begin(long const at, long const count)
{
    I->at = at;
    I->count = count;
    for (auto &t : I->tets) t.clear();
    for (auto &r : I->refs) r.clear();
}

size_t Layers::bytes() const
{
    size_t b = 0;
    for (auto const &t : I->tets) b += t.capacity() * sizeof( Tet );
    for (auto const &r : I->refs) b += r.capacity() * sizeof( Impl::Ref );
    return b;
}

void Layers::add(int const thread, double const (&p)[4][3], double const density, uint64_t const key)
{
    Grid const &G = I->G;
    long lo[3], hi[3], k0[3], k1[3];
    long const from[3] = { G.first[0] + I->at, G.first[1], G.first[2] }, cells[3] = { I->count, G.dims[1], G.dims[2] };
    for (int d = 0; d < 3; ++d)
    {
        double const a = std::min( std::min( p[0][d], p[1][d] ), std::min( p[2][d], p[3][d] ) ), b = std::max( std::max( p[0][d], p[1][d] ), std::max( p[2][d], p[3][d] ) );
        lo[d] = long( std::floor( a ) ) - from[d];
        hi[d] = long( std::floor( b ) ) - from[d];
        // the periods k by which it must move to reach the window: 0 <= hi + k n, lo + k n < cells
        if ( G.periodic )
        {
            k0[d] = long( std::ceil( double( -hi[d] ) / double( G.n[d] ) ) );
            k1[d] = long( std::floor( double( cells[d] - 1 - lo[d] ) / double( G.n[d] ) ) );
        }
        else { k0[d] = 0; k1[d] = hi[d] >= 0 and lo[d] < cells[d] ? 0 : -1; }
        if ( k1[d] < k0[d] ) return;
    }
    std::vector<Tet> &T = I->tets[size_t( thread )];
    std::vector<Impl::Ref> &R = I->refs[size_t( thread )];
    for (long x = k0[0]; x <= k1[0]; ++x)
        for (long y = k0[1]; y <= k1[1]; ++y)
            for (long z = k0[2]; z <= k1[2]; ++z)
            {
                long const move[3] = { x * G.n[0] - from[0], y * G.n[1] - from[1], z * G.n[2] - from[2] };
                Tet t;
                for (int v = 0; v < 4; ++v) for (int d = 0; d < 3; ++d) t.p[v][d] = p[v][d] + double( move[d] );
                t.density = density;
                t.key = key;
                if ( T.size() >= 0xFFFFFFFFull ) throw std::runtime_error( "a layer with more than 4e9 tetrahedra a thread" );
                uint32_t const id = uint32_t( T.size() );
                T.push_back( t );
                long const y0 = std::max( 0L, lo[1] + y * G.n[1] ) / BLOCK, y1 = std::min( cells[1] - 1, hi[1] + y * G.n[1] ) / BLOCK;
                long const z0 = std::max( 0L, lo[2] + z * G.n[2] ) / BLOCK, z1 = std::min( cells[2] - 1, hi[2] + z * G.n[2] ) / BLOCK;
                for (long j = y0; j <= y1; ++j)
                    for (long k = z0; k <= z1; ++k) R.push_back( Impl::Ref{ uint32_t( j * I->blocks[1] + k ), id } );
            }
}

// The cells lo .. hi - 1 of the layer (z and y the window's), 'list' the tetrahedra that may reach them in their keys' order
void Layers::Impl::cells(Worker &W, long const lo[3], long const hi[3], std::vector<Tet const*> const &list, float *const total, float *const same)
{
    double const t0 = now();
    long const n[3] = { hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2] };
    size_t const cells = size_t( n[0] * n[1] * n[2] );
    double const o[3] = { double( lo[0] ), double( lo[1] ), double( lo[2] ) };
    W.shapes.clear();
    W.cut.clear();
    W.start.assign( cells + 1, 0 );
    for (Tet const *const t : list)
    {
        Shape s;
        if ( not shape( *t, o, s ) ) continue;
        double const q[3] = { s.p[0][0], s.p[0][1], s.p[0][2] };
        double p[4][3];
        int a[3], b[3];
        bool out = false;
        for (int d = 0; d < 3; ++d)
        {
            for (int v = 0; v < 4; ++v) p[v][d] = s.p[v][d] - q[d];
            a[d] = int( std::max( 0., std::floor( s.lo[d] ) ) );
            b[d] = int( std::min( double( n[d] ), std::floor( s.hi[d] ) + 1. ) );
            out = out or a[d] >= b[d];
        }
        if ( out ) continue;
        uint32_t const id = uint32_t( W.shapes.size() );
        size_t const before = W.cut.size();
        exactProj::sweep( p, a, b, [&](int const d, int const i) { return double( i ) - q[d]; }, [](int, int const i) -> long { return i; },
            [&](int const *, long const *const c, double const V)
            {
                if ( not ( V > 0. ) ) return;
                uint32_t const cell = uint32_t( ( c[0] * n[1] + c[1] ) * n[2] + c[2] );
                W.cut.push_back( Piece{ cell, id, V } );
                ++W.start[cell+1];
            } );
        if ( W.cut.size() > before ) W.shapes.push_back( s );
    }
    for (size_t c = 0; c < cells; ++c) W.start[c+1] += W.start[c];
    W.piece.resize( W.cut.size() );
    {
        std::vector<uint32_t> &next = W.refs;
        next.assign( W.start.begin(), W.start.end() - 1 );
        for (Piece const &p : W.cut) W.piece[next[p.cell]++] = p;
    }
    W.R.pieces += W.piece.size();
    double const t1 = now();
    W.R.cutSec += t1 - t0;
    for (size_t c = 0; c < cells; ++c)
    {
        Piece const *const p = W.piece.data() + W.start[c];
        uint32_t const m = W.start[c+1] - W.start[c];
        double volume = 0., one = 0.;
        for (uint32_t i = 0; i < m; ++i)
        {
            double const r = W.shapes[p[i].tet].density, mass = r * p[i].volume;
            volume += p[i].volume;
            W.R.mass += mass;
            one += mass * std::min( r, cap );
            if ( r > cap ) W.R.beyond += mass * ( r - cap );
        }
        long const x = long( c ) / ( n[1] * n[2] ), y = long( c ) / n[2] % n[1], z = long( c ) % n[2];
        double two = 0.;
        if ( m > 1 and std::fabs( volume - 1. ) > 1e-10 )   // (1: one stream. Less: a cell on the rim of a mesh, which may fold too)
        {
            double const corner[3] = { double( x ), double( y ), double( z ) };
            long const g[3] = { G.first[0] + at + lo[0] + x, G.first[1] + lo[1] + y, G.first[2] + lo[2] + z };
            uint64_t number = 0;                 // the cell's own, in the whole grid
            for (int d = 0; d < 3; ++d) number = number * uint64_t( G.n[d] ) + uint64_t( ( g[d] % G.n[d] + G.n[d] ) % G.n[d] );
            if ( W.each( p, m, corner, volume - 1., two ) ) ++W.R.exact;
            else two = W.pairs( p, m, corner, number, one, error, cap );
            ++W.R.cells;
        }
        W.R.same += one;
        W.R.pairs += two;
        size_t const to = ( size_t( lo[0] + x ) * size_t( G.dims[1] ) + size_t( lo[1] + y ) ) * size_t( G.dims[2] ) + size_t( lo[2] + z );
        total[to] = float( one + two );
        if ( same ) same[to] = float( one );
    }
    W.R.pairSec += now() - t1;
}

void Layers::Impl::block(Worker &W, long const lo[3], long const hi[3], std::vector<Tet const*> const &list, float *const total, float *const same)
{
    int d = 0;
    for (int e = 1; e < 3; ++e) if ( hi[e] - lo[e] > hi[d] - lo[d] ) d = e;
    if ( list.size() <= BLOCK_TETS or hi[d] - lo[d] < 2 ) { cells( W, lo, hi, list, total, same ); return; }
    long const mid = ( lo[d] + hi[d] ) / 2;
    for (int side = 0; side < 2; ++side)
    {
        long a[3] = { lo[0], lo[1], lo[2] }, b[3] = { hi[0], hi[1], hi[2] };
        ( side ? a[d] : b[d] ) = mid;
        std::vector<Tet const*> part;
        for (Tet const *const t : list)
        {
            double const l = std::min( std::min( t->p[0][d], t->p[1][d] ), std::min( t->p[2][d], t->p[3][d] ) );
            double const h = std::max( std::max( t->p[0][d], t->p[1][d] ), std::max( t->p[2][d], t->p[3][d] ) );
            if ( side ? h >= double( mid ) : l < double( mid ) ) part.push_back( t );
        }
        block( W, a, b, part, total, same );
    }
}

void Layers::finish(float *const total, float *const same)
{
    size_t const nBlocks = size_t( I->blocks[0] ) * size_t( I->blocks[1] ), nThreads = I->tets.size();
    // the blocks' lists, the fullest first
    std::vector<size_t> start( nBlocks + 1, 0 );
    for (auto const &r : I->refs) for (Impl::Ref const &x : r) ++start[size_t( x.block ) + 1];
    std::vector<uint32_t> turn( nBlocks );
    for (size_t b = 0; b < nBlocks; ++b) turn[b] = uint32_t( b );
    std::sort( turn.begin(), turn.end(), [&](uint32_t const x, uint32_t const y) { return start[size_t( x ) + 1] != start[size_t( y ) + 1] ? start[size_t( x ) + 1] > start[size_t( y ) + 1] : x < y; } );
    for (size_t b = 0; b < nBlocks; ++b) start[b+1] += start[b];
    std::vector<Tet const*> of( start[nBlocks] );
    {
        std::vector<size_t> next( start.begin(), start.end() - 1 );
        for (size_t t = 0; t < nThreads; ++t)
            for (Impl::Ref const &x : I->refs[t]) of[next[x.block]++] = &I->tets[t][x.tet];
    }
    for (size_t t = 0; t < nThreads; ++t) I->worker[t].R.tets += I->tets[t].size();
    #pragma omp parallel num_threads( int( nThreads ) )
    {
#ifdef OPEN_MP
        Worker &W = I->worker[size_t( omp_get_thread_num() )];
#else
        Worker &W = I->worker[0];
#endif
        std::vector<Tet const*> list;
        #pragma omp for schedule(dynamic)
        for (long k = 0; k < long( nBlocks ); ++k)
        {
            size_t const b = turn[size_t( k )];
            long const j = long( b ) / I->blocks[1], z = long( b ) % I->blocks[1];
            list.assign( of.begin() + long( start[b] ), of.begin() + long( start[b+1] ) );
            // (one order whoever added them; a tetrahedron's own images by where they lie)
            std::sort( list.begin(), list.end(), [](Tet const *const x, Tet const *const y)
                       { return x->key != y->key ? x->key < y->key : std::memcmp( x->p, y->p, sizeof x->p ) < 0; } );
            long const lo[3] = { 0, j * BLOCK, z * BLOCK };
            long const hi[3] = { I->count, std::min( I->G.dims[1], ( j + 1 ) * BLOCK ), std::min( I->G.dims[2], ( z + 1 ) * BLOCK ) };
            I->block( W, lo, hi, list, total, same );
        }
    }
}

Report Layers::report() const
{
    Report R;
    for (Worker const &w : I->worker)
    {
        R.tets += w.R.tets; R.pieces += w.R.pieces; R.cells += w.R.cells; R.exact += w.R.exact; R.points += w.R.points; R.capped += w.R.capped;
        R.mass += w.R.mass; R.same += w.R.same; R.beyond += w.R.beyond; R.pairs += w.R.pairs; R.variance += w.R.variance; R.cutSec += w.R.cutSec; R.pairSec += w.R.pairSec;
    }
    return R;
}

} // namespace pairSums
