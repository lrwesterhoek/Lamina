/* THE SWEEP, FOUR AT A TIME (mesh_faces.h says what it sums): the lines of a block's faces and its edges are collected first and then
   followed through the grid four side by side, each in a lane of its own.

   A line of a face in a grid plane, or an edge, crosses a few cells, and how many no processor can guess: one after the other, most
   of the time went into wrong guesses and into the numbers each needs before its first cell. So they are put by their number of
   crossings first, and four with the same number take the same steps from their first cell to their last: no lane waits, and there
   is nothing to guess. The four come from any faces: what a face's lines need of it is kept until they are through (Face).

   The sums are those of Sweep, with the velocity's own terms gathered in three. With V the velocity on the face times the volume's
   jump w, (b, c) its slopes along x and y, a the slope of the height along x, G the jumps; a stretch from t0 to t1 of a line, L long
   along the integral's axis, u the height in its layer and Vm the value in its middle:
     - on the plane x = i + 1, V taken in the middle of the strip of a cell's width below it, e the integral of u - a / 2:
           own   e Vm + (a L / 12) b + (L (u2 - u1) (t1 - t0) / 12) dV - (near / 2) G      run   L Vm - (e + (K - 1/2) L) G,  L G
     - on the plane z = k + 1, X2 and X3 the integrals of x^2 / 2 and x^3 / 3:  what goes from the cell below it to the one above
           a X2 Vm + (a L (x2^2 - x1^2) (t1 - t0) / 24) dV - a X3 b + (a^2 X3 / 2) G
   An ordinary face has the last term of each alone. The 4th lane holds the momentum's normal component, where that is summed. */

#ifndef MESH_BATCH_HEADER
#define MESH_BATCH_HEADER

#include "mesh_faces.h"

#if defined( __aarch64__ )
#include <arm_neon.h>
#elif defined( __SSE4_1__ )
#include <immintrin.h>
#endif

namespace meshFaces
{

namespace four
{

typedef long long Index __attribute__(( vector_size( 32 ), aligned( 8 ), may_alias ));
typedef int32_t Small __attribute__(( vector_size( 16 ), aligned( 4 ), may_alias ));

// before a loop over the four lanes: written out four times, so that a lane is a register's and not one to be looked up in memory
#if defined( __clang__ )
#define MESH_ALL_FOUR _Pragma( "clang loop unroll(full)" )
#else
#define MESH_ALL_FOUR _Pragma( "GCC unroll 4" )
#endif

MESH_INLINE Vec all(double const c) { return Vec{ c, c, c, c }; }
MESH_INLINE Vec pick(Index const m, Vec const a, Vec const b) { return m ? a : b; }
MESH_INLINE Vec least(Vec const a, Vec const b) { return a < b ? a : b; }
MESH_INLINE Vec most(Vec const a, Vec const b) { return a > b ? a : b; }
MESH_INLINE Index integers(Vec const v)          // (whole numbers that fit 32 bits)
{
#if defined( __aarch64__ )
    return __builtin_convertvector( v, Index );
#else
    return __builtin_convertvector( __builtin_convertvector( v, Small ), Index );
#endif
}

// the whole part of v >= 0
MESH_INLINE Vec whole(Vec const v)
{
#if defined( __aarch64__ )
    Half const *const h = reinterpret_cast<Half const*>( &v );
    float64x2_t const a = vrndq_f64( (float64x2_t)h[0] ), b = vrndq_f64( (float64x2_t)h[1] );
    return Vec{ a[0], a[1], b[0], b[1] };
#elif defined( __AVX__ )
    return (Vec)_mm256_round_pd( (__m256d)v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC );
#else
    return __builtin_convertvector( __builtin_convertvector( v, Small ), Vec );
#endif
}

#if defined( __clang__ )
#define MESH_SHUFFLE( a, b, i, j, k, l ) __builtin_shufflevector( a, b, i, j, k, l )
#else
#define MESH_SHUFFLE( a, b, i, j, k, l ) __builtin_shuffle( a, b, ::meshFaces::four::Index{ i, j, k, l } )
#endif

// four vectors, one to a lane: x their first elements, and so on
MESH_INLINE void across(Vec const &a, Vec const &b, Vec const &c, Vec const &d, Vec &x, Vec &y, Vec &z, Vec &w)
{
    Vec const p = MESH_SHUFFLE( a, c, 0, 1, 4, 5 ), q = MESH_SHUFFLE( b, d, 0, 1, 4, 5 );
    Vec const r = MESH_SHUFFLE( a, c, 2, 3, 6, 7 ), s = MESH_SHUFFLE( b, d, 2, 3, 6, 7 );
    x = MESH_SHUFFLE( p, q, 0, 4, 2, 6 );
    y = MESH_SHUFFLE( p, q, 1, 5, 3, 7 );
    z = MESH_SHUFFLE( r, s, 0, 4, 2, 6 );
    w = MESH_SHUFFLE( r, s, 1, 5, 3, 7 );
}

// Four numbers that are each to multiply a whole vector: x86 reads one into all lanes from memory for nothing, NEON multiplies by one
// lane of a register
struct Each
{
#if defined( __x86_64__ ) || defined( __i386__ )
    alignas( 32 ) double at[4];
    MESH_INLINE Each(Vec const v)
    {
        std::memcpy( at, &v, sizeof( v ) );
        __asm__( "" : "+m"( at ) );        // (or the compiler takes them out of the register again, a shuffle each)
    }
#else
    Vec at;
    MESH_INLINE Each(Vec const v) : at( v ) {}
#endif
    MESH_INLINE Vec operator[](int const l) const { return Vec{ at[l], at[l], at[l], at[l] }; }
    MESH_INLINE double one(int const l) const { return at[l]; }
};

// ... and four that are each to go into the 4th lane alone
struct Fourth : Each
{
    MESH_INLINE Fourth(Vec const v) : Each( v ) {}
#if defined( __aarch64__ )
    MESH_INLINE void add(int const l, Vec &to) const { Half &h = reinterpret_cast<Half*>( &to )[1]; h += Half{ 0., one( l ) }; }
#else
    MESH_INLINE void add(int const l, Vec &to) const { to += ( *this )[l] * Vec{ 0., 0., 0., 1. }; }
#endif
};

// ... and four pairs
struct Pairs
{
    alignas( 32 ) double at[8];
    MESH_INLINE Pairs(Vec const a, Vec const b)
    {
        Vec const even = MESH_SHUFFLE( a, b, 0, 4, 2, 6 ), odd = MESH_SHUFFLE( a, b, 1, 5, 3, 7 );
        std::memcpy( at, &even, sizeof( even ) );
        std::memcpy( at + 4, &odd, sizeof( odd ) );
#if defined( __x86_64__ ) || defined( __i386__ )
        __asm__( "" : "+m"( at ) );
#endif
    }
    MESH_INLINE Half operator[](int const l) const { return *reinterpret_cast<Half const*>( at + 4 * ( l & 1 ) + ( l & 2 ) ); }
    MESH_INLINE Vec twice(int const l) const { Half const h = ( *this )[l]; return Vec{ h[0], h[1], h[0], h[1] }; }
};

// The cells along one axis of four ways from p, d long (as Sweep::Way, for coordinates that are not negative)
struct Ways
{
    Vec n, at, t, step, s, first;     // crossings left, the next one and where it counts, their distance; +-1; the first cell

    // the first cell, and how many are crossed after it: less than 0 on the way down
    static MESH_INLINE void count(Vec const p, Vec const q, Vec &cell, Vec &crossings)
    {
        Vec const none = {}, one = all( 1. );
        Index const up = q >= p;
        Vec const lo = least( p, q ), hi = most( p, q ), a = whole( lo ), top = whole( hi ), e = top - pick( top == hi, one, none );   // (its cells: a .. e)
        Vec const n = most( e - a, none );
        cell = pick( up, e - n, a + n );
        crossings = pick( up, n, -n );
    }

    MESH_INLINE Ways() : n{}, at{}, t{}, step{}, s{}, first{} {}
    MESH_INLINE Ways(Vec const p, Vec const d, Vec const cell, Vec const crossings)
    {
        Vec const none = {}, one = all( 1. ), inv = one / d;       // (infinite: then n = 0)
        Index const up = crossings >= none;
        n = pick( up, crossings, -crossings );
        s = pick( up, one, -one );
        first = cell;
        step = pick( up, inv, -inv );
        at = ( cell + pick( up, one, none ) - p ) * inv;
        t = pick( n > none, at, all( 2. ) );
    }
    // only the crossings between from and to are kept
    MESH_INLINE void part(Vec const from, Vec const to)
    {
        Vec const one = all( 1. ), none = {};
        Index const late = ( n > none ) & ( at <= from );
        Vec const passed = pick( late, least( n, whole( pick( late, ( from - at ) / step, none ) ) + one ), none );
        first += passed * s;
        n -= passed;
        at += pick( late, passed * step, none );
        Index const more = ( n > none ) & ( at < to );
        Vec const left = pick( more, ( to - at ) / step, none ), below = whole( left );
        n = pick( more, least( n, below + pick( below < left, one, none ) ), none );
        t = pick( n > none, at, all( 2. ) );
    }
    MESH_INLINE void part(Vec const from, Vec const to, double const cell0, double const cell1)
    {
        part( from, to );
        Vec const none = {}, a = all( cell0 ), b = all( cell1 - 1. );
        Vec const start = most( least( first, b ), a ), end = most( least( first + n * s, b ), a ), off = ( start - first ) * s;
        at += pick( n > none, pick( off < none, -off, off ) * step, none );
        first = start;
        n = ( end - start ) * s;
        t = pick( n > none, at, all( 2. ) );
    }
    MESH_INLINE void next(Index const go)
    {
        Vec const none = {};
        at += pick( go, step, none );
        n -= pick( go, all( 1. ), none );
        t = pick( n > none, at, all( 2. ) );
    }
};

// four lines from p, d long: the part of each with its coordinate between a and b (none: to = 0)
MESH_INLINE void within(Vec const p, Vec const d, double const a, double const b, Vec &from, Vec &to)
{
    Vec const A = all( a ), B = all( b ), q = p + d, atA = ( A - p ) / d, atB = ( B - p ) / d, none = {}, one = all( 1. );
    from = most( from, pick( p < A, atA, pick( p > B, atB, none ) ) );
    to = least( to, pick( q < A, atA, pick( q > B, atB, one ) ) );
    to = pick( ( most( p, q ) <= A ) | ( least( p, q ) > B ), none, to );
}

} // namespace four

// A thread's room for Batch, kept from block to block
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wignored-attributes"   // (a vector's elements have the type's natural alignment: more than asked)
struct BatchRoom
{
    struct Around { Vec const *vp, *vq; void const *E; uint16_t mask; };   // an edge's velocities and what its faces add up to
    std::vector<Vec> face, line, edge;
    std::vector<Around> around;
    std::vector<int32_t> list[6];
    static Vec *begin(std::vector<Vec> &of, size_t const n)
    {
        if ( of.size() < n + 1 ) of.resize( n + 1 );
        return reinterpret_cast<Vec*>( ( reinterpret_cast<uintptr_t>( of.data() ) + 31u ) & ~uintptr_t( 31 ) );
    }
};
#pragma GCC diagnostic pop

// What only some sums take from a face (Batch::Face, Batch::Turned)
template <bool ON> struct OfFlux {};
template <> struct OfFlux<true> { Vec fV, fb, fc; };         // r times the velocity at the first corner and its slopes: along axis a in lane a
template <bool ON> struct OfOpen {};
template <> struct OfOpen<true> { Vec n; };                  // its area vector over that along z
template <bool ON> struct OfGradient {};
template <> struct OfGradient<true> { Vec d[3]; };
template <bool ON> struct TurnedOpen {};
template <> struct TurnedOpen<true> { Vec C; bool wall; };   // w b dz/dy (4th: w dz/dy); too steep along y: its part in the y sums is not here

/* The faces and edges of one block: face() for each face that the sweep takes (Sweep::slopes), edge() for each edge once its faces are
   added up, end() when all are in. S without the sums weighted by the density (SUM_MOMENTUM and what goes with it). */
template <int S>
struct Batch
{
    typedef four::Index Index;
    typedef four::Each Each;
    typedef four::Ways Ways;
    static constexpr bool VEL = ( S & SUM_VELOCITY ) != 0, FAC = ( S & SUM_FACES ) != 0, FLX = ( S & SUM_FLUX ) != 0;
    static constexpr bool FOUR = FLX || ( S & SUM_LINEAR ) != 0, GRA = ( S & SUM_GRADIENT ) != 0, MARKS = ( S & NO_BITS ) == 0;
    static constexpr bool OWN = ( S & SUM_OPEN ) != 0;
    static constexpr int N = stride( S );
    static_assert( ( S & SUM_MOMENTUM ) == 0, "the sums weighted by the density go face by face" );

    // What a face's lines need. The jumps G of an axis differ in the 4th lane alone, and only with SUM_FLUX
    static constexpr int AXES = FLX ? 3 : 1;
    struct alignas( 32 ) Face : OfFlux<FLX>, OfOpen<OWN>, OfGradient<GRA>
    {
        Vec from, P[2];            // its corners, and behind the first one a
        Vec rw;                    // r, r, w, w
        Vec G[AXES];
        Vec V, b, c;               // (w != 0) w times the velocity at the first corner and its slopes
        uint16_t mask;
    };
    static constexpr int axis(int const a) { return FLX ? a : 0; }
    // ... and what its edges do: the sums' coefficients along x (Joined)
    struct Turned : TurnedOpen<OWN>, OfGradient<GRA> { Vec m, G, B; double a; uint16_t mask; };
    typedef meshFaces::Joined<VEL, GRA, OWN> Joined;

    static constexpr int FACES = 256;              // so many faces at a time ...
    static constexpr int LIST = 1024;              // ... and so many of their lines in one list
    static constexpr int DEEP = 12, LINES = 64;    // the buckets: 0 .. DEEP - 1 crossings, and all with more; the lines in one

    double *cells, *volume, *folds;
    uint16_t *bits;
    int32_t *ends, *foldEnds;
    long ny, nz;
    double lo[2], hi[2];             // the wanted columns (Block::only)
    bool narrow;
    Face *faces;
    int nFaces = 0;
    struct List { int32_t *at; int n = 0; } list[3][2];          // the lines (face, plane) of an axis, of the ordinary faces and of the others
    Vec *lines;                      // the buckets, four vectors a line
    Vec *edges;                      // the same of the edges
    typedef BatchRoom::Around Around;
    Around *around;
    int filled[DEEP + 1] = {}, edgesIn[2][DEEP + 1] = {};

    explicit Batch(Block &B, BatchRoom &room)
        : cells( B.cells() ), volume( B.volume.data() ), folds( OWN ? B.foldCells() : nullptr ), bits( B.mask.data() ), ends( B.ends.data() ),
          foldEnds( B.foldEnds.data() ), ny( B.dim[1] ), nz( B.dim[2] ),
          lo{ double( B.from[0] ), double( B.from[1] ) }, hi{ double( B.to[0] ), double( B.to[1] ) }, narrow( B.narrow ),
          faces( reinterpret_cast<Face*>( BatchRoom::begin( room.face, sizeof( Face ) / sizeof( Vec ) * FACES ) ) ),
          lines( BatchRoom::begin( room.line, size_t( 4 * ( DEEP + 1 ) * LINES ) ) ),
          edges( BatchRoom::begin( room.edge, size_t( 8 * ( DEEP + 1 ) * LINES ) ) )
    {
        if ( room.around.size() < size_t( 2 * ( DEEP + 1 ) * LINES ) ) room.around.resize( size_t( 2 * ( DEEP + 1 ) * LINES ) );
        around = room.around.data();
        for (int l = 0; l < 6; ++l)
        {
            if ( room.list[l].size() < size_t( 2 * LIST + 8 ) ) room.list[l].resize( size_t( 2 * LIST + 8 ) );
            list[l / 2][l % 2].at = room.list[l].data();
        }
    }

    /* A face, its corners in cells of the block's box and their velocities. The jumps: A of (dv/dz, density), B of (density x dv/dz, or with
       SUM_LINEAR the density's d/dz; the covered volume); 'gradient' of dv/dx, dv/dy, dv/dz (SUM_GRADIENT). False: too steep or too
       heavy for the sweep, and nothing is done */
    template <bool OPEN>
    MESH_INLINE bool face(Vec const (&P)[3], Vec const (&v)[3], Vec const A, Vec const B, uint16_t const mask, double const heavy, Turned &T,
                          Vec const *const gradient = nullptr)
    {
        double const r = A[3], w = OPEN ? B[3] : 0.;
        Vec const e = P[1] - P[0], g = P[2] - P[0];
        double const det = e[0] * g[1] - e[1] * g[0], n = e[2] * g[1] - g[2] * e[1];
        if ( !( std::fabs( n ) < STEEP * std::fabs( det ) ) ) return false;
        double const inv = 1. / det, a = n * inv;
        if ( std::fabs( r ) * ( 1. + std::fabs( a ) ) > heavy ) return false;
        // (the sweep's terms are as large as the density's change along the face, whatever its area)
        if constexpr ( ( S & SUM_LINEAR ) != 0 )
            if ( std::fabs( B[0] ) * ( std::fabs( e[0] ) + std::fabs( e[1] ) + std::fabs( g[0] ) + std::fabs( g[1] ) ) * ( 1. + std::fabs( a ) ) > heavy ) return false;
        Face &f = faces[nFaces];
        f.from = Vec{ P[0][0], P[0][1], P[0][2], a };
        f.P[0] = P[1]; f.P[1] = P[2];
        f.rw = Vec{ r, r, w, w };
        f.mask = mask;
        T.m = Vec{ r, r * a, w, w * a };
        T.mask = mask;
        if constexpr ( VEL )
        {
            // (the 4th lane is free without a sum of its own: r, for the edges)
            for (int x = 0; x < AXES; ++x) f.G[x] = FOUR ? Vec{ A[0], A[1], A[2], B[x] } : A;
            T.G = f.G[AXES - 1];
            T.a = a;
            if constexpr ( FLX || OPEN )
            {
                Vec const d1 = v[1] - v[0], d2 = v[2] - v[0], b = ( g[1] * inv ) * d1 - ( e[1] * inv ) * d2, c = ( e[0] * inv ) * d2 - ( g[0] * inv ) * d1;
                T.B = w * b;
                if constexpr ( FLX )
                {
                    T.B[3] = r * b[2];
                    f.fV = r * v[0]; f.fb = r * b; f.fc = r * c;
                }
                if constexpr ( OPEN ) { f.V = w * v[0]; f.b = w * b; f.c = w * c; }
                if constexpr ( OPEN && OWN )
                {
                    double const up = e[0] * g[2] - g[0] * e[2];
                    T.wall = !( std::fabs( up ) < STEEP * std::fabs( det ) );
                    double const along = T.wall ? 0. : up * inv;
                    f.n = Vec{ -a, -along, 1., 0. };
                    T.C = ( w * along ) * b;
                    T.C[3] = w * along;
                }
            }
        }
        if constexpr ( GRA ) for (int x = 0; x < 3; ++x) f.d[x] = T.d[x] = gradient[x];
        // the planes that cut it: min <= c < max
        Vec const least = four::least( four::least( P[0], P[1] ), P[2] ), most = four::most( four::most( P[0], P[1] ), P[2] );
        Vec const none = {}, one = four::all( 1. ), below = four::whole( least ), under = four::whole( most );
        Vec const first = below + four::pick( below < least, one, none ), end = under + four::pick( under < most, one, none );
        four::Small const from = __builtin_convertvector( first, four::Small ), planes = __builtin_convertvector( end, four::Small ) - from;
        if ( __builtin_expect( narrow, 0 ) )
        {   // (a plane goes with the cells below it)
            for (int x = 0; x < ( FAC ? 2 : 1 ); ++x)
            {
                int const one = std::max( from[x], int( lo[x] ) + 1 );
                put( list[x][OPEN], one, std::max( std::min( from[x] + planes[x], int( hi[x] ) + 1 ) - one, 0 ) );
            }
            put( list[2][OPEN], from[2], planes[2] );
        }
        else
        {
            put( list[0][OPEN], from[0], planes[0] );
            put( list[2][OPEN], from[2], planes[2] );
            if constexpr ( FAC ) put( list[1][OPEN], from[1], planes[1] );
        }
        if ( ++nFaces == FACES ) drain();
        return true;
    }

    // adds a face to one of its edges ('sign': the edge's direction in its outline)
    template <bool OPEN> static MESH_INLINE void join(Joined &E, Rim &rim, double const sign, Turned const &T)
    {
        if constexpr ( OPEN || !VEL || FOUR ) E.m += sign * T.m;
        if constexpr ( VEL )
        {
            Vec const G = sign * T.G, Ga = T.a * G;
            E.G0 += G; E.G1 += Ga; E.G2 += T.a * Ga;
            if constexpr ( FLX || OPEN ) { Vec const B = sign * T.B; E.B += B; E.AB += T.a * B; }
            if constexpr ( OWN && OPEN ) E.C[0] += sign * T.C;
        }
        if constexpr ( GRA )
            for (int x = 0; x < 3; ++x) { E.d[x] += sign * T.d[x]; E.ad[x] += ( sign * T.a ) * T.d[x]; }
        rim.mask |= T.mask;
        rim.open |= OPEN;
    }

    // an edge from p to q, once all its faces are added up (an edge that is not open: its sums of r, w and G are 0, each tetrahedron around
    // it gives two of its faces with opposite signs). What it points to stays where it is until end()
    MESH_INLINE void edge(Vec const &p, Vec const &q, Vec const &vp, Vec const &vq, Joined const &E, Rim const &rim)
    {
        using namespace four;
        Vec d = q - p, from = p, first, n;
        bool const open = rim.open;
        if ( narrow )
        {
            Vec const lo4 = { lo[0], lo[1], -1., -1. }, hi4 = { hi[0], hi[1], 1e300, 1e300 };
            Index const beside = ( most( p, q ) <= lo4 ) | ( least( p, q ) > hi4 );      // (on a plane: the cells below it)
            if ( beside[0] | beside[1] ) return;
        }
        Ways::count( p, q, first, n );
        Vec const steps = pick( n < Vec{}, -n, n );
        int const count = int( steps[0] + steps[1] + steps[2] ), b = narrow ? DEEP : std::min( count, int( DEEP ) );
        int &in = edgesIn[open][b];
        size_t const place = size_t( open * ( DEEP + 1 ) + b ) * LINES + size_t( in );
        Vec *const to = edges + 4 * place;
        to[0] = from; to[1] = d; to[2] = first; to[3] = n;
        around[place] = Around{ &vp, &vq, &E, rim.mask };
        if ( ++in == LINES ) { if ( open ) runEdges<true>( b ); else runEdges<false>( b ); in = 0; }
    }

    // all the faces, and then all the edges, are in
    void end()
    {
        drain();
        for (int b = 0; b <= DEEP; ++b)
        {
            if ( edgesIn[0][b] ) { runEdges<false>( b ); edgesIn[0][b] = 0; }
            if ( edgesIn[1][b] ) { runEdges<true>( b ); edgesIn[1][b] = 0; }
        }
    }

private:
    MESH_INLINE void put(List &l, int const plane, int n)
    {
        typedef int32_t Eight __attribute__(( vector_size( 32 ), aligned( 4 ), may_alias ));
        Eight four = { nFaces, plane, nFaces, plane + 1, nFaces, plane + 2, nFaces, plane + 3 };
        *reinterpret_cast<Eight*>( l.at + 2 * l.n ) = four;
        while ( __builtin_expect( n > 4, 0 ) )
        {
            l.n += 4; n -= 4;
            if ( l.n > LIST - 4 ) drainLines();
            four += Eight{ 0, 4, 0, 4, 0, 4, 0, 4 };
            *reinterpret_cast<Eight*>( l.at + 2 * l.n ) = four;
        }
        l.n += n;
        if ( __builtin_expect( l.n > LIST - 4, 0 ) ) drainLines();
    }

    void drainLines()
    {
        start<0, false>( list[0][0] ); start<2, false>( list[2][0] );
        start<0, true>( list[0][1] ); start<2, true>( list[2][1] );
        if constexpr ( FAC ) { start<1, false>( list[1][0] ); start<1, true>( list[1][1] ); }
    }
    void drain() { drainLines(); nFaces = 0; }

    // element 'a' of a vector of each of the four faces
    static MESH_INLINE Vec of(Face const *const (&f)[4], Vec Face::*const v, int const a) { return Vec{ (f[0]->*v)[a], (f[1]->*v)[a], (f[2]->*v)[a], (f[3]->*v)[a] }; }

    // The lines of a list: where each begins and ends, and into the bucket of its crossings with it
    template <int A, bool OPEN> void start(List &from)
    {
        if ( __builtin_expect( narrow, 0 ) ) start<A, OPEN, true>( from );
        else start<A, OPEN, false>( from );
    }
    template <int A, bool OPEN, bool NARROW> void start(List &from)
    {
        using namespace four;
        constexpr int U = A == 1 ? 0 : 1, V = A == 2 ? 0 : 2;       // the plane's own axes: that of the integral, and the height (or x)
        int const n = from.n;
        from.n = 0;
        Vec const none = {}, one = all( 1. );
        for (int i = 0; i < n; i += 4)
        {
            int32_t const *const at = from.at + 2 * i;
            int const m = std::min( 4, n - i ), i1 = m > 1 ? 2 : 0, i2 = m > 2 ? 4 : 0, i3 = m > 3 ? 6 : 0;
            Face const &f0 = faces[at[0]], &f1 = faces[at[i1]], &f2 = faces[at[i2]], &f3 = faces[at[i3]];
            Vec const z = { double( at[1] ), double( at[i1 + 1] ), double( at[i2 + 1] ), double( at[i3 + 1] ) };
            Vec P0[3], P1[3], P2[3], a, unused;
            across( f0.from, f1.from, f2.from, f3.from, P0[0], P0[1], P0[2], a );
            across( f0.P[0], f1.P[0], f2.P[0], f3.P[0], P1[0], P1[1], P1[2], unused );
            across( f0.P[1], f1.P[1], f2.P[1], f3.P[1], P2[0], P2[1], P2[2], unused );
            // the corner that is alone on its side of the plane, and the two after it in the face's order (on the plane: below it)
            Index const s0 = P0[A] <= z, s1 = P1[A] <= z, s2 = P2[A] <= z, is0 = ~( s1 ^ s2 ), is1 = ~( s0 ^ s2 );
            Index const under = ( is0 & s0 ) | ( ~is0 & ( ( is1 & s1 ) | ( ~is1 & s2 ) ) );
            auto const corner = [&](int const d, Vec &o, Vec &p, Vec &q)
            {
                o = pick( is0, P0[d], pick( is1, P1[d], P2[d] ) );
                p = pick( is0, P1[d], pick( is1, P2[d], P0[d] ) ) - o;
                q = pick( is0, P2[d], pick( is1, P0[d], P1[d] ) ) - o;
            };
            Vec oz, pz, qz, ou, pu, qu, ov, pv, qv;
            corner( A, oz, pz, qz ); corner( U, ou, pu, qu ); corner( V, ov, pv, qv );
            Vec const k = ( z - oz ) / ( pz * qz ), tp = k * qz, tq = k * pz;
            // the line, from the side after that corner to the one before it: the way the outline goes up through the plane, or back
            Vec const u0 = ou + tp * pu, v0 = ov + tp * pv, u1 = ou + tq * qu, v1 = ov + tq * qv, du = u1 - u0, dv = v1 - v0;
            Vec const turn = pick( A == 1 ? ~under : under, one, -one );      // (y = j seen from behind)
            Vec firstU, firstV, nU, nV;
            Ways::count( u0, u1, firstU, nU );
            Ways::count( v0, v1, firstV, nV );
            Vec const count = pick( nU < none, -nU, nU ) + pick( nV < none, -nV, nV );
            Small const crossings = __builtin_convertvector( count, Small );
            Vec const face = (Vec)Index{ at[0], at[i1], at[i2], at[i3] };
            Vec R[4][3];
            across( u0, v0, du, dv, R[0][0], R[1][0], R[2][0], R[3][0] );
            across( firstU, firstV, nU, nV, R[0][1], R[1][1], R[2][1], R[3][1] );
            across( z, turn, a, face, R[0][2], R[1][2], R[2][2], R[3][2] );
            Vec t0 = none, t1 = one;
            if constexpr ( NARROW )
            {
                within( u0, du, lo[U], hi[U], t0, t1 );
                if constexpr ( A == 2 ) within( v0, dv, lo[V], hi[V], t0, t1 );
            }
            MESH_ALL_FOUR
            for (int l = 0; l < 4; ++l)
            {
                if ( __builtin_expect( l >= m, 0 ) ) break;
                if ( NARROW && !( t0[l] < t1[l] ) ) continue;
                int const b = NARROW ? DEEP : std::min( crossings[l], int( DEEP ) ), in = filled[b];
                Vec *const to = lines + 4 * ( b * LINES + in );
                to[0] = R[l][0]; to[1] = R[l][1]; to[2] = R[l][2];
                if constexpr ( NARROW ) to[3] = Vec{ t0[l], t1[l], 0., 0. };
                filled[b] = in + 1;
                if ( __builtin_expect( in + 1 == LINES, 0 ) ) { run<A, OPEN>( b ); filled[b] = 0; }
            }
        }
        for (int b = 0; b <= DEEP; ++b)
            if ( filled[b] ) { run<A, OPEN>( b ); filled[b] = 0; }
    }

    template <int A, bool OPEN> void run(int const b)
    {
        if ( b == 0 ) run<A, OPEN, 0>( b, 0 );
        else if ( b < DEEP ) run<A, OPEN, 1>( b, b );
        else run<A, OPEN, 2>( b, -1 );
    }

    // WAY 0: they lie in one cell, 1: all have n crossings, 2: each its own number
    template <int A, bool OPEN, int WAY> __attribute__(( noinline )) void run(int const b, int n)
    {
        using namespace four;
        Vec const *const at = lines + 4 * b * LINES;
        int const all4 = filled[b];
        for (int i = 0; i < all4; i += 4)
        {
            int const m = all4 - i;
            Vec const *const L0 = at + 4 * i, *const L1 = m > 1 ? L0 + 4 : L0, *const L2 = m > 2 ? L0 + 8 : L0, *const L3 = m > 3 ? L0 + 12 : L0;
            Vec pu, pv, du, dv, firstU, firstV, nU, nV, z, turn, a, face;
            across( L0[0], L1[0], L2[0], L3[0], pu, pv, du, dv );
            across( L0[1], L1[1], L2[1], L3[1], firstU, firstV, nU, nV );
            across( L0[2], L1[2], L2[2], L3[2], z, turn, a, face );
            if ( __builtin_expect( m < 4, 0 ) ) turn *= Vec{ 1., m > 1 ? 1. : 0., m > 2 ? 1. : 0., 0. };   // (the first one again, with no weight)
            Index const id = (Index)face;
            Face const *const f[4] = { faces + id[0], faces + id[1], faces + id[2], faces + id[3] };
            Vec t0 = {}, end = all( 1. );
            Ways Y, Q;
            if constexpr ( WAY > 0 ) { Y = Ways( pu, du, firstU, nU ); Q = Ways( pv, dv, firstV, nV ); }
            else { Y.first = firstU; Q.first = firstV; }
            if constexpr ( WAY == 2 )
            {
                if ( narrow )
                {
                    Vec unused, last;
                    across( L0[3], L1[3], L2[3], L3[3], t0, end, unused, last );
                    constexpr int U = A == 1 ? 0 : 1;
                    Y.part( t0, end, lo[U], hi[U] );
                    if constexpr ( A == 2 ) Q.part( t0, end, lo[0], hi[0] ); else Q.part( t0, end );
                }
                Vec const count = Y.n + Q.n;
                n = int( std::max( std::max( count[0], count[1] ), std::max( count[2], count[3] ) ) );
            }
            follow<A, OPEN, WAY>( f, pu, pv, du, dv, Y, Q, z, turn, a, t0, end, n );
        }
    }

    template <int A, bool OPEN, int WAY>
    MESH_INLINE void follow(Face const *const (&f)[4], Vec const pu, Vec const pv, Vec const du, Vec const dv, Ways &Y, Ways &Q,
                            Vec const z, Vec const turn, Vec const a, Vec t0, Vec const end, int left)
    {
        using namespace four;
        double *const cells = this->cells, *const volume = this->volume, *const folds = this->folds;     // (or they are read again after every sum)
        uint16_t *const bits = this->bits;
        int32_t *const ends = this->ends, *const foldEnds = this->foldEnds;
        Vec const none = {}, one = all( 1. ), firstU = Y.first, firstV = Q.first;
        // the cell's column and place
        double const NY = double( ny ), NZ = double( nz );
        Vec const plane = z - one, length = turn * du;
        Vec const col = A == 0 ? plane * NY + firstU : A == 1 ? firstU * NY + plane : firstV * NY + firstU;
        Index column = integers( col ), place = integers( col * NZ + ( A == 2 ? plane : firstV ) );
        Index layer = integers( A == 2 ? plane : firstV );
        Index const upU = Y.s > none, upV = Q.s > none;
        long const stepU = A == 1 ? ny : 1, stepV = A == 2 ? ny : 0, overU = stepU * nz, overV = A == 2 ? ny * nz : 1;
        Index const colU = ( upU & ( 2 * stepU ) ) - stepU, atU = ( upU & ( 2 * overU ) ) - overU;
        Index const colV = ( upV & ( 2 * stepV ) ) - stepV, atV = ( upV & ( 2 * overV ) ) - overV, layerV = ( upV & 2ll ) - 1ll;
        Vec side = firstV, v1 = pv + t0 * dv;                          // (of the cell, along V)
        constexpr bool VAL = VEL && OPEN;
        // the velocity's own terms: where the line begins, and along it
        Vec V[4], dV[4], Vp[4], dVp[4];
        if constexpr ( VAL )
            MESH_ALL_FOUR
            for (int l = 0; l < 4; ++l)
            {
                Face const &F = *f[l];
                double const x0 = F.from[0], y0 = F.from[1];
                if constexpr ( A == 0 )
                {
                    V[l] = F.V + ( z[l] - 0.5 - x0 ) * F.b + ( pu[l] - y0 ) * F.c;
                    dV[l] = du[l] * F.c;
                    if constexpr ( FAC ) { Vp[l] = V[l] + 0.5 * F.b; dVp[l] = dV[l]; }
                }
                else if constexpr ( A == 1 ) { Vp[l] = F.V + ( pu[l] - x0 ) * F.b + ( z[l] - y0 ) * F.c; dVp[l] = du[l] * F.b; }
                else { V[l] = F.V + ( pv[l] - x0 ) * F.b + ( pu[l] - y0 ) * F.c; dV[l] = dv[l] * F.b + du[l] * F.c; }
            }
        // ... and those of the momentum along z and along the plane's axis (the 4th lane), four lines in one vector
        Vec Z = {}, dZ = {}, bZ = {}, Zp = {}, dZp = {};
        if constexpr ( FLX )
        {
            Vec const u0 = pu - of( f, &Face::from, A == 1 ? 0 : 1 );
            if constexpr ( A == 0 )
            {
                Vec const x0 = z - of( f, &Face::from, 0 ), c = of( f, &Face::fc, 2 ), cx = of( f, &Face::fc, 0 );
                Z = of( f, &Face::fV, 2 ) + ( x0 - 0.5 ) * of( f, &Face::fb, 2 ) + u0 * c;
                dZ = du * c;
                Zp = of( f, &Face::fV, 0 ) + x0 * of( f, &Face::fb, 0 ) + u0 * cx;
                dZp = du * cx;
            }
            else if constexpr ( A == 1 )
            {
                Vec const b = of( f, &Face::fb, 1 );
                Zp = of( f, &Face::fV, 1 ) + u0 * b + ( z - of( f, &Face::from, 1 ) ) * of( f, &Face::fc, 1 );
                dZp = du * b;
            }
            else
            {
                Vec const c = of( f, &Face::fc, 2 );
                bZ = of( f, &Face::fb, 2 );
                Z = of( f, &Face::fV, 2 ) + ( pv - of( f, &Face::from, 0 ) ) * bZ + u0 * c;
                dZ = dv * bZ + du * c;
            }
        }
        Vec const long1 = pick( du < none, -du, du ) + ( A == 0 ? none : pick( dv < none, -dv, dv ) );

        for (;; --left)
        {
            Index inQ = {};
            Vec t1 = end;
            if constexpr ( WAY > 0 )
                if ( WAY == 2 || left )
                {
                    inQ = Q.t < Y.t;
                    t1 = least( pick( inQ, Q.t, Y.t ), end );
                }
            Vec const v2 = pv + t1 * dv, part = t1 - t0, L = length * part, u1 = v1 - side, u2 = v2 - side;
            alignas( 32 ) long long cellAt[4], colAt[4], reachAt[4];
            Index const top = A == 2 ? layer + 1ll : layer, span = ( -top << 32 ) | ( layer & 0xffffffffll );
            std::memcpy( cellAt, &place, sizeof( place ) );
            std::memcpy( colAt, &column, sizeof( column ) );
            std::memcpy( reachAt, &span, sizeof( span ) );
            auto const touch = [&](int32_t *const of, int const l)
            {
                meshFaces::Ends &e = *reinterpret_cast<meshFaces::Ends*>( of + 2 * colAt[l] );
                meshFaces::Ends const v = *reinterpret_cast<meshFaces::Ends const*>( &reachAt[l] );
                e = e < v ? e : v;
            };
            Vec const mid4 = 0.5 * ( t0 + t1 );
            if constexpr ( A != 2 )
            {
                Vec const sum = u1 + u2, Lu = ( 0.5 * L ) * sum, e = Lu - ( 0.5 * a ) * L, up = ( side - 0.5 ) * L;
                Vec const Luu = VEL ? ( L * ( 1. / 3. ) ) * ( u1 * sum + u2 * u2 ) : none;
                Each const eL( L ), eNear( 0.5 * ( Luu - a * Lu + ( a * a * ( 1. / 3. ) ) * L ) ), eRun( e + up ), eOwn( e );
                Vec const tilt = ( ( 1. / 12. ) * L ) * ( u2 - u1 ) * part, ofP = Zp + mid4 * dZp;
                Each const eMid( mid4 ), eTilt( tilt ), eB( ( ( 1. / 12. ) * L ) * a );
                Each const eLu( Lu ), eLuu( 0.5 * Luu ), eRunP( Lu + up );
                Pairs const eAndL( e, L ), LuAndL( Lu, L );
                Fourth const run4( L * ( Z + mid4 * dZ ) ), own4P( Lu * ofP + tilt * dZp ), run4P( L * ofP );
                MESH_ALL_FOUR
                for (int l = 0; l < 4; ++l)
                {
                    touch( ends, l );
                    if constexpr ( OPEN && OWN && A != 1 ) touch( foldEnds, l );
                    Face const &F = *f[l];
                    double *const c = cells + N * cellAt[l];
                    if constexpr ( A == 0 )
                    {
                        if constexpr ( VAL ) *reinterpret_cast<Vec*>( c ) += eAndL.twice( l ) * F.rw;
                        else
                        {
                            if constexpr ( !( S & SUM_LINEAR ) ) *reinterpret_cast<Half*>( c ) += eAndL[l] * *reinterpret_cast<Half const*>( &F.rw );
                            if constexpr ( OPEN ) *reinterpret_cast<Half*>( volume + 2 * cellAt[l] ) += eAndL[l] * reinterpret_cast<Half const*>( &F.rw )[1];
                        }
                        if constexpr ( VEL )
                        {
                            Vec *const v = reinterpret_cast<Vec*>( c );
                            Vec const G = F.G[axis( 2 )];
                            Vec own = -eNear[l] * G, run = -eRun[l] * G;
                            if constexpr ( VAL )
                            {
                                Vec const mid = V[l] + eMid[l] * dV[l], I = eL[l] * mid;
                                own += eOwn[l] * mid + eTilt[l] * dV[l] + eB[l] * F.b;
                                run += I;
                                if constexpr ( OWN )
                                {
                                    Vec *const o = reinterpret_cast<Vec*>( folds + 12 * cellAt[l] );
                                    for (int j = 0; j < 3; ++j) o[j] += F.n[j] * I;
                                }
                            }
                            if constexpr ( FLX ) run4.add( l, run );
                            v[1] += own;
                            v[2] += run;
                            v[3] += eL[l] * G;
                        }
                        if constexpr ( GRA ) Cut<S, false>::addGradient( c, eOwn.one( l ), eL.one( l ), F.d );
                    }
                    if constexpr ( FAC )
                    {
                        Vec *const v = reinterpret_cast<Vec*>( c + 16 + 16 * A );
                        Vec const G = F.G[axis( A )];
                        Vec own = -eLuu[l] * G, run = -eRunP[l] * G;
                        if constexpr ( VAL )
                        {
                            Vec const mid = Vp[l] + eMid[l] * dVp[l];
                            own += eLu[l] * mid + eTilt[l] * dVp[l];
                            run += eL[l] * mid;
                            *reinterpret_cast<Half*>( c + 16 + 16 * A + 12 ) += LuAndL[l] * reinterpret_cast<Half const*>( &F.rw )[1];
                        }
                        if constexpr ( FLX ) { own4P.add( l, own ); run4P.add( l, run ); }
                        v[0] += own;
                        v[1] += run;
                        v[2] += eL[l] * G;
                    }
                }
            }
            else
            {
                Vec const uu = u1 * u1 + u2 * u2, X2 = ( ( 1. / 6. ) * L ) * ( uu + u1 * u2 ), X3 = ( ( 1. / 12. ) * L ) * ( ( u1 + u2 ) * uu );
                Each const eX2( a * X2 ), eX3( ( 0.5 * a * a ) * X3 ), eMid( mid4 ), eB( a * X3 );
                Vec const tilt = ( ( 1. / 12. ) * L ) * part * ( u2 - u1 ), X1 = ( 0.5 * L ) * ( u1 + u2 );
                Each const eTilt( ( 0.5 * a ) * ( u1 + u2 ) * tilt ), eX( X1 ), eBare( X2 ), eTiltP( tilt );
                Fourth const P4( X1 * ( Z + mid4 * dZ ) + tilt * dZ - X2 * bZ );
                MESH_ALL_FOUR
                for (int l = 0; l < 4; ++l)
                {
                    touch( ends, l );
                    if constexpr ( OPEN && OWN && A != 1 ) touch( foldEnds, l );
                    Face const &F = *f[l];
                    double *const c = cells + N * cellAt[l];
                    if constexpr ( VAL )
                    {
                        Vec const m = (Vec)( (Index)( eX2[l] * F.rw ) & Index{ -1, 0, -1, 0 } );
                        *reinterpret_cast<Vec*>( c ) -= m;
                        *reinterpret_cast<Vec*>( c + N ) += m;
                    }
                    else
                    {
                        if constexpr ( !( S & SUM_LINEAR ) ) { double const m = eX2.one( l ) * F.rw[0]; c[0] -= m; c[N] += m; }
                        if constexpr ( OPEN ) { double *const o = volume + 2 * cellAt[l], m = eX2.one( l ) * F.rw[2]; o[0] -= m; o[2] += m; }
                    }
                    if constexpr ( VEL )
                    {
                        Vec *const v = reinterpret_cast<Vec*>( c ), *const above = reinterpret_cast<Vec*>( c + N );
                        Vec const G = F.G[axis( 2 )];
                        Vec T = eX3[l] * G, P = eX2[l] * G;
                        if constexpr ( VAL )
                        {
                            Vec const mid = V[l] + eMid[l] * dV[l], B = F.b;
                            T += eX2[l] * mid + eTilt[l] * dV[l] - eB[l] * B;
                            if constexpr ( FAC )
                            {
                                Vec const I = eX[l] * mid + eTiltP[l] * dV[l] - eBare[l] * B;
                                P += I;
                                c[N + 30] -= eX.one( l ) * F.rw[2];
                                if constexpr ( OWN )
                                {
                                    Vec *const o = reinterpret_cast<Vec*>( folds + 12 * cellAt[l] );
                                    for (int j = 0; j < 3; ++j) { Vec const s = F.n[j] * I; o[j] += s; o[3 + j] -= s; }
                                }
                            }
                        }
                        if constexpr ( FLX ) P4.add( l, P );
                        v[1] -= T; above[1] += T;
                        if constexpr ( FAC ) above[12] -= P;
                    }
                    if constexpr ( GRA )
                    {
                        Vec *const g = reinterpret_cast<Vec*>( c + gradientAt( S ) ), *const gAbove = reinterpret_cast<Vec*>( c + N + gradientAt( S ) );
                        for (int d = 0; d < 3; ++d) { Vec const s = eX2[l] * F.d[d]; g[d] -= s; gAbove[d] += s; }
                    }
                }
            }
            if constexpr ( A != 1 && MARKS )
            {
                Index const seen = part * long1 > all( TINY );
                MESH_ALL_FOUR
                for (int l = 0; l < 4; ++l)
                {
                    uint16_t const bit = uint16_t( seen[l] ) & f[l]->mask;
                    bits[cellAt[l]] |= bit;
                    if constexpr ( A == 2 ) bits[cellAt[l] + 1] |= bit;
                }
            }
            if ( WAY == 0 || !left ) break;
            t0 = t1; v1 = v2;
            Index const goY = WAY == 1 ? ~inQ : ( ~inQ ) & (Index)( Y.n > none );
            side += pick( inQ, Q.s, none );
            if constexpr ( A != 2 ) layer += inQ & layerV;
            if constexpr ( A == 2 ) column += inQ & colV;
            column += goY & colU;
            place += ( inQ & atV ) + ( goY & atU );
            Q.next( inQ );
            Y.next( goY );
        }
    }

    template <bool OPEN> void runEdges(int const b)
    {
        if ( b == 0 ) runEdges<OPEN, 0>( b, 0 );
        else if ( b < DEEP ) runEdges<OPEN, 1>( b, b );
        else runEdges<OPEN, 2>( b, -1 );
    }

    template <bool OPEN, int WAY> __attribute__(( noinline )) void runEdges(int const b, int n)
    {
        using namespace four;
        size_t const place = size_t( OPEN * ( DEEP + 1 ) + b ) * LINES;
        Vec const *const at = edges + 4 * place, none = {}, one = all( 1. );
        Around const *const of = around + place;
        int const all4 = edgesIn[OPEN][b];
        for (int i = 0; i < all4; i += 4)
        {
            int const m = all4 - i, i1 = m > 1, i2 = m > 2 ? 2 : 0, i3 = m > 3 ? 3 : 0;
            Vec const *const L0 = at + 4 * i, *const L1 = L0 + 4 * i1, *const L2 = L0 + 4 * i2, *const L3 = L0 + 4 * i3;
            Around const *const A[4] = { of + i, of + i + i1, of + i + i2, of + i + i3 };
            Vec px, py, pz, dx, dy, dz, fx, fy, fz, nx, ny_, nz_, unused;
            across( L0[0], L1[0], L2[0], L3[0], px, py, pz, unused );
            across( L0[1], L1[1], L2[1], L3[1], dx, dy, dz, unused );
            across( L0[2], L1[2], L2[2], L3[2], fx, fy, fz, unused );
            across( L0[3], L1[3], L2[3], L3[3], nx, ny_, nz_, unused );
            Vec weight = one;
            if ( __builtin_expect( m < 4, 0 ) ) weight = Vec{ 1., m > 1 ? 1. : 0., m > 2 ? 1. : 0., 0. };   // (the first one again, with no weight)
            Ways X, Y, Z;
            if constexpr ( WAY > 0 ) { X = Ways( px, dx, fx, nx ); Y = Ways( py, dy, fy, ny_ ); Z = Ways( pz, dz, fz, nz_ ); }
            Vec t0 = none, end = one;
            if constexpr ( WAY == 2 )
            {
                if ( narrow )
                {
                    within( px, dx, lo[0], hi[0], t0, end );
                    within( py, dy, lo[1], hi[1], t0, end );
                    Index const real = t0 < end;
                    if ( !( real[0] | real[1] | real[2] | real[3] ) ) continue;
                    t0 = pick( real, t0, none );                    // (the others stand still where they begin)
                    end = pick( real, end, none );
                    weight = pick( real, weight, none );
                    X.part( t0, end, lo[0], hi[0] ); Y.part( t0, end, lo[1], hi[1] ); Z.part( t0, end );
                    fx = X.first; fy = Y.first; fz = Z.first;
                }
                Vec const count = X.n + Y.n + Z.n;
                n = int( std::max( std::max( count[0], count[1] ), std::max( count[2], count[3] ) ) );
            }
            followEdges<OPEN, WAY>( A, px, pz, dx, dy, dz, fx, fy, fz, X, Y, Z, weight, t0, end, n );
        }
    }

    template <bool OPEN, int WAY>
    MESH_INLINE void followEdges(Around const *const (&A)[4], Vec const px, Vec const pz, Vec const dx, Vec const dy, Vec const dz,
                                 Vec const fx, Vec const fy, Vec const fz, Ways &X, Ways &Y, Ways &Z, Vec const weight, Vec t0, Vec const end, int left)
    {
        using namespace four;
        double *const cells = this->cells, *const volume = this->volume, *const folds = this->folds;     // (or they are read again after every sum)
        uint16_t *const bits = this->bits;
        int32_t *const ends = this->ends, *const foldEnds = this->foldEnds;
        Vec const none = {};
        double const NY = double( ny ), NZ = double( nz );
        Vec const col = fx * NY + fy;
        Index column = integers( col ), place = integers( col * NZ + fz ), layer = integers( fz );
        Index const upX = X.s > none, upY = Y.s > none, upZ = Z.s > none;
        long const overX = ny * nz;
        Index const colX = ( upX & ( 2 * ny ) ) - ny, atX = ( upX & ( 2 * overX ) ) - overX, colY = ( upY & 2ll ) - 1ll, atY = ( upY & ( 2 * nz ) ) - nz,
                    atZ = ( upZ & 2ll ) - 1ll;
        Vec cx = fx, cz = fz;
        // the sums around each edge: of r, r a, w and w a, one to a lane, and the vectors
        Vec R = {}, Ra = {}, W = {}, Wa = {};
        Joined const *const J[4] = { static_cast<Joined const*>( A[0]->E ), static_cast<Joined const*>( A[1]->E ), static_cast<Joined const*>( A[2]->E ),
                                   static_cast<Joined const*>( A[3]->E ) };
        if constexpr ( OPEN || !VEL || FOUR ) across( J[0]->m, J[1]->m, J[2]->m, J[3]->m, R, Ra, W, Wa );
        if constexpr ( VEL && !FOUR )
        {   // (they went with G: join)
            R = Vec{ J[0]->G0[3], J[1]->G0[3], J[2]->G0[3], J[3]->G0[3] };
            Ra = Vec{ J[0]->G1[3], J[1]->G1[3], J[2]->G1[3], J[3]->G1[3] };
        }
        Vec V[4], dV[4], G1[4], G2[4], U[4], dU[4];
        if constexpr ( VEL )
            MESH_ALL_FOUR
            for (int l = 0; l < 4; ++l)
            {
                Joined const &E = *J[l];
                if constexpr ( OPEN )
                {
                    V[l] = *A[l]->vp; dV[l] = *A[l]->vq - V[l];
                    G1[l] = E.G1 - E.B; G2[l] = E.AB - 0.5 * E.G2;
                    if constexpr ( FLX )
                    {   // (the runs' 4th lane)
                        Vec const only = { 0., 0., 0., R[l] };
                        U[l] = W[l] * V[l] + only * V[l][2]; dU[l] = W[l] * dV[l] + only * dV[l][2];
                    }
                }
                else { G1[l] = E.G1; G2[l] = -0.5 * E.G2; U[l] = E.G1 - E.B; }
            }
        Vec const long1 = pick( dx < none, -dx, dx ) + pick( dy < none, -dy, dy ) + pick( dz < none, -dz, dz ), across1 = weight * dy;
        for (;; --left)
        {
            Index inX = {}, inY = {}, inZ = {};
            Vec t1 = end;
            if constexpr ( WAY > 0 )
                if ( WAY == 2 || left )
                {
                    inZ = ( Z.t < X.t ) & ( Z.t < Y.t );
                    inX = ~inZ & ( X.t < Y.t );
                    inY = ~( inZ | inX );
                    t1 = least( pick( inZ, Z.t, pick( inX, X.t, Y.t ) ), end );
                }
            alignas( 32 ) long long cellAt[4], colAt[4], reachAt[4];
            Index const span = ( -layer << 32 ) | ( layer & 0xffffffffll );
            std::memcpy( cellAt, &place, sizeof( place ) );
            std::memcpy( colAt, &column, sizeof( column ) );
            std::memcpy( reachAt, &span, sizeof( span ) );
            // two Gauss points: exact for the cubics here
            Vec const h = 0.5 * ( t1 - t0 ), tm = 0.5 * ( t0 + t1 ), H = across1 * h, off = h * 0.57735026918962576451, g1 = tm - off, g2 = tm + off;
            Vec const x0 = px - cx, z0 = pz - cz, xa = x0 + g1 * dx, xb = x0 + g2 * dx, ua = z0 + g1 * dz, ub = z0 + g2 * dz;
            Vec const xxa = xa * xa, xxb = xb * xb, XX = ( 0.5 * H ) * ( xxa + xxb );
            Vec const X1 = H * ( xa + xb ), xua = xa * ua, xub = xb * ub, XU = H * ( xua + xub );
            Vec const own = OPEN ? R * XU - Ra * XX : -Ra * XX, ownW = W * XU - Wa * XX;
            Vec const XXU = ( 0.5 * H ) * ( xxa * ua + xxb * ub ), XXX = ( H * ( 1. / 3. ) ) * ( xxa * xa + xxb * xb );
            Each const eXX( XX ), eXXU( XXU ), eXXX( XXX ), eOwn( own ), eOwnW( ownW ), eX1( X1 ), eXU( XU );
            Each const eXUU( ( 0.5 * H ) * ( xua * ua + xub * ub ) ), eRun( XU + ( cz - 0.5 ) * X1 );
            Vec const XT = H * ( xa * g1 + xb * g2 );
            Each const eTilt( W * ( H * ( xua * g1 + xub * g2 ) ) - Wa * ( ( 0.5 * H ) * ( xxa * g1 + xxb * g2 ) ) );
            Each const eMid( FLX ? X1 : W * X1 ), eMidTilt( FLX ? XT : W * XT );
            Pairs const mass( own, R * X1 ), vol( ownW, W * X1 );
            MESH_ALL_FOUR
            for (int l = 0; l < 4; ++l)
            {
                meshFaces::Ends &e = *reinterpret_cast<meshFaces::Ends*>( ends + 2 * colAt[l] );
                meshFaces::Ends const r = *reinterpret_cast<meshFaces::Ends const*>( &reachAt[l] );
                e = e < r ? e : r;
                Joined const &E = *J[l];
                double *const c = cells + N * cellAt[l];
                if constexpr ( OPEN && OWN )
                {
                    meshFaces::Ends &o = *reinterpret_cast<meshFaces::Ends*>( foldEnds + 2 * colAt[l] );
                    o = o < r ? o : r;
                    Vec *const to = reinterpret_cast<Vec*>( folds + 12 * cellAt[l] );
                    Vec const I = eMid[l] * V[l] + eMidTilt[l] * dV[l], XX = eXX[l];
                    to[0] += XX * E.AB - E.m[3] * I;
                    to[1] += XX * E.C[0] - E.C[0][3] * I;
                    to[2] += E.m[2] * I - XX * E.B;
                }
                if constexpr ( !VEL )
                {
                    if constexpr ( OPEN )
                    {
                        *reinterpret_cast<Half*>( c ) += mass[l];
                        *reinterpret_cast<Half*>( volume + 2 * cellAt[l] ) += vol[l];
                    }
                    else c[0] += eOwn.one( l );
                }
                else
                {
                    Vec *const v = reinterpret_cast<Vec*>( c );
                    if constexpr ( OPEN )
                    {
                        reinterpret_cast<Half*>( c )[0] += mass[l];
                        reinterpret_cast<Half*>( c )[1] += vol[l];
                        v[1] += eOwnW[l] * V[l] + eTilt[l] * dV[l] + eXXU[l] * G1[l] + eXXX[l] * G2[l] - eXUU[l] * E.G0;
                        if constexpr ( FLX ) v[2] += eMid[l] * U[l] + eMidTilt[l] * dU[l] + eXX[l] * G1[l] - eRun[l] * E.G0;
                        else v[2] += eMid[l] * V[l] + eMidTilt[l] * dV[l] + eXX[l] * G1[l] - eRun[l] * E.G0;
                        v[3] += eX1[l] * E.G0;
                    }
                    else
                    {
                        if constexpr ( !( S & SUM_LINEAR ) ) c[0] += eOwn.one( l );
                        v[1] += eXXU[l] * G1[l] + eXXX[l] * G2[l];
                        v[2] += eXX[l] * U[l];
                    }
                    if constexpr ( GRA )
                    {
                        Vec *const g = reinterpret_cast<Vec*>( c + gradientAt( S ) );
                        for (int a = 0; a < 3; ++a)
                        {
                            g[a] -= eXX[l] * E.ad[a];
                            if constexpr ( OPEN ) { g[a] += eXU[l] * E.d[a]; g[3 + a] += eX1[l] * E.d[a]; }
                        }
                    }
                }
            }
            if constexpr ( MARKS )
            {
                Index const seen = ( t1 - t0 ) * long1 > all( TINY );
                MESH_ALL_FOUR
                for (int l = 0; l < 4; ++l) bits[cellAt[l]] |= uint16_t( seen[l] ) & A[l]->mask;
            }
            if ( WAY == 0 || !left ) break;
            t0 = t1;
            if constexpr ( WAY == 2 ) { inX &= (Index)( X.n > none ); inY &= (Index)( Y.n > none ); }
            cx += pick( inX, X.s, none );
            cz += pick( inZ, Z.s, none );
            layer += inZ & atZ;
            column += ( inX & colX ) + ( inY & colY );
            place += ( inX & atX ) + ( inY & atY ) + ( inZ & atZ );
            Z.next( inZ ); X.next( inX ); Y.next( inY );
        }
    }
};

} // namespace meshFaces

#endif
