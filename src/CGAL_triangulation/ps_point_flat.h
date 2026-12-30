/* The point evaluation on FLAT MESHES (ps_flat_mesh.h), a part of the point evaluation (ps_point_eval.cc, ps_serve.cc): which cells
   may hold which points, from the cells' corners alone; only a cell with such a point goes through phaseSpaceCell, whose exact test
   decides. The candidates are all that this test can accept and hardly more, so an answer is the one of a walk through a
   tessellation, bit for bit. Where the points make a grid (Context::lattice) each cell takes, on every row of them, those between
   its faces; loose points each look for their cells in a tree of boxes over the mesh (CellTree), or in the mesh's own index. */

#ifndef PS_POINT_FLAT_HEADER
#define PS_POINT_FLAT_HEADER

#include "ps_point_eval_detail.h"

#if defined(PHASE_SPACE) && NO_DIM == 3

#ifdef __AVX__
#include <immintrin.h>
#endif

namespace psPointEvalDetail {

typedef double Four __attribute__(( vector_size( 32 ), aligned( 8 ), may_alias ));
typedef long long FourMask __attribute__(( vector_size( 32 ), aligned( 8 ), may_alias ));
inline Four four(double const x) { return Four{ x, x, x, x }; }
inline double least(Four const v) { return std::min( std::min( v[0], v[1] ), std::min( v[2], v[3] ) ); }
inline double most(Four const v) { return std::max( std::max( v[0], v[1] ), std::max( v[2], v[3] ) ); }

// The corners of a cell by axis (x[d][v]): the first in the box, the others next to it across a periodic boundary. And its extent, with
// twice the slack of the exact test (tetReach)
struct CellCorners
{
    Four x[3];
    double lo[3], hi[3];

    CellCorners() = default;
    CellCorners(psFlat::FlatMesh const &m, uint64_t const c)
    {
        uint32_t const *const at = m.cells + 4 * size_t( c );
        PosReal const *const e[4] = { m.euler + 3 * size_t( at[0] ), m.euler + 3 * size_t( at[1] ), m.euler + 3 * size_t( at[2] ),
                                      m.euler + 3 * size_t( at[3] ) };
        for (int d = 0; d < 3; ++d)
        {
            x[d] = Four{ double( e[0][d] ), double( e[1][d] ), double( e[2][d] ), double( e[3][d] ) };
            if ( not g_pe.ctx.periodic ) continue;
            double const L = g_pe.ctx.boxLen[d], out = std::floor( ( x[d][0] - g_pe.ctx.boxLo[d] ) / L );
            Four const off = x[d] - four( x[d][0] );
            x[d] -= (Four)( (FourMask)( off > four( 0.5 * L ) ) & (FourMask)four( L ) );
            x[d] += (Four)( (FourMask)( off < four( -0.5 * L ) ) & (FourMask)four( L ) );
            if ( out != 0. ) x[d] -= four( out * L );
        }
        reach();
    }
    void reach()
    {
        double const give = 1.e-12 + g_pe.ctx.canon.epsAbs;
        for (int d = 0; d < 3; ++d)
        {
            lo[d] = least( x[d] );
            hi[d] = most( x[d] );
            double const slack = 2. * ( 1.e-5 * ( hi[d] - lo[d] ) + give );
            lo[d] -= slack;
            hi[d] += slack;
        }
        if ( not g_pe.ctx.flatTets ) return;
        double e[3][3];                          // (--ps-flat-tets: the exact test thickens a flat one)
        for (int v = 0; v < 3; ++v) for (int d = 0; d < 3; ++d) e[v][d] = x[d][v+1] - x[d][0];
        double const more = psThickenReach( e );
        for (int d = 0; d < 3; ++d) { lo[d] -= more; hi[d] += more; }
    }
    // Flatter than the degeneracy tolerance, or nearly so: its determinant against its longest edge cubed (which 'edge3' becomes)
    static bool flatCell(double const e[3][3], double &edge3)
    {
        double longest = 0.;
        for (int v = 0; v < 3; ++v)
        {
            double const *const p = e[v], *const q = e[( v + 1 ) % 3];
            longest = std::max( longest, p[0] * p[0] + p[1] * p[1] + p[2] * p[2] );
            longest = std::max( longest, ( p[0] - q[0] ) * ( p[0] - q[0] ) + ( p[1] - q[1] ) * ( p[1] - q[1] ) + ( p[2] - q[2] ) * ( p[2] - q[2] ) );
        }
        edge3 = longest * std::sqrt( longest );
        double const det = e[0][0] * ( e[1][1] * e[2][2] - e[1][2] * e[2][1] ) - e[0][1] * ( e[1][0] * e[2][2] - e[1][2] * e[2][0] )
                         + e[0][2] * ( e[1][0] * e[2][1] - e[1][1] * e[2][0] );
        return std::fabs( det ) < 1.1e-6 * edge3;
    }
    // whether it goes around the box: then more than one image of a point can be near
    bool wide() const
    {
        bool w = false;
        for (int d = 0; d < 3; ++d) w = w or ( g_pe.ctx.periodic and hi[d] - lo[d] >= g_pe.ctx.boxLen[d] );
        return w;
    }
};

// The four barycentric weights of a point r off a cell's first corner: sum over d of w[d] r[d], and 1 more for the last. A point that
// the exact test may take has none below -tol. False for a cell too flat for them: every point around it may be inside then
struct CellFaces
{
    Four w[3];
    double tol;
    bool of(CellCorners const &c)
    {
        double A[3][3], inv[3][3], det;
        for (int v = 0; v < 3; ++v) for (int d = 0; d < 3; ++d) A[v][d] = c.x[d][v+1] - c.x[d][0];
        if ( not adjugateInverse( A, inv, det, [](double const q) { return q == 0. or not std::isfinite( q ); } ) ) return false;
        double edge3;
        if ( g_pe.ctx.flatTets and CellCorners::flatCell( A, edge3 ) ) return false;
        tol = 2. * fineBand( g_pe.ctx.canon, A, std::fabs( det ) );
        for (int d = 0; d < 3; ++d) w[d] = Four{ inv[d][0], inv[d][1], inv[d][2], -( inv[d][0] + inv[d][1] + inv[d][2] ) };
        return tol < 1.;
    }
};

// The cells registered in the bucket of a mesh's own index where the point x lies: the first one's place in the list, and how many
inline std::pair<uint64_t, uint64_t> flatBucket(psFlat::FlatMesh const &m, double const x[3])
{
    size_t b = 0;
    for (int d = 0; d < 3; ++d)
        b = b * size_t( m.nb[d] ) + size_t( std::min( std::max( std::floor( ( x[d] - g_pe.ctx.boxLo[d] ) * m.invW[d] ), 0. ), double( m.nb[d] - 1 ) ) );
    return { m.istart[b], m.istart[b+1] - m.istart[b] };
}

// Whether the cell may hold the point x
inline bool mayHold(CellCorners const &c, double const x[3])
{
    double r[3];
    for (int d = 0; d < 3; ++d)
    {
        double q = x[d];
        if ( g_pe.ctx.periodic )                 // (the one image that can be within the extent)
        {
            double const L = g_pe.ctx.boxLen[d];
            if ( q < c.lo[d] ) q += L;
            else if ( q >= c.lo[d] + L ) q -= L;
        }
        if ( q < c.lo[d] or q > c.hi[d] ) return false;
        r[d] = q - c.x[d][0];
    }
    CellFaces F;
    if ( not F.of( c ) or c.wide() ) return true;
    return least( F.w[0] * r[0] + F.w[1] * r[1] + F.w[2] * r[2] + Four{ 0., 0., 0., 1. } ) >= -F.tol;
}


inline size_t shareOf(size_t const n) { return std::max( size_t(1) << 15, n / 512 + 1 ); }

/* The order of n things along a (Morton) curve through 1024^3 places of the box [lo, hi], where(i, x) their coordinates: a counting sort
   by the first 12 bits of a place, then each part on its own. The same order at any number of threads */
template <class F>
std::vector<uint32_t> alongCurve(size_t const n, double const lo[3], double const hi[3], F const &where)
{
    double per[3];
    for (int d = 0; d < 3; ++d) per[d] = hi[d] > lo[d] ? 1024. / ( hi[d] - lo[d] ) : 0.;
    auto placeOf = [&](size_t const i)
    {
        double x[3];
        where( i, x );
        uint32_t k = 0;
        for (int d = 0; d < 3; ++d)
        {
            uint32_t v = uint32_t( std::min( 1023., std::max( 0., ( x[d] - lo[d] ) * per[d] ) ) );
            v = ( v | ( v << 16 ) ) & 0x030000FFu;         // (its ten bits, two places apart)
            v = ( v | ( v << 8 ) ) & 0x0300F00Fu;
            v = ( v | ( v << 4 ) ) & 0x030C30C3u;
            v = ( v | ( v << 2 ) ) & 0x09249249u;
            k |= v << ( 2 - d );
        }
        return k;
    };
    size_t const P = 4096, G = shareOf( n ), tasks = ( n + G - 1 ) / G;
    std::vector<uint64_t> keyed( n );
    std::vector<uint32_t> order( n );
    if ( n < 4 * P )
    {
        for (size_t i = 0; i < n; ++i) keyed[i] = ( uint64_t( placeOf( i ) ) << 32 ) | uint64_t( i );
        std::sort( keyed.begin(), keyed.end() );
        for (size_t i = 0; i < n; ++i) order[i] = uint32_t( keyed[i] );
        return order;
    }
    std::vector<uint32_t> start( tasks * P, 0 );
    pointTasks( tasks, 10 * n, [&](size_t const t)
    { for (size_t i = t * G; i < std::min( n, ( t + 1 ) * G ); ++i) ++start[t * P + ( placeOf( i ) >> 18 )]; } );
    std::vector<size_t> part( P + 1, 0 );
    size_t sum = 0;
    for (size_t p = 0; p < P; ++p)
    {
        part[p] = sum;
        for (size_t t = 0; t < tasks; ++t) { size_t const k = start[t * P + p]; start[t * P + p] = uint32_t( sum ); sum += k; }
    }
    part[P] = sum;
    pointTasks( tasks, 10 * n, [&](size_t const t)
    {
        for (size_t i = t * G; i < std::min( n, ( t + 1 ) * G ); ++i)
        {
            uint32_t const k = placeOf( i );
            keyed[start[t * P + ( k >> 18 )]++] = ( uint64_t( k ) << 32 ) | uint64_t( i );
        }
    } );
    pointTasks( P, 10 * n, [&](size_t const p)
    {
        std::sort( keyed.begin() + std::ptrdiff_t( part[p] ), keyed.begin() + std::ptrdiff_t( part[p+1] ) );
        for (size_t i = part[p]; i < part[p+1]; ++i) order[i] = uint32_t( keyed[i] );
    } );
    return order;
}

/* A tree of boxes over a mesh's cells: the cells along a curve through the box, eight to a leaf, eight leaves or nodes to a node, so
   that a point finds its cells, and a box those that reach into it, in a few steps. A leaf holds its cells' corners in 65534ths of
   its box, 32 bytes a cell, so that nearly every cell without the point is left out there, eight at a time, unread. Made in a
   fraction of the time that the mesh took. A cell lies where its first corner is in the box, so a point near a face looks as its
   images too. */
class CellTree
{
    typedef float Eight __attribute__(( vector_size( 32 ), aligned( 4 ), may_alias ));
    typedef int EightMask __attribute__(( vector_size( 32 ), aligned( 4 ), may_alias ));
    typedef uint16_t EightShort __attribute__(( vector_size( 16 ), aligned( 2 ), may_alias ));
    struct Node { float lo[3][8], hi[3][8]; };
    struct Leaf { uint16_t x[4][3][8]; };        // the corners of its cells
    static constexpr size_t LEAF = 8;

    std::vector<uint32_t> order;                 // the cells along the curve
    std::vector<Leaf> corners;
    std::vector<uint8_t> flats;                  // ... a leaf's that the exact test may thicken, one bit each ('--ps-flat-tets')
    std::vector<std::vector<Node>> levels;       // the bottom one's slots are leaves, another's the nodes of the one below
    double lo[3], hi[3], leafSize[3] = { 0., 0., 0. };     // the box of all, and a leaf's on average

    static unsigned bits(EightMask const m)
    {
#ifdef __AVX__
        return unsigned( _mm256_movemask_ps( (__m256)m ) );
#else
        unsigned b = 0;
        for (int i = 0; i < 8; ++i) b |= unsigned( m[i] & 1 ) << i;
        return b;
#endif
    }
    static Eight all(float const x) { return Eight{ x, x, x, x, x, x, x, x }; }

    // The length that a leaf's corners are counted in: never so short that the exact test's own margins would show
    static double stepOf(double const from[3], double const to[3])
    {
        double const give = std::max( 1.e-12, 128. * ( g_pe.ctx.canon.epsAbs + g_pe.ctx.canon.roundAbs ) );
        return std::max( give, std::max( to[0] - from[0], std::max( to[1] - from[1], to[2] - from[2] ) ) / 65534. );
    }
    /* Which of a leaf's cells may hold the point q in its box. With the corners a_0 ... a_3 as seen from the point it is in a cell
       when the four volumes a_1 (a_2 x a_3), -a_0 (a_2 x a_3), a_3 (a_0 x a_1) and -a_2 (a_0 x a_1) have one sign. A coordinate
       is off by half a step, so a volume by 9.2 M^2 at most, M the largest coordinate; the rest of the 11 covers float's rounding and
       the band around a face that the exact test decides in */
    static unsigned mayHoldOf(Eight const x[4][3], double const from[3], double const per, double const q[3])
    {
        Eight a[4][3], least[3], most[3];
        for (int d = 0; d < 3; ++d)
        {
            Eight const p = all( float( ( q[d] - from[d] ) * per ) );
            for (int v = 0; v < 4; ++v) a[v][d] = x[v][d] - p;
            Eight const lo0 = a[0][d] < a[1][d] ? a[0][d] : a[1][d], hi0 = a[0][d] < a[1][d] ? a[1][d] : a[0][d],
                        lo1 = a[2][d] < a[3][d] ? a[2][d] : a[3][d], hi1 = a[2][d] < a[3][d] ? a[3][d] : a[2][d];
            least[d] = lo0 < lo1 ? lo0 : lo1;
            most[d]  = hi0 < hi1 ? hi1 : hi0;
        }
        EightMask box = { -1, -1, -1, -1, -1, -1, -1, -1 };
        for (int d = 0; d < 3; ++d) box &= (EightMask)( least[d] <= all( 2.f ) ) & (EightMask)( most[d] >= all( -2.f ) );
        if ( bits( box ) == 0 ) return 0;
        Eight M = all( 0.f );
        for (int d = 0; d < 3; ++d)
        {
            Eight const m = -least[d] > most[d] ? -least[d] : most[d];
            M = M > m ? M : m;
        }
        auto cross = [&](int const u, int const v, Eight c[3])
        {
            c[0] = a[u][1] * a[v][2] - a[u][2] * a[v][1];
            c[1] = a[u][2] * a[v][0] - a[u][0] * a[v][2];
            c[2] = a[u][0] * a[v][1] - a[u][1] * a[v][0];
        };
        auto dot = [&](int const u, Eight const c[3]) { return a[u][0] * c[0] + a[u][1] * c[1] + a[u][2] * c[2]; };
        Eight c23[3], c01[3];
        cross( 2, 3, c23 );
        cross( 0, 1, c01 );
        Eight const V[4] = { dot( 1, c23 ), -dot( 0, c23 ), dot( 3, c01 ), -dot( 2, c01 ) }, M2 = ( M + 1.f ) * ( M + 1.f ), off = 11.f * M2;
        EightMask plus = { -1, -1, -1, -1, -1, -1, -1, -1 }, minus = plus;
        for (int v = 0; v < 4; ++v) { plus &= (EightMask)( V[v] >= -off ); minus &= (EightMask)( V[v] <= off ); }
        return bits( box & ( plus | minus ) );
    }

    // f(leaf, its box) for each leaf with a box that the box [from, to] meets, until it returns false
    template <class F> void leaves(double const from[3], double const to[3], F const &f) const
    {
        if ( levels.empty() ) return;
        Eight at[3], end[3];
        for (int d = 0; d < 3; ++d) { at[d] = all( float( from[d] ) ); end[d] = all( float( to[d] ) ); }
        struct { uint32_t node; int level; } stack[8 * 12];
        int n = 0;
        stack[n++] = { 0, int( levels.size() ) - 1 };
        while ( n > 0 )
        {
            auto const s = stack[--n];
            Node const &N = levels[size_t( s.level )][s.node];
            EightMask in = { -1, -1, -1, -1, -1, -1, -1, -1 };
            for (int d = 0; d < 3; ++d)
                in &= (EightMask)( *reinterpret_cast<Eight const *>( N.lo[d] ) <= end[d] )
                    & (EightMask)( *reinterpret_cast<Eight const *>( N.hi[d] ) >= at[d] );
            for (unsigned b = bits( in ); b != 0; b &= b - 1)
            {
                uint32_t const child = 8 * s.node + uint32_t( __builtin_ctz( b ) );
                if ( s.level > 0 ) stack[n++] = { child, s.level - 1 };
                else if ( not f( size_t( child ), N, child % 8 ) ) return;
            }
        }
    }
    // f(shift) for the images of the box [from, to] that meet the whole tree's
    template <class F> void images(double const *const from, double const *const to, F const &f) const
    {
        int const K = g_pe.ctx.periodic ? 1 : 0;
        double const *const L = g_pe.ctx.boxLen;
        double s[3];
        auto near = [&](int const d) { return from[d] + s[d] <= hi[d] and to[d] + s[d] >= lo[d]; };
        for (int i = -K; i <= K; ++i)
        {
            s[0] = double( i ) * L[0];
            if ( not near( 0 ) ) continue;
            for (int j = -K; j <= K; ++j)
            {
                s[1] = double( j ) * L[1];
                if ( not near( 1 ) ) continue;
                for (int k = -K; k <= K; ++k) { s[2] = double( k ) * L[2]; if ( near( 2 ) ) f( s ); }
            }
        }
    }

public:
    static double bytesPerCell() { return 4. + ( double( sizeof(Leaf) ) + double( sizeof(Node) ) / 7. ) / double( LEAF ); }

    explicit CellTree(psFlat::FlatMesh const &m)
    {
        size_t const n = size_t( m.nc ), G = shareOf( n ), tasks = ( n + G - 1 ) / G;
        for (int d = 0; d < 3; ++d) { lo[d] = std::numeric_limits<double>::max(); hi[d] = -lo[d]; }
        if ( n == 0 ) return;
        // where the cells are, and their order along the curve there
        std::vector<float> mid( 3 * n );
        std::mutex merge;
        pointTasks( tasks, 100 * n, [&](size_t const t)
        {
            double a[3], b[3];
            for (int d = 0; d < 3; ++d) { a[d] = std::numeric_limits<double>::max(); b[d] = -a[d]; }
            for (size_t c = t * G; c < std::min( n, ( t + 1 ) * G ); ++c)
            {
                CellCorners const C( m, c );
                for (int d = 0; d < 3; ++d)
                {
                    a[d] = std::min( a[d], C.lo[d] );
                    b[d] = std::max( b[d], C.hi[d] );
                    mid[3*c+size_t(d)] = float( 0.5 * ( C.lo[d] + C.hi[d] ) );
                }
            }
            std::lock_guard<std::mutex> const lock( merge );
            for (int d = 0; d < 3; ++d) { lo[d] = std::min( lo[d], a[d] ); hi[d] = std::max( hi[d], b[d] ); }
        } );
        order = alongCurve( n, lo, hi, [&](size_t const c, double x[3]) { for (int d = 0; d < 3; ++d) x[d] = double( mid[3*c+size_t(d)] ); } );
        std::vector<float>().swap( mid );
        // the leaves and their boxes, then the nodes' (rounded outwards)
        float const none = std::numeric_limits<float>::infinity();
        size_t const wide = 8 * LEAF;
        levels.emplace_back( ( n + wide - 1 ) / wide );
        std::vector<Node> &bottom = levels[0];
        corners.resize( ( n + LEAF - 1 ) / LEAF );
        if ( g_pe.ctx.flatTets ) flats.assign( corners.size(), 0 );
        pointTasks( ( bottom.size() + 511 ) / 512, 100 * n, [&](size_t const t)
        {
            CellCorners C[LEAF];
            for (size_t k = t * 512; k < std::min( bottom.size(), ( t + 1 ) * 512 ); ++k)
                for (size_t s = 0; s < 8; ++s)
                {
                    size_t const i = k * wide + s * LEAF, m1 = i < n ? std::min( LEAF, n - i ) : 0;
                    double a[3], b[3];
                    for (int d = 0; d < 3; ++d) { a[d] = double( none ); b[d] = -a[d]; }
                    for (size_t c = 0; c < m1; ++c)
                    {
                        C[c] = CellCorners( m, order[i+c] );
                        for (int d = 0; d < 3; ++d) { a[d] = std::min( a[d], C[c].lo[d] ); b[d] = std::max( b[d], C[c].hi[d] ); }
                    }
                    for (int d = 0; d < 3; ++d)
                    {
                        bottom[k].lo[d][s] = m1 ? std::nextafter( float( a[d] ), -none ) : none;
                        bottom[k].hi[d][s] = m1 ? std::nextafter( float( b[d] ), none ) : -none;
                        a[d] = double( bottom[k].lo[d][s] );
                        b[d] = double( bottom[k].hi[d][s] );
                    }
                    if ( m1 == 0 ) continue;
                    if ( not flats.empty() )
                        for (size_t c = 0; c < m1; ++c)
                        {
                            double e[3][3], edge3;
                            for (int v = 0; v < 3; ++v) for (int d = 0; d < 3; ++d) e[v][d] = C[c].x[d][v+1] - C[c].x[d][0];
                            if ( CellCorners::flatCell( e, edge3 ) ) flats[i / LEAF] |= uint8_t( 1u << c );
                        }
                    double const step = stepOf( a, b );
                    Leaf &l = corners[i / LEAF];
                    for (int v = 0; v < 4; ++v) for (int d = 0; d < 3; ++d) for (size_t c = 0; c < LEAF; ++c)
                        l.x[v][d][c] = uint16_t( ( C[std::min( c, m1 - 1 )].x[d][v] - a[d] ) / step + 0.5 );
                }
        } );
        for (size_t l = 0, every = std::max( corners.size() / 4096, size_t(1) ), k = ( corners.size() + every - 1 ) / every; l < corners.size(); l += every)
            for (int d = 0; d < 3; ++d) leafSize[d] += double( bottom[l / 8].hi[d][l % 8] - bottom[l / 8].lo[d][l % 8] ) / double( k );
        while ( levels.back().size() > 1 )
        {
            std::vector<Node> const &below = levels.back();
            std::vector<Node> up( ( below.size() + 7 ) / 8 );
            for (size_t k = 0; k < 8 * up.size(); ++k)
                for (int d = 0; d < 3; ++d)
                {
                    bool const in = k < below.size();
                    up[k / 8].lo[d][k % 8] = in ? *std::min_element( below[k].lo[d], below[k].lo[d] + 8 ) : none;
                    up[k / 8].hi[d][k % 8] = in ? *std::max_element( below[k].hi[d], below[k].hi[d] + 8 ) : -none;
                }
            levels.push_back( std::move( up ) );
        }
    }

    // whether a point of the box [from, to] can lie in a cell at all
    bool meets(double const *const box) const
    {
        bool any = false;
        images( box, box + 3, [&](double const *) { any = true; } );
        return any;
    }

    /* f(k, cell) for the cells that may hold the points x_k = x[3 k + d], k < n (now and then twice). Points close together, no
       farther than a leaf is large, go down the tree as one, 64 at most: they meet the same leaves */
    template <class F> void holding(size_t const n, double const *const x, F const &f) const
    {
        typedef float Points[64];
        alignas( 32 ) Points at[3];
        for (size_t i = 0; i < n; )
        {
            double from[3], to[3];
            for (int d = 0; d < 3; ++d) from[d] = to[d] = x[3*i+size_t(d)];
            size_t m = 1;
            for (; m < 64 and i + m < n; ++m)
            {
                double a[3], b[3];
                bool near = true;
                for (int d = 0; d < 3; ++d)
                {
                    a[d] = std::min( from[d], x[3*(i+m)+size_t(d)] );
                    b[d] = std::max( to[d], x[3*(i+m)+size_t(d)] );
                    near = near and b[d] - a[d] <= leafSize[d];
                }
                if ( not near ) break;
                for (int d = 0; d < 3; ++d) { from[d] = a[d]; to[d] = b[d]; }
            }
            images( from, to, [&](double const s[3])
            {
                double const a[3] = { from[0] + s[0], from[1] + s[1], from[2] + s[2] }, b[3] = { to[0] + s[0], to[1] + s[1], to[2] + s[2] };
                for (size_t k = 0; k < ( m + 7 ) / 8 * 8; ++k)
                    for (int d = 0; d < 3; ++d) at[d][k] = k < m ? float( x[3*(i+k)+size_t(d)] + s[d] ) : std::numeric_limits<float>::quiet_NaN();
                leaves( a, b, [&](size_t const leaf, Node const &N, uint32_t const slot)
                {
                    Eight corner[4][3];
                    double o[3], per = 0.;
                    for (size_t k = 0; k < m; k += 8)
                    {
                        EightMask in = { -1, -1, -1, -1, -1, -1, -1, -1 };
                        for (int d = 0; d < 3; ++d)
                        {
                            Eight const &p = *reinterpret_cast<Eight const *>( at[d] + k );
                            in &= (EightMask)( p >= all( N.lo[d][slot] ) ) & (EightMask)( p <= all( N.hi[d][slot] ) );
                        }
                        for (unsigned q = bits( in ); q != 0; q &= q - 1)
                        {
                            if ( per == 0. )
                            {
                                for (int d = 0; d < 3; ++d) o[d] = double( N.lo[d][slot] );
                                double const end[3] = { double( N.hi[0][slot] ), double( N.hi[1][slot] ), double( N.hi[2][slot] ) };
                                per = 1. / stepOf( o, end );
                                for (int v = 0; v < 4; ++v) for (int d = 0; d < 3; ++d)
                                    corner[v][d] = __builtin_convertvector( *reinterpret_cast<EightShort const *>( corners[leaf].x[v][d] ), Eight );
                            }
                            size_t const p = i + k + size_t( __builtin_ctz( q ) );
                            double const y[3] = { x[3*p] + s[0], x[3*p+1] + s[1], x[3*p+2] + s[2] };
                            for (unsigned c = mayHoldOf( corner, o, per, y ) | ( flats.empty() ? 0u : unsigned( flats[leaf] ) ); c != 0; c &= c - 1)
                                if ( size_t const j = LEAF * leaf + size_t( __builtin_ctz( c ) ); j < order.size() ) f( p, order[j] );
                        }
                    }
                    return true;
                } );
            } );
            i += m;
        }
    }

    // the leaves that holding() reads for the point x
    size_t leavesAt(double const x[3]) const
    {
        size_t n = 0;
        images( x, x, [&](double const s[3])
        {
            double const at[3] = { x[0] + s[0], x[1] + s[1], x[2] + s[2] };
            leaves( at, at, [&](size_t, Node const &, uint32_t) { ++n; return true; } );
        } );
        return n;
    }

    // the cells that may hold a point of the grid 'axis', each once: those that reach into its box, or where a period parts it into those
    // on either side of the gap. It stops once 'left' of them, which several trees share, are used up
    void around(PointAxis const (&axis)[3], std::vector<uint32_t> &cells, std::atomic<int64_t> &left) const
    {
        cells.clear();
        double end[3][2][2];
        int n[3];
        for (int d = 0; d < 3; ++d)
        {
            std::vector<double> const &x = axis[d].at;
            size_t cut = 0;
            for (size_t i = 1; i < x.size(); ++i) if ( cut == 0 or x[i] - x[i-1] > x[cut] - x[cut-1] ) cut = i;
            n[d] = cut > 0 and x[cut] - x[cut-1] > 0.25 * ( x.back() - x.front() ) ? 2 : 1;
            end[d][0][0] = x.front(); end[d][0][1] = n[d] == 2 ? x[cut-1] : x.back();
            end[d][1][0] = x[cut];    end[d][1][1] = x.back();
        }
        std::vector<uint32_t> found;
        int looks = 0;
        int64_t room = left.load();
        for (int k = 0; k < n[0] * n[1] * n[2]; ++k)
        {
            double const *const e[3] = { end[0][k % n[0]], end[1][k / n[0] % n[1]], end[2][k / n[0] / n[1]] };
            double const from[3] = { e[0][0], e[1][0], e[2][0] }, to[3] = { e[0][1], e[1][1], e[2][1] };
            images( from, to, [&](double const s[3])
            {
                double const a[3] = { from[0] + s[0], from[1] + s[1], from[2] + s[2] }, b[3] = { to[0] + s[0], to[1] + s[1], to[2] + s[2] };
                ++looks;
                leaves( a, b, [&](size_t const leaf, Node const &, uint32_t)
                {
                    found.push_back( uint32_t( leaf ) );
                    return int64_t( LEAF * found.size() ) <= room;
                } );
            } );
        }
        if ( ( left -= int64_t( LEAF * found.size() ) ) < 0 ) return;
        std::sort( found.begin(), found.end() );
        if ( looks > 1 ) found.erase( std::unique( found.begin(), found.end() ), found.end() );
        for (uint32_t const l : found)
            for (size_t i = LEAF * size_t( l ); i < std::min( LEAF * ( size_t( l ) + 1 ), order.size() ); ++i) cells.push_back( order[i] );
    }
};


// The points of a grid that a cell may hold
struct GridPoints
{
    struct Point { uint32_t p; double x[3]; };
    std::vector<Point> found;

    bool look(CellCorners const &c)              // false for none
    {
        found.clear();
        double const *const lo = c.lo, *const hi = c.hi;
        bool const narrow = not c.wide();
        Spans S[3];
        for (int d = 0; d < 3; ++d) if ( not spansOf( d, lo[d], hi[d], narrow, S[d] ) ) return false;
        int r = 2;                               // the rows run along the axis with the most points
        for (int d = 1; d >= 0; --d) if ( S[d].count > S[r].count ) r = d;
        int const a = r == 0 ? 1 : 0, b = 3 - r - a;
        PointAxis const &A = g_pe.ctx.axis[a], &B = g_pe.ctx.axis[b], &R = g_pe.ctx.axis[r];
        // where a row enters and leaves the cell: past the faces whose weight grows along it, before the others
        double const none = std::numeric_limits<double>::infinity(),
                     give = 1.e-5 * ( hi[r] - lo[r] ) + 1.e-12 + g_pe.ctx.canon.epsAbs;
        Four in[3] = { four( -none ), four( 0. ), four( 0. ) }, out[3] = { four( none ), four( 0. ), four( 0. ) };
        CellFaces F;
        if ( narrow and F.of( c ) )
            for (int v = 0; v < 4; ++v)
            {
                double const w = F.w[r][v], per = -1. / w;
                if ( std::fabs( w ) < 1.e-12 * ( std::fabs( F.w[a][v] ) + std::fabs( F.w[b][v] ) ) ) continue;   // (along the face)
                Four *const t = w > 0. ? in : out;
                double const at0 = F.tol + ( v == 3 ? 1. : 0. ) - F.w[a][v] * c.x[a][0] - F.w[b][v] * c.x[b][0];
                t[0][v] = c.x[r][0] + at0 * per + ( w > 0. ? -give : give );
                t[1][v] = F.w[a][v] * per;
                t[2][v] = F.w[b][v] * per;
            }
        for (int sa = 0; sa < S[a].n; ++sa)
        for (long i = S[a].s[sa].from; i < S[a].s[sa].to; ++i)
        {
            double const xa = A.at[size_t(i)] + S[a].s[sa].shift;
            Four const in0 = in[0] + in[1] * xa, out0 = out[0] + out[1] * xa;
            for (int sb = 0; sb < S[b].n; ++sb)
            for (long j = S[b].s[sb].from; j < S[b].s[sb].to; ++j)
            {
                double const xb = B.at[size_t(j)] + S[b].s[sb].shift;
                double const from = most( in0 + in[2] * xb ), to = least( out0 + out[2] * xb );
                if ( from > to ) continue;
                uint32_t const row = A.step[size_t(i)] + B.step[size_t(j)];
                for (int sr = 0; sr < S[r].n; ++sr)
                {
                    Span const &s = S[r].s[sr];
                    long const k0 = from > lo[r] ? std::max( s.from, R.below( from - s.shift ) ) : s.from,
                               k1 = to < hi[r] ? std::min( s.to, R.below( to - s.shift ) ) : s.to;
                    for (long k = k0; k < k1; ++k)
                    {
                        found.push_back( Point{ row + R.step[size_t(k)], {} } );
                        double *const x = found.back().x;
                        x[a] = A.at[size_t(i)];
                        x[b] = B.at[size_t(j)];
                        x[r] = R.at[size_t(k)];
                    }
                }
            }
        }
        return not found.empty();
    }

private:
    // coordinates [from, to) of an axis, and what to add to them for the images next to the cell
    struct Span { long from, to; double shift; };
    struct Spans { Span s[3]; int n = 0; long count = 0; };
    static bool spansOf(int const d, double const lo, double const hi, bool const narrow, Spans &S)
    {
        PointAxis const &A = g_pe.ctx.axis[d];
        if ( not narrow )                        // (every point once, whichever its image)
        {
            S.count = long( A.at.size() );
            S.s[S.n++] = Span{ 0, S.count, 0. };
            return true;
        }
        for (int k = g_pe.ctx.periodic ? -1 : 0, end = -k; k <= end; ++k)
        {
            double const shift = double( k ) * g_pe.ctx.boxLen[d];
            if ( hi - shift < A.at.front() or lo - shift > A.at.back() ) continue;
            long const from = A.below( lo - shift ), to = A.below( hi - shift );
            if ( from >= to ) continue;
            S.s[S.n++] = Span{ from, to, shift };
            S.count += to - from;
        }
        return S.n > 0;
    }
};

} // namespace psPointEvalDetail

#endif
#endif
