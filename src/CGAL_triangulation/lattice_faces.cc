/* The shared-face deposit of a lattice's blocks: see lattice_faces.h, and mesh_faces.h and mesh_batch.h for the kernel. */

#include "lattice_faces.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>

#include "mesh_batch.h"
#include "mesh_faces.h"

namespace latticeFaces
{

namespace
{

using meshFaces::Vec;

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wignored-attributes"
// a tetrahedron's field, times its orientation: the density, 1, and the velocity's gradient
struct Field { double r, o; };
struct FieldV { double r, o; Vec d[3]; };        // (dv/dx, dv/dy: SUM_GRADIENT only)
#pragma GCC diagnostic pop

template <Sums W> struct Types;
template <> struct Types<SUM_DENSITY> { static constexpr int S = meshFaces::NO_BITS; using F = Field; };
template <> struct Types<SUM_VELOCITY> { static constexpr int S = meshFaces::SUM_VELOCITY | meshFaces::NO_BITS; using F = FieldV; };
template <> struct Types<SUM_GRADIENT> { static constexpr int S = meshFaces::SUM_VELOCITY | meshFaces::SUM_GRADIENT | meshFaces::NO_BITS; using F = FieldV; };

} // namespace

struct Worker::Impl
{
    Sums what = SUM_DENSITY;
    int np[3] = { 0, 0, 0 };
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wignored-attributes"
    std::vector<Vec> x, v;
    std::vector<Vec> edge;                            // (Batch::Joined)
#pragma GCC diagnostic pop
    std::vector<meshFaces::Rim> rim;                  // (its 'ends' not 0 where a face has come)
    std::vector<Field> field;
    std::vector<FieldV> fieldV;
    meshFaces::Block block;
    meshFaces::BatchRoom room;

    template <Sums W> std::vector<typename Types<W>::F> &fields()
    { if constexpr ( W == SUM_DENSITY ) return field; else return fieldV; }

    template <Sums W> size_t tetrahedra(Point const *pt, double mass, double thin, std::vector<double> &det);
    template <Sums W> long long deposit(int const n[3], int const *const place[3], Slab const &slab, ColumnLocks &locks);
};

Worker::Worker() : own( new Impl ) {}
Worker::~Worker() = default;
Worker::Worker(Worker &&) noexcept = default;

size_t Worker::tetrahedra(Sums const what, Point const *const pt, int const np[3], double const mass, double const thin, std::vector<double> &det)
{
    own->what = what;
    for (int d = 0; d < 3; ++d) own->np[d] = np[d];
    return what == SUM_DENSITY ? own->tetrahedra<SUM_DENSITY>( pt, mass, thin, det ) : what == SUM_VELOCITY ? own->tetrahedra<SUM_VELOCITY>( pt, mass, thin, det )
                                                                                                : own->tetrahedra<SUM_GRADIENT>( pt, mass, thin, det );
}

long long Worker::deposit(int const n[3], int const *const place[3], Slab const &slab, ColumnLocks &locks)
{
    return own->what == SUM_DENSITY ? own->deposit<SUM_DENSITY>( n, place, slab, locks ) : own->what == SUM_VELOCITY ? own->deposit<SUM_VELOCITY>( n, place, slab, locks )
                                                                                                        : own->deposit<SUM_GRADIENT>( n, place, slab, locks );
}

template <Sums W>
size_t Worker::Impl::tetrahedra(Point const *const pt, double const mass, double const thin, std::vector<double> &det)
{
    constexpr bool VEL = W != SUM_DENSITY;
    size_t const nPts = size_t( np[0] ) * np[1] * np[2], nCubes = size_t( np[0] - 1 ) * ( np[1] - 1 ) * ( np[2] - 1 );
    if ( x.size() < nPts ) { x.resize( nPts ); v.resize( nPts ); }
    auto &F = fields<W>();
    if ( F.size() < 6 * nCubes ) F.resize( 6 * nCubes );
    if ( det.size() < 6 * nCubes ) det.resize( 6 * nCubes );
    for (size_t p = 0; p < nPts; ++p)
    {
        x[p] = Vec{ pt[p].x[0] + GENERIC[0], pt[p].x[1] + GENERIC[1], pt[p].x[2] + GENERIC[2], 0. };
        v[p] = VEL ? Vec{ pt[p].v[0], pt[p].v[1], pt[p].v[2], 0. } : Vec{ 0., 0., 0., 0. };
    }
    int const p1 = np[1] * np[2], p2 = np[2];
    int const corner[8] = { 0, p1, p2, p1 + p2, 1, p1 + 1, p2 + 1, p1 + p2 + 1 };
    size_t cu = 0, good = 0;
    for (int i = 0; i + 1 < np[0]; ++i)
        for (int j = 0; j + 1 < np[1]; ++j)
            for (int k = 0; k + 1 < np[2]; ++k, ++cu)
            {
                size_t const o = ( size_t( i ) * np[1] + j ) * np[2] + k;
                Vec e[8], w[8];                       // the corners from the first
                for (int c = 1; c < 8; ++c)
                {
                    e[c] = x[o + corner[c]] - x[o];
                    if constexpr ( VEL ) w[c] = v[o + corner[c]] - v[o];
                }
                Vec const D = e[7];
                double const D2 = D[0]*D[0] + D[1]*D[1] + D[2]*D[2];
                for (int t = 0; t < 6; ++t)
                {
                    Vec const A = e[KUHN[t][1]], B = e[KUHN[t][2]];
                    double const bc = B[0] * D[1] - B[1] * D[0], ca = D[0] * A[1] - D[1] * A[0], ab = A[0] * B[1] - A[1] * B[0];
                    double const dt = A[2] * bc + B[2] * ca + D[2] * ab;
                    double const L2 = std::max( D2, std::max( A[0]*A[0] + A[1]*A[1] + A[2]*A[2], B[0]*B[0] + B[1]*B[1] + B[2]*B[2] ) );
                    double const L = std::sqrt( L2 ), L1 = std::max( 1., L );
                    auto &f = F[6*cu + size_t( t )];
                    f.r = f.o = 0.;
                    if constexpr ( VEL ) f.d[0] = f.d[1] = f.d[2] = Vec{ 0., 0., 0., 0. };
                    det[6*cu + size_t( t )] = 0.;
                    if ( !( std::fabs( dt ) > L * L1 * std::max( 1e-6 * L, thin * L1 ) ) ) continue;
                    ++good;
                    det[6*cu + size_t( t )] = dt;
                    double const inv = 1. / dt;
                    f.r = 6. * mass * inv;
                    f.o = dt > 0. ? 1. : -1.;
                    if constexpr ( VEL )
                    {
                        double const s = f.o * inv;
                        Vec const a = w[KUHN[t][1]], b = w[KUHN[t][2]], c = w[7];
                        f.d[2] = ( bc * s ) * a + ( ca * s ) * b + ( ab * s ) * c;
                        if constexpr ( W == SUM_GRADIENT )
                        {
                            f.d[0] = ( ( B[1] * D[2] - B[2] * D[1] ) * s ) * a + ( ( D[1] * A[2] - D[2] * A[1] ) * s ) * b + ( ( A[1] * B[2] - A[2] * B[1] ) * s ) * c;
                            f.d[1] = ( ( B[2] * D[0] - B[0] * D[2] ) * s ) * a + ( ( D[2] * A[0] - D[0] * A[2] ) * s ) * b + ( ( A[2] * B[0] - A[0] * B[2] ) * s ) * c;
                        }
                    }
                }
            }
    return good;
}

template <Sums W>
long long Worker::Impl::deposit(int const n[3], int const *const place[3], Slab const &slab, ColumnLocks &locks)
{
    constexpr int S = Types<W>::S;
    constexpr bool VEL = W != SUM_DENSITY, GRA = W == SUM_GRADIENT;
    using Batch = meshFaces::Batch<S>;
    using F = typename Types<W>::F;
    using E = typename Batch::Joined;
    size_t const nPts = size_t( np[0] ) * np[1] * np[2];
    int const nc[3] = { np[0] - 1, np[1] - 1, np[2] - 1 };
    int const p1 = np[1] * np[2], p2 = np[2];
    int const corner[8] = { 0, p1, p2, p1 + p2, 1, p1 + 1, p2 + 1, p1 + p2 + 1 };
    block.start( S, n[0], n[1], n[2] );
    int from[2], to[2];                                         // (a thin window, or a pass over a few layers, wants few of a block's columns)
    for (int d = 0; d < 2; ++d)
    {
        from[d] = 0; to[d] = n[d];
        while ( to[d] > 0 && place[d][to[d] - 1] < 0 ) --to[d];
        while ( from[d] < to[d] && place[d][from[d]] < 0 ) ++from[d];
        if ( from[d] == to[d] ) return 0;
    }
    block.only( from[0], to[0], from[1], to[1] );
    rim.assign( 7 * nPts, meshFaces::Rim() );
    size_t const room4 = 7 * nPts * ( sizeof( E ) / sizeof( Vec ) );
    if ( edge.size() < room4 ) edge.resize( room4 );
    std::memset( static_cast<void*>( edge.data() ), 0, room4 * sizeof( Vec ) );
    E *const edges = reinterpret_cast<E*>( edge.data() );
    Batch batch( block, room );
    double const heavy = 1e5 * slab.mean;
    meshFaces::Weighted unweighted;
    unweighted.on = false;

    // One face, its corners a < b < c of the cube at o as they lie in tetrahedra p and q, whose fields it takes with these signs
    auto const face = [&](F const &p, double const s, F const *const q, double const u, size_t const o, int const a, int const b, int const c)
    {
        // (as Batch::face takes them)
        Vec A = {}, B = { 0., 0., 0., s * p.o }, D[3] = {};
        if constexpr ( VEL ) { A = s * p.d[2]; if constexpr ( GRA ) for (int d = 0; d < 3; ++d) D[d] = s * p.d[d]; }
        A[3] = s * p.r;
        double other = 0.;
        if ( q )
        {
            other = q->o;
            if constexpr ( VEL ) { A += u * q->d[2]; if constexpr ( GRA ) for (int d = 0; d < 3; ++d) D[d] += u * q->d[d]; }
            A[3] = s * p.r + u * q->r;
            B[3] += u * q->o;
        }
        if ( p.o == 0. && other == 0. ) return;                 // (both went one by one)
        size_t const a0 = o + size_t( corner[a] ), b0 = o + size_t( corner[b] ), c0 = o + size_t( corner[c] );
        if ( block.narrow && block.beside( x[a0], x[b0], x[c0] ) ) return;
        Vec const P[3] = { x[a0], x[b0], x[c0] }, V[3] = { v[a0], v[b0], v[c0] };
        size_t const ab = 7 * a0 + size_t( ( a ^ b ) - 1 ), bc = 7 * b0 + size_t( ( b ^ c ) - 1 ), ac = 7 * a0 + size_t( ( a ^ c ) - 1 );
        rim[ab].ends = rim[bc].ends = rim[ac].ends = 1;
        auto const cut = [&](auto const open)
        {
            constexpr bool OPEN = decltype( open )::value;
            typename Batch::Turned T;
            if ( batch.template face<OPEN>( P, V, A, B, 0, heavy, T, D ) )
            {
                Batch::template join<OPEN>( edges[ab], rim[ab], 1., T );
                Batch::template join<OPEN>( edges[bc], rim[bc], 1., T );
                Batch::template join<OPEN>( edges[ac], rim[ac], -1., T );
                return;
            }
            meshFaces::Jump J;
            J.r = A[3]; J.w = B[3]; J.mask = 0;
            for (int j = 0; j < 3; ++j) { J.g[j] = A[j]; J.p[j] = 0.; J.d[j] = D[j]; }
            meshFaces::Cut<S, OPEN>::face( block, P, V, J, unweighted );
            rim[ab].open = rim[bc].open = rim[ac].open = true;                 // (what the other faces around its edges add up to does not vanish)
        };
        if ( B[3] == 0. ) cut( std::false_type() );
        else cut( std::true_type() );
    };

    // Each face with the jump across it: one opposite its tetrahedron's vertex 0 or 2 looks outward in the order given, one opposite
    // 1 or 3 inward (where the determinant is positive; the fields carry its sign)
    F const *const tets = fields<W>().data();
    size_t const cs[3] = { size_t( nc[1] ) * nc[2], size_t( nc[2] ), 1 };
    size_t cu = 0;
    for (int i = 0; i < nc[0]; ++i)
        for (int j = 0; j < nc[1]; ++j)
            for (int k = 0; k < nc[2]; ++k, ++cu)
            {
                size_t const o = ( size_t( i ) * np[1] + j ) * np[2] + k;
                F const *const T = tets + 6 * cu;
                // the six inside, on the cube's diagonal
                face( T[0], -1., &T[2], -1., o, 0, 3, 7 );
                face( T[1], -1., &T[4], -1., o, 0, 5, 7 );
                face( T[3], -1., &T[5], -1., o, 0, 6, 7 );
                face( T[0], 1., &T[1], 1., o, 0, 1, 7 );
                face( T[2], 1., &T[3], 1., o, 0, 2, 7 );
                face( T[4], 1., &T[5], 1., o, 0, 4, 7 );
                // the lower sides, with the neighbour's upper ones
                F const *N = i ? T - 6 * cs[0] : nullptr;
                face( T[3], -1., N, 1., o, 0, 2, 6 );
                face( T[5], -1., N ? N + 1 : N, 1., o, 0, 4, 6 );
                N = j ? T - 6 * cs[1] : nullptr;
                face( T[1], -1., N ? N + 2 : N, 1., o, 0, 1, 5 );
                face( T[4], -1., N ? N + 3 : N, 1., o, 0, 4, 5 );
                N = k ? T - 6 * cs[2] : nullptr;
                face( T[0], -1., N ? N + 4 : N, 1., o, 0, 1, 3 );
                face( T[2], -1., N ? N + 5 : N, 1., o, 0, 2, 3 );
                // the upper sides at the block's end
                if ( i + 1 == nc[0] ) { face( T[0], 1., nullptr, 0., o, 1, 3, 7 ); face( T[1], 1., nullptr, 0., o, 1, 5, 7 ); }
                if ( j + 1 == nc[1] ) { face( T[2], 1., nullptr, 0., o, 2, 3, 7 ); face( T[3], 1., nullptr, 0., o, 2, 6, 7 ); }
                if ( k + 1 == nc[2] ) { face( T[4], 1., nullptr, 0., o, 4, 5, 7 ); face( T[5], 1., nullptr, 0., o, 4, 6, 7 ); }
            }

    // the edges, each once for all the faces around it
    for (size_t p = 0; p < nPts; ++p)
        for (int d = 1; d < 8; ++d)
        {
            size_t const e = 7 * p + size_t( d - 1 ), q = p + size_t( corner[d] );
            if ( rim[e].ends != 0 ) batch.edge( x[p], x[q], v[p], v[q], edges[e], rim[e] );
        }
    batch.end();

    long long added = 0;
    double const vol = slab.cellVol;
    block.template flush<S>( [&](int const i, int const j, int k0, int k1, meshFaces::CellSums const *const sums, uint16_t const *)
    {
        // (a column of a block is a short run of cells far from the last one: the one after the next asked for ahead)
        size_t const later = size_t( i ) * size_t( n[1] ) + size_t( j ) + 2;
        if ( later < size_t( n[0] ) * size_t( n[1] ) )
        {
            int const X = place[0][later / size_t( n[1] )], Y = place[1][later % size_t( n[1] )], a = block.ends[2 * later], b = -block.ends[2 * later + 1];
            if ( X >= 0 && Y >= 0 && a <= b && place[2][a] >= 0 )
            {
                char const *const at = reinterpret_cast<char const*>( slab.sums + 2 * ( ( size_t( X ) * slab.ny + size_t( Y ) ) * slab.nz + size_t( place[2][a] ) ) );
                for (int l = 0; l <= b - a; l += 4) __builtin_prefetch( at + 16 * l, 1 );
            }
        }
        int const X = place[0][i], Y = place[1][j];
        if ( X < 0 || Y < 0 ) return;
        size_t const col = size_t( X ) * slab.ny + size_t( Y );
        int const *const lz = place[2];
        ColumnLocks::Guard const lock( locks, col );
        double *const to = slab.sums + 2 * col * slab.nz;
        for (int k = k0; k <= k1; ++k)
        {
            if ( lz[k] < 0 ) continue;
            size_t const z = size_t( lz[k] );
            to[2 * z] += sums[k].mass;
            to[2 * z + 1] += sums[k].volume * vol;
            if constexpr ( VEL ) for (int c = 0; c < 3; ++c) slab.velocity[3 * ( col * slab.nz + z ) + size_t( c )] += sums[k].velocity[c] * vol;
            if constexpr ( GRA )
                for (int a = 0; a < 3; ++a)
                    for (int c = 0; c < 3; ++c) slab.gradient[9 * ( col * slab.nz + z ) + size_t( 3 * c + a )] += block.slopes[size_t( k )].d[a][c] * ( vol / slab.dx[a] );
            ++added;
        }
    } );
    return added;
}

} // namespace latticeFaces
