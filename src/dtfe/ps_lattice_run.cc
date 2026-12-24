/* PS-DTFE on the particles' initial LATTICE instead of a Delaunay tessellation ('--ps-elements quadratic' or
   'lattice-linear'): curved phase-space cells and folds resolved inside them.

   Initial conditions made from a cubic lattice (N-GenIC and similar codes; NOT glass starts such as TNG's, whose
   z = 127 positions are a glass) give each particle a lattice site, so their neighbours are known without a
   tessellation. Each lattice cube of 2 x 2 x 2 spacings
   (one of 3 per axis when the side is odd) is one ELEMENT, its 27 (or up to 64) particles the nodes of a tensor-product
   Lagrange interpolant of the displacement and the velocity: 'quadratic' is Hahn & Angulo's (2016) tri-quadratic
   element on the particles we have, 'lattice-linear' the same lattice cut into straight tetrahedra (a check of this
   code path against the Delaunay one). An element is cut into m^3 sub-cubes per lattice cube ('--ps-subdivide m'), each
   into the 6 tetrahedra of its Kuhn (Freudenthal) split, and the grid gets the exact integrals of these straight
   sub-tetrahedra over its cells: a cell's mass is exact for this piecewise-straight approximation of the curved
   element, and converges to the curved element's as m grows.

   Two ways to those integrals. The density, the stream count, the velocity and its gradient come from the tetrahedra's
   FACES, each cut into the cells once for the two tetrahedra on it (exact_faces.h; groups of 2 x 2 x 4 elements at a time,
   so only the faces on a group's outside are cut twice): 3.8 times faster than the exact clip of the Delaunay path
   (exact_proj.h), which takes the tetrahedra one by one and stays for what needs every piece of them (the per-stream
   records, the dispersion, the caustics), for refined folds and for the few tetrahedra that are all but flat.

   Folds ('--ps-fold-levels L'): where the six sub-tetrahedra of a sub-cube disagree on the sign of their Jacobian, the
   sheet folds over inside it; that sub-cube is cut into 8 again, its new points from the curved element, up to L more
   times. A straight tetrahedron has a constant Jacobian, so a fold can only lie on a face between two of them; inside a
   curved element it lies where it is, and the refinement puts the faces there. A sub-tetrahedron's MASS is the
   lattice's mean density times its Lagrangian volume, whatever its Eulerian volume, so the density spike at the fold
   (integrable, ~1/sqrt(distance)) is never evaluated: the mass is placed by the clipped volumes, and the grid's total
   is the particles' total to rounding.

   Fields: 'density_a' (with '.a_streams', the volume-weighted stream count) and 'velocity_a' (volume-weighted over the
   streams, as the Delaunay path's): the cell sums are made in x slabs of the grid sized to LAMINA_LATTICE_SLAB_GB
   (default a quarter of the machine's memory, less when the particles and the grids leave less: ps_lattice_plan.h),
   every element that reaches a slab re-evaluated for it. The sums are doubles added atomically by the threads, so a
   rerun can differ at double rounding (the Delaunay path's fixed-point sums are order-free). Masses are uniform per
   lattice site ('--ps-vertex-mass' has nothing to correct here).

   The particles come from a list (the general reader), from the lattice an earlier run kept (ps_lattice_cache.h), or,
   with '--ps-lattice-ids', straight from the snapshot onto their sites (io/lattice_sites.cc): 24 bytes a site. */

#if NO_DIM==3

#include "../CGAL_triangulation/exact_proj.h"
#include "../CGAL_triangulation/exact_faces.h"
#include "../run_progress.h"
#include "../ps_lattice_cache.h"
#include "../ps_lattice_plan.h"

#include <array>
#include <atomic>
#include <mutex>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <omp.h>

namespace psLattice {

// a double added atomically (compare-and-swap on its bits)
inline void atomicAdd(double *p, double const v)
{
    uint64_t *const u = reinterpret_cast<uint64_t*>( p );
    uint64_t old = __atomic_load_n( u, __ATOMIC_RELAXED );
    while ( true )
    {
        double d;
        std::memcpy( &d, &old, 8 );
        d += v;
        uint64_t nw;
        std::memcpy( &nw, &d, 8 );
        if ( __atomic_compare_exchange_n( u, &old, nw, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED ) ) return;
    }
}

// 1-D Lagrange weights of the nodes 0..len at u (len = 1: linear, 2: quadratic, 3: cubic)
inline void lagrangeWeights(int const len, double const u, double *w)
{
    for (int j = 0; j <= len; ++j)
    {
        double num = 1., den = 1.;
        for (int k = 0; k <= len; ++k)
            if ( k != j ) { num *= ( u - k ); den *= double( j - k ); }
        w[j] = num / den;
    }
}

struct Run
{
    size_t n = 0;                 // lattice sites per side
    double L[3], box0[3], h[3];   // box, its origin, the lattice spacing
    double f0[3];                 // the lattice's offset in spacings: site i sits at box0 + (i + f0) h
    std::vector<double> disp;     // [site][3] displacement from the site (minimum image)
    std::vector<float>  pos;      // ... or the position as the snapshot stores it, 'unit' of its units per Mpc
    double unit = 1.;
    std::vector<float>  vel;      // [site][3]
    bool quadratic = true;        // curved elements (tri-quadratic, or tri-cubic with cubic)
    bool cubic = false;           // '--ps-elements cubic': elements of 3 x 3 x 3 spacings
    int  m = 2, foldLevels = 2;
    // elements per axis: their first node and length in spacings (2, one 3 on an odd side; 1 for lattice-linear)
    std::vector<int> eStart, eLen;
    // the grid
    size_t G[3];
    double g0[3], dx[3], cellVol = 1.;
    double tetMassUnit = 0.;      // mass of a lattice cube (one site's mass)
    // the output window (--grid-window; else the whole grid): cells [W0, W0 + WN) per axis of the G grid, wrapping
    long W0[3] = { 0, 0, 0 }, WN[3] = { 0, 0, 0 };
    // accumulation slab: window x layers [s0, s1)
    size_t s0 = 0, s1 = 0;
    double *den = nullptr, *wv = nullptr, *mv = nullptr;   // per cell: mass, volume, volume x velocity (3)
    // the other fields, per cell: volume x velocity gradient (9, 'gradient_a'); mass, mass x velocity (3) and mass x
    // velocity second moment (6) ('dispersion_a'); the orientations seen (bit 0 positive, 1 folded: '--ps-caustics')
    double *grad = nullptr, *dW = nullptr, *dM = nullptr, *dS = nullptr;
    uint32_t *caus = nullptr;
    // per-stream records (--ps-cell-streams K, 0 = off): the streams of each cell, at most K
    int streamCap = 0;

    // site s = (i, j, k): its particle's displacement along each axis (minimum image)
    inline void siteDisp(size_t const s, long const idx[3], double out[3]) const
    {
        if ( pos.empty() ) { for (int d = 0; d < 3; ++d) out[d] = disp[3*s + d]; return; }
        for (int d = 0; d < 3; ++d)
        {
            double const q = box0[d] + ( double( idx[d] ) + f0[d] ) * h[d];
            double dd = double( pos[3*s + d] ) / unit - q;
            dd -= L[d] * std::round( dd / L[d] );
            out[d] = dd;
        }
    }
};

// a piece of a cell from one lattice cube's sub-tetrahedra of one orientation: the unit the streams are built from
struct SRec
{
    uint32_t cell;      // in the slab
    uint32_t pad;
    uint64_t key;       // the sub-cube's index on the (n m)^3 sub-lattice << 1 | (Jacobian > 0)
    float mass, vol, mv[3];   // its mass and volume in the cell, mass x velocity
};

// a point of a sub-cube: Eulerian position and velocity
struct Pt { double x[3], v[3]; };

// one thread's state: counters, and (per-stream) the records of the element being cut and of the slab
struct Sink
{
    long long nTets = 0, nRefined = 0, nFlat = 0, nPieces = 0, nOneCell = 0, nDone = 0;
    uint64_t key = 0;                 // the current sub-cube's index (<< 1), the orientation bit added per tet
    std::vector<SRec> elem, slab;
    // the shared faces' route: the block's cells, its points in cells from its corner, its tetrahedra's coefficients
    std::vector<Pt> pts;
    exactFaces::Block block;
    std::vector<exactFaces::Point> pt;
    std::vector<exactFaces::Coef> coef;
};

// the site of an unwrapped node, its wrapped indices into 'idx'
inline size_t site(Run const &R, long const i, long const j, long const k, long idx[3])
{
    long const n = long(R.n);
    idx[0] = i % n; if ( idx[0] < 0 ) idx[0] += n;
    idx[1] = j % n; if ( idx[1] < 0 ) idx[1] += n;
    idx[2] = k % n; if ( idx[2] < 0 ) idx[2] += n;
    return ( size_t(idx[0]) * R.n + size_t(idx[1]) ) * R.n + size_t(idx[2]);
}

// memory of the slab's sums: from the C allocator, zeroed as it is first touched, and never a '--scratch-dir' file
// (the full grids', which the slabs are there to fill)
template <typename T>
struct SlabArray
{
    T *p = nullptr;
    explicit SlabArray(size_t const n)
    {
        if ( n == 0 ) return;
        p = static_cast<T*>( std::calloc( n, sizeof(T) ) );
        if ( !p ) throwError( "No memory for the lattice run's slab (", double( n * sizeof(T) ) / 1e9, " GB). A thinner one: "
                              "LAMINA_LATTICE_SLAB_GB." );
    }
    ~SlabArray() { std::free( p ); }
    SlabArray(SlabArray const &) = delete;
    SlabArray &operator=(SlabArray const &) = delete;
    T *data() const { return p; }
    T &operator[](size_t const i) const { return p[i]; }
    void clear(size_t const n) const   // the first n back to zero, over the threads
    {
        size_t const piece = size_t(1) << 20;
        #pragma omp parallel for schedule(static)
        for (long c = 0; c < long( ( n + piece - 1 ) / piece ); ++c)
            std::memset( static_cast<void*>( p + size_t(c) * piece ), 0, std::min( piece, n - size_t(c) * piece ) * sizeof(T) );
    }
};

// one element: its nodes' Lagrangian origin (in spacings, unwrapped), lengths, and node values [a][b][c][6]
struct Element
{
    long o[3];
    int  len[3];
    double node[4][4][4][6];
    // the interpolant at local coordinates u (in spacings, 0..len): Lagrangian position q (in spacings, unwrapped),
    // Eulerian position x and velocity v
    inline void eval(Run const &R, double const u[3], double x[3], double v[3]) const
    {
        double w[3][4];
        for (int d = 0; d < 3; ++d) lagrangeWeights( len[d], u[d], w[d] );
        double s[6] = { 0., 0., 0., 0., 0., 0. };
        for (int a = 0; a <= len[0]; ++a)
            for (int b = 0; b <= len[1]; ++b)
            {
                double const wab = w[0][a] * w[1][b];
                for (int c = 0; c <= len[2]; ++c)
                {
                    double const ww = wab * w[2][c];
                    double const *nd = node[a][b][c];
                    for (int q = 0; q < 6; ++q) s[q] += ww * nd[q];
                }
            }
        for (int d = 0; d < 3; ++d)
        {
            x[d] = R.box0[d] + ( double(o[d]) + u[d] + R.f0[d] ) * R.h[d] + s[d];
            v[d] = s[3+d];
        }
    }
};

// the 6 Kuhn tetrahedra of a cube, as corner bit masks (bit d = +1 along axis d), and their Lagrangian orientation
static int const KUHN[6][4] = { {0, 1, 3, 7}, {0, 1, 5, 7}, {0, 2, 3, 7}, {0, 2, 6, 7}, {0, 4, 5, 7}, {0, 4, 6, 7} };

inline double det3(double const a[3], double const b[3], double const c[3])
{
    return a[0] * ( b[1]*c[2] - b[2]*c[1] ) - a[1] * ( b[0]*c[2] - b[2]*c[0] ) + a[2] * ( b[0]*c[1] - b[1]*c[0] );
}

// the Lagrangian orientation sign of each Kuhn tetrahedron (a unit cube's corners), computed once
inline std::array<int,6> kuhnLagSign()
{
    std::array<int,6> s{};
    for (int t = 0; t < 6; ++t)
    {
        double e[3][3];
        for (int v = 1; v <= 3; ++v)
            for (int d = 0; d < 3; ++d)
                e[v-1][d] = double( ( KUHN[t][v] >> d ) & 1 ) - double( ( KUHN[t][0] >> d ) & 1 );
        s[t] = det3( e[0], e[1], e[2] ) > 0. ? 1 : -1;
    }
    return s;
}

// The clip finds a tetrahedron's volume to some 1e-16 / (width x height), in cells (or in its lengths, if it is longer than a
// cell). One with less than kThin for that product, or lower than kFlat, is made wider and higher, or its mass would drown in
// the rounding: a flat one by some kFlat, one pressed into a line or a point by up to kLine
double const kThin = 1e-8, kFlat = 1e-7, kLine = 1e-4;

// one straight sub-tetrahedron into the window's sums
inline void depositTet(Run &R, Sink &K, Pt const *P[4], double const mass, int const lagSign)
{
    double e[3][3];
    for (int v = 1; v <= 3; ++v)
        for (int d = 0; d < 3; ++d) e[v-1][d] = P[v]->x[d] - P[0]->x[d];
    double const det = det3( e[0], e[1], e[2] );
    ++K.nTets;
    double L2 = 0.;
    int longest = 0;                                 // its longest edge from vertex 0
    for (int v = 0; v < 3; ++v)
    {
        double const l2 = e[v][0]*e[v][0] + e[v][1]*e[v][1] + e[v][2]*e[v][2];
        if ( l2 > L2 ) { L2 = l2; longest = v; }
    }
    double const L = std::sqrt( L2 );
    bool const flat = std::fabs( det ) <= 1e-9 * L2 * L;           // (its velocity gradient means nothing)
    double const unit = std::max( L, std::max( R.dx[0], std::max( R.dx[1], R.dx[2] ) ) ), least = kLine * unit;
    double det1 = det;
    if ( !( std::fabs( det ) >= kFlat * unit * unit * L ) || !( L > 0. ) )
    {
        if ( !( L >= least ) )                       // all but a point: whole into its first vertex's cell
            for (int d = 0; d < 3; ++d)
            {
                double const at = ( P[0]->x[d] - R.g0[d] ) / R.dx[d];
                for (int v = 0; v < 3; ++v) e[v][d] = 0.;
                e[d][d] = ( at - std::floor( at ) < 0.5 ? kLine : -kLine ) * R.dx[d];
            }
        else
        {
            // the longest edge and the vertex farthest from its line: the base
            double const *const u = e[longest];
            double off[3][3], far2 = -1.;
            int b = 0;
            for (int v = 0; v < 3; ++v)
            {
                if ( v == longest ) continue;
                double const t = ( e[v][0]*u[0] + e[v][1]*u[1] + e[v][2]*u[2] ) / L2;
                for (int d = 0; d < 3; ++d) off[v][d] = e[v][d] - t * u[d];
                double const o2 = off[v][0]*off[v][0] + off[v][1]*off[v][1] + off[v][2]*off[v][2];
                if ( o2 > far2 ) { far2 = o2; b = v; }
            }
            double wide = std::sqrt( far2 );
            if ( wide < least )
            {   // pressed into a line: that vertex away from it, on the side where it is (any side, where that is but rounding)
                double w[3] = { off[b][0], off[b][1], off[b][2] }, w2 = far2;
                if ( !( wide > 1e-6 * least ) )
                {
                    int ax = 0;
                    for (int d = 1; d < 3; ++d) if ( std::fabs( u[d] ) < std::fabs( u[ax] ) ) ax = d;
                    w2 = 0.;
                    for (int d = 0; d < 3; ++d) { w[d] = ( d == ax ? 1. : 0. ) - u[ax] * u[d] / L2; w2 += w[d] * w[d]; }
                }
                for (int d = 0; d < 3; ++d) e[b][d] += least / std::sqrt( w2 ) * w[d] - off[b][d];
                wide = least;
            }
            // the last vertex away from the base's plane, as far as it takes
            int const c = 3 - longest - b;
            double nrm[3] = { u[1]*e[b][2] - u[2]*e[b][1], u[2]*e[b][0] - u[0]*e[b][2], u[0]*e[b][1] - u[1]*e[b][0] };
            double const area = std::sqrt( nrm[0]*nrm[0] + nrm[1]*nrm[1] + nrm[2]*nrm[2] );
            for (int d = 0; d < 3; ++d) nrm[d] /= area;
            double const high = e[c][0]*nrm[0] + e[c][1]*nrm[1] + e[c][2]*nrm[2], want = unit * std::max( kThin * unit / wide, kFlat );
            if ( std::fabs( high ) < want )
                for (int d = 0; d < 3; ++d) e[c][d] += ( ( high < 0. ? -want : want ) - high ) * nrm[d];
        }
        det1 = det3( e[0], e[1], e[2] );
        K.nFlat += det1 != det;
    }
    // the frame: vertex 0; positively oriented for the sweep (1 and 2 swapped when the tet is folded)
    int ord[4] = { 0, 1, 2, 3 };
    if ( det1 < 0. ) { ord[1] = 2; ord[2] = 1; }
    double p[4][3] = { { 0., 0., 0. } };
    for (int v = 1; v < 4; ++v)
        for (int d = 0; d < 3; ++d) p[v][d] = e[ord[v]-1][d];
    double const absDet = std::fabs( det1 );
    double const vol = absDet / 6.;
    // edge matrix rows in the sweep frame and its inverse (barycentric weights of a piece's centroid)
    double Er[3][3];
    for (int v = 1; v <= 3; ++v) for (int d = 0; d < 3; ++d) Er[v-1][d] = p[v][d] - p[0][d];
    double inv[3][3];
    {
        double const a = Er[0][0], b = Er[0][1], c = Er[0][2], dd = Er[1][0], ee = Er[1][1], ff = Er[1][2], gg = Er[2][0], hh = Er[2][1], ii = Er[2][2];
        double const D = a*(ee*ii - ff*hh) - b*(dd*ii - ff*gg) + c*(dd*hh - ee*gg);
        inv[0][0] = (ee*ii - ff*hh)/D; inv[0][1] = (c*hh - b*ii)/D; inv[0][2] = (b*ff - c*ee)/D;
        inv[1][0] = (ff*gg - dd*ii)/D; inv[1][1] = (a*ii - c*gg)/D; inv[1][2] = (c*dd - a*ff)/D;
        inv[2][0] = (dd*hh - ee*gg)/D; inv[2][1] = (b*gg - a*hh)/D; inv[2][2] = (a*ee - b*dd)/D;
    }
    double xo[3];
    for (int d = 0; d < 3; ++d) xo[d] = P[0]->x[d];
    // the cell window of its bounding box (raw indices; x limited to the slab's images)
    double mn[3], mx[3];
    for (int d = 0; d < 3; ++d)
    {
        mn[d] = mx[d] = p[0][d];
        for (int v = 1; v < 4; ++v) { mn[d] = std::min( mn[d], p[v][d] ); mx[d] = std::max( mx[d], p[v][d] ); }
    }
    int cLo[3], cHi[3];
    for (int d = 0; d < 3; ++d)
    {
        cLo[d] = int( std::floor( ( xo[d] + mn[d] - R.g0[d] ) / R.dx[d] ) );
        cHi[d] = int( std::floor( ( xo[d] + mx[d] - R.g0[d] ) / R.dx[d] ) ) + 1;
    }
    long const Gx = long(R.G[0]);
    auto edge = [&](int const d, int const raw) -> double { return R.g0[d] + raw * R.dx[d] - xo[d]; };
    auto local = [&](int const d, int const raw) -> long
    {   // the cell's place in the window (x: in the slab), or -1
        long const n = long(R.G[d]);
        long w = ( raw - R.W0[d] ) % n; if ( w < 0 ) w += n;
        if ( w >= R.WN[d] ) return -1;
        if ( d == 0 )
        {
            if ( w < long(R.s0) || w >= long(R.s1) ) return -1;
            return w - long(R.s0);
        }
        return w;
    };
    double const massPerVol = mass / vol;
    bool const streams = R.streamCap > 0;
    uint64_t const key = K.key | uint64_t( det * lagSign > 0. ? 1 : 0 );
    size_t const ny = size_t( R.WN[1] ), nz = size_t( R.WN[2] );
    // the tetrahedron's velocity gradient G[i][j] = d v_j / d x_i (constant on it): inv (rows: barycentric weights of
    // a point's offset) times the vertices' velocity differences
    double G[3][3] = { { 0., 0., 0. }, { 0., 0., 0. }, { 0., 0., 0. } };
    if ( ( R.grad || R.dS ) && !flat )   // (a thickened flat one: none, its true shape has no volume)
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                for (int k = 1; k <= 3; ++k) G[i][j] += inv[i][k-1] * ( P[ord[k]]->v[j] - P[ord[0]]->v[j] );
    uint32_t const orient = det * lagSign > 0. ? 1u : 2u;
    // one piece into the sums: its cell, volume, mean velocity and (dispersion) its position covariance
    auto add = [&](size_t const c, double const pv, double const *vb, double const (*cov)[3])
    {
        ++K.nPieces;
        atomicAdd( R.den + c, pv * massPerVol );
        atomicAdd( R.wv + c, pv );
        if ( R.mv ) for (int j = 0; j < 3; ++j) atomicAdd( R.mv + 3*c + j, pv * vb[j] );
        if ( R.grad ) for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) atomicAdd( R.grad + 9*c + 3*j + i, pv * G[i][j] );
        if ( R.dS )
        {   // the piece's mass times its velocity's second moment: the mean's square and G^T cov G (the linear profile's spread)
            double const pm = pv * massPerVol;
            atomicAdd( R.dW + c, pm );
            for (int j = 0; j < 3; ++j) atomicAdd( R.dM + 3*c + j, pm * vb[j] );
            int q = 0;
            for (int a = 0; a < 3; ++a)
                for (int b = a; b < 3; ++b, ++q)
                {
                    double gcg = 0.;
                    for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) gcg += G[i][a] * cov[i][k] * G[k][b];
                    atomicAdd( R.dS + 6*c + q, pm * ( vb[a] * vb[b] + gcg ) );
                }
        }
        if ( R.caus ) __atomic_fetch_or( R.caus + c, orient, __ATOMIC_RELAXED );
        if ( streams )
        {
            double const pm = pv * massPerVol;
            K.elem.push_back( SRec{ uint32_t( c ), 0u, key, float( pm ), float( pv ),
                                    { float( pm * vb[0] ), float( pm * vb[1] ), float( pm * vb[2] ) } } );
        }
    };
    if ( cHi[0] - cLo[0] == 1 && cHi[1] - cLo[1] == 1 && cHi[2] - cLo[2] == 1 )
    {   // within one cell (most of a halo core's at a fine cut): the whole tetrahedron is its piece, its mean velocity
        // the vertices' mean (the clip would find the same to rounding)
        long const l0 = local( 0, cLo[0] ), l1 = local( 1, cLo[1] ), l2 = local( 2, cLo[2] );
        if ( l0 < 0 || l1 < 0 || l2 < 0 ) return;
        ++K.nOneCell;
        size_t const c = ( size_t( l0 ) * ny + size_t( l1 ) ) * nz + size_t( l2 );
        double vb[3];
        for (int j = 0; j < 3; ++j) vb[j] = 0.25 * ( P[0]->v[j] + P[1]->v[j] + P[2]->v[j] + P[3]->v[j] );
        double cov[3][3] = { { 0., 0., 0. }, { 0., 0., 0. }, { 0., 0., 0. } };
        if ( R.dS )
        {   // a tetrahedron's: (sum p p^T + (sum p)(sum p)^T) / 20 less the centroid's square
            double sp[3] = { 0., 0., 0. };
            for (int v = 0; v < 4; ++v) for (int d = 0; d < 3; ++d) sp[d] += p[v][d];
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                {
                    double pp = 0.;
                    for (int v = 0; v < 4; ++v) pp += p[v][a] * p[v][b];
                    cov[a][b] = ( pp + sp[a] * sp[b] ) / 20. - sp[a] * sp[b] / 16.;
                }
        }
        add( c, vol, vb, cov );
        return;
    }
    // which raw x ranges of the bbox fall in the slab (periodic images)
    long const x0 = R.W0[0] + long(R.s0), x1 = R.W0[0] + long(R.s1);   // the slab's raw x cells (one image)
    long const kLo = ( cLo[0] - x1 ) / Gx - 1, kHi = ( cHi[0] - x0 ) / Gx + 1;
    for (long k = kLo; k <= kHi; ++k)
    {
        long const a = std::max<long>( cLo[0], x0 + k * Gx ), b = std::min<long>( cHi[0], x1 + k * Gx );
        if ( a >= b ) continue;
        int lo[3] = { int(a), cLo[1], cLo[2] }, hi[3] = { int(b), cHi[1], cHi[2] };
        auto visit = [&](int const *, long const *loc, double const *mom)
            {
                double const pv = mom[0];
                if ( !( pv > 0. ) ) return;
                size_t const c = ( size_t(loc[0]) * ny + size_t(loc[1]) ) * nz + size_t(loc[2]);
                // the piece's mean velocity: the linear profile at its centroid (barycentric weights, clamped)
                double const cx = mom[1] / pv - p[0][0], cy = mom[2] / pv - p[0][1], cz = mom[3] / pv - p[0][2];
                double lam[4];
                lam[1] = cx * inv[0][0] + cy * inv[1][0] + cz * inv[2][0];
                lam[2] = cx * inv[0][1] + cy * inv[1][1] + cz * inv[2][1];
                lam[3] = cx * inv[0][2] + cy * inv[1][2] + cz * inv[2][2];
                lam[0] = 1. - lam[1] - lam[2] - lam[3];
                double sum = 0.;
                for (int v = 0; v < 4; ++v) { lam[v] = std::min( 1., std::max( 0., lam[v] ) ); sum += lam[v]; }
                if ( !( sum > 0. ) ) { lam[0] = 1.; sum = 1.; }
                double vb[3];
                for (int j = 0; j < 3; ++j)
                {
                    vb[j] = 0.;
                    for (int v = 0; v < 4; ++v) vb[j] += lam[v] * P[ord[v]]->v[j];
                    vb[j] /= sum;
                }
                double cov[3][3] = { { 0., 0., 0. }, { 0., 0., 0. }, { 0., 0., 0. } };
                if ( R.dS )
                {   // the piece's position covariance from its order-2 moments (xx xy xz yy yz zz)
                    double const cen[3] = { mom[1] / pv, mom[2] / pv, mom[3] / pv };
                    int q = 4;
                    for (int a = 0; a < 3; ++a)
                        for (int b = a; b < 3; ++b, ++q) cov[a][b] = cov[b][a] = mom[q] / pv - cen[a] * cen[b];
                }
                add( c, pv, vb, cov );
            };
        if ( R.dS ) exactProj::sweepMoments<2>( p, lo, hi, edge, local, visit );
        else exactProj::sweepMoments<1>( p, lo, hi, edge, local, visit );
    }
}

// a sub-cube of an element, its 8 corners given, local origin u0 and size du (in spacings): its 6 Kuhn tetrahedra,
// or (a fold inside, levels left) its 8 halves
void subCube(Run &R, Sink &K, Element const &E, Pt const *C[8], double const u0[3], double const du, int const level,
             std::array<int,6> const &lagSign)
{
    if ( level < R.foldLevels )
    {
        int pos = 0, neg = 0;
        for (int t = 0; t < 6; ++t)
        {
            double e[3][3];
            for (int v = 1; v <= 3; ++v)
                for (int d = 0; d < 3; ++d) e[v-1][d] = C[KUHN[t][v]]->x[d] - C[KUHN[t][0]]->x[d];
            double const dj = det3( e[0], e[1], e[2] ) * lagSign[t];
            if ( dj > 0. ) ++pos; else ++neg;
        }
        if ( pos > 0 && neg > 0 )
        {
            ++K.nRefined;
            Pt Q[3][3][3];
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                    for (int c = 0; c < 3; ++c)
                    {
                        if ( ( a % 2 == 0 ) && ( b % 2 == 0 ) && ( c % 2 == 0 ) )
                        {   // a corner: the parent's point, as is (neighbouring sub-cubes share it bit for bit)
                            Q[a][b][c] = *C[ ( a / 2 ) | ( ( b / 2 ) << 1 ) | ( ( c / 2 ) << 2 ) ];
                            continue;
                        }
                        double const u[3] = { u0[0] + 0.5 * du * a, u0[1] + 0.5 * du * b, u0[2] + 0.5 * du * c };
                        E.eval( R, u, Q[a][b][c].x, Q[a][b][c].v );
                    }
            for (int a = 0; a < 2; ++a)
                for (int b = 0; b < 2; ++b)
                    for (int c = 0; c < 2; ++c)
                    {
                        Pt const *Kc[8];
                        for (int q = 0; q < 8; ++q) Kc[q] = &Q[a + ( q & 1 )][b + ( ( q >> 1 ) & 1 )][c + ( ( q >> 2 ) & 1 )];
                        double const u1[3] = { u0[0] + 0.5 * du * a, u0[1] + 0.5 * du * b, u0[2] + 0.5 * du * c };
                        subCube( R, K, E, Kc, u1, 0.5 * du, level + 1, lagSign );
                    }
            return;
        }
    }
    double const mass = R.tetMassUnit * du * du * du / 6.;   // the lattice's density times the Lagrangian volume
    if ( R.streamCap > 0 )
    {   // the level-0 sub-cube this one lies in, on the (n m)^3 sub-lattice (its centre's: a fold's halves share it)
        uint64_t const nm = uint64_t( R.n ) * uint64_t( R.m );
        uint64_t ix[3];
        for (int d = 0; d < 3; ++d)
        {
            long v = ( E.o[d] * long( R.m ) + long( std::floor( ( u0[d] + 0.5 * du ) * R.m ) ) ) % long( nm );
            if ( v < 0 ) v += long( nm );
            ix[d] = uint64_t( v );
        }
        K.key = ( ( ix[0] * nm + ix[1] ) * nm + ix[2] ) << 1;
    }
    for (int t = 0; t < 6; ++t)
    {
        Pt const *P[4] = { C[KUHN[t][0]], C[KUHN[t][1]], C[KUHN[t][2]], C[KUHN[t][3]] };
        depositTet( R, K, P, mass, lagSign[t] );
    }
}

// A box of sub-cubes (a[d] .. b[d] - 1 of the points' sub-lattice, strides s1, s2) into the window, each face cut once
// (exact_faces.h). It is halved until its cells and its sub-cubes fit the scratch (at most 8 and 3 MB a thread); a single
// sub-cube with too many cells goes tetrahedron by tetrahedron
double const kBlockCells = 32768., kBlockCubes = 4096.;

template <exactFaces::Sums S>
void cubes(Run &R, Sink &K, Pt const *pts, int const s1, int const s2, int const a[3], int const b[3], double const mass,
           std::array<int,6> const &lagSign)
{
    using namespace exactFaces;
    int const np[3] = { b[0] - a[0] + 1, b[1] - a[1] + 1, b[2] - a[2] + 1 }, nc[3] = { np[0] - 1, np[1] - 1, np[2] - 1 };
    double const nSub = double( nc[0] ) * nc[1] * nc[2];
    auto halve = [&]()
    {
        int d = 0;
        for (int e = 1; e < 3; ++e) if ( nc[e] > nc[d] ) d = e;
        int m0[3] = { a[0], a[1], a[2] }, m1[3] = { b[0], b[1], b[2] };
        m1[d] = m0[d] = a[d] + nc[d] / 2;
        cubes<S>( R, K, pts, s1, s2, a, m1, mass, lagSign );
        cubes<S>( R, K, pts, s1, s2, m0, b, mass, lagSign );
    };
    if ( nSub > kBlockCubes ) { halve(); return; }
    size_t const nPts = size_t( np[0] ) * np[1] * np[2];
    if ( K.pt.size() < nPts ) K.pt.resize( nPts );
    Point *const q = K.pt.data();
    double mn[3] = { 1e300, 1e300, 1e300 }, mx[3] = { -1e300, -1e300, -1e300 };
    size_t at = 0;
    for (int i = 0; i < np[0]; ++i)
        for (int j = 0; j < np[1]; ++j)
            for (int k = 0; k < np[2]; ++k, ++at)
            {
                Pt const &P = pts[ ( size_t( a[0] + i ) * s1 + ( a[1] + j ) ) * s2 + ( a[2] + k ) ];
                for (int d = 0; d < 3; ++d)
                {
                    double const x = ( P.x[d] - R.g0[d] ) / R.dx[d];
                    q[at].x[d] = x; q[at].v[d] = P.v[d];
                    mn[d] = std::min( mn[d], x ); mx[d] = std::max( mx[d], x );
                }
            }
    long lo[3];
    int n[3];
    for (int d = 0; d < 3; ++d)
    {   // (the last cell from the shifted coordinate, as the points' below: x - lo may round up onto the next plane)
        lo[d] = long( std::floor( mn[d] ) );
        n[d] = int( mx[d] - double( lo[d] ) ) + 1;
    }
    if ( double( n[0] ) * n[1] * n[2] > kBlockCells )
    {
        if ( nSub > 1. ) halve();
        else
        {
            Pt const *C[8];
            for (int c = 0; c < 8; ++c)
                C[c] = &pts[ ( size_t( a[0] + ( c & 1 ) ) * s1 + ( a[1] + ( ( c >> 1 ) & 1 ) ) ) * s2 + ( a[2] + ( ( c >> 2 ) & 1 ) ) ];
            for (int t = 0; t < 6; ++t)
            {
                Pt const *P[4] = { C[KUHN[t][0]], C[KUHN[t][1]], C[KUHN[t][2]], C[KUHN[t][3]] };
                depositTet( R, K, P, mass, lagSign[t] );
            }
        }
        return;
    }
    Block &B = K.block;
    B.shape( n[0], n[1], n[2], S );
    auto place = [&](int const d, long const raw) -> int
    {
        long const g = long( R.G[d] );
        long w = ( raw - R.W0[d] ) % g; if ( w < 0 ) w += g;
        if ( w >= R.WN[d] ) return -1;
        if ( d == 0 ) return w < long( R.s0 ) || w >= long( R.s1 ) ? -1 : int( w - long( R.s0 ) );
        return int( w );
    };
    bool any[3] = { false, false, false };
    for (int i = 0; i < n[0]; ++i) any[0] |= ( B.li[i] = place( 0, lo[0] + i ) ) >= 0;
    for (int j = 0; j < n[1]; ++j) any[1] |= ( B.lj[j] = place( 1, lo[1] + j ) ) >= 0;
    B.kBot = n[2]; B.kTop = -1;
    for (int k = 0; k < n[2]; ++k)
        if ( ( B.lk[k] = place( 2, lo[2] + k ) ) >= 0 ) { any[2] = true; B.kBot = std::min( B.kBot, k ); B.kTop = k; }
    bool const inside = any[0] && any[1] && any[2];
    if ( !inside )
    {   // (depositTet moves the vertices of a tetrahedron without a thickness, perhaps over a plane into the window)
        double unit = std::max( R.dx[0], std::max( R.dx[1], R.dx[2] ) );
        for (int d = 0; d < 3; ++d) unit = std::max( unit, ( mx[d] - mn[d] ) * R.dx[d] );
        for (int d = 0; d < 3; ++d)
        {
            double const by = 2. * kLine * unit / R.dx[d];
            if ( !any[d] && place( d, long( std::floor( mn[d] - by ) ) ) < 0 && place( d, long( std::floor( mx[d] + by ) ) ) < 0 ) return;
        }
    }
    for (size_t p = 0; p < nPts; ++p)
        for (int d = 0; d < 3; ++d) { q[p].x[d] -= double( lo[d] ); q[p].c[d] = int( q[p].x[d] ); }
    // the tetrahedra: their coefficients (0 for those thinner than a millionth of their length or of a cell, and for all that
    // depositTet makes thicker: they go one by one)
    double const dxMax = std::max( R.dx[0], std::max( R.dx[1], R.dx[2] ) ), thin = kFlat * dxMax * dxMax * dxMax / R.cellVol;
    int const p1 = np[1] * np[2], p2 = np[2];
    int const corner[8] = { 0, p1, p2, p1 + p2, 1, p1 + 1, p2 + 1, p1 + p2 + 1 };
    size_t const nCubes = size_t( nc[0] ) * nc[1] * nc[2];
    if ( K.coef.size() < 6 * nCubes ) K.coef.resize( 6 * nCubes );
    Coef *const Q = K.coef.data();
    size_t cu = 0;
    for (int i = 0; i < nc[0]; ++i)
        for (int j = 0; j < nc[1]; ++j)
            for (int k = 0; k < nc[2]; ++k, ++cu)
            {
                Point const *const o = q + ( size_t(i) * np[1] + j ) * np[2] + k;
                for (int t = 0; t < 6; ++t)
                {
                    Point const *V[4];
                    for (int v = 0; v < 4; ++v) V[v] = o + corner[ KUHN[t][v] ];
                    double e[3][3], w[3][3];
                    for (int v = 0; v < 3; ++v)
                        for (int d = 0; d < 3; ++d) { e[v][d] = V[v+1]->x[d] - V[0]->x[d]; w[v][d] = V[v+1]->v[d] - V[0]->v[d]; }
                    double const X[3][3] = {
                        { e[1][1]*e[2][2] - e[1][2]*e[2][1], e[1][2]*e[2][0] - e[1][0]*e[2][2], e[1][0]*e[2][1] - e[1][1]*e[2][0] },
                        { e[2][1]*e[0][2] - e[2][2]*e[0][1], e[2][2]*e[0][0] - e[2][0]*e[0][2], e[2][0]*e[0][1] - e[2][1]*e[0][0] },
                        { e[0][1]*e[1][2] - e[0][2]*e[1][1], e[0][2]*e[1][0] - e[0][0]*e[1][2], e[0][0]*e[1][1] - e[0][1]*e[1][0] } };
                    double const det = e[0][0] * X[0][0] + e[0][1] * X[0][1] + e[0][2] * X[0][2];
                    double L2 = 0.;
                    for (int v = 0; v < 3; ++v) L2 = std::max( L2, e[v][0]*e[v][0] + e[v][1]*e[v][1] + e[v][2]*e[v][2] );
                    double *const c = Q[6*cu + t].q;
                    double const L = std::sqrt( L2 ), L1 = std::max( 1., L );
                    if ( !( std::fabs( det ) > L * L1 * std::max( 1e-6 * L, thin * L1 ) ) )
                    {
                        for (int z = 0; z < NQ; ++z) c[z] = 0.;
                        Pt const *const O = &pts[ ( size_t( a[0] + i ) * s1 + ( a[1] + j ) ) * s2 + ( a[2] + k ) ];
                        Pt const *P[4];
                        for (int v = 0; v < 4; ++v)
                        {
                            int const m = KUHN[t][v];
                            P[v] = O + ( size_t( m & 1 ) * s1 + ( ( m >> 1 ) & 1 ) ) * s2 + ( ( m >> 2 ) & 1 );
                        }
                        depositTet( R, K, P, mass, lagSign[t] );
                        continue;
                    }
                    ++K.nTets;
                    double const sg = det > 0. ? 1. : -1., f = 1. / std::fabs( det );
                    c[0] = 6. * mass / det; c[1] = sg;
                    if ( S == SUM_DENSITY ) continue;
                    for (int d = 0; d < 3; ++d)
                        for (int v = 0; v < 3; ++v) c[5 + 3*d + v] = ( X[0][d] * w[0][v] + X[1][d] * w[1][v] + X[2][d] * w[2][v] ) * f;
                    for (int v = 0; v < 3; ++v)
                        c[2+v] = sg * V[0]->v[v] - V[0]->x[0] * c[5+v] - V[0]->x[1] * c[8+v] - V[0]->x[2] * c[11+v];
                }
            }
    if ( !inside ) return;
    // the faces, each with the coefficients' jump across it: a face opposite its tetrahedron's vertex 0 or 2 looks outward in
    // the order given, one opposite 1 or 3 inward (where the determinant is positive; the coefficients carry its sign)
    auto one = [&](Coef const &p, double const s, Coef const &r, double const u, Point const &A, Point const &Bp, Point const &Cp)
    {
        double const w = s * p.q[1] + u * r.q[1];
        if ( w == 0. && p.q[1] == 0. ) return;                // (both went one by one)
        double G[9];
        if ( S == SUM_GRADIENT ) for (int z = 0; z < 9; ++z) G[z] = s * p.q[5+z] + u * r.q[5+z];
        if ( w == 0. )
        {   // between two tetrahedra of one stream
            double C[4] = { s * p.q[0] + u * r.q[0] };
            if ( S != SUM_DENSITY ) for (int z = 0; z < 3; ++z) C[1+z] = s * p.q[11+z] + u * r.q[11+z];
            face<S, true>( B, A, Bp, Cp, C, G );
            return;
        }
        double C[NQ];
        for (int z = 0; z < ( S == SUM_DENSITY ? 2 : int( NQ ) ); ++z) C[z] = s * p.q[z] + u * r.q[z];
        face<S, false>( B, A, Bp, Cp, C, G );
    };
    static Coef const none = {};
    int const cs[3] = { nc[1] * nc[2], nc[2], 1 };
    cu = 0;
    for (int i = 0; i < nc[0]; ++i)
        for (int j = 0; j < nc[1]; ++j)
            for (int k = 0; k < nc[2]; ++k, ++cu)
            {
                Point const *const o = q + ( size_t(i) * np[1] + j ) * np[2] + k;
                Point const *V[8];
                for (int c = 0; c < 8; ++c) V[c] = o + corner[c];
                Coef const *const T = Q + 6*cu;
                // the six inside, on the cube's diagonal
                one( T[0], -1., T[2], -1., *V[0], *V[3], *V[7] );
                one( T[1], -1., T[4], -1., *V[0], *V[5], *V[7] );
                one( T[3], -1., T[5], -1., *V[0], *V[6], *V[7] );
                one( T[0], 1., T[1], 1., *V[0], *V[1], *V[7] );
                one( T[2], 1., T[3], 1., *V[0], *V[2], *V[7] );
                one( T[4], 1., T[5], 1., *V[0], *V[4], *V[7] );
                // the lower sides, with the neighbour's upper ones
                Coef const *N = i ? T - 6*cs[0] : nullptr;
                one( T[3], -1., N ? N[0] : none, 1., *V[0], *V[2], *V[6] );
                one( T[5], -1., N ? N[1] : none, 1., *V[0], *V[4], *V[6] );
                N = j ? T - 6*cs[1] : nullptr;
                one( T[1], -1., N ? N[2] : none, 1., *V[0], *V[1], *V[5] );
                one( T[4], -1., N ? N[3] : none, 1., *V[0], *V[4], *V[5] );
                N = k ? T - 6*cs[2] : nullptr;
                one( T[0], -1., N ? N[4] : none, 1., *V[0], *V[1], *V[3] );
                one( T[2], -1., N ? N[5] : none, 1., *V[0], *V[2], *V[3] );
                // the upper sides at the box's end
                if ( i + 1 == nc[0] ) { one( T[0], 1., none, 0., *V[1], *V[3], *V[7] ); one( T[1], 1., none, 0., *V[1], *V[5], *V[7] ); }
                if ( j + 1 == nc[1] ) { one( T[2], 1., none, 0., *V[2], *V[3], *V[7] ); one( T[3], 1., none, 0., *V[2], *V[6], *V[7] ); }
                if ( k + 1 == nc[2] ) { one( T[4], 1., none, 0., *V[4], *V[5], *V[7] ); one( T[5], 1., none, 0., *V[4], *V[6], *V[7] ); }
            }
    size_t const ny = size_t( R.WN[1] ), nz = size_t( R.WN[2] );
    flush<S>( B, [&](int const x, int const y, int const z, double const d, double const w, double const v[3], double const g[9])
    {
        size_t const c = ( size_t( x ) * ny + size_t( y ) ) * nz + size_t( z );
        ++K.nPieces;
        atomicAdd( R.den + c, d );
        atomicAdd( R.wv + c, w * R.cellVol );
        if ( S != SUM_DENSITY ) for (int j = 0; j < 3; ++j) atomicAdd( R.mv + 3*c + j, v[j] * R.cellVol );
        if ( S == SUM_GRADIENT )        // (g[3i + j] = d v_j / d x_i, x in cells)
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) atomicAdd( R.grad + 9*c + 3*j + i, g[3*i + j] * ( R.cellVol / R.dx[i] ) );
    } );
}

// an element's nodes, and its sub-lattice of points into pts[i][j][k] (strides s1, s2; m a spacing)
void points(Run const &R, long const ei, long const ej, long const ek, Element &E, Pt *const pts, size_t const s1, size_t const s2)
{
    long const eIdx[3] = { ei, ej, ek };
    for (int d = 0; d < 3; ++d) { E.o[d] = R.eStart[eIdx[d]]; E.len[d] = R.eLen[eIdx[d]]; }
    for (int a = 0; a <= E.len[0]; ++a)
        for (int b = 0; b <= E.len[1]; ++b)
            for (int c = 0; c <= E.len[2]; ++c)
            {
                long idx[3];
                size_t const s = site( R, E.o[0] + a, E.o[1] + b, E.o[2] + c, idx );
                R.siteDisp( s, idx, E.node[a][b][c] );
                for (int d = 0; d < 3; ++d)
                {
                    E.node[a][b][c][3+d] = double( R.vel[3*s + d] );
                }
            }
    int const m = R.m;
    int const n0 = E.len[0] * m + 1, n1 = E.len[1] * m + 1, n2 = E.len[2] * m + 1;
    // through the separable weights
    std::vector<double> w0( size_t(n0) * 4 ), w1( size_t(n1) * 4 ), w2( size_t(n2) * 4 );
    for (int i = 0; i < n0; ++i) lagrangeWeights( E.len[0], double(i) / m, &w0[4*i] );
    for (int i = 0; i < n1; ++i) lagrangeWeights( E.len[1], double(i) / m, &w1[4*i] );
    for (int i = 0; i < n2; ++i) lagrangeWeights( E.len[2], double(i) / m, &w2[4*i] );
    // contract z, then y, then x
    std::vector<double> A( size_t(E.len[0] + 1) * ( E.len[1] + 1 ) * n2 * 6, 0. ), B( size_t(E.len[0] + 1) * n1 * n2 * 6, 0. );
    for (int a = 0; a <= E.len[0]; ++a)
        for (int b = 0; b <= E.len[1]; ++b)
            for (int k = 0; k < n2; ++k)
            {
                double *o = &A[ ( ( size_t(a) * ( E.len[1] + 1 ) + b ) * n2 + k ) * 6 ];
                for (int c = 0; c <= E.len[2]; ++c)
                    for (int q = 0; q < 6; ++q) o[q] += w2[4*k + c] * E.node[a][b][c][q];
            }
    for (int a = 0; a <= E.len[0]; ++a)
        for (int j = 0; j < n1; ++j)
            for (int k = 0; k < n2; ++k)
            {
                double *o = &B[ ( ( size_t(a) * n1 + j ) * n2 + k ) * 6 ];
                for (int b = 0; b <= E.len[1]; ++b)
                {
                    double const *s = &A[ ( ( size_t(a) * ( E.len[1] + 1 ) + b ) * n2 + k ) * 6 ];
                    for (int q = 0; q < 6; ++q) o[q] += w1[4*j + b] * s[q];
                }
            }
    for (int i = 0; i < n0; ++i)
        for (int j = 0; j < n1; ++j)
            for (int k = 0; k < n2; ++k)
            {
                double s[6] = { 0., 0., 0., 0., 0., 0. };
                for (int a = 0; a <= E.len[0]; ++a)
                {
                    double const *b = &B[ ( ( size_t(a) * n1 + j ) * n2 + k ) * 6 ];
                    for (int q = 0; q < 6; ++q) s[q] += w0[4*i + a] * b[q];
                }
                Pt &P = pts[ ( size_t(i) * s1 + j ) * s2 + k ];
                double const u[3] = { double(i) / m, double(j) / m, double(k) / m };
                for (int d = 0; d < 3; ++d)
                {
                    P.x[d] = R.box0[d] + ( double(E.o[d]) + u[d] + R.f0[d] ) * R.h[d] + s[d];
                    P.v[d] = s[3+d];
                }
            }
}

// a box of elements [g0, g1) into the window, every face inside it cut once
void patch(Run &R, Sink &K, long const g0[3], long const g1[3], std::array<int,6> const &lagSign)
{
    int const m = R.m;
    int n[3];
    for (int d = 0; d < 3; ++d) n[d] = ( R.eStart[g1[d] - 1] + R.eLen[g1[d] - 1] - R.eStart[g0[d]] ) * m;
    size_t const s1 = size_t( n[1] ) + 1, s2 = size_t( n[2] ) + 1, all = ( size_t( n[0] ) + 1 ) * s1 * s2;
    if ( K.pts.size() < all ) K.pts.resize( all );
    Element E;
    for (long i = g0[0]; i < g1[0]; ++i)
        for (long j = g0[1]; j < g1[1]; ++j)
            for (long k = g0[2]; k < g1[2]; ++k)
                points( R, i, j, k, E, &K.pts[ ( size_t( R.eStart[i] - R.eStart[g0[0]] ) * m * s1 + ( R.eStart[j] - R.eStart[g0[1]] ) * m ) * s2
                                                + ( R.eStart[k] - R.eStart[g0[2]] ) * m ], s1, s2 );
    int const a[3] = { 0, 0, 0 };
    double const du = 1. / m;
    double const mass = R.tetMassUnit * du * du * du / 6.;
    if ( R.grad ) cubes<exactFaces::SUM_GRADIENT>( R, K, K.pts.data(), s1, s2, a, n, mass, lagSign );
    else if ( R.mv ) cubes<exactFaces::SUM_VELOCITY>( R, K, K.pts.data(), s1, s2, a, n, mass, lagSign );
    else cubes<exactFaces::SUM_DENSITY>( R, K, K.pts.data(), s1, s2, a, n, mass, lagSign );
}

// one element into the window, sub-cube by sub-cube
void element(Run &R, Sink &K, long const ei, long const ej, long const ek, std::array<int,6> const &lagSign)
{
    Element E;
    int const m = R.m;
    int const n0 = R.eLen[ei] * m + 1, n1 = R.eLen[ej] * m + 1, n2 = R.eLen[ek] * m + 1;
    std::vector<Pt> pts( size_t(n0) * n1 * n2 );
    points( R, ei, ej, ek, E, pts.data(), n1, n2 );
    double const du = 1. / m;
    for (int i = 0; i + 1 < n0; ++i)
        for (int j = 0; j + 1 < n1; ++j)
            for (int k = 0; k + 1 < n2; ++k)
            {
                Pt const *C[8];
                for (int q = 0; q < 8; ++q)
                    C[q] = &pts[ ( size_t( i + ( q & 1 ) ) * n1 + ( j + ( ( q >> 1 ) & 1 ) ) ) * n2 + ( k + ( ( q >> 2 ) & 1 ) ) ];
                double const u0[3] = { i * du, j * du, k * du };
                subCube( R, K, E, C, u0, du, 0, lagSign );
            }
    if ( R.streamCap > 0 && !K.elem.empty() )
    {   // the element's records combined per (cell, cube, orientation), into the slab's
        std::sort( K.elem.begin(), K.elem.end(), [](SRec const &a, SRec const &b)
                   { return a.cell != b.cell ? a.cell < b.cell : a.key < b.key; } );
        SRec cur = K.elem[0];
        for (size_t i = 1; i <= K.elem.size(); ++i)
        {
            if ( i < K.elem.size() && K.elem[i].cell == cur.cell && K.elem[i].key == cur.key )
            {
                SRec const &r = K.elem[i];
                cur.mass += r.mass; cur.vol += r.vol;
                for (int j = 0; j < 3; ++j) cur.mv[j] += r.mv[j];
                continue;
            }
            K.slab.push_back( cur );
            if ( i < K.elem.size() ) cur = K.elem[i];
        }
        K.elem.clear();
    }
}

// an element's Eulerian extent along axis d in grid cells (raw), from its nodes, padded for the curved interpolant's
// overshoot: a tensor Lagrange interpolant stays within (Lambda^3 - 1) / 2 of its nodes' range beyond them, Lambda the
// 1-D Lebesgue constant (1.25 for 3 equispaced nodes: 0.48; 1.63 for 4: 1.67)
// (all three axes in one pass over the nodes: the element pass of a run covers 16.7M elements on 512^3)
inline void elementSpans(Run const &R, long const ix[3], long lo[3], long hi[3])
{
    double mn[3] = { 1e300, 1e300, 1e300 }, mx[3] = { -1e300, -1e300, -1e300 };
    long const o[3] = { R.eStart[ix[0]], R.eStart[ix[1]], R.eStart[ix[2]] };
    int const len[3] = { R.eLen[ix[0]], R.eLen[ix[1]], R.eLen[ix[2]] };
    for (int a = 0; a <= len[0]; ++a)
        for (int b = 0; b <= len[1]; ++b)
            for (int c = 0; c <= len[2]; ++c)
            {
                long idx[3];
                size_t const s = site( R, o[0] + a, o[1] + b, o[2] + c, idx );
                double disp[3];
                R.siteDisp( s, idx, disp );
                int const u[3] = { a, b, c };
                for (int d = 0; d < 3; ++d)
                {
                    double const x = R.box0[d] + ( double(o[d] + u[d]) + R.f0[d] ) * R.h[d] + disp[d];
                    mn[d] = std::min( mn[d], x ); mx[d] = std::max( mx[d], x );
                }
            }
    int const lmax = std::max( len[0], std::max( len[1], len[2] ) );
    for (int d = 0; d < 3; ++d)
    {
        double const pad = ( lmax >= 3 ? 1.7 : 0.5 ) * ( mx[d] - mn[d] ) + R.dx[d];
        lo[d] = long( std::floor( ( mn[d] - pad - R.g0[d] ) / R.dx[d] ) );
        hi[d] = long( std::floor( ( mx[d] + pad - R.g0[d] ) / R.dx[d] ) ) + 1;
    }
}

// does the raw cell span [lo, hi) reach [a, b) on a periodic axis of n cells (any image)?
inline bool spanReaches(long const lo, long const hi, long const a, long const b, long const n)
{
    if ( hi - lo >= n ) return true;
    for (long k = ( lo - b ) / n - 1; k <= ( hi - a ) / n + 1; ++k)
        if ( std::max( lo, a + k * n ) < std::min( hi, b + k * n ) ) return true;
    return false;
}

} // namespace psLattice

// The lattice run: the particles' lattice, its elements, the grid in x slabs, the averaged fields into aQuantities.
static void psLatticeRun(DTFE_State &state, User_options &userOptions, Quantities *aQuantities)
{
    using namespace psLattice;
    MESSAGE::Message message( userOptions.verboseLevel );
    auto const t0 = std::chrono::steady_clock::now();
    std::vector<Particle_data> &parts = state.particles;
    // the placed lattice kept by an earlier run (main() took the file's header): no particles were read
    std::string const cacheFile = userOptions.psLatticeCacheFile;
    bool const fromCache = !cacheFile.empty();
    // ... or the snapshot's particles already on their sites (io/lattice_sites.cc)
    std::shared_ptr<PSLatticeSites> const direct = userOptions.psLatticeSites;
    bool const fromList = !fromCache && !direct;
    size_t const N = fromList ? parts.size() : userOptions.psPresetN;
    Run R;
    R.cubic = userOptions.psElements == "cubic";
    R.quadratic = userOptions.psElements == "quadratic" || R.cubic;
    R.m = userOptions.psSubdivide;
    R.foldLevels = R.quadratic ? userOptions.psFoldLevels : 0;   // (straight elements fold only on their faces)
    R.n = size_t( std::llround( std::cbrt( double(N) ) ) );
    if ( R.n * R.n * R.n != N )
        throwError( "'--ps-elements ", userOptions.psElements, "' needs the particles of a cubic lattice: ", N,
                    " particles is no cube of an integer." );
    if ( R.quadratic && R.n < 3 )
        throwError( "'--ps-elements ", userOptions.psElements, "' needs at least 3 particles per side." );
    Box &box = userOptions.boxCoordinates;
    for (int d = 0; d < 3; ++d)
    {
        R.box0[d] = double( box[2*d] );
        R.L[d] = double( box[2*d+1] ) - R.box0[d];
        R.h[d] = R.L[d] / double( R.n );
        R.G[d] = userOptions.gridSize[d];
        R.g0[d] = double( userOptions.region[2*d] );
        R.dx[d] = ( double( userOptions.region[2*d+1] ) - R.g0[d] ) / double( R.G[d] );
        R.cellVol *= R.dx[d];
    }
    double worst = 0.;
    if ( fromCache )
    {
        PSLatticeCache::Header h;
        auto const tRead = std::chrono::steady_clock::now();
        if ( !PSLatticeCache::readHeader( userOptions, cacheFile, h ) || h.N != N || !PSLatticeCache::load( cacheFile, h, R.disp, R.pos, R.vel ) )
            throwError( "The lattice kept in '", cacheFile, "' could not be read (changed or cut short since the run "
                        "began). Delete it and run again: the run then reads the snapshot." );
        for (int d = 0; d < 3; ++d) R.f0[d] = h.f0[d];
        R.unit = h.unit;
        worst = h.worst;
        message << "PS-DTFE lattice run: the placed lattice read from the cache in "
                << std::chrono::duration<double>( std::chrono::steady_clock::now() - tRead ).count() << " s\n" << MESSAGE::Flush;
    }
    else if ( direct )
    {
        for (int d = 0; d < 3; ++d) R.f0[d] = 0.;   // (the IDs' sites are the lattice's own)
        R.unit = direct->unit;
        R.disp = std::move( direct->disp );
        R.pos = std::move( direct->pos );
        R.vel = std::move( direct->vel );
    }
    else
    {
    // the lattice's offset: the circular mean of the initial positions' fractional part, per axis (summed in fixed
    // chunks over the threads, then the chunks in order: the same sum at any thread count)
    {
        size_t const nChunk = 1024, per = ( N + nChunk - 1 ) / nChunk;
        std::vector<double> part( 6 * nChunk, 0. );
        #pragma omp parallel for schedule(dynamic, 8)
        for (long c = 0; c < long(nChunk); ++c)
        {
            double acc[6] = { 0., 0., 0., 0., 0., 0. };
            for (size_t i = size_t(c) * per; i < std::min( N, size_t(c + 1) * per ); ++i)
                for (int d = 0; d < 3; ++d)
                {
                    double const f = ( double( parts[i].lagrangianPosition(d) ) - R.box0[d] ) / R.h[d];
                    double const ang = 2. * M_PI * ( f - std::floor( f ) );
                    acc[2*d] += std::cos( ang ); acc[2*d+1] += std::sin( ang );
                }
            for (int q = 0; q < 6; ++q) part[6*size_t(c) + q] = acc[q];
        }
        for (int d = 0; d < 3; ++d)
        {
            double sc = 0., ss = 0.;
            for (size_t c = 0; c < nChunk; ++c) { sc += part[6*c + 2*d]; ss += part[6*c + 2*d + 1]; }
            double f0 = std::atan2( ss, sc ) / ( 2. * M_PI );
            R.f0[d] = f0 - std::floor( f0 + 0.5 );   // in [-0.5, 0.5): a lattice on the sites keeps its own indices
        }
    }
    R.disp.assign( 3 * N, 0. );
    R.vel.assign( 3 * N, 0.f );
    std::vector<uint8_t> seen( N, 0 );
    long long dup = 0;
    // each particle onto its site (in parallel: a site claimed twice is an error, so which claim wins does not matter)
    #pragma omp parallel for schedule(static) reduction(max:worst) reduction(+:dup)
    for (long ii = 0; ii < long(N); ++ii)
    {
        size_t const i = size_t( ii );
        long idx[3];
        for (int d = 0; d < 3; ++d)
        {
            double const u = ( double( parts[i].lagrangianPosition(d) ) - R.box0[d] ) / R.h[d] - R.f0[d];
            double const r = std::round( u );
            worst = std::max( worst, std::fabs( u - r ) );
            long k = long( r ) % long( R.n );
            if ( k < 0 ) k += long( R.n );
            idx[d] = k;
        }
        size_t const s = ( size_t(idx[0]) * R.n + size_t(idx[1]) ) * R.n + size_t(idx[2]);
        if ( __atomic_exchange_n( &seen[s], uint8_t(1), __ATOMIC_RELAXED ) ) { ++dup; continue; }
        for (int d = 0; d < 3; ++d)
        {
            double const q = R.box0[d] + ( double( idx[d] ) + R.f0[d] ) * R.h[d];
            double dd = double( parts[i].position(d) ) - q;
            dd -= R.L[d] * std::round( dd / R.L[d] );
            R.disp[3*s + d] = dd;
            R.vel[3*s + d] = float( parts[i].velocity(d) );
        }
    }
    if ( dup > 0 || worst > 0.45 )
    {
        std::ostringstream why;
        why << "'--ps-elements " << userOptions.psElements << "': the initial positions are no lattice (" << dup
            << " sites claimed twice; the largest offset from a site is " << worst << " spacings, at most 0.45 allowed).";
        throwError( why.str() );
    }
    std::vector<Particle_data>().swap( parts );   // the lattice holds what is needed
    std::vector<uint8_t>().swap( seen );
    }
    // kept for the next run with these inputs (Explore's zooms): beside the tessellations, '--tessellation-cache'
    if ( !fromCache && PSLatticeCache::eligible( userOptions ) )
    {
        PSLatticeCache::Header h;
        h.N = N;
        h.raw = !R.pos.empty();
        h.unit = R.unit;
        for (int d = 0; d < 3; ++d) h.f0[d] = R.f0[d];
        h.worst = worst;
        for (int i = 0; i < 6; ++i) h.box[i] = double( box[i] );
        h.hubble = double( userOptions.hubbleParam );
        h.scaleFactor = double( userOptions.scaleFactor );
        h.averageDensity = double( userOptions.averageDensity );
        h.averageDensityExact = userOptions.averageDensityExact;
        auto const tWrite = std::chrono::steady_clock::now();
        std::string why;
        size_t const bytes = PSLatticeCache::store( userOptions, h, R.disp, R.pos, R.vel, why );
        if ( bytes > 0 )
            message << "PS-DTFE lattice run: the placed lattice kept in '" << PSLatticeCache::path( userOptions ) << "' ("
                    << double( bytes ) / 1e9 << " GB, " << std::chrono::duration<double>( std::chrono::steady_clock::now()
                    - tWrite ).count() << " s): the next run with these inputs reads it instead of the snapshot\n" << MESSAGE::Flush;
        else if ( !why.empty() )
        {
            MESSAGE::Warning warning( userOptions.verboseLevel );
            warning << "The placed lattice was not kept in the tessellation cache: " << why << ". The run goes on; the next "
                    << "one reads the snapshot again.\n" << MESSAGE::EndWarning;
        }
    }
    R.tetMassUnit = 1.;                               // one site's mass; the density is normalized below
    double const rhoBar = double( N ) / ( R.L[0] * R.L[1] * R.L[2] );
    // elements per axis
    {
        long const n = long( R.n );
        if ( !R.quadratic ) for (long i = 0; i < n; ++i) { R.eStart.push_back( int(i) ); R.eLen.push_back( 1 ); }
        else
        {
            // quadratic: 2 spacings (one of 3 on an odd side); cubic: 3 spacings (the last one or two of 2)
            long i = 0;
            while ( i < n )
            {
                int const len = R.cubic ? ( ( n - i == 4 || n - i == 2 ) ? 2 : 3 ) : ( ( n - i == 3 ) ? 3 : 2 );
                R.eStart.push_back( int(i) ); R.eLen.push_back( len );
                i += len;
            }
        }
    }
    long const nE = long( R.eStart.size() );
    message << "PS-DTFE lattice run: " << R.n << "^3 particles on a lattice (largest offset from a site "
            << worst << " spacings), " << nE << "^3 " << ( R.cubic ? "tri-cubic" : R.quadratic ? "tri-quadratic" : "straight" )
            << " elements, " << R.m << " sub-cubes per spacing, " << R.foldLevels << " fold levels\n" << MESSAGE::Flush;
    // the output window (--grid-window; its cell range set by psResolveWindow), else the whole grid
    for (int d = 0; d < 3; ++d)
    {
        bool const on = userOptions.psWindowOn && userOptions.psWindowDims[d] > 0;
        R.W0[d] = on ? long( userOptions.psWindowLo[d] ) : 0;
        R.WN[d] = on ? long( userOptions.psWindowDims[d] ) : long( R.G[d] );
    }
    bool const windowed = R.WN[0] < long( R.G[0] ) || R.WN[1] < long( R.G[1] ) || R.WN[2] < long( R.G[2] );
    if ( windowed )
        message << "PS-DTFE lattice run: the window of " << R.WN[0] << "x" << R.WN[1] << "x" << R.WN[2] << " cells at ("
                << R.W0[0] << ", " << R.W0[1] << ", " << R.W0[2] << ") of the " << R.G[0] << "x" << R.G[1] << "x" << R.G[2]
                << " grid\n" << MESSAGE::Flush;
    // the elements go in groups, boxes of gs[0] x gs[1] x gs[2] of them: the x span of every group (which slabs need it).
    // With a window, only the elements that reach it on all three axes, listed one by one (a zoom's few thousand); one by one
    // at a fine cut too, where few faces lie on an element's outside
    bool const single = windowed || R.m > kLatticeGroupMaxCut;
    long const gs[3] = { single ? 1 : kLatticeGroup[0], single ? 1 : kLatticeGroup[1], single ? 1 : kLatticeGroup[2] };
    long const ng[3] = { ( nE + gs[0] - 1 ) / gs[0], ( nE + gs[1] - 1 ) / gs[1], ( nE + gs[2] - 1 ) / gs[2] };
    size_t const nEl = size_t(nE) * nE * nE, nGroups = size_t(ng[0]) * ng[1] * ng[2];
    // a group's elements, [lo, hi) an axis
    auto groupBox = [&]( size_t const g, long lo[3], long hi[3] ) {
        long const at[3] = { long( g / ( size_t(ng[1]) * ng[2] ) ), long( ( g / ng[2] ) % ng[1] ), long( g % ng[2] ) };
        for (int d = 0; d < 3; ++d) { lo[d] = at[d] * gs[d]; hi[d] = std::min( nE, lo[d] + gs[d] ); }
    };
    auto const tSpans = std::chrono::steady_clock::now();
    struct Span { uint64_t g; int32_t lo, hi; };      // a window's: the group and its raw x cells [lo, hi)
    std::vector<Span> list;
    std::vector<int32_t> spLo, spHi;
    if ( windowed )
    {
        std::vector<std::vector<Span>> found( std::max( 1, omp_get_max_threads() ) );
        #pragma omp parallel for schedule(static)
        for (long e = 0; e < long(nEl); ++e)
        {
            long const ix[3] = { e / ( nE * nE ), ( e / nE ) % nE, e % nE };
            long lo[3], hi[3];
            elementSpans( R, ix, lo, hi );
            bool reach = true;
            for (int d = 0; d < 3 && reach; ++d) reach = spanReaches( lo[d], hi[d], R.W0[d], R.W0[d] + R.WN[d], long( R.G[d] ) );
            if ( reach ) found[ omp_get_thread_num() ].push_back( Span{ uint64_t( e ), int32_t( lo[0] ), int32_t( hi[0] ) } );
        }
        for (auto &f : found) { list.insert( list.end(), f.begin(), f.end() ); std::vector<Span>().swap( f ); }
        std::sort( list.begin(), list.end(), [](Span const &a, Span const &b) { return a.g < b.g; } );
        message << "PS-DTFE lattice run: " << list.size() << " of " << nEl << " elements reach the window (their spans in "
                << std::chrono::duration<double>( std::chrono::steady_clock::now() - tSpans ).count() << " s)\n" << MESSAGE::Flush;
    }
    else
    {
        spLo.resize( nGroups ); spHi.resize( nGroups );
        #pragma omp parallel for schedule(static)
        for (long g = 0; g < long(nGroups); ++g)
        {
            long a = LONG_MAX, b = LONG_MIN, e0[3], e1[3], ix[3];
            groupBox( size_t(g), e0, e1 );
            for (ix[0] = e0[0]; ix[0] < e1[0]; ++ix[0])
                for (ix[1] = e0[1]; ix[1] < e1[1]; ++ix[1])
                    for (ix[2] = e0[2]; ix[2] < e1[2]; ++ix[2])
                    {
                        long lo[3], hi[3];
                        elementSpans( R, ix, lo, hi );
                        a = std::min( a, lo[0] ); b = std::max( b, hi[0] );
                    }
            spLo[g] = int32_t( a ); spHi[g] = int32_t( b );
        }
    }
    size_t const nList = windowed ? list.size() : nGroups;
    size_t const nx = size_t( R.WN[0] ), plane = size_t( R.WN[1] ) * size_t( R.WN[2] ), nCells = nx * plane;
    R.streamCap = userOptions.psCellStreams;
    bool const streams = R.streamCap > 0;
    // the other fields Explore's zoom reads: the velocity gradient (and what is derived from it), the dispersion, caustics
    Field const &af = userOptions.aField;
    bool const wantGrad = af.velocity_gradient || af.velocity_divergence || af.velocity_shear || af.velocity_vorticity;
    bool const wantDisp = af.velocity_dispersion;
    bool const wantCaus = userOptions.psCaustics;
    // the slab: its 2 double sums a cell (+3 velocity, +9 gradient, +10 dispersion, +1 caustic word; with per-stream records room for
    // ~16 cube pieces a cell, sorted twice) over as many x layers as the memory left takes
    static_assert( sizeof(SRec) == size_t( kLatticeSRecBytes ), "ps_lattice_plan.h kLatticeSRecBytes" );
    PSLatticePlan const plan = psLatticePlan( userOptions, double( N ), R.pos.empty() ? 36. : 24., fromList,
                                              windowed ? double( list.capacity() * sizeof(Span) ) : -1. );
    size_t const layers = plan.layers;
    message << "PS-DTFE lattice run: about " << plan.run() / 1e9 << " GB at its peak (particles " << plan.sites / 1e9 << ", grids "
            << plan.grids / 1e9 << ", a slab of " << layers << " of " << nx << " x layers " << plan.perLayer * double( layers ) / 1e9
            << ")";
    if ( plan.read > plan.run() ) message << "; the particle list took " << plan.read / 1e9 << " GB while it was read";
    message << "\n" << MESSAGE::Flush;
    runProgressSetPredicted( plan.peak() );
    if ( plan.run() > autoTunePhysicalRAM() )
    {
        MESSAGE::Warning warning( userOptions.verboseLevel );
        warning << "This run needs more memory than the machine has (" << autoTunePhysicalRAM() / 1e9 << " GB): fewer fields, a coarser "
                << "'--grid', or '--scratch-dir' (the full grids in files on a fast disk).\n" << MESSAGE::EndWarning;
    }
    bool const wantVel = af.velocity;
    SlabArray<double> const den( layers * plane ), wv( layers * plane ), mv( wantVel || wantGrad ? 3 * layers * plane : 0 ),
                            grad( wantGrad ? 9 * layers * plane : 0 ),
                            dW( wantDisp ? layers * plane : 0 ), dM( wantDisp ? 3 * layers * plane : 0 ), dS( wantDisp ? 6 * layers * plane : 0 );
    SlabArray<uint32_t> const caus( wantCaus ? layers * plane : 0 );
    aQuantities->density.assign( nCells, Real(0.) );
    aQuantities->stream_count.assign( nCells, Real(0.) );
    if ( wantVel ) aQuantities->velocity.assign( nCells, Pvector<Real,noVelComp>() );
    if ( wantGrad ) aQuantities->velocity_gradient.assign( nCells, Pvector<Real,noGradComp>::zero() );
    if ( wantDisp ) aQuantities->velocity_dispersion.assign( nCells, Pvector<Real,noDispComp>::zero() );
    if ( wantCaus ) aQuantities->caustic_bits.assign( nCells, Real(0.) );
    // each face cut once (exact_faces.h), where the sums are the density's, the volume's, the velocity's and its gradient's;
    // the records, the dispersion, the caustics and refined folds take the elements tetrahedron by tetrahedron
    bool const sharedFaces = R.foldLevels == 0 && !streams && !wantDisp && !wantCaus && !Env::isSet( "LAMINA_TEST_LATTICE_TETS" );
    auto const lagSign = kuhnLagSign();
    int const nThreads = std::max( 1, omp_get_max_threads() );
    std::vector<Sink> sinks( nThreads );
    // per-stream output: the number of streams per cell (uint32) and their records, cell by cell (float32 x 5)
    std::vector<uint32_t> nStreams;
    std::FILE *recFile = nullptr;
    size_t nRecords = 0, nCapped = 0, maxStreams = 0;
    std::string const recName = userOptions.outputFilename + ".a_stream_rec", cntName = userOptions.outputFilename + ".a_stream_n";
    if ( streams )
    {
        nStreams.assign( nCells, 0u );
        recFile = std::fopen( recName.c_str(), "wb" );
        if ( !recFile ) throwError( "Cannot write the per-stream records '", recName, "'." );
    }
    double const denNorm = 1. / ( rhoBar * R.cellVol );
    size_t nSlabs = 0;
    // progress: the share done of the groups that reach a slab, over all slabs (the others cost next to nothing, and the
    // threads may take them first), in the log and the progress sidecar every 60 s
    size_t const slabsTotal = ( nx + layers - 1 ) / layers;
    auto reaches = [&]( long const i, size_t const s0 ) {
        size_t const g = windowed ? size_t( list[ size_t(i) ].g ) : size_t( i );
        return spanReaches( windowed ? list[ size_t(i) ].lo : spLo[g], windowed ? list[ size_t(i) ].hi : spHi[g],
                            R.W0[0] + long( s0 ), R.W0[0] + long( std::min( nx, s0 + layers ) ), long( R.G[0] ) );
    };
    long work = 0;
    #pragma omp parallel for schedule(static) reduction(+:work)
    for (long i = 0; i < long(nList); ++i)
        for (size_t s0 = 0; s0 < nx; s0 += layers) work += reaches( i, s0 );
    std::atomic<long> elDone{ 0 };
    std::mutex progressMutex;
    auto const tLoop = std::chrono::steady_clock::now();
    auto lastReport = tLoop;
    runProgressPhase( "lattice", 0, 1000 );
    auto report = [&]( size_t const slab ) {
        std::unique_lock<std::mutex> lock( progressMutex, std::try_to_lock );
        if ( !lock.owns_lock() ) return;
        auto const now = std::chrono::steady_clock::now();
        if ( now - lastReport < std::chrono::seconds( 60 ) ) return;
        lastReport = now;
        double const f = double( elDone.load() ) / double( std::max( 1l, work ) );
        double const el = std::chrono::duration<double>( now - tLoop ).count();
        double const eta = f > 0. ? el * ( 1. - f ) / f : -1.;
        std::ostringstream line;
        line.setf( std::ios::fixed ); line.precision( 0 );
        line << "\t lattice run: " << 100. * f << "% (slab " << slab + 1 << " of " << slabsTotal << "), "
             << el / 60. << " min so far";
        if ( eta >= 0. ) line << ", about " << eta / 60. << " min left";
        message << line.str() << "\n" << MESSAGE::Flush;
        runProgressPhase( "lattice", long( 1000. * f ), 1000, eta );
    };
    for (size_t s0 = 0; s0 < nx; s0 += layers)
    {
        ++nSlabs;
        R.s0 = s0; R.s1 = std::min( nx, s0 + layers );
        size_t const cells = ( R.s1 - R.s0 ) * plane;
        if ( s0 > 0 ) { den.clear( cells ); wv.clear( cells ); }
        R.den = den.data(); R.wv = wv.data();
        if ( wantVel || wantGrad ) { if ( s0 > 0 ) mv.clear( 3 * cells ); R.mv = mv.data(); }
        if ( wantGrad ) { if ( s0 > 0 ) grad.clear( 9 * cells ); R.grad = grad.data(); }
        if ( wantDisp )
        {
            if ( s0 > 0 ) { dW.clear( cells ); dM.clear( 3 * cells ); dS.clear( 6 * cells ); }
            R.dW = dW.data(); R.dM = dM.data(); R.dS = dS.data();
        }
        if ( wantCaus ) { if ( s0 > 0 ) caus.clear( cells ); R.caus = caus.data(); }
        long const Gx = long( R.G[0] ), x0 = R.W0[0] + long( R.s0 ), x1 = R.W0[0] + long( R.s1 );
        bool const oneSlab = R.s0 == 0 && R.s1 == nx && !windowed;   // (every element reaches it)
        #pragma omp parallel for schedule(dynamic, 4)
        for (long i = 0; i < long(nList); ++i)
        {
            // does the group reach the slab (any periodic image)?
            if ( !reaches( i, s0 ) ) continue;
            long e0[3], e1[3], ix[3];
            groupBox( windowed ? size_t( list[ size_t(i) ].g ) : size_t( i ), e0, e1 );
            Sink &K = sinks[ omp_get_thread_num() ];
            if ( sharedFaces ) patch( R, K, e0, e1, lagSign );
            else
                for (ix[0] = e0[0]; ix[0] < e1[0]; ++ix[0])
                    for (ix[1] = e0[1]; ix[1] < e1[1]; ++ix[1])
                        for (ix[2] = e0[2]; ix[2] < e1[2]; ++ix[2])
                        {
                            if ( !windowed && !oneSlab )      // (and this element?)
                            {
                                long lo[3], hi[3];
                                elementSpans( R, ix, lo, hi );
                                if ( !spanReaches( lo[0], hi[0], x0, x1, Gx ) ) continue;
                            }
                            element( R, K, ix[0], ix[1], ix[2], lagSign );
                        }
            // (counted 64 at a time: one shared counter per group could hold the threads up)
            if ( ++sinks[ omp_get_thread_num() ].nDone % 64 == 0 ) { elDone.fetch_add( 64, std::memory_order_relaxed ); report( nSlabs - 1 ); }
        }
        #pragma omp parallel for schedule(static)
        for (long cl = 0; cl < long(cells); ++cl)
        {
            size_t const c = size_t( cl ), g = R.s0 * plane + c;
            aQuantities->density[g] = Real( den[c] * denNorm );
            aQuantities->stream_count[g] = Real( wv[c] / R.cellVol );
            if ( wantVel && wv[c] > 0. )
                for (int j = 0; j < 3; ++j) aQuantities->velocity[g][j] = Real( mv[3*c + j] / wv[c] );
            // the gradient volume-weighted, as the velocity ([j*3 + i] = d v_j / d x_i)
            if ( wantGrad && wv[c] > 0. )
                for (int q = 0; q < 9; ++q) aQuantities->velocity_gradient[g][q] = Real( grad[9*c + q] / wv[c] );
            // the dispersion about the mass-weighted mean, as the Delaunay path's: <v v^T>_m - mu mu^T, the diagonal >= 0
            if ( wantDisp && dW[c] > 0. )
            {
                double mu[3];
                for (int j = 0; j < 3; ++j) mu[j] = dM[3*c + j] / dW[c];
                int q = 0;
                for (int a = 0; a < 3; ++a)
                    for (int b = a; b < 3; ++b, ++q)
                    {
                        double v = dS[6*c + q] / dW[c] - mu[a] * mu[b];
                        if ( a == b ) v = std::max( 0., v );
                        aQuantities->velocity_dispersion[g][q] = Real( v );
                    }
            }
            if ( wantCaus ) aQuantities->caustic_bits[g] = Real( caus[c] );
        }
        if ( !streams ) continue;
        // the slab's cube pieces by cell (counting sort over the threads' lists)
        std::vector<size_t> start( cells + 1, 0 );
        for (auto const &k : sinks) for (SRec const &r : k.slab) ++start[ r.cell + 1 ];
        for (size_t c = 0; c < cells; ++c) start[c+1] += start[c];
        std::vector<SRec> all( start[cells] );
        {
            std::vector<size_t> at( start.begin(), start.end() - 1 );
            for (auto &k : sinks) { for (SRec const &r : k.slab) all[ at[r.cell]++ ] = r; std::vector<SRec>().swap( k.slab ); }
        }
        // each cell's streams: its pieces joined where their cubes are lattice neighbours (26) of one orientation,
        // heaviest first, at most K (the K-th then holds every lighter one)
        std::vector<std::vector<float>> out( nThreads );
        std::vector<size_t> cellOut( cells + 1, 0 );
        std::vector<std::pair<size_t,size_t>> cellSpan( cells );   // per cell: its thread and the first float
        uint64_t const nm = uint64_t( R.n ) * uint64_t( R.m );
        // neighbours that join: 1 = the 6 across faces (default), 2 = also across edges (18), 3 = all 26
        int const adjMax = int( Env::integer( "LAMINA_CELL_STREAMS_ADJ", 1 ) );
        #pragma omp parallel
        {
            int const tid = omp_get_thread_num();
            std::vector<int> parent;
            std::vector<double> acc;
            std::vector<int> order;
            size_t capped = 0, mx = 0;
            #pragma omp for schedule(dynamic, 256)
            for (long c = 0; c < long(cells); ++c)
            {
                SRec *const r = all.data() + start[c];
                int const k = int( start[c+1] - start[c] );
                cellSpan[c] = { size_t(tid), out[tid].size() };
                if ( k == 0 ) { cellOut[c+1] = 0; continue; }
                std::sort( r, r + k, [](SRec const &a, SRec const &b) { return a.key < b.key; } );
                parent.resize( k );
                for (int i = 0; i < k; ++i) parent[i] = i;
                auto find = [&](int i) { while ( parent[i] != i ) { parent[i] = parent[ parent[i] ]; i = parent[i]; } return i; };
                for (int i = 0; i < k; ++i)
                {
                    uint64_t const st = r[i].key >> 1, sg = r[i].key & 1;
                    long const ix = long( st / ( nm * nm ) ), iy = long( ( st / nm ) % nm ), iz = long( st % nm );
                    for (int dx = -1; dx <= 1; ++dx)
                        for (int dy = -1; dy <= 1; ++dy)
                            for (int dz = -1; dz <= 1; ++dz)
                            {
                                int const off = std::abs( dx ) + std::abs( dy ) + std::abs( dz );
                                if ( off == 0 || off > adjMax ) continue;
                                auto wrap = [&](long v) { v %= long( nm ); return uint64_t( v < 0 ? v + long( nm ) : v ); };
                                uint64_t const nk = ( ( ( wrap( ix + dx ) * nm + wrap( iy + dy ) ) * nm + wrap( iz + dz ) ) << 1 ) | sg;
                                if ( nk < r[i].key ) continue;   // each pair once, from its lower key
                                SRec const *const f = std::lower_bound( r, r + k, nk,
                                    [](SRec const &a, uint64_t const v) { return a.key < v; } );
                                if ( f != r + k && f->key == nk )
                                {
                                    int const a = find( i ), b = find( int( f - r ) );
                                    if ( a != b ) parent[ std::max( a, b ) ] = std::min( a, b );
                                }
                            }
                }
                // the streams' sums: mass, volume, mass x velocity
                acc.assign( size_t(k) * 5, 0. );
                for (int i = 0; i < k; ++i)
                {
                    double *const s = &acc[ size_t( find( i ) ) * 5 ];
                    s[0] += r[i].mass; s[1] += r[i].vol;
                    for (int j = 0; j < 3; ++j) s[2+j] += r[i].mv[j];
                }
                order.clear();
                for (int i = 0; i < k; ++i) if ( parent[i] == i ) order.push_back( i );
                std::sort( order.begin(), order.end(), [&](int const a, int const b)
                           { return acc[5*a] != acc[5*b] ? acc[5*a] > acc[5*b] : a < b; } );
                size_t const ns = order.size();
                mx = std::max( mx, ns );
                nStreams[ R.s0 * plane + c ] = uint32_t( ns );
                size_t const keep = std::min( ns, size_t( R.streamCap ) );
                if ( ns > keep )
                {   // the lighter streams into the last one kept
                    ++capped;
                    double *const last = &acc[ size_t( order[keep-1] ) * 5 ];
                    for (size_t q = keep; q < ns; ++q)
                        for (int j = 0; j < 5; ++j) last[j] += acc[ size_t( order[q] ) * 5 + j ];
                }
                for (size_t q = 0; q < keep; ++q)
                {
                    double const *const s = &acc[ size_t( order[q] ) * 5 ];
                    out[tid].push_back( float( s[0] * denNorm ) );          // the stream's rho / rho_bar in the cell
                    out[tid].push_back( float( s[1] / R.cellVol ) );        // the cell volume it covers (fraction)
                    for (int j = 0; j < 3; ++j) out[tid].push_back( float( s[0] > 0. ? s[2+j] / s[0] : 0. ) );   // mass-weighted velocity
                }
                cellOut[c+1] = keep;
            }
            #pragma omp critical
            { nCapped += capped; maxStreams = std::max( maxStreams, mx ); }
        }
        // written cell by cell
        for (size_t c = 0; c < cells; ++c)
        {
            size_t const kept = cellOut[c+1];
            if ( kept == 0 ) continue;
            float const *src = out[ cellSpan[c].first ].data() + cellSpan[c].second;
            if ( std::fwrite( src, sizeof(float), 5 * kept, recFile ) != 5 * kept )
                throwError( "Cannot write the per-stream records '", recName, "'." );
            nRecords += kept;
        }
    }
    long long nTets = 0, nRefined = 0, nFlat = 0, nPieces = 0, nOneCell = 0;
    for (auto const &k : sinks)
    { nTets += k.nTets; nRefined += k.nRefined; nFlat += k.nFlat; nPieces += k.nPieces; nOneCell += k.nOneCell; }
    double massSum = 0.;
    for (size_t g = 0; g < aQuantities->density.size(); ++g) massSum += double( aQuantities->density[g] );
    double const secs = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
    engineNote::tessellation( "lattice" );
    engineNote::deposit( sharedFaces ? "shared faces" : "cell by cell" );
    message << "PS-DTFE lattice run: " << nTets << " straight sub-tetrahedra (" << nRefined
            << " sub-cubes refined at folds, " << nFlat << " flat ones thickened), ";
    if ( sharedFaces ) message << "each face cut once, " << nPieces << " sums into cells, ";
    else message << nPieces << " cell pieces (" << nOneCell << " sub-tetrahedra within one cell), ";
    message << nSlabs << " x slab(s) of " << layers
            << " layers; mean rho/rho_bar "
            << massSum / double( aQuantities->density.size() ) << "; " << secs << " s\n" << MESSAGE::Flush;
    if ( streams )
    {
        std::fclose( recFile );
        std::FILE *cf = std::fopen( cntName.c_str(), "wb" );
        if ( !cf || std::fwrite( nStreams.data(), sizeof(uint32_t), nStreams.size(), cf ) != nStreams.size() )
            throwError( "Cannot write the per-stream counts '", cntName, "'." );
        std::fclose( cf );
        message << "PS-DTFE per-stream records: " << nRecords << " (" << double( nRecords ) / double( nStreams.size() )
                << " a cell, " << nRecords * 20 + nStreams.size() * 4 << " bytes), at most " << maxStreams
                << " streams in a cell, " << nCapped << " cells over the cap of " << R.streamCap << " -> '" << cntName
                << "' (uint32 per cell) and '" << recName << "' (float32 x 5 per stream: rho/rho_bar, volume fraction, "
                << "vx vy vz)\n" << MESSAGE::Flush;
        psCellStreamMaps( userOptions );
    }
    if ( !userOptions.aField.density ) { aQuantities->density.clear(); aQuantities->stream_count.clear(); }
}

#endif // NO_DIM==3
