/* THE SHARED-FACE DEPOSIT's kernel: exact cell integrals of a tetrahedral mesh from its FACES, each cut on the grid once.
   mesh_deposit.cc drives it; the tetrahedron-by-tetrahedron deposit (exact_proj.h, face_sweep.h) makes the same sums and
   stays for the tetrahedra and options this one leaves out.

   THE IDEA. In grid units, take a block of tetrahedra s, each with a field q_s linear in (x, y, z) inside it. Write z_f(x, y) for
   the height of face f. A tetrahedron is what lies below its upper faces less what lies below its lower ones, so
       sum_s q_s 1_s (x, y, z)  =  sum_f  J_f(x, y, z) [z < z_f(x, y)],     J_f = +-q_a -+ q_b,
   J_f the JUMP of q across the face its two tetrahedra a and b share. A cell's integral of the left side is then a sum over faces:
   whole columns below a face (summed down each z column once, in 'flush'), and the piece of the column the face itself lies in. Each
   face is cut into cells once instead of twice, and a tetrahedron's interior cells cost nothing.
   The density jumps at a face (J constant). The velocity v is CONTINUOUS there, so only its slope jumps:
       J = [dv/dz] (z - z_f),
   three numbers and no large terms that must cancel; its volume and value terms remain on the faces where the sheet folds
   over and on the block's own boundary (GEN below).
   The same identity holds in every grid plane x = i or y = j, with the face's section (a chord) in place of the face: the
   cell faces' integrals of the mean velocity, its covered area and the momentum flux (the face gradient's sums) come from
   the chords that the cutting finds anyway. The planes z = k need no cutting at all: they are the columns' running sums.
   The sums weighted by the density (WEIGHTED below) are the same for q = rho (v, 1) and q = rho v v.

   SIGNS. A face is given by its corners in the order that is counter-clockwise seen from outside its tetrahedron a IN THE UNFOLDED
   (Lagrangian) SHEET. With o = +-1 the tetrahedron's orientation in the grid's space, its projected area dA (signed by that order)
   carries o_a q_a, and the neighbour b, which sees the face from the other side, -o_b q_b. So J dA = (o_a q_a - o_b q_b) dA with
   no case distinction: 0 for the volume of an ordinary face, +-2 where the sheet folds. */

#ifndef MESH_FACES_HEADER
#define MESH_FACES_HEADER

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace meshFaces
{

// What a pass sums beside each cell's mass and covered volume
enum { SUM_VELOCITY = 1,   // the volume integral of the velocity
       SUM_FACES = 2,      // ... and over each cell's lower faces the integral of the velocity and the covered area
       SUM_FLUX = 4,       // ... and the integral of density times the velocity's normal component
       SUM_LINEAR = 8,     // the density is linear in a tetrahedron and continuous, as the velocity is (standard DTFE): it goes with
                           // the velocity as its 4th component, and J.r is 0 (with SUM_VELOCITY, without SUM_FLUX)
       SUM_MOMENTUM = 16,  // the volume integral of density times (velocity, 1) (with SUM_VELOCITY)
       SUM_SECOND = 32,    // ... and of density times velocity times velocity (with SUM_MOMENTUM)
       SUM_FACE_MOMENTUM = 64,   // ... and over each cell's lower faces the integral of density times (velocity, 1) (with SUM_FACES)
       SUM_GRADIENT = 128,       // ... and the volume integral of each tetrahedron's own velocity gradient (with SUM_VELOCITY)
       NO_BITS = 256 };          // the caustic bits are not kept

// Four doubles (NEON: two registers). gcc keeps its 32-byte stack slots aligned on every system but Windows: unaligned moves there, and
// they cost nothing. clang drops 'aligned' from the type on its way through a template: the natural alignment, which Block's scratch has
#if defined( __clang__ )
typedef double Vec __attribute__(( vector_size( 32 ), may_alias ));
#else
typedef double Vec __attribute__(( vector_size( 32 ), aligned( 8 ), may_alias ));
#endif

typedef double Half __attribute__(( vector_size( 16 ), aligned( 8 ), may_alias ));

#define MESH_INLINE inline __attribute__(( always_inline ))

// A column's touched layers, { the lowest, - the highest }: two minima
typedef int32_t Ends __attribute__(( vector_size( 8 ), aligned( 4 ), may_alias ));
MESH_INLINE void reach(int32_t *const ends, long const col, int const a, int const b)
{
    Ends &e = *reinterpret_cast<Ends*>( ends + 2 * col );
    Ends const v = { a, -b };
    e = e < v ? e : v;
}

// (x, y, z, w) -> (y, z, x, w)
#if defined( __clang__ )
MESH_INLINE Vec next(Vec const v) { return __builtin_shufflevector( v, v, 1, 2, 0, 3 ); }
#else
MESH_INLINE Vec next(Vec const v) { typedef long long Pick __attribute__(( vector_size( 32 ) )); return __builtin_shuffle( v, Pick{ 1, 2, 0, 3 } ); }
#endif

// A symmetric tensor of space in two registers, (xx, yy, zz, -) and (xy, yz, zx, -): a b + b a
struct Pair
{
    Vec on, off;
    MESH_INLINE void add(double const f, Pair const &p) { on += f * p.on; off += f * p.off; }
};
MESH_INLINE Pair both(Vec const a, Vec const b) { return Pair{ 2. * a * b, a * next( b ) + next( a ) * b }; }
MESH_INLINE Pair square(Vec const a) { return Pair{ a * a, a * next( a ) }; }

/* A cell's scratch, in doubles. 'own' holds what a face piece gives the cell it lies in, 'run' what it gives EVERY cell below:
   a piece in layer K adds R0 + k R1 to the cell in layer k < K.
     [0] mass own  [1] mass run  [2] volume own  [3] volume run      (without velocities the volume has its own array, Block::volume:
                                                                      an ordinary face has nothing for it)
     [4..7] velocity own  [8..11] R0  [12..15] R1                      (the 4th: density x v_z, for the planes z = k)
     [16..31] the same three, then area own, area run, for the plane x = i + 1 ABOVE the cell (the 4th: density x v_x)
     [32..47] ... for the plane y = j + 1 above the cell (the 4th: density x v_y)
     [30] and [48..51] what the faces' level lines give the plane z = k: its area, and the velocity (the 4th: density x v_z)
                       (Sweep only: the rest of that plane's sums are the running ones)
   Behind them, where they are asked for, the sums weighted by the density:
     momentumAt      own, R0, R1 of density x (v, 1)
     faceMomentumAt  the same three for the plane x = i + 1, for the plane y = j + 1, and what the level lines give the plane z = k
     secondAt        own and the run's three terms of density x v v, a Pair each
     gradientAt      own of dv/dx, dv/dy, dv/dz, then their run: constant in a tetrahedron, as the density is */
constexpr int momentumAt(int const S) { return S & SUM_FACES ? 52 : S & SUM_VELOCITY ? 16 : 2; }
constexpr int faceMomentumAt(int const S) { return momentumAt( S ) + ( S & SUM_MOMENTUM ? 12 : 0 ); }
constexpr int secondAt(int const S) { return faceMomentumAt( S ) + ( S & SUM_FACE_MOMENTUM ? 28 : 0 ); }
constexpr int gradientAt(int const S) { return secondAt( S ) + ( S & SUM_SECOND ? 32 : 0 ); }
constexpr bool plain(int const S) { return ( S & SUM_VELOCITY ) == 0; }      // mass and volume, nothing else
constexpr int stride(int const S) { return gradientAt( S ) + ( S & SUM_GRADIENT ? 24 : 0 ); }

// One face's numbers: the jumps J (header), in the order of its corners
struct Jump
{
    double r;          // of the density
    double w;          // of the covered volume (GEN only: 0 on an ordinary face)
    double g[3];       // of dv/dz, the three velocity components
    double p[3];       // of density x dv_a/dz, a = x, y, z (SUM_LINEAR: of the density's d/dz, three times)
    uint16_t mask;     // the two tetrahedra's caustic bits
    Vec d[3];          // of dv/dx, dv/dy, dv/dz (SUM_GRADIENT)
};

// What one cell gets from a block (flush)
struct CellSums
{
    double mass, volume, velocity[4];
    double face[3][4];    // the planes x and y above the cell, and z below it: the velocity's integral, then the momentum's normal component
    double area[3];
};

// ... and of the sums weighted by the density (SUM_MOMENTUM and what goes with it), all with the velocities as they are
struct WeightedSums
{
    double momentum[4];   // the 4th: the mass
    double face[3][4];    // the planes x and y above the cell, and z below it; the 4th: the density's integral
    double second[2][4];  // (xx, yy, zz, -) and (xy, yz, zx, -)
};

/* WEIGHTED: density rho, constant in a tetrahedron, times (v, 1) and times v v. The density jumps at every face, and the velocity
   does not: with r, p and h the jumps of rho, rho dv/dz and rho dv/dz dv/dz, u the height in the layer and v the velocity there,
       own:  r u v - u^2 p / 2                 r u v v - (p v + v p) u^2 / 2 + h u^3 / 3
       run:  (r v - u p) + d p                 (r v v - u (p v + v p) + (u^2 + 1/12) h) + d (p v + v p - 2 u h) + d^2 h
   d = k + 1/2 - K the way from the layer K to the middle of the cell k below. All velocities here are taken from the block's own
   mean (Block::base): what a second moment is wanted for is a small difference of large ones.
   The integrals along x that the sweep needs (THE SWEEP, below) are polynomials in x, u and v whose coefficients are linear in
   the face's numbers, so the faces around an edge are added up here too. */
struct Weighted
{
    double r, ra;             // of r and r a (a, b: the slopes of the face's height and velocity along x)
    Vec p;                    // of p
    Vec c1, c2;               // a p - r b,  2 r a b - a^2 p
    Pair h;                   // of h
    Pair t1, t2, t3;          // (p b + b p) / 4 - a h / 2,  (r b b - a (p b + b p) + a^2 h) / 3,
                              // -r a b b / 4 + a^2 (p b + b p) / 8 - a^3 h / 12
    bool on;                  // any of them is not 0
};

// ... and of the velocity's gradient (SUM_GRADIENT): dv/dx, dv/dy, dv/dz
struct GradientSums { double d[3][4]; };

struct Block
{
    int dim[3] = { 0, 0, 0 };           // the cells of the block's box
    double base[4] = { 0., 0., 0., 0. };   // the velocity that the sums weighted by the density are taken from
    int from[2] = { 0, 0 }, to[2] = { 0, 0 };   // the wanted columns, from .. to - 1 along x and y: those of the others are left out, whole ...
    bool narrow = false;                // ... or in part, where they are fewer than all
    int S = 0;
    std::vector<double> cell;           // stride(S) per cell, z fastest, from the first 32-byte boundary (cells)
    std::vector<double> volume;         // plain(S): the volume's own and run
    std::vector<int32_t> ends;          // each column's touched layers (reach; first > last: none)
    std::vector<uint16_t> mask;         // the caustic bits of the tetrahedra with a face piece in the cell
    std::vector<double> folds;          // OpenFace: 12 per cell, by the plane's axis ([4 j + i]: the velocity's component i)
    std::vector<int32_t> foldLo, foldHi;   // ... each column's layers with any
    std::vector<CellSums> sums;         // flush: one column's
    std::vector<WeightedSums> weighted; // ... with SUM_MOMENTUM
    std::vector<GradientSums> slopes;   // ... with SUM_GRADIENT

    void start(int const s, int const nx, int const ny, int const nz)
    {
        S = s;
        dim[0] = nx; dim[1] = ny; dim[2] = nz;
        only( 0, nx, 0, ny );
        size_t const col = size_t( nx ) * size_t( ny ), n = col * size_t( nz );
        if ( cell.size() < n * size_t( stride( s ) ) + 4 ) cell.assign( n * size_t( stride( s ) ) + 4, 0. );   // (else zero: flush cleans up)
        if ( plain( s ) && volume.size() < 2 * n ) volume.assign( 2 * n, 0. );
        if ( !( s & NO_BITS ) && mask.size() < n ) mask.assign( n, 0 );
        if ( ends.size() < 2 * col ) ends.resize( 2 * col );
        for (size_t c = 0; c < col; ++c) { ends[2 * c] = nz; ends[2 * c + 1] = 1; }
    }

    // (every column's sums are its own: the faces and edges are followed through these alone)
    void only(int const x0, int const x1, int const y0, int const y1)
    {
        from[0] = x0; to[0] = x1; from[1] = y0; to[1] = y1;
        narrow = x0 > 0 || y0 > 0 || x1 < dim[0] || y1 < dim[1];
    }
    // the face lies beside them
    MESH_INLINE bool beside(Vec const &a, Vec const &b, Vec const &c) const
    {
        for (int d = 0; d < 2; ++d)
            if ( std::max( a[d], std::max( b[d], c[d] ) ) < double( from[d] ) || std::min( a[d], std::min( b[d], c[d] ) ) > double( to[d] ) ) return true;
        return false;
    }

    void startFolds()
    {
        size_t const col = size_t( dim[0] ) * size_t( dim[1] ), n = col * size_t( dim[2] );
        if ( folds.size() < 12 * n ) folds.assign( 12 * n, 0. );     // (else zero: clearFolds)
        if ( foldLo.size() < col ) { foldLo.resize( col ); foldHi.resize( col ); }
        std::fill_n( foldLo.begin(), col, dim[2] );
        std::fill_n( foldHi.begin(), col, -1 );
    }
    double *foldColumn(size_t const col) { return folds.data() + col * size_t( dim[2] ) * 12; }
    void clearFolds(size_t const col)
    {
        if ( foldHi[col] >= foldLo[col] )
            std::memset( foldColumn( col ) + 12 * size_t( foldLo[col] ), 0, size_t( foldHi[col] - foldLo[col] + 1 ) * 12 * sizeof( double ) );
    }

    double *cells() { return cell.data() + ( ( 32 - ( reinterpret_cast<uintptr_t>( cell.data() ) & 31u ) ) & 31u ) / sizeof( double ); }

    /* The block's sums: f(i, j, k0, k1, sums, bits) for the touched layers k0 .. k1 of every column (sums and bits by k), then
       the scratch is zero again.
       A column's sums run from its highest piece to its lowest: below that every closed tetrahedron cancels (what is left is
       rounding, and is dropped). */
    template <int SS, class F> void flush(F &&f)
    {
        constexpr int N = stride( SS );
        int const nz = dim[2];
        constexpr bool MOM = ( SS & SUM_MOMENTUM ) != 0, SEC = ( SS & SUM_SECOND ) != 0, FMO = ( SS & SUM_FACE_MOMENTUM ) != 0;
        if ( sums.size() < size_t( nz ) ) sums.resize( size_t( nz ) );
        if ( MOM && weighted.size() < size_t( nz ) ) weighted.resize( size_t( nz ) );
        if ( SS & SUM_GRADIENT && slopes.size() < size_t( nz ) ) slopes.resize( size_t( nz ) );
        Vec const from = { base[0], base[1], base[2], 0. };
        for (int i = 0; i < dim[0]; ++i)
            for (int j = 0; j < dim[1]; ++j)
            {
                size_t const col = size_t( i ) * size_t( dim[1] ) + size_t( j );
                int const kLo = ends[2 * col], kHi = -ends[2 * col + 1];
                if ( kHi < kLo ) continue;
                double *const base = cells() + col * size_t( nz ) * size_t( N ), *const own = plain( SS ) ? volume.data() + col * size_t( nz ) * 2 : nullptr;
                constexpr bool MARKS = ( SS & NO_BITS ) == 0;
                uint16_t *const bits = MARKS ? mask.data() + col * size_t( nz ) : nullptr;
                double m = 0., w = 0.;
                Vec const none = { 0., 0., 0., 0. };
                Vec a0 = none, a1 = none, x0 = none, x1 = none, y0 = none, y1 = none;
                double nx = 0., ny = 0.;
                Vec m0 = none, m1 = none, mx0 = none, mx1 = none, my0 = none, my1 = none;
                Pair q0 = { none, none }, q1 = { none, none }, q2 = { none, none };
                Vec d[3] = { none, none, none };
                for (int k = kHi; k >= kLo; --k)
                {
                    double const *const c = base + size_t( k ) * size_t( N );
                    double const kd = double( k );
                    CellSums &s = sums[size_t( k )];
                    double const *const vol = plain( SS ) ? own + 2 * k : c + 2;
                    s.mass = c[0] + m;
                    s.volume = vol[0] + w;
                    m += c[1];
                    w += vol[1];
                    if constexpr ( ( SS & SUM_VELOCITY ) != 0 )
                    {
                        Vec const *const v = reinterpret_cast<Vec const*>( c );
                        Vec const vel = v[1] + a0 + kd * a1;
                        std::memcpy( s.velocity, &vel, sizeof( vel ) );
                        a0 += v[2];
                        a1 += v[3];
                        if constexpr ( ( SS & SUM_FACES ) != 0 )
                        {
                            Vec const fz = a0 + ( kd - 0.5 ) * a1 + v[12];   // the plane z = k: the pieces above it, this layer's included
                            Vec const fx = v[4] + x0 + kd * x1, fy = v[8] + y0 + kd * y1;
                            std::memcpy( s.face[0], &fx, sizeof( fx ) );
                            std::memcpy( s.face[1], &fy, sizeof( fy ) );
                            std::memcpy( s.face[2], &fz, sizeof( fz ) );
                            s.area[0] = c[28] + nx;
                            s.area[1] = c[44] + ny;
                            s.area[2] = w + c[30];
                            nx += c[29];
                            ny += c[45];
                            x0 += v[5]; x1 += v[6];
                            y0 += v[9]; y1 += v[10];
                        }
                    }
                    if constexpr ( ( SS & SUM_GRADIENT ) != 0 )
                    {
                        Vec const *const v = reinterpret_cast<Vec const*>( c + gradientAt( SS ) );
                        for (int a = 0; a < 3; ++a)
                        {
                            Vec const g = v[a] + d[a];
                            std::memcpy( slopes[size_t( k )].d[a], &g, sizeof( g ) );
                            d[a] += v[3 + a];
                        }
                    }
                    if constexpr ( MOM )
                    {
                        WeightedSums &t = weighted[size_t( k )];
                        Vec const *const v = reinterpret_cast<Vec const*>( c + momentumAt( SS ) );
                        Vec const near = v[0] + m0 + kd * m1, mom = near + near[3] * from;
                        std::memcpy( t.momentum, &mom, sizeof( mom ) );
                        m0 += v[1];
                        m1 += v[2];
                        if constexpr ( FMO )
                        {
                            Vec const *const w = reinterpret_cast<Vec const*>( c + faceMomentumAt( SS ) );
                            Vec const near[3] = { w[0] + mx0 + kd * mx1, w[3] + my0 + kd * my1, m0 + ( kd - 0.5 ) * m1 + w[6] };
                            for (int a = 0; a < 3; ++a)
                            {
                                Vec const f = near[a] + near[a][3] * from;
                                std::memcpy( t.face[a], &f, sizeof( f ) );
                            }
                            mx0 += w[1]; mx1 += w[2];
                            my0 += w[4]; my1 += w[5];
                        }
                        if constexpr ( SEC )
                        {
                            Pair const *const w = reinterpret_cast<Pair const*>( c + secondAt( SS ) );
                            Pair a = w[0];
                            a.add( 1., q0 ); a.add( -0.5, q1 ); a.add( 0.25, q2 );
                            a.on += from * ( near + mom );
                            a.off += from * next( mom ) + near * next( from );
                            std::memcpy( t.second, &a, sizeof( a ) );
                            // the run seen from this layer, and this layer's own pieces
                            q0.add( -1., q1 ); q0.add( 1., q2 ); q0.add( 1., w[1] );
                            q1.add( -2., q2 ); q1.add( 1., w[2] );
                            q2.add( 1., w[3] );
                        }
                    }
                }
                f( i, j, kLo, kHi, sums.data(), bits );
                std::memset( base + size_t( kLo ) * size_t( N ), 0, size_t( kHi - kLo + 1 ) * size_t( N ) * sizeof( double ) );
                if ( plain( SS ) ) std::memset( own + 2 * kLo, 0, size_t( kHi - kLo + 1 ) * 2 * sizeof( double ) );
                if ( MARKS ) std::memset( bits + kLo, 0, size_t( kHi - kLo + 1 ) * sizeof( uint16_t ) );
            }
    }
};

/* One face cut on the grid into polygons, one to a cell (the faces that Sweep leaves out: see there). S: the sums (above). GEN: the volume's jump J.w is not 0 (a fold, or the block's boundary): the terms of
   the velocity's value come in, which an ordinary face does not have. A value on the face (the velocity times J.w, and in the 4th
   lane the momentum's normal component) is V(p) = V0 + T . (p - ref), T its gradient WITHIN the face's plane: no larger for
   a face seen edge on, where the slopes in x and y alone would blow up. */
template <int S, bool GEN>
struct Cut
{
    static constexpr bool VEL = ( S & SUM_VELOCITY ) != 0, FAC = ( S & SUM_FACES ) != 0, FLX = ( S & SUM_FLUX ) != 0;
    static constexpr bool FOUR = FLX || ( S & SUM_LINEAR ) != 0;   // the 4th lane has a slope of its own
    static constexpr bool VAL = FLX || ( GEN && VEL );      // a value is read on the face
    static constexpr bool MOM = ( S & SUM_MOMENTUM ) != 0, SEC = ( S & SUM_SECOND ) != 0, FMO = ( S & SUM_FACE_MOMENTUM ) != 0;
    static constexpr bool GRA = ( S & SUM_GRADIENT ) != 0;
    static constexpr int N = stride( S );
    static constexpr int MAXP = 16;

    double *cells, *volume;
    uint16_t *bits;
    int32_t *ends;
    long ny, nz;
    int iFrom, iTo, jFrom, jTo;      // (Block::only)
    double r, w;
    Vec g[3];                        // dv/dz's jump, and in the 4th the momentum's for the planes of axis a
    Vec d[3];                        // the whole gradient's (SUM_GRADIENT)
    Vec ref, value[3], slope[3][3];  // (axis a's 4th lane: the momentum along a)
    uint16_t mask;
    Weighted const *Q;               // the sums weighted by the density (null: this face has none): its jumps ...
    double turn;                     // ... to be taken times this sign
    Vec speed, tilt[3];              // the velocity on the face from the block's own, as value and slope

    template <int X> static MESH_INLINE Vec with(Vec const v, double const c)   // v with coordinate X = c
    {
        typedef long long Sel __attribute__(( vector_size( 32 ) ));
        Sel const pick = { X == 0 ? -1ll : 0ll, X == 1 ? -1ll : 0ll, X == 2 ? -1ll : 0ll, 0ll };
        return (Vec)( ( (Sel)v & ~pick ) | ( (Sel)Vec{ c, c, c, c } & pick ) );
    }
    static MESH_INLINE Vec lerp(Vec const p, Vec const q, double const t) { return p + t * ( q - p ); }
    static MESH_INLINE void addGradient(double *const c, double const own, double const run, Vec const (&d)[3])
    {
        Vec *const v = reinterpret_cast<Vec*>( c + gradientAt( S ) );
        for (int a = 0; a < 3; ++a) { v[a] += own * d[a]; v[3 + a] += run * d[a]; }
    }

    template <int A> MESH_INLINE Vec at(Vec const p) const
    {
        Vec const d = p - ref;
        return value[A] + d[0] * slope[A][0] + d[1] * slope[A][1] + d[2] * slope[A][2];
    }

    MESH_INLINE Vec speedAt(Vec const p) const
    {
        Vec const d = p - ref;
        return speed + d[0] * tilt[0] + d[1] * tilt[1] + d[2] * tilt[2];
    }

    MESH_INLINE void touch(long const col, int const a, int const b) { reach( ends, col, a, b ); }

    // ... and a chord's part's share of the sums weighted by the density; w1 and w2: the velocity at its ends
    template <int A> MESH_INLINE void chordWeighted(double const u1, double const u2, Vec const w1, Vec const w2, double const dl,
                                                    long const col, int const K)
    {
        Vec *const v = reinterpret_cast<Vec*>( cells + ( col * nz + K ) * N + faceMomentumAt( S ) + 12 * A );
        double const h = 0.5 * dl, sixth = dl * ( 1. / 6. ), r = Q->r;
        Vec const p = Q->p;
        v[0] += ( r * sixth * ( 2. * u1 + u2 ) ) * w1 + ( r * sixth * ( 2. * u2 + u1 ) ) * w2 - ( sixth * ( u1*u1 + u1*u2 + u2*u2 ) ) * p;
        v[1] += ( r * h ) * ( w1 + w2 ) - ( h * ( u1 + u2 ) + ( K - 0.5 ) * dl ) * p;
        v[2] += dl * p;
    }

    // a chord's part inside one layer K of its column, for the plane of axis A below the cell: length dl (signed), at its ends the
    // heights u in the layer and the values v
    template <int A> MESH_INLINE void chordPiece(double const u1, double const u2, Vec const v1, Vec const v2, double const dl,
                                                 long const col, int const K)
    {
        double *const c = cells + ( col * nz + K ) * N + 16 + 16 * A;
        Vec *const v = reinterpret_cast<Vec*>( c );
        double const h = 0.5 * dl, sixth = dl * ( 1. / 6. );
        double const U = h * ( u1 + u2 ), U2 = sixth * ( u1*u1 + u1*u2 + u2*u2 );   // (U2: half the integral of u^2)
        Vec own = -U2 * g[A], r0 = -( U + ( K - 0.5 ) * dl ) * g[A];
        if constexpr ( VAL )
        {
            own += ( sixth * ( 2. * u1 + u2 ) ) * v1 + ( sixth * ( 2. * u2 + u1 ) ) * v2;
            r0 += h * ( v1 + v2 );
        }
        v[0] += own;
        v[1] += r0;
        v[2] += dl * g[A];
        if constexpr ( GEN )
        {
            c[12] += w * U;
            c[13] += w * dl;
        }
    }

    // the plane y = j: a chord inside one column, cut at the layers; dl its signed length
    MESH_INLINE void chordY(Vec a, Vec b, double const dl, long const col)
    {
        double za = a[2], zb = b[2];
        if ( za > zb ) { std::swap( a, b ); std::swap( za, zb ); }
        int const top = int( std::ceil( zb ) ) - 1;
        int k = std::min( int( std::floor( za ) ), top );
        touch( col, k, top );
        Vec va = {}, vb = {}, wa = {}, wb = {};
        if constexpr ( VAL ) { va = at<1>( a ); vb = at<1>( b ); }
        bool const heavy = FMO && Q;
        if ( heavy ) { wa = speedAt( a ); wb = speedAt( b ); }
        if ( k == top )
        {
            chordPiece<1>( za - k, zb - k, va, vb, dl, col, k );
            if ( heavy ) chordWeighted<1>( za - k, zb - k, wa, wb, turn * dl, col, k );
            return;
        }
        double const inv = 1. / ( zb - za );
        Vec const dv = vb - va, dw = wb - wa;
        Vec from = va, wFrom = wa;
        double t0 = 0., u = za - k;
        for (; k < top; ++k)
        {
            double const t = ( double( k + 1 ) - za ) * inv;
            Vec const to = va + t * dv;
            chordPiece<1>( u, 1., from, to, dl * ( t - t0 ), col, k );
            if ( heavy )
            {
                Vec const wTo = wa + t * dw;
                chordWeighted<1>( u, 1., wFrom, wTo, turn * dl * ( t - t0 ), col, k );
                wFrom = wTo;
            }
            from = to; t0 = t; u = 0.;
        }
        chordPiece<1>( 0., zb - top, from, vb, dl * ( 1. - t0 ), col, top );
        if ( heavy ) chordWeighted<1>( 0., zb - top, wFrom, wb, turn * dl * ( 1. - t0 ), col, top );
    }

    // the plane x = i: the chord from p (on the way up in x) to q (on the way down), cell by cell along its length
    MESH_INLINE void chordX(Vec a, Vec b, int const i)
    {
        double const dl = b[1] - a[1];
        if ( dl == 0. ) return;
        double za = a[2], zb = b[2];
        if ( za > zb ) { std::swap( a, b ); std::swap( za, zb ); }
        double const ya = a[1], yb = b[1], dy = yb - ya, dz = zb - za;
        int const step = dy > 0. ? 1 : -1;
        int j, jEnd;
        if ( step > 0 ) { j = int( std::floor( ya ) ); jEnd = std::max( j, int( std::ceil( yb ) ) - 1 ); }
        else { jEnd = int( std::floor( yb ) ); j = std::max( jEnd, int( std::ceil( ya ) ) - 1 ); }
        int const top = int( std::ceil( zb ) ) - 1;
        int k = std::min( int( std::floor( za ) ), top );
        Vec va = {}, vb = {}, wa = {}, wb = {};
        if constexpr ( VAL ) { va = at<0>( a ); vb = at<0>( b ); }
        bool const heavy = FMO && Q;
        if ( heavy ) { wa = speedAt( a ); wb = speedAt( b ); }
        long col = ( i - 1 ) * ny + j;        // (stored with the cells below the plane)
        if ( j == jEnd && k == top )
        {
            touch( col, k, k );
            chordPiece<0>( za - k, zb - k, va, vb, dl, col, k );
            if ( heavy ) chordWeighted<0>( za - k, zb - k, wa, wb, turn * dl, col, k );
            return;
        }
        double const invY = 1. / dy, invZ = dz > 0. ? 1. / dz : 0.;
        double const side = step > 0 ? 1. : 0.;
        Vec const dv = vb - va, dw = wb - wa;
        Vec from = va, wFrom = wa;
        double t0 = 0., u = za - k;
        double tY = j == jEnd ? 2. : ( double( j ) + side - ya ) * invY, tZ = k == top ? 2. : ( double( k + 1 ) - za ) * invZ;
        while ( j != jEnd || k != top )
        {
            bool const up = tZ <= tY;
            double const t = up ? tZ : tY, u2 = up ? 1. : za + t * dz - k;
            Vec const to = va + t * dv;
            touch( col, k, k );
            chordPiece<0>( u, u2, from, to, dl * ( t - t0 ), col, k );
            if ( heavy )
            {
                Vec const wTo = wa + t * dw;
                chordWeighted<0>( u, u2, wFrom, wTo, turn * dl * ( t - t0 ), col, k );
                wFrom = wTo;
            }
            from = to; t0 = t;
            if ( up ) { ++k; u = 0.; tZ = k == top ? 2. : ( double( k + 1 ) - za ) * invZ; }
            else { j += step; col += step; u = u2; tY = j == jEnd ? 2. : ( double( j ) + side - ya ) * invY; }
        }
        touch( col, k, k );
        chordPiece<0>( u, zb - k, from, vb, dl * ( 1. - t0 ), col, k );
        if ( heavy ) chordWeighted<0>( u, zb - k, wFrom, wb, turn * dl * ( 1. - t0 ), col, k );
    }

    // a convex polygon of the face inside one cell: the integrals over its projection (signed) and the cell's shares
    MESH_INLINE void piece(Vec const *p, int const n, long const col, int const K)
    {
        double *const c = cells + ( col * nz + K ) * N;
        double const u0 = p[0][2] - K;
        Vec const p0 = p[0];
        if constexpr ( !VEL )
        {
            double A = 0., D = 0.;
            double x1 = p[1][0] - p[0][0], y1 = p[1][1] - p[0][1], d1 = p[1][2] - p[0][2];
            for (int i = 2; i < n; ++i)
            {
                double const x2 = p[i][0] - p[0][0], y2 = p[i][1] - p[0][1], d2 = p[i][2] - p[0][2], a = x1 * y2 - y1 * x2;
                A += a;
                D += a * ( d1 + d2 );
                x1 = x2; y1 = y2; d1 = d2;
            }
            A *= 0.5;
            double const U = u0 * A + D * ( 1. / 6. );
            c[0] += r * U;
            c[1] += r * A;
            if constexpr ( GEN ) { double *const o = volume + ( col * nz + K ) * 2; o[0] += w * U; o[1] += w * A; }
        }
        else
        {
            double A = 0.;                      // twice the area; then 6 x and 24 x the integrals of (x, y, z) and of (x, y, z) z from p[0]
            Vec M = {}, MZ = {};
            Vec e = p[1] - p0;
            for (int i = 2; i < n; ++i)
            {
                Vec const f = p[i] - p0, s = e + f;
                double const a = e[0] * f[1] - e[1] * f[0];
                A += a;
                M += a * s;
                MZ += a * ( s[2] * s + e[2] * e + f[2] * f );
                e = f;
            }
            A *= 0.5;
            M *= Vec{ 1. / 6., 1. / 6., 1. / 6., 0. };
            MZ *= Vec{ 1. / 24., 1. / 24., 1. / 24., 0. };
            double const U = u0 * A + M[2], U2 = 0.5 * ( u0 * ( U + M[2] ) + MZ[2] );   // (U2: half the integral of u^2)
            Vec *const v = reinterpret_cast<Vec*>( c );
            Vec const G = g[2];
            Vec own = -U2 * G, r0 = -( U + ( K - 0.5 ) * A ) * G;
            if constexpr ( VAL )
            {
                Vec const V = at<2>( p0 );
                r0 += A * V + M[0] * slope[2][0] + M[1] * slope[2][1] + M[2] * slope[2][2];
                if constexpr ( GEN )
                {
                    Vec const R = u0 * M + MZ;
                    own += U * V + R[0] * slope[2][0] + R[1] * slope[2][1] + R[2] * slope[2][2];
                }
            }
            if constexpr ( GEN ) v[0] += Vec{ r * U, r * A, w * U, w * A };
            else { c[0] += r * U; c[1] += r * A; }
            v[1] += own;
            v[2] += r0;
            v[3] += A * G;
            if constexpr ( GRA ) addGradient( c, U, A, d );
            if constexpr ( MOM )
                if ( Q )
                {
                    Vec *const m = reinterpret_cast<Vec*>( c + momentumAt( S ) );
                    Vec const V = speedAt( p0 ), R = u0 * M + MZ;
                    m[0] += ( turn * Q->r ) * ( U * V + R[0] * tilt[0] + R[1] * tilt[1] + R[2] * tilt[2] ) - ( turn * U2 ) * Q->p;
                    m[1] += ( turn * Q->r ) * ( A * V + M[0] * tilt[0] + M[1] * tilt[1] + M[2] * tilt[2] ) - ( turn * ( U + ( K - 0.5 ) * A ) ) * Q->p;
                    m[2] += ( turn * A ) * Q->p;
                    if constexpr ( SEC ) second( p, n, c, K );
                }
        }
        if constexpr ( ( S & NO_BITS ) == 0 ) bits[col * nz + K] |= mask;
    }

    // the same polygon's share of the second moments: each triangle of its fan at four points, exact for cubics
    MESH_INLINE void second(Vec const *p, int const n, double *const c, int const K)
    {
        constexpr double S1 = 0.84494897427831780982, S2 = 0.35505102572168219018;      // (Gauss-Jacobi: the weight is s itself)
        constexpr double W1 = 0.31804138174397716939, W2 = 0.18195861825602283061;
        constexpr double T1 = 0.21132486540518711775, T2 = 0.78867513459481288225;
        constexpr double at[4][3] = { { S1 * T1, S1 * T2, 0.5 * W1 }, { S1 * T2, S1 * T1, 0.5 * W1 },
                                      { S2 * T1, S2 * T2, 0.5 * W2 }, { S2 * T2, S2 * T1, 0.5 * W2 } };
        Pair *const q = reinterpret_cast<Pair*>( c + secondAt( S ) );
        Vec e = p[1] - p[0];
        for (int i = 2; i < n; ++i)
        {
            Vec const f = p[i] - p[0];
            double const a = turn * ( e[0] * f[1] - e[1] * f[0] );
            for (int g = 0; g < 4; ++g)
            {
                Vec const x = p[0] + at[g][0] * e + at[g][1] * f, v = speedAt( x );
                double const u = x[2] - K, w = a * at[g][2];
                Pair const vv = square( v ), pv = both( Q->p, v );
                q[0].add( w * u * Q->r, vv ); q[0].add( -0.5 * w * u * u, pv ); q[0].add( w * u * u * u * ( 1. / 3. ), Q->h );
                q[1].add( w * Q->r, vv ); q[1].add( -w * u, pv ); q[1].add( w * ( u * u + 1. / 12. ), Q->h );
                q[2].add( w, pv ); q[2].add( -2. * w * u, Q->h );
                q[3].add( w, Q->h );
            }
            e = f;
        }
    }

    /* Splits the convex polygon p at coordinate X = c: the part below into 'below' (returned count), the rest (points AT c included)
       into 'above'. up / down: the points of 'above' where its outline crosses c on the way up / down. */
    template <int X>
    static MESH_INLINE int split(Vec const *p, int const n, double const c, Vec *below, Vec *above, int &nAbove, int &up, int &down)
    {
        int nb = 0, na = 0;
        Vec prev = p[n-1];
        double dp = p[n-1][X] - c;
        for (int i = 0; i < n; ++i)
        {
            Vec const q = p[i];
            double const dq = p[i][X] - c;
            if ( ( dp < 0. ) != ( dq < 0. ) )
            {
                Vec const m = with<X>( lerp( prev, q, dp / ( dp - dq ) ), c );
                below[nb++] = m;
                ( dp < 0. ? up : down ) = na;
                above[na++] = m;
            }
            below[nb] = q;
            above[na] = q;
            nb += dq < 0.;
            na += !( dq < 0. );
            dp = dq;
            prev = q;
        }
        nAbove = na;
        return nb;
    }

    // the polygon inside one column, cut at the layers
    MESH_INLINE void column(Vec const *p, int n, long const col)
    {
        double a = p[0][2], b = a;
        for (int i = 1; i < n; ++i) { a = std::min( a, p[i][2] ); b = std::max( b, p[i][2] ); }
        int const top = int( std::ceil( b ) ) - 1;
        int k = std::min( int( std::floor( a ) ), top );
        touch( col, k, top );
        if ( k == top ) { piece( p, n, col, k ); return; }
        Vec buf[2][MAXP], below[MAXP];
        int which = 0, up, down;
        for (; k < top; ++k)
        {
            int na;
            int const nb = split<2>( p, n, double( k + 1 ), below, buf[which], na, up, down );
            if ( nb > 2 ) piece( below, nb, col, k );
            p = buf[which];
            n = na;
            which ^= 1;
        }
        if ( n > 2 ) piece( p, n, col, top );
    }

    // the polygon between the planes x = i and x = i + 1, cut at the planes y = j, whose chords it yields
    MESH_INLINE void strip(Vec const *p, int n, int const i)
    {
        double a = p[0][1], b = a;
        for (int m = 1; m < n; ++m) { a = std::min( a, p[m][1] ); b = std::max( b, p[m][1] ); }
        int j = int( std::floor( a ) );
        int const last = std::max( j, int( std::ceil( b ) ) - 1 );
        long const row = i * ny;
        if constexpr ( FAC )
            if ( a == double( j ) && b > a )
            {   // it starts ON the plane y = j: the edge that lies in it, if one does, is the chord (the limit from above)
                int up = -1, down = -1;
                for (int m = 0; m < n; ++m)
                {
                    int const nx = m + 1 < n ? m + 1 : 0;
                    if ( p[m][1] == a && p[nx][1] > a ) up = m;
                    if ( p[m][1] > a && p[nx][1] == a ) down = nx;
                }
                if ( up >= 0 && down >= 0 && p[up][0] != p[down][0] ) chordY( p[down], p[up], p[up][0] - p[down][0], row + j - 1 );
            }
        if ( j == last ) { if ( j >= jFrom && j < jTo ) column( p, n, row + j ); return; }
        Vec buf[2][MAXP], below[MAXP];
        int which = 0;
        for (; j < last; ++j)
        {
            int na, up = -1, down = -1;
            Vec *const above = buf[which];
            int const nb = split<1>( p, n, double( j + 1 ), below, above, na, up, down );
            if ( nb > 2 && j >= jFrom && j < jTo ) column( below, nb, row + j );
            if constexpr ( FAC )
                if ( up >= 0 && down >= 0 ) chordY( above[down], above[up], above[up][0] - above[down][0], row + j );
            p = above;
            n = na;
            which ^= 1;
        }
        if ( n > 2 && last >= jFrom && last < jTo ) column( p, n, row + last );
    }

    // the values on the face, from its corners'
    MESH_INLINE void values(Vec const (&P)[3], Vec const (&v)[3], double const (&base)[4])
    {
        Vec const e = P[1] - P[0], f = P[2] - P[0];
        double const n[3] = { e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0] };
        double const nn = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
        // (a face that is a line as far as arithmetic can tell: its first corner's value. Against its own sides: the faces in the core
        // of a halo have next to no area in cells, but a jump in density that makes up for it)
        double const ee = e[0] * e[0] + e[1] * e[1] + e[2] * e[2], ff = f[0] * f[0] + f[1] * f[1] + f[2] * f[2];
        double const inv = nn > 1e-24 * ee * ff ? 1. / nn : 0.;
        double const h[3] = { ( f[1] * n[2] - f[2] * n[1] ) * inv, ( f[2] * n[0] - f[0] * n[2] ) * inv, ( f[0] * n[1] - f[1] * n[0] ) * inv };
        double const k[3] = { ( n[1] * e[2] - n[2] * e[1] ) * inv, ( n[2] * e[0] - n[0] * e[2] ) * inv, ( n[0] * e[1] - n[1] * e[0] ) * inv };
        Vec const v0 = v[0], d1 = v[1] - v0, d2 = v[2] - v0;
        ref = P[0];
        if constexpr ( VAL ) for (int a = FAC ? 0 : 2; a < 3; ++a) value[a] = w * v0 + Vec{ 0., 0., 0., FLX ? r * v0[a] : 0. };
        if constexpr ( MOM ) speed = v0 - Vec{ base[0], base[1], base[2], -1. };
        for (int d = 0; d < 3; ++d)
        {
            Vec const t = h[d] * d1 + k[d] * d2, s = w * t;
            if constexpr ( VAL ) for (int a = FAC ? 0 : 2; a < 3; ++a) slope[a][d] = s + Vec{ 0., 0., 0., FLX ? r * t[a] : 0. };
            if constexpr ( MOM ) tilt[d] = t;
        }
    }

    // the face P0 P1 P2 (header, SIGNS), in cells of the block's box
    static void face(Block &B, Vec const (&P)[3], Vec const (&v)[3], Jump const &J, Weighted const &W)
    {
        // the corners by x; the outline a, c, b keeps the given order's sign with 'odd'
        int a = 0, b = 1, c = 2;
        bool odd = true;                      // (the outline a c b = 0 2 1 is an odd permutation of 0 1 2)
        if ( P[a][0] > P[b][0] ) { std::swap( a, b ); odd = !odd; }
        if ( P[b][0] > P[c][0] ) { std::swap( b, c ); odd = !odd; }
        if ( P[a][0] > P[b][0] ) { std::swap( a, b ); odd = !odd; }
        double const xa = P[a][0], xb = P[b][0], xc = P[c][0];
        if ( !( xc > xa ) ) return;           // upright and at one x: no area, no chord
        Vec const pa = P[a], pb = P[b], pc = P[c];

        Cut K;
        K.cells = B.cells();
        K.volume = B.volume.data();
        K.bits = B.mask.data();
        K.ends = B.ends.data();
        K.ny = B.dim[1];
        K.nz = B.dim[2];
        K.iFrom = B.from[0]; K.iTo = B.to[0]; K.jFrom = B.from[1]; K.jTo = B.to[1];
        double const sign = odd ? -1. : 1.;
        K.r = sign * J.r;
        K.w = sign * J.w;
        if constexpr ( VEL )
            for (int d = 0; d < 3; ++d) K.g[d] = Vec{ sign * J.g[0], sign * J.g[1], sign * J.g[2], FOUR ? sign * J.p[d] : 0. };
        if constexpr ( GRA ) for (int d = 0; d < 3; ++d) K.d[d] = sign * J.d[d];
        K.Q = MOM && W.on ? &W : nullptr;
        K.turn = sign;
        if ( VAL || K.Q ) K.values( P, v, B.base );
        K.mask = J.mask;

        int i = int( std::floor( xa ) );
        int const last = std::max( i, int( std::ceil( xc ) ) - 1 );
        if constexpr ( FAC )
            if ( xa == double( i ) && xb == xa ) K.chordX( pa, pb, i );   // (an edge in the plane: the limit from above)
        if ( i == last )                      // one strip
        {
            Vec const poly[3] = { pa, pc, pb };
            if ( i >= K.iFrom && i < K.iTo ) K.strip( poly, 3, i );
            return;
        }
        Vec const ac = ( pc - pa ) * ( 1. / ( xc - xa ) );
        Vec const ab = ( pb - pa ) * ( xb > xa ? 1. / ( xb - xa ) : 0. ), bc = ( pc - pb ) * ( xc > xb ? 1. / ( xc - xb ) : 0. );
        Vec low = pa, up = pa;                // the outline at the strip's lower plane: on a c, and on a b c
        bool first = true;                    // (the first strip starts in the point a)
        for (; i <= last; ++i)
        {
            Vec poly[5];
            int n = 0;
            poly[n++] = low;
            double const x = double( i + 1 );
            Vec low1 = low, up1 = up;
            if ( i < last )
            {
                low1 = with<0>( pa + ( x - xa ) * ac, x );
                up1 = with<0>( x < xb ? pa + ( x - xa ) * ab : pb + ( x - xb ) * bc, x );
                poly[n++] = low1;
                poly[n++] = up1;
            }
            else poly[n++] = pc;
            if ( xb < x && xb >= double( i ) ) poly[n++] = pb;
            if ( !first ) poly[n++] = up;
            first = false;
            if ( n > 2 && i >= K.iFrom && i < K.iTo ) K.strip( poly, n, i );
            low = low1;
            up = up1;
            if constexpr ( FAC )
                if ( i < last ) K.chordX( low, up, i + 1 );
        }
    }
};

/* THE STREAMS' OWN GRADIENT, summed over the streams, from the sums over the cells' faces. In space the streams' summed velocity
   S = sum_s v_s 1_s is a field whose gradient is that of every stream inside it, and a jump where a stream ends: at a fold (two end
   there), or at the block's own boundary. So over a cell
       sum_s (integral of dv_i/dx_j in s)  =  S_i over the cell's upper face on axis j - S_i over the lower one
                                               + the integral of J.w v_i dN_j over the open faces' pieces in the cell,
   dN the face's area vector (its corners in the header's order), J.w its volume jump: 0 on the ordinary faces, which need nothing.
   The first two are the sums the mean flow's gradient takes; here is the third. */
struct OpenFace
{
    static constexpr int MAXP = 16;
    Block &B;
    int a, b, m;                 // the face is seen along axis m, where its area is largest
    double n[3];                 // its area vector over the component m, times J.w
    Vec ref, value, da, db;      // the velocity on it: value + (p - ref)_a da + (p - ref)_b db

    MESH_INLINE void piece(Vec const *const p, int const count, size_t const col, int const k)
    {
        double A = 0., Ma = 0., Mb = 0.;
        double x1 = p[1][a] - p[0][a], y1 = p[1][b] - p[0][b];
        for (int i = 2; i < count; ++i)
        {
            double const x2 = p[i][a] - p[0][a], y2 = p[i][b] - p[0][b], t = x1 * y2 - y1 * x2;
            A += t;
            Ma += t * ( x1 + x2 );
            Mb += t * ( y1 + y2 );
            x1 = x2; y1 = y2;
        }
        Vec const at = value + ( p[0][a] - ref[a] ) * da + ( p[0][b] - ref[b] ) * db;
        Vec const I = ( 0.5 * A ) * at + ( Ma * ( 1. / 6. ) ) * da + ( Mb * ( 1. / 6. ) ) * db;
        B.foldLo[col] = std::min( B.foldLo[col], k );
        B.foldHi[col] = std::max( B.foldHi[col], k );
        double *const c = B.foldColumn( col ) + 12 * size_t( k );
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 3; ++i) c[4 * j + i] += n[j] * I[i];
    }

    // the convex polygon between the planes of axes 0 .. X - 1, cut at those of axis X; col: its column so far
    template <int X> MESH_INLINE void cut(Vec const *p, int count, size_t const col)
    {
        double lo = p[0][X], hi = lo;
        for (int i = 1; i < count; ++i) { lo = std::min( lo, p[i][X] ); hi = std::max( hi, p[i][X] ); }
        int const top = B.dim[X] - 1, last = std::min( top, std::max( 0, int( std::ceil( hi ) ) - 1 ) );
        int k = std::min( last, std::max( 0, int( std::floor( lo ) ) ) );
        Vec buf[2][MAXP], below[MAXP];
        int which = 0, up, down;
        auto const next = [&](Vec const *const q, int const nq, int const at)
        {
            if ( nq < 3 ) return;
            if constexpr ( X == 2 ) piece( q, nq, col, at );
            else cut<X + 1>( q, nq, ( col + size_t( at ) ) * ( X == 0 ? size_t( B.dim[1] ) : size_t( 1 ) ) );
        };
        for (; k < last; ++k)
        {
            int na;
            int const nb = Cut<0, false>::split<X>( p, count, double( k + 1 ), below, buf[which], na, up, down );
            next( below, nb, k );
            p = buf[which];
            count = na;
            which ^= 1;
        }
        next( p, count, last );
    }

    static void face(Block &B, Vec const (&P)[3], Vec const (&v)[3], double const w)
    {
        Vec const e = P[1] - P[0], f = P[2] - P[0];
        double const N[3] = { e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0] };
        int m = std::fabs( N[1] ) > std::fabs( N[0] ) ? 1 : 0;
        if ( std::fabs( N[2] ) > std::fabs( N[m] ) ) m = 2;
        if ( !( std::fabs( N[m] ) > 0. ) ) return;
        OpenFace F{ B, ( m + 1 ) % 3, ( m + 2 ) % 3, m, {}, P[0], v[0], {}, {} };
        double const inv = 1. / N[m];
        Vec const d1 = v[1] - v[0], d2 = v[2] - v[0];
        F.da = inv * ( f[F.b] * d1 - e[F.b] * d2 );
        F.db = inv * ( e[F.a] * d2 - f[F.a] * d1 );
        for (int j = 0; j < 3; ++j) F.n[j] = w * N[j] * inv;
        F.cut<0>( P, 3, 0 );
    }
};

/* THE SWEEP: a face's integrals from its outline instead of its polygons. For any f(x, y) on a face, the integral over its piece in
   one cell is the line integral of F dy along the piece's outline, F the integral of f over x from the cell's own side x = i. The
   outline's parts:
     - on the planes y = j, dy = 0, and on the side x = i, F = 0: nothing;
     - on the side x = i + 1: a stretch of the face's chord in that plane, which the plane's own sums want as well;
     - on a layer's plane z = c: a stretch of the face's level line. The pieces below and above it share it with opposite signs,
       and what is left of the two is a transfer between those two cells alone;
     - on the face's own edges. The terms are LINEAR in the face's numbers, so an edge's faces are added up first (Edge) and the
       edge is followed through the grid ONCE for all of them (some five faces).
   With u the height in the layer, a = dz/dx on the face, V a value on it and b = dV/dx (both slopes at constant y):
       f = 1: x     f = u: x u - a x^2 / 2     f = u^2 / 2: (x u^2 - a x^2 u + a^2 x^3 / 3) / 2
       f = V: x V - b x^2 / 2     f = V u: x V u - x^2 (a V + b u) / 2 + a b x^3 / 3.
   A steep face (large a) would lose digits to these cancelling terms: it goes to Cut, as does one of a very thin tetrahedron. */

// The faces around one edge, added up with the sign of the edge's direction in each face's outline
struct Edge
{
    Vec m;               // sums of r, r a, w, w a
    Vec G0, G1, G2;      // of G, G a, G a^2 (4th lane: the momentum along z)
    Vec B, AB;           // of w b (4th: r b_z) and of w a b
    uint32_t from, to;   // its vertices in the block
    uint16_t mask;
    bool open;           // some face with w != 0
};

// ... and with SUM_GRADIENT: sums of J.d, and of J.d a
struct EdgeGradient { Vec r[3], ra[3]; };

// the slope of a face's height at constant y, and of its velocity: false for a face too steep or too heavy for the sweep
struct Slopes
{
    double a;
    Vec b;
};

// The sums weighted by the density (Weighted), whose terms along x follow from r, p and h and the slopes a and b
template <int S>
MESH_INLINE void weigh(Weighted &W, double const a, Vec const b)
{
    W.ra = W.r * a;
    W.c1 = a * W.p - W.r * b;
    W.c2 = ( 2. * W.ra ) * b - ( a * a ) * W.p;
    if constexpr ( ( S & SUM_SECOND ) != 0 )
    {
        Pair const pb = both( W.p, b ), bb = square( b );
        W.t1 = Pair{ 0.25 * pb.on, 0.25 * pb.off };
        W.t1.add( -0.5 * a, W.h );
        double const third = 1. / 3.;
        W.t2 = Pair{ ( third * W.r ) * bb.on, ( third * W.r ) * bb.off };
        W.t2.add( -third * a, pb ); W.t2.add( third * a * a, W.h );
        W.t3 = Pair{ ( -0.25 * W.ra ) * bb.on, ( -0.25 * W.ra ) * bb.off };
        W.t3.add( 0.125 * a * a, pb ); W.t3.add( -third * 0.25 * a * a * a, W.h );
    }
}

// whether the terms of a face's highest moments in the sweep (the momentum, or the second ones) stay below 'most'
template <int S>
MESH_INLINE bool light(Weighted const &W, Vec const (&P)[3], double const most)
{
    Vec sum = {};
    if constexpr ( ( S & SUM_SECOND ) != 0 ) for (Pair const &t : { W.h, W.t1, W.t2, W.t3 }) sum += t.on * t.on + t.off * t.off;
    else for (Vec const &t : { W.p, W.c1, W.c2 }) sum += t * t;
    double const y = std::fabs( P[1][1] - P[0][1] ) + std::fabs( P[2][1] - P[0][1] );
    return ( sum[0] + sum[1] + sum[2] ) * y * y <= most * most;
}

/* A stretch of an outline, summed over a few points of it (x from the cell's side, u from its floor in the layer, W the weight of its
   dy): the sums' shares of the strip between the cell's side and it. ALL: r, p and h count, which around a closed edge add up to 0 */
template <int S, bool ALL>
struct Strip
{
    static constexpr bool SEC = ( S & SUM_SECOND ) != 0;
    double xx = 0., xxu = 0., xxx = 0., x = 0., xu = 0., xuu = 0.;         // of W times these
    double xxuu = 0., xxxu = 0., xxxx = 0., xuuu = 0.;
    Vec vxx = {}, vx = {}, vxu = {}, vxxu = {}, vxxx = {}, vxuu = {};      // ... times (the velocity, 1)
    Pair low = {}, run = {};                                               // ... times the velocity twice, with r a and r

    MESH_INLINE void point(double const W, double const X, double const u, Vec const v, Weighted const &E)
    {
        double const w = W * X, w2 = w * X, w3 = w2 * X, w2u = w2 * u, wu = w * u, wuu = wu * u;
        xx += w2; xxu += w2u; xxx += w3;
        vxx += w2 * v;
        if constexpr ( ALL ) { x += w; xu += wu; xuu += wuu; vx += w * v; vxu += wu * v; }
        if constexpr ( SEC )
        {
            xxuu += w2u * u; xxxu += w3 * u; xxxx += w3 * X;
            vxxu += w2u * v; vxxx += w3 * v;
            if constexpr ( ALL ) { xuuu += wuu * u; vxuu += wuu * v; }
            Pair const vv = square( v );
            low.add( ( ALL ? E.r * wu : 0. ) - 0.5 * E.ra * w2, vv );
            if constexpr ( ALL ) run.add( E.r * w, vv );
        }
    }

    MESH_INLINE void add(double *const c, Weighted const &E, int const K)
    {
        Vec *const m = reinterpret_cast<Vec*>( c + momentumAt( S ) );
        Vec own = ( 0.5 * xxu ) * E.c1 + ( xxx * ( 1. / 6. ) ) * E.c2 - ( 0.5 * E.ra ) * vxx, below = ( 0.5 * xx ) * E.c1;
        if constexpr ( ALL )
        {
            own += E.r * vxu - ( 0.5 * xuu ) * E.p;
            below += E.r * vx - ( xu + ( K - 0.5 ) * x ) * E.p;
            m[2] += x * E.p;
        }
        m[0] += own;
        m[1] += below;
        if constexpr ( SEC )
        {
            Pair *const q = reinterpret_cast<Pair*>( c + secondAt( S ) );
            low.add( 0.5, both( E.c1, vxxu ) ); low.add( 1. / 6., both( E.c2, vxxx ) );
            low.add( xxuu, E.t1 ); low.add( xxxu, E.t2 ); low.add( xxxx, E.t3 );
            run.add( 0.5, both( E.c1, vxx ) ); run.add( 2. * xxu, E.t1 ); run.add( xxx, E.t2 );
            if constexpr ( ALL )
            {
                low.add( -0.5, both( E.p, vxuu ) ); low.add( xuuu * ( 1. / 3. ), E.h );
                run.add( -1., both( E.p, vxu ) ); run.add( xuu + x * ( 1. / 12. ), E.h );
                q[2].add( 1., both( E.p, vx ) ); q[2].add( -2. * xu, E.h );
                q[3].add( x, E.h );
            }
            q[0].add( 1., low );
            q[1].add( 1., run );
            q[2].add( -2. * xx, E.t1 );
        }
    }
};

// Gauss's points on (-1, 1): two are exact for cubics, three for the second moments' polynomials of the 4th degree
constexpr double GAUSS2[2][2] = { { -0.57735026918962576451, 1. }, { 0.57735026918962576451, 1. } };
constexpr double GAUSS3[3][2] = { { -0.77459666924148337704, 5. / 9. }, { 0., 8. / 9. }, { 0.77459666924148337704, 5. / 9. } };

template <int S>
struct Sweep
{
    static constexpr bool VEL = ( S & SUM_VELOCITY ) != 0, FAC = ( S & SUM_FACES ) != 0, FLX = ( S & SUM_FLUX ) != 0;
    static constexpr bool FOUR = FLX || ( S & SUM_LINEAR ) != 0;
    static constexpr bool MOM = ( S & SUM_MOMENTUM ) != 0, SEC = ( S & SUM_SECOND ) != 0, FMO = ( S & SUM_FACE_MOMENTUM ) != 0;
    static constexpr bool GRA = ( S & SUM_GRADIENT ) != 0;
    static constexpr int N = stride( S );
    static constexpr double STEEP = 256., TINY = 1e-8;    // (TINY: a stretch this short is rounding or mesh_deposit.h's GENERIC, and marks no cell)

    double *cells, *volume;
    uint16_t *bits;
    int32_t *ends;
    long ny, nz;
    double lo[2], hi[2];             // the wanted columns (Block::only): lines and edges are followed inside them alone, ...
    bool narrow;                     // ... where they are not all
    Vec base;                        // (the block's velocity, -1: what a velocity less it is, with a 1 behind)

    // (after Block::start and Block::only)
    explicit Sweep(Block &B) : cells( B.cells() ), volume( B.volume.data() ), bits( B.mask.data() ), ends( B.ends.data() ), ny( B.dim[1] ), nz( B.dim[2] ),
                               lo{ double( B.from[0] ), double( B.from[1] ) }, hi{ double( B.to[0] ), double( B.to[1] ) }, narrow( B.narrow ),
                               base{ B.base[0], B.base[1], B.base[2], -1. } {}

    // a part of the way from p (t = 0) to q (t = 1)
    struct Part { double from = 0., to = 1.; };
    // ... the one inside the wanted columns, seen along x (AXES & 1) and y (AXES & 2); false: there is none
    template <int AXES> MESH_INLINE bool inside(Vec const p, Vec const q, Part &T) const
    {
        for (int d = 0; d < 2; ++d)
        {
            if ( !( AXES >> d & 1 ) ) continue;
            double const a = p[d], b = q[d], way = b - a;
            if ( std::max( a, b ) <= lo[d] || std::min( a, b ) > hi[d] ) return false;   // (on a plane: the cells below it)
            if ( a < lo[d] ) T.from = std::max( T.from, ( lo[d] - a ) / way );
            if ( b < lo[d] ) T.to = std::min( T.to, ( lo[d] - a ) / way );
            if ( a > hi[d] ) T.from = std::max( T.from, ( hi[d] - a ) / way );
            if ( b > hi[d] ) T.to = std::min( T.to, ( hi[d] - a ) / way );
        }
        return T.from < T.to;
    }

    MESH_INLINE void touch(long const col, int const a, int const b) { reach( ends, col, a, b ); }
    MESH_INLINE void mark(long const cell, uint16_t const mask, double const length)
    {
        if constexpr ( ( S & NO_BITS ) == 0 ) bits[cell] |= length > TINY ? mask : uint16_t( 0 );
    }

    // The cells along one axis of the way from p (t = 0) to q (t = 1): the first one, the crossings and where they lie
    struct Way
    {
        int i, n, s;
        double t, at, step;
        MESH_INLINE Way(double const p, double const q)
        {   // (the way down as the way up in the mirror, without a branch: which one it is, no processor can guess)
            double const f = q >= p ? 1. : -1., a = f * p, b = f * q, inv = 1. / ( b - a );   // (infinite: then n = 0)
            int const e = int( std::ceil( b ) ) - 1, c = std::min( int( std::floor( a ) ), e );
            n = e - c;
            s = q >= p ? 1 : -1;
            i = q >= p ? c : -1 - c;
            step = inv;
            at = ( double( c + 1 ) - a ) * inv;
            t = n > 0 ? at : 2.;
        }
        // a part of the way, and its cells among [first, end). (The crossings stay those of the whole way: one almost in a plane would
        // lose its digits with its ends moved)
        MESH_INLINE void part(Part const &T)
        {
            if ( n > 0 && at <= T.from )
            {
                int const passed = std::min( n, int( ( T.from - at ) / step ) + 1 );
                i += passed * s; n -= passed; at += passed * step;
            }
            if ( n > 0 ) n = at < T.to ? std::min( n, int( std::ceil( ( T.to - at ) / step ) ) ) : 0;
            t = n > 0 ? at : 2.;
        }
        MESH_INLINE void part(Part const &T, double const first, double const end)
        {
            part( T );
            int const a = int( first ), b = int( end ) - 1, from = std::max( std::min( i, b ), a ), to = std::max( std::min( i + n * s, b ), a );
            if ( n > 0 ) at += std::abs( from - i ) * step;
            i = from;
            n = std::abs( to - from );
            t = n > 0 ? at : 2.;
        }
        // crosses into the next cell where 'go'
        MESH_INLINE void next(bool const go)
        {
            i += go ? s : 0;
            n -= go;
            at += go ? step : 0.;
            t = n > 0 ? at : 2.;
        }
    };

    // one stretch of a chord in a plane x = c or y = c: its share of the plane's own sums
    static MESH_INLINE void planeShare(double *const c, double const w, Vec const G, Vec const V1, Vec const V2, double const L,
                                       double const u1, double const u2, double const Lu, double const Luu, int const K)
    {
        Vec *const v = reinterpret_cast<Vec*>( c );
        double const sixth = L * ( 1. / 6. );
        v[0] += ( sixth * ( 2. * u1 + u2 ) ) * V1 + ( sixth * ( 2. * u2 + u1 ) ) * V2 - ( 0.5 * Luu ) * G;
        v[1] += ( 0.5 * L ) * ( V1 + V2 ) - ( Lu + ( K - 0.5 ) * L ) * G;
        v[2] += L * G;
        c[12] += w * Lu;
        c[13] += w * L;
    }

    // ... of the sums weighted by the density; w1 and w2: the velocity at its ends
    static MESH_INLINE void planeWeighted(double *const c, Weighted const &Q, Vec const w1, Vec const w2, double const L,
                                          double const u1, double const u2, double const Lu, double const Luu, int const K)
    {
        Vec *const v = reinterpret_cast<Vec*>( c );
        double const sixth = L * ( 1. / 6. ) * Q.r;
        v[0] += ( sixth * ( 2. * u1 + u2 ) ) * w1 + ( sixth * ( 2. * u2 + u1 ) ) * w2 - ( 0.5 * Luu ) * Q.p;
        v[1] += ( 0.5 * L * Q.r ) * ( w1 + w2 ) - ( Lu + ( K - 0.5 ) * L ) * Q.p;
        v[2] += L * Q.p;
    }

    /* THE ORDINARY FACE (J.w = 0), and any face where no velocity is summed: all its lines in the planes of an axis, four side by side. They
       are most of a run's time on a grid finer than the particles, of some four stretches each, and one by one the processor would mostly
       guess wrong where each ends: side by side, a line that is through stands still, its stretches of length 0. The sums are those of
       chordX, chordY and level below. A: the planes' axis. OPEN: J.w is not 0 */
    typedef long long Index __attribute__(( vector_size( 32 ), aligned( 8 ), may_alias ));
    typedef int32_t Small __attribute__(( vector_size( 16 ), aligned( 4 ), may_alias ));
    static MESH_INLINE Vec all(double const c) { return Vec{ c, c, c, c }; }
    static MESH_INLINE Vec pick(Index const m, Vec const a, Vec const b) { return m ? a : b; }
    static MESH_INLINE Vec least4(Vec const a, Vec const b) { return a < b ? a : b; }
    static MESH_INLINE Vec most4(Vec const a, Vec const b) { return a > b ? a : b; }
    static MESH_INLINE Vec whole(Vec const v) { return __builtin_convertvector( __builtin_convertvector( v, Small ), Vec ); }   // (v >= 0)

    // the cells along one axis of four lines from p to q (as Way, for coordinates that are not negative)
    struct Ways
    {
        Vec n, at, t, step, s, first;     // crossings left, the next one and where it counts, their distance; +-1; the first cell
        MESH_INLINE Ways(Vec const p, Vec const q)
        {
            Index const up = q >= p;
            Vec const lo = pick( up, p, q ), hi = pick( up, q, p ), one = all( 1. ), none = {};
            Vec const a = whole( lo ), top = whole( hi ), e = top - pick( top == hi, one, none );   // (its cells: a .. e)
            n = pick( e > a, e - a, none );
            s = pick( up, one, -one );
            first = pick( up, e - n, a + n );
            Vec const inv = one / ( q - p );                                                         // (infinite: then n = 0)
            step = pick( up, inv, -inv );
            at = ( first + pick( up, one, none ) - p ) * inv;
            t = pick( n > none, at, all( 2. ) );
        }
        // (as Way::part)
        MESH_INLINE void part(Vec const from, Vec const to)
        {
            Vec const one = all( 1. ), none = {};
            Index const late = ( n > none ) & ( at <= from );
            Vec const passed = pick( late, least4( n, whole( pick( late, ( from - at ) / step, none ) ) + one ), none );
            first += passed * s;
            n -= passed;
            at += pick( late, passed * step, none );
            Index const more = ( n > none ) & ( at < to );
            Vec const left = pick( more, ( to - at ) / step, none ), below = whole( left );
            n = pick( more, least4( n, below + pick( below < left, one, none ) ), none );
            t = pick( n > none, at, all( 2. ) );
        }
        MESH_INLINE void part(Vec const from, Vec const to, double const cell0, double const cell1)
        {
            part( from, to );
            Vec const none = {}, a = all( cell0 ), b = all( cell1 - 1. );
            Vec const start = most4( least4( first, b ), a ), end = most4( least4( first + n * s, b ), a ), off = ( start - first ) * s;
            at += pick( n > none, pick( off < none, -off, off ) * step, none );
            first = start;
            n = ( end - start ) * s;
            t = pick( n > none, at, all( 2. ) );
        }
        MESH_INLINE void next(Index const go)
        {
            Vec const one = all( 1. ), none = {};
            at += pick( go, step, none );
            n -= pick( go, one, none );
            t = pick( n > none, at, all( 2. ) );
        }
    };

    // four lines from p, d long: the part of each with its coordinate between a and b (as inside)
    static MESH_INLINE void within(Vec const p, Vec const d, double const a, double const b, Vec &from, Vec &to)
    {
        Vec const A = all( a ), B = all( b ), q = p + d, atA = ( A - p ) / d, atB = ( B - p ) / d, none = {}, one = all( 1. );
        from = most4( from, pick( p < A, atA, pick( p > B, atB, none ) ) );
        to = least4( to, pick( q < A, atA, pick( q > B, atB, one ) ) );
        to = pick( ( most4( p, q ) <= A ) | ( least4( p, q ) > B ), none, to );
    }

    template <int A, bool OPEN>
    MESH_INLINE void lines(Vec const (&P)[3], Jump const &J, double const slope, Vec const (&G)[3])
    {
        int a = 0, b = 1, c = 2;
        bool even = true;
        if ( P[a][A] > P[b][A] ) { std::swap( a, b ); even = !even; }
        if ( P[b][A] > P[c][A] ) { std::swap( b, c ); even = !even; }
        if ( P[a][A] > P[b][A] ) { std::swap( a, b ); even = !even; }
        double const za = P[a][A], zb = P[b][A], zc = P[c][A];
        double from = std::ceil( za ), end = zc;
        if constexpr ( A != 2 )
            if ( narrow ) { from = std::max( from, lo[A] + 1. ); end = std::min( end, hi[A] + 0.5 ); }   // (a plane goes with the cells below it)
        if ( !( from < end ) ) return;
        constexpr int U = A == 1 ? 0 : 1, V = A == 2 ? 0 : 2;       // the plane's own axes: that of the integral, and the height (or x)
        double const inv = 1. / ( zc - za ), invAB = zb > za ? 1. / ( zb - za ) : 0., invBC = zc > zb ? 1. / ( zc - zb ) : 0.;
        double const turn = even == ( A != 1 ) ? 1. : -1.;          // (the line goes from the side a b c to the side a c, or back; y = j seen from behind)
        Vec const Lu = all( ( P[c][U] - P[a][U] ) * inv ), Lv = all( ( P[c][V] - P[a][V] ) * inv );
        Vec const ABu = all( ( P[b][U] - P[a][U] ) * invAB ), ABv = all( ( P[b][V] - P[a][V] ) * invAB );
        Vec const BCu = all( ( P[c][U] - P[b][U] ) * invBC ), BCv = all( ( P[c][V] - P[b][V] ) * invBC );
        Vec const Au = all( P[a][U] ), Av = all( P[a][V] ), Bu = all( P[b][U] ), Bv = all( P[b][V] );
        for (; from < end; from += 4.)
        {
            Vec z = all( from ) + Vec{ 0., 1., 2., 3. };
            Index real = z < all( end );
            z = pick( real, z, all( from ) );                       // (the others: the first one's place, with no weight)
            Vec const zA = z - za, zB = z - zb;
            Index const low = z < all( zb );
            Vec const pu = pick( low, Au + zA * ABu, Bu + zB * BCu ), pv = pick( low, Av + zA * ABv, Bv + zB * BCv );
            Vec const du = Au + zA * Lu - pu, dv = Av + zA * Lv - pv;
            Vec t0 = {}, t1 = all( 1. );
            if ( narrow )
            {
                within( pu, du, lo[U], hi[U], t0, t1 );
                if constexpr ( A == 2 ) within( pv, dv, lo[V], hi[V], t0, t1 );
                real &= t0 < t1;
                if ( !( real[0] | real[1] | real[2] | real[3] ) ) continue;
                t0 = pick( real, t0, Vec{} );                       // (the others stand still where they begin)
                t1 = pick( real, t1, Vec{} );
            }
            line<A, OPEN>( z, pu, pv, du, dv, t0, t1, pick( real, all( turn ), Vec{} ), J, slope, G );
        }
    }

    template <int A, bool OPEN>
    MESH_INLINE void line(Vec const z, Vec const pu, Vec const pv, Vec const du, Vec const dv, Vec t0, Vec const end, Vec const weight,
                          Jump const &J, double const slope, Vec const (&G)[3])
    {
        Ways Y( pu, pu + du ), Q( pv, pv + dv );
        if ( narrow )
        {
            Y.part( t0, end, lo[A == 1 ? 0 : 1], hi[A == 1 ? 0 : 1] );
            if constexpr ( A == 2 ) Q.part( t0, end, lo[0], hi[0] );
            else Q.part( t0, end );
        }
        Vec const none = {}, length = weight * du;
        // the cell's column and place, as whole numbers
        Vec const plane = z - 1.;
        double const NY = double( ny ), NZ = double( nz );
        Vec column = A == 0 ? plane * NY + Y.first : A == 1 ? Y.first * NY + plane : Q.first * NY + Y.first;
        Vec place = column * NZ + ( A == 2 ? plane : Q.first );
        Vec const colY = A == 1 ? Y.s * NY : Y.s, colQ = A == 2 ? Q.s * NY : none, atY = colY * NZ, atQ = A == 2 ? colQ * NZ : Q.s;
        Vec side = Q.first, v1 = pv + t0 * dv;                        // (of the cell, along V)
        Vec const count = Y.n + Q.n;
        for (int left = int( std::max( std::max( count[0], count[1] ), std::max( count[2], count[3] ) ) ); ; --left)
        {
            Index const inQ = Q.t < Y.t;
            Vec const t = pick( inQ, Q.t, Y.t ), t1 = pick( t < end, t, end ), v2 = pv + t1 * dv, part = t1 - t0, L = length * part;
            Vec const u1 = v1 - side, u2 = v2 - side;
            Small const at = __builtin_convertvector( place, Small ), col = __builtin_convertvector( column, Small ), K = at - col * int32_t( nz );
            if constexpr ( A != 2 )
            {
                Vec const Lu = ( 0.5 * L ) * ( u1 + u2 ), e = Lu - ( 0.5 * slope ) * L;
                Vec const Luu = VEL ? ( L * ( 1. / 3. ) ) * ( u1 * ( u1 + u2 ) + u2 * u2 ) : none, up = ( side - 0.5 ) * L;
                Vec const near = Luu - slope * Lu + ( slope * slope * ( 1. / 3. ) ) * L;
                for (int l = 0; l < 4; ++l)
                {
                    touch( col[l], K[l], K[l] );
                    double *const c = cells + N * long( at[l] );
                    if constexpr ( A == 0 )
                    {
                        *reinterpret_cast<Half*>( c ) += J.r * Half{ e[l], L[l] };
                        if constexpr ( OPEN ) *reinterpret_cast<Half*>( volume + 2 * long( at[l] ) ) += J.w * Half{ e[l], L[l] };
                        if constexpr ( VEL )
                        {
                            Vec *const v = reinterpret_cast<Vec*>( c );
                            v[1] -= ( 0.5 * near[l] ) * G[2];
                            v[2] -= ( e[l] + up[l] ) * G[2];
                            v[3] += L[l] * G[2];
                        }
                        if constexpr ( GRA ) Cut<S, false>::addGradient( c, e[l], L[l], J.d );
                    }
                    if constexpr ( FAC )
                    {
                        Vec *const v = reinterpret_cast<Vec*>( c + 16 + 16 * A );
                        v[0] -= ( 0.5 * Luu[l] ) * G[A];
                        v[1] -= ( Lu[l] + up[l] ) * G[A];
                        v[2] += L[l] * G[A];
                    }
                }
            }
            else
            {
                Vec const uu = u1 * u1 + u2 * u2, X2 = ( ( 1. / 6. ) * slope * L ) * ( uu + u1 * u2 ), m = J.r * X2;
                Vec const X3 = VEL ? ( ( 1. / 24. ) * slope * slope * L ) * ( ( u1 + u2 ) * uu ) : none;
                for (int l = 0; l < 4; ++l)
                {
                    touch( col[l], K[l], K[l] + 1 );
                    double *const c = cells + N * long( at[l] );
                    c[0] -= m[l]; c[N] += m[l];
                    if constexpr ( OPEN ) { double *const o = volume + 2 * long( at[l] ), w = J.w * X2[l]; o[0] -= w; o[2] += w; }
                    if constexpr ( VEL )
                    {
                        Vec *const v = reinterpret_cast<Vec*>( c ), *const above = reinterpret_cast<Vec*>( c + N );
                        Vec const T = X3[l] * G[2];
                        v[1] -= T; above[1] += T;
                        if constexpr ( FAC ) above[12] -= X2[l] * G[2];
                    }
                    if constexpr ( GRA )
                    {
                        Vec *const g = reinterpret_cast<Vec*>( c + gradientAt( S ) ), *const gAbove = reinterpret_cast<Vec*>( c + N + gradientAt( S ) );
                        for (int a = 0; a < 3; ++a) { Vec const s = X2[l] * J.d[a]; g[a] -= s; gAbove[a] += s; }
                    }
                }
            }
            if constexpr ( A != 1 && ( S & NO_BITS ) == 0 )
            {
                Vec const size = part * ( pick( du < none, -du, du ) + ( A == 0 ? none : pick( dv < none, -dv, dv ) ) );
                for (int l = 0; l < 4; ++l)
                {
                    uint16_t const bit = size[l] > TINY && weight[l] != 0. ? J.mask : uint16_t( 0 );
                    bits[at[l]] |= bit;
                    if constexpr ( A == 2 ) bits[at[l] + 1] |= bit;
                }
            }
            if ( !left ) break;
            t0 = t1; v1 = v2;
            Index const goY = ( ~inQ ) & (Index)( Y.n > none );
            side += pick( inQ, Q.s, none );
            column += pick( inQ, colQ, pick( goY, colY, none ) );
            place += pick( inQ, atQ, pick( goY, atY, none ) );
            Q.next( inQ );
            Y.next( goY );
        }
    }

    // the plane x = i + 1: the face's chord from p (where its outline goes up in x) to q, its share of the cells below the plane too
    MESH_INLINE void chordX(Vec const p, Vec const q, Vec const vp, Vec const vq, Part const &T, int const i, Jump const &J, Slopes const &F,
                            Vec const (&G)[3], Weighted const &Q)
    {
        double const dl = q[1] - p[1], z0 = p[2], dz = q[2] - p[2], length = std::fabs( dl );
        Way Y( p[1], q[1] ), Z( p[2], q[2] );
        if ( narrow ) { Y.part( T, lo[1], hi[1] ); Z.part( T ); }
        Vec V0 = {}, dV = {}, X0 = {}, dX = {}, Bz = {};
        if constexpr ( VEL )
        {
            Vec const d = vq - vp;
            V0 = J.w * vp; dV = J.w * d; Bz = J.w * F.b;
            X0 = V0; dX = dV;
            if constexpr ( FLX )
            {
                Vec const only = { 0., 0., 0., J.r };
                V0 += only * vp[2]; dV += only * d[2]; Bz += only * F.b[2];
                X0 += only * vp[0]; dX += only * d[0];
            }
        }
        double t0 = T.from, z1 = z0 + t0 * dz;
        Vec V1 = V0 + t0 * dV, X1 = X0 + t0 * dX;
        bool const heavy = MOM && Q.on;
        Vec const w0 = vp - base, dw = vq - vp;
        Vec w1 = w0 + t0 * dw;
        for (int left = Y.n + Z.n; ; --left)
        {
            bool const inZ = Z.t < Y.t;
            double const t1 = left ? ( inZ ? Z.t : Y.t ) : T.to, z2 = z0 + t1 * dz;
            int const K = Z.i;
            long const col = i * ny + Y.i, at = col * nz + K;
            double *const c = cells + at * N;
            double const L = dl * ( t1 - t0 ), u1 = z1 - K, u2 = z2 - K;
            double const Lu = 0.5 * L * ( u1 + u2 ), e = Lu - 0.5 * F.a * L;
            touch( col, K, K );
            {
                Vec *const v = reinterpret_cast<Vec*>( c );
                double const Luu = L * ( 1. / 3. ) * ( u1*u1 + u1*u2 + u2*u2 ), sixth = L * ( 1. / 6. );
                Vec const V2 = V0 + t1 * dV;
                Vec const LV = ( 0.5 * L ) * ( V1 + V2 ), LVu = ( sixth * ( 2. * u1 + u2 ) ) * V1 + ( sixth * ( 2. * u2 + u1 ) ) * V2;
                v[0] += Vec{ J.r * e, J.r * L, J.w * e, J.w * L };
                v[1] += LVu - ( 0.5 * F.a ) * LV + ( F.a * L * ( 1. / 3. ) - 0.5 * Lu ) * Bz
                        - ( 0.5 * ( Luu - F.a * Lu + F.a * F.a * L * ( 1. / 3. ) ) ) * G[2];
                v[2] += LV - ( 0.5 * L ) * Bz - ( e + ( K - 0.5 ) * L ) * G[2];
                v[3] += L * G[2];
                if constexpr ( GRA ) Cut<S, true>::addGradient( c, e, L, J.d );
                if constexpr ( FAC )
                {
                    Vec const X2 = X0 + t1 * dX;
                    planeShare( c + 16, J.w, G[0], X1, X2, L, u1, u2, Lu, Luu, K );
                    X1 = X2;
                }
                if constexpr ( MOM )
                    if ( heavy )
                    {   // (the strip is the cell's whole width: cubics)
                        double const h = 0.5 * ( t1 - t0 ), tm = 0.5 * ( t0 + t1 );
                        Strip<S, true> strip;
                        for (int g = 0; g < 2; ++g)
                        {
                            double const t = tm + h * GAUSS2[g][0];
                            strip.point( dl * h, 1., z0 + t * dz - K, w0 + t * dw, Q );
                        }
                        strip.add( c, Q, K );
                        if constexpr ( FMO )
                        {
                            Vec const w2 = w0 + t1 * dw;
                            planeWeighted( c + faceMomentumAt( S ), Q, w1, w2, L, u1, u2, Lu, Luu, K );
                            w1 = w2;
                        }
                    }
                V1 = V2;
            }
            mark( at, J.mask, length * ( t1 - t0 ) );
            if ( !left ) break;
            t0 = t1; z1 = z2;
            Z.next( inZ );
            Y.next( !inZ );
        }
    }

    // the plane y = j + 1: its own sums only
    MESH_INLINE void chordY(Vec const p, Vec const q, Vec const vp, Vec const vq, Part const &T, int const j, Jump const &J, Vec const G,
                            Weighted const &Q)
    {
        double const dl = p[0] - q[0], z0 = p[2], dz = q[2] - p[2];
        Way X( p[0], q[0] ), Z( p[2], q[2] );
        if ( narrow ) { X.part( T, lo[0], hi[0] ); Z.part( T ); }
        Vec const d = vq - vp;
        Vec V0 = J.w * vp, dV = J.w * d;
        if constexpr ( FLX )
        {
            Vec const only = { 0., 0., 0., J.r };
            V0 += only * vp[1]; dV += only * d[1];
        }
        double t0 = T.from, z1 = z0 + t0 * dz;
        Vec V1 = V0 + t0 * dV;
        Vec const w0 = vp - base, dw = vq - vp;
        Vec w1 = w0 + t0 * dw;
        for (int left = X.n + Z.n; ; --left)
        {
            bool const inZ = Z.t < X.t;
            double const t1 = left ? ( inZ ? Z.t : X.t ) : T.to, z2 = z0 + t1 * dz;
            int const K = Z.i;
            long const col = X.i * ny + j;
            double const L = dl * ( t1 - t0 ), u1 = z1 - K, u2 = z2 - K;
            Vec const V2 = V0 + t1 * dV;
            touch( col, K, K );
            planeShare( cells + ( col * nz + K ) * N + 32, J.w, G, V1, V2, L, u1, u2, 0.5 * L * ( u1 + u2 ),
                        L * ( 1. / 3. ) * ( u1*u1 + u1*u2 + u2*u2 ), K );
            if constexpr ( FMO )
                if ( Q.on )
                {
                    Vec const w2 = w0 + t1 * dw;
                    planeWeighted( cells + ( col * nz + K ) * N + faceMomentumAt( S ) + 12, Q, w1, w2, L, u1, u2, 0.5 * L * ( u1 + u2 ),
                                   L * ( 1. / 3. ) * ( u1*u1 + u1*u2 + u2*u2 ), K );
                    w1 = w2;
                }
            if ( !left ) break;
            t0 = t1; z1 = z2; V1 = V2;
            Z.next( inZ );
            X.next( !inZ );
        }
    }

    // the plane z = k + 1: the face's level line, what the cell below it (k) gains from the cell above
    MESH_INLINE void level(Vec const p, Vec const q, Vec const vp, Vec const vq, Part const &T, int const k, Jump const &J, Slopes const &F,
                           Vec const G, Weighted const &Q)
    {
        double const y0 = p[1], dy = q[1] - y0, x0 = p[0], dx = q[0] - x0, length = std::fabs( dx ) + std::fabs( dy );
        Way X( p[0], q[0] ), Y( p[1], q[1] );
        if ( narrow ) { X.part( T, lo[0], hi[0] ); Y.part( T, lo[1], hi[1] ); }
        double t0 = T.from, x1 = x0 + t0 * dx;
        double const mr = -J.r * F.a, mw = -J.w * F.a, half = -0.5 * F.a * F.a;
        Vec const d = vq - vp, wb = ( J.w * F.a ) * F.b;
        Vec W0 = {}, dW = {}, Wb = {};
        if constexpr ( FAC )
        {
            W0 = J.w * vp; dW = J.w * d; Wb = J.w * F.b;
            if constexpr ( FLX )
            {
                Vec const only = { 0., 0., 0., J.r };
                W0 += only * vp[2]; dW += only * d[2]; Wb += only * F.b[2];
            }
        }
        for (int left = X.n + Y.n; ; --left)
        {
            bool const inX = X.t < Y.t;
            double const t1 = left ? ( inX ? X.t : Y.t ) : T.to, x2 = x0 + t1 * dx;
            long const col = X.i * ny + Y.i, at = col * nz + k;
            double *const c = cells + at * N;
            double const L = dy * ( t1 - t0 ), a = x1 - X.i, b = x2 - X.i;
            double const X2 = L * ( 1. / 6. ) * ( a*a + a*b + b*b );
            touch( col, k, k + 1 );
            {
                double const X3 = L * ( 1. / 12. ) * ( a + b ) * ( a*a + b*b );
                Vec T = ( half * X3 ) * G;
                if ( J.w != 0. )
                {
                    double const s = mw * L * ( 1. / 24. );
                    T += ( s * ( 3.*a*a + 2.*a*b + b*b ) ) * ( vp + t0 * d ) + ( s * ( a*a + 2.*a*b + 3.*b*b ) ) * ( vp + t1 * d ) + X3 * wb;
                }
                Vec *const v = reinterpret_cast<Vec*>( c ), *const above = reinterpret_cast<Vec*>( c + N );
                Vec const m = { mr * X2, 0., mw * X2, 0. };
                v[0] += m; above[0] -= m;
                v[1] += T; above[1] -= T;
                if constexpr ( GRA )
                {
                    Vec *const g = reinterpret_cast<Vec*>( c + gradientAt( S ) ), *const gAbove = reinterpret_cast<Vec*>( c + N + gradientAt( S ) );
                    for (int a = 0; a < 3; ++a) { Vec const s = ( F.a * X2 ) * J.d[a]; g[a] -= s; gAbove[a] += s; }
                }
                if constexpr ( FAC )
                {   // the plane's own sums: the pieces above it end here
                    Vec P = ( X2 * F.a ) * G;
                    if ( FLX || J.w != 0. )
                    {
                        double const s = L * ( 1. / 6. );
                        P += ( s * ( 2.*a + b ) ) * ( W0 + t0 * dW ) + ( s * ( a + 2.*b ) ) * ( W0 + t1 * dW ) - X2 * Wb;
                    }
                    above[12] -= P;
                    c[N + 30] -= J.w * L * 0.5 * ( a + b );
                }
                if constexpr ( MOM )
                    if ( Q.on ) levelWeighted( c, t0, t1, vp - base, d, a - t0 * dx, dx, dy, X2, L, F, Q );
            }
            mark( at, J.mask, length * ( t1 - t0 ) );
            mark( at + 1, J.mask, length * ( t1 - t0 ) );
            if ( !left ) break;
            t0 = t1; x1 = x2;
            X.next( inX );
            Y.next( !inX );
        }
    }

    // ... and of the sums weighted by the density: the line's stretch from t0 to t1, x = x0 + t dx and the velocity w0 + t dw on it
    static MESH_INLINE void levelWeighted(double *const c, double const t0, double const t1, Vec const w0, Vec const dw, double const x0, double const dx,
                                          double const dy, double const X2, double const L, Slopes const &F, Weighted const &Q)
    {
        double const h = 0.5 * ( t1 - t0 ), tm = 0.5 * ( t0 + t1 );
        Vec *const m = reinterpret_cast<Vec*>( c + momentumAt( S ) ), *const mAbove = reinterpret_cast<Vec*>( c + N + momentumAt( S ) );
        double xxx = 0., xxxx = 0.;
        Vec vxx = {}, vxxx = {};
        Pair low = {};
        for (int g = 0; g < ( SEC ? 3 : 2 ); ++g)
        {   // (Strip's own at u = 0)
            double const t = tm + h * ( SEC ? GAUSS3[g][0] : GAUSS2[g < 2 ? g : 1][0] ), W = dy * h * ( SEC ? GAUSS3[g][1] : 1. );
            double const x = x0 + t * dx, w2 = W * x * x, w3 = w2 * x;
            Vec const v = w0 + t * dw;
            xxx += w3;
            vxx += w2 * v;
            if constexpr ( SEC ) { xxxx += w3 * x; vxxx += w3 * v; low.add( w2, square( v ) ); }
        }
        Vec const own = ( xxx * ( 1. / 6. ) ) * Q.c2 - ( 0.5 * Q.ra ) * vxx;
        m[0] += own;
        mAbove[0] -= own;
        if constexpr ( SEC )
        {
            Pair *const q = reinterpret_cast<Pair*>( c + secondAt( S ) ), *const qAbove = reinterpret_cast<Pair*>( c + N + secondAt( S ) );
            Pair s = both( Q.c2, ( 1. / 6. ) * vxxx );
            s.add( -0.5 * Q.ra, low ); s.add( xxxx, Q.t3 );
            q[0].add( 1., s ); qAbove[0].add( -1., s );
        }
        if constexpr ( FMO )
        {
            double const s = L * ( 1. / 6. ) * Q.r, a = x0 + t0 * dx, b = x0 + t1 * dx;
            reinterpret_cast<Vec*>( c + N + faceMomentumAt( S ) )[6] -= ( X2 * F.a ) * Q.p + ( s * ( 2.*a + b ) ) * ( w0 + t0 * dw )
                                                                        + ( s * ( a + 2.*b ) ) * ( w0 + t1 * dw ) - ( X2 * Q.r ) * F.b;
        }
    }

    // f(p, q, vp, vq, c) for every plane c of axis A that cuts the face (min <= c < max): p where its outline goes up through c, q
    // where it comes down
    template <int A, class F>
    static MESH_INLINE void planes(Vec const (&P)[3], Vec const (&v)[3], F &&f)
    {
        int a = 0, b = 1, c = 2;
        bool even = true;
        if ( P[a][A] > P[b][A] ) { std::swap( a, b ); even = !even; }
        if ( P[b][A] > P[c][A] ) { std::swap( b, c ); even = !even; }
        if ( P[a][A] > P[b][A] ) { std::swap( a, b ); even = !even; }
        double const za = P[a][A], zb = P[b][A], zc = P[c][A];
        int k = int( std::ceil( za ) );
        if ( !( double( k ) < zc ) ) return;
        double const inv = 1. / ( zc - za ), invAB = zb > za ? 1. / ( zb - za ) : 0., invBC = zc > zb ? 1. / ( zc - zb ) : 0.;
        Vec const Pa = P[a], Pb = P[b], va = v[a], vb = v[b], D = P[c] - Pa, dv = v[c] - va;
        for (; double( k ) < zc; ++k)
        {
            double const z = double( k ), t = ( z - za ) * inv;
            Vec const l = Pa + t * D, vl = va + t * dv;
            bool const low = z < zb;
            double const s = low ? ( z - za ) * invAB : ( z - zb ) * invBC;
            Vec const from = low ? Pa : Pb, to = low ? Pb : P[c], vf = low ? va : vb, vt = low ? vb : v[c];
            Vec const u = from + s * ( to - from ), vu = vf + s * ( vt - vf );
            if ( even ) f( u, l, vu, vl, k );
            else f( l, u, vl, vu, k );
        }
    }

    // a face: its chords and level lines
    MESH_INLINE void face(Vec const (&P)[3], Vec const (&v)[3], Jump const &J, Slopes const &F, Weighted const &Q)
    {
        Vec G[3] = {};
        if constexpr ( VEL ) for (int d = 0; d < 3; ++d) G[d] = Vec{ J.g[0], J.g[1], J.g[2], FOUR ? J.p[d] : 0. };
        if constexpr ( !FLX && !MOM )
            if ( !VEL || J.w == 0. )
            {
                if ( J.w == 0. ) { lines<0, false>( P, J, F.a, G ); lines<2, false>( P, J, F.a, G ); }
                else if constexpr ( !VEL ) { lines<0, true>( P, J, F.a, G ); lines<2, true>( P, J, F.a, G ); }
                if constexpr ( FAC ) lines<1, false>( P, J, F.a, G );
                return;
            }
        auto const wanted = [&](int const d, int const c) { return !narrow || ( double( c ) > lo[d] && double( c ) <= hi[d] ); };
        planes<0>( P, v, [&](Vec const p, Vec const q, Vec const vp, Vec const vq, int const c)
                   { Part T; if ( wanted( 0, c ) && ( !narrow || inside<2>( p, q, T ) ) ) chordX( p, q, vp, vq, T, c - 1, J, F, G, Q ); } );
        planes<2>( P, v, [&](Vec const p, Vec const q, Vec const vp, Vec const vq, int const c)
                   { Part T; if ( !narrow || inside<3>( p, q, T ) ) level( p, q, vp, vq, T, c - 1, J, F, G[2], Q ); } );
        if constexpr ( FAC )
            planes<1>( P, v, [&](Vec const p, Vec const q, Vec const vp, Vec const vq, int const c)
                       { Part T; if ( wanted( 1, c ) && ( !narrow || inside<1>( p, q, T ) ) ) chordY( p, q, vp, vq, T, c - 1, J, G[1], Q ); } );
    }

    // the face's slopes; false: it goes to Cut
    static MESH_INLINE bool slopes(Vec const (&P)[3], Vec const (&v)[3], Jump const &J, double const heavy, Slopes &F)
    {
        Vec const e = P[1] - P[0], f = P[2] - P[0];
        double const det = e[0] * f[1] - e[1] * f[0], n = e[2] * f[1] - f[2] * e[1];
        if ( !( std::fabs( n ) < STEEP * std::fabs( det ) ) ) return false;
        double const inv = 1. / det;
        F.a = n * inv;
        if ( std::fabs( J.r ) * ( 1. + std::fabs( F.a ) ) > heavy ) return false;
        // (the sweep's terms are as large as the density's change along the face, whatever its area)
        if constexpr ( ( S & SUM_LINEAR ) != 0 )
            if ( std::fabs( J.p[0] ) * ( std::fabs( e[0] ) + std::fabs( e[1] ) + std::fabs( f[0] ) + std::fabs( f[1] ) ) * ( 1. + std::fabs( F.a ) ) > heavy ) return false;
        if constexpr ( VEL ) F.b = ( f[1] * inv ) * ( v[1] - v[0] ) - ( e[1] * inv ) * ( v[2] - v[0] );
        return true;
    }

    // adds a face to one of its edges ('sign': the edge's direction in its outline)
    static MESH_INLINE void join(Edge &E, double const sign, Jump const &J, Slopes const &F)
    {
        double const r = sign * J.r, w = sign * J.w, a = F.a;
        E.m += Vec{ r, r * a, w, w * a };
        if constexpr ( VEL )
        {
            Vec const G = Vec{ sign * J.g[0], sign * J.g[1], sign * J.g[2], FOUR ? sign * J.p[2] : 0. }, Ga = a * G;
            E.G0 += G; E.G1 += Ga; E.G2 += a * Ga;
            if constexpr ( FLX ) E.B += Vec{ 0., 0., 0., r * F.b[2] };
            if ( J.w != 0. ) { E.B += w * F.b; E.AB += ( w * a ) * F.b; }
        }
        E.mask |= J.mask;
        E.open |= J.w != 0.;
    }

    static MESH_INLINE void join(EdgeGradient &E, double const sign, Jump const &J, Slopes const &F)
    {
        for (int a = 0; a < 3; ++a) { E.r[a] += sign * J.d[a]; E.ra[a] += ( sign * F.a ) * J.d[a]; }
    }

    static MESH_INLINE void join(Weighted &E, double const sign, Weighted const &Q)
    {
        if ( !Q.on ) return;
        E.on = true;
        E.r += sign * Q.r; E.ra += sign * Q.ra;
        E.p += sign * Q.p; E.c1 += sign * Q.c1; E.c2 += sign * Q.c2;
        if constexpr ( SEC ) { E.h.add( sign, Q.h ); E.t1.add( sign, Q.t1 ); E.t2.add( sign, Q.t2 ); E.t3.add( sign, Q.t3 ); }
    }

    // an edge through the grid. OPEN: a face with w != 0 around it; else its sums of r, w and G are 0 (each tetrahedron around it
    // gives two of its faces with opposite signs)
    template <bool OPEN>
    MESH_INLINE void edge(Vec const p, Vec const q, Vec const vp, Vec const vq, Edge const &E, Weighted const &Q, EdgeGradient const &D = EdgeGradient())
    {
        Part T;
        if ( narrow && !inside<3>( p, q, T ) ) return;
        double const dy = q[1] - p[1], dx = q[0] - p[0], dz = q[2] - p[2], length = std::fabs( dx ) + std::fabs( dy ) + std::fabs( dz );
        Way X( p[0], q[0] ), Y( p[1], q[1] ), Z( p[2], q[2] );
        if ( narrow ) { X.part( T, lo[0], hi[0] ); Y.part( T, lo[1], hi[1] ); Z.part( T ); }
        Vec V0 = {}, dV = {};
        double const Rr = OPEN ? E.m[0] : 0., Ra = E.m[1], Ww = OPEN ? E.m[2] : 0., Wa = OPEN ? E.m[3] : 0.;
        if constexpr ( OPEN && VEL )
        {
            Vec const d = vq - vp;
            V0 = Ww * vp; dV = Ww * d;
            if constexpr ( FLX )
            {
                Vec const only = { 0., 0., 0., Rr };
                V0 += only * vp[2]; dV += only * d[2];
            }
        }
        double t0 = T.from;
        for (int left = X.n + Y.n + Z.n; ; --left)
        {
            bool const inZ = Z.t < X.t && Z.t < Y.t, inX = !inZ && X.t < Y.t;
            double const t1 = left ? ( inZ ? Z.t : inX ? X.t : Y.t ) : T.to;
            int const K = Z.i;
            long const col = X.i * ny + Y.i, at = col * nz + K;
            double *const c = cells + at * N;
            touch( col, K, K );
            mark( at, E.mask, length * ( t1 - t0 ) );
            // two Gauss points: exact for the cubics here
            double const h = 0.5 * ( t1 - t0 ), tm = 0.5 * ( t0 + t1 ), W = dy * h, off = h * 0.57735026918962576451;
            double const g1 = tm - off, g2 = tm + off;
            double const xa = p[0] + g1 * dx - X.i, xb = p[0] + g2 * dx - X.i, ua = p[2] + g1 * dz - K, ub = p[2] + g2 * dz - K;
            double const xxa = xa * xa, xxb = xb * xb;
            double const XX = 0.5 * W * ( xxa + xxb );
            double X1 = 0., XU = 0.;
            if constexpr ( OPEN ) { X1 = W * ( xa + xb ); XU = W * ( xa * ua + xb * ub ); }
            if constexpr ( !VEL )
            {
                if constexpr ( OPEN )
                {
                    *reinterpret_cast<Half*>( c ) += Half{ Rr * XU - Ra * XX, Rr * X1 };
                    *reinterpret_cast<Half*>( volume + 2 * at ) += Half{ Ww * XU - Wa * XX, Ww * X1 };
                }
                else c[0] -= Ra * XX;
            }
            else
            {
                Vec *const v = reinterpret_cast<Vec*>( c );
                double const XXU = 0.5 * W * ( xxa * ua + xxb * ub ), XXX = W * ( 1. / 3. ) * ( xxa * xa + xxb * xb );
                if constexpr ( OPEN )
                {
                    double const XUU = 0.5 * W * ( xa * ua * ua + xb * ub * ub );
                    double const XT = W * ( xa * g1 + xb * g2 ), TU = W * ( xa * ua * g1 + xb * ub * g2 ), TX = 0.5 * W * ( xxa * g1 + xxb * g2 );
                    v[0] += Vec{ Rr * XU - Ra * XX, Rr * X1, Ww * XU - Wa * XX, Ww * X1 };
                    v[1] += ( Ww * XU - Wa * XX ) * vp + ( Ww * TU - Wa * TX ) * ( vq - vp ) - XXU * E.B + XXX * E.AB
                            - XUU * E.G0 + XXU * E.G1 - ( 0.5 * XXX ) * E.G2;
                    v[2] += X1 * V0 + XT * dV - XX * E.B + XX * E.G1 - ( XU + ( K - 0.5 ) * X1 ) * E.G0;
                    v[3] += X1 * E.G0;
                }
                else
                {
                    c[0] -= Ra * XX;
                    v[1] += XXU * E.G1 - ( 0.5 * XXX ) * E.G2;
                    v[2] += XX * ( E.G1 - E.B );
                }
                if constexpr ( GRA )
                {
                    Vec *const g = reinterpret_cast<Vec*>( c + gradientAt( S ) );
                    for (int a = 0; a < 3; ++a)
                    {
                        g[a] -= XX * D.ra[a];
                        if constexpr ( OPEN ) { g[a] += XU * D.r[a]; g[3 + a] += X1 * D.r[a]; }
                    }
                }
                if constexpr ( MOM )
                    if ( Q.on )
                    {
                        Strip<S, OPEN> strip;
                        for (int g = 0; g < ( SEC ? 3 : 2 ); ++g)
                        {
                            double const t = tm + h * ( SEC ? GAUSS3[g][0] : GAUSS2[g < 2 ? g : 1][0] );
                            strip.point( W * ( SEC ? GAUSS3[g][1] : 1. ), p[0] + t * dx - X.i, p[2] + t * dz - K, vp - base + t * ( vq - vp ), Q );
                        }
                        strip.add( c, Q, K );
                    }
            }
            if ( !left ) break;
            t0 = t1;
            Z.next( inZ );
            X.next( inX );
            Y.next( !inZ && !inX );
        }
    }
};

/* The sums weighted by the density of ONE tetrahedron, from its pieces: it is cut along the grid into tetrahedra that lie in one
   cell each, whose integrals are their mass times means over their corners, so nothing cancels. For those in one cell already, and
   for the very thin or steep ones, whose terms on the shared faces (up to (rho dv/dz) dv/dz) would swamp the sums of the cells
   around them. x: the corners in cells of the block's box; v: (velocity from the block's own, 1); 'density' in the sums' unit */
template <int S>
struct Whole
{
    static constexpr bool SEC = ( S & SUM_SECOND ) != 0, FMO = ( S & SUM_FACE_MOMENTUM ) != 0;
    Block &B;
    double density;

    double *cell(int const (&at)[3])
    {
        size_t const col = size_t( at[0] ) * size_t( B.dim[1] ) + size_t( at[1] );
        reach( B.ends.data(), long( col ), at[2], at[2] );
        return B.cells() + ( col * size_t( B.dim[2] ) + size_t( at[2] ) ) * size_t( stride( S ) );
    }

    // a tetrahedron of this mass inside one cell
    void inCell(int const (&at)[3], Vec const (&v)[4], double const mass)
    {
        double *const c = cell( at );
        Vec const sum = v[0] + v[1] + v[2] + v[3];
        reinterpret_cast<Vec*>( c + momentumAt( S ) )[0] += ( 0.25 * mass ) * sum;
        if constexpr ( SEC )
        {
            Pair all = square( sum );
            for (int i = 0; i < 4; ++i) all.add( 1., square( v[i] ) );
            reinterpret_cast<Pair*>( c + secondAt( S ) )[0].add( mass * ( 1. / 20. ), all );
        }
    }

    static int below(double const x) { return int( std::ceil( x ) ) - 1; }

    // a triangle in the plane of axis X at the upper side of the cells at[X], 'weight' its density times its area seen along X
    template <int X, int D> void section(int (&at)[3], Vec const (&x)[3], Vec const (&v)[3], double const weight)
    {
        if ( !( weight > 0. ) ) return;
        if constexpr ( D == 3 )
        {   // (the plane z is kept with the cell above it)
            int to[3] = { at[0], at[1], at[2] + ( X == 2 ) };
            if ( to[2] >= B.dim[2] ) return;
            reinterpret_cast<Vec*>( cell( to ) + faceMomentumAt( S ) )[3 * X] += ( weight * ( 1. / 3. ) ) * ( v[0] + v[1] + v[2] );
        }
        else if constexpr ( D <= X ) section<X, D + 1>( at, x, v, weight );
        else
        {
            double const lo = std::min( x[0][D], std::min( x[1][D], x[2][D] ) ), hi = std::max( x[0][D], std::max( x[1][D], x[2][D] ) );
            int const first = int( std::floor( lo ) ), last = std::max( first, below( hi ) );
            if ( first == last ) { at[D] = first; section<X, D + 1>( at, x, v, weight ); return; }
            double const c = double( first + ( last - first + 1 ) / 2 );
            int in[3], nBelow = 0, nAbove = 0;
            for (int i = 0; i < 3; ++i) if ( x[i][D] < c ) in[nBelow++] = i; else in[2 - nAbove++] = i;
            int const o = nBelow == 1 ? in[0] : in[2], a = nBelow == 1 ? in[1] : in[0], b = nBelow == 1 ? in[2] : in[1];   // (o alone on its side)
            double const s = ( c - x[o][D] ) / ( x[a][D] - x[o][D] ), t = ( c - x[o][D] ) / ( x[b][D] - x[o][D] );
            Vec const xa = on<D>( x[o] + s * ( x[a] - x[o] ), c ), xb = on<D>( x[o] + t * ( x[b] - x[o] ), c );
            Vec const va = v[o] + s * ( v[a] - v[o] ), vb = v[o] + t * ( v[b] - v[o] );
            section<X, D>( at, { x[o], xa, xb }, { v[o], va, vb }, weight * s * t );
            section<X, D>( at, { xa, xb, x[b] }, { va, vb, v[b] }, weight * s * ( 1. - t ) );
            section<X, D>( at, { xa, x[a], x[b] }, { va, v[a], v[b] }, weight * ( 1. - s ) );
        }
    }

    template <int X> static MESH_INLINE Vec on(Vec v, double const c) { v[X] = c; return v; }

    // three tetrahedra that fill the wedge between the triangles (0, 1, 2) and (3, 4, 5)
    template <int X> void wedge(int (&at)[3], Vec const (&x)[6], Vec const (&v)[6], double const (&mass)[3])
    {
        cut<X>( at, { x[0], x[1], x[2], x[5] }, { v[0], v[1], v[2], v[5] }, mass[0] );
        cut<X>( at, { x[0], x[1], x[4], x[5] }, { v[0], v[1], v[4], v[5] }, mass[1] );
        cut<X>( at, { x[0], x[3], x[4], x[5] }, { v[0], v[3], v[4], v[5] }, mass[2] );
    }

    // a tetrahedron that lies in the cells at[0 .. X - 1] of the axes before X, cut at the planes of the axes from X on
    template <int X> void cut(int (&at)[3], Vec const (&x)[4], Vec const (&v)[4], double const mass)
    {
        if ( !( mass > 0. ) ) return;
        if constexpr ( X == 3 ) inCell( at, v, mass );
        else
        {
            int o[4] = { 0, 1, 2, 3 };
            for (int i = 1; i < 4; ++i) for (int j = i; j > 0 && x[o[j]][X] < x[o[j-1]][X]; --j) std::swap( o[j], o[j-1] );
            Vec const p[4] = { x[o[0]], x[o[1]], x[o[2]], x[o[3]] }, w[4] = { v[o[0]], v[o[1]], v[o[2]], v[o[3]] };
            int const first = int( std::floor( p[0][X] ) ), last = std::max( first, below( p[3][X] ) );
            if ( first == last ) { at[X] = first; cut<X + 1>( at, x, v, mass ); return; }
            int const plane = first + ( last - first + 1 ) / 2;
            double const c = double( plane );
            // the point of the edge from i to j in the plane, and how far along the edge it lies
            auto const part = [&](int const i, int const j) { return ( c - p[i][X] ) / ( p[j][X] - p[i][X] ); };
            auto const point = [&](int const i, int const j, double const t) { return on<X>( p[i] + t * ( p[j] - p[i] ), c ); };
            auto const speed = [&](int const i, int const j, double const t) { return w[i] + t * ( w[j] - w[i] ); };
            Vec q[4], u[4];                    // the section
            int const nBelow = ( p[0][X] < c ) + ( p[1][X] < c ) + ( p[2][X] < c );
            if ( nBelow == 2 )
            {
                double const s = part( 0, 2 ), t = part( 0, 3 ), f = part( 1, 2 ), g = part( 1, 3 );
                q[0] = point( 0, 2, s ); q[1] = point( 0, 3, t ); q[2] = point( 1, 2, f ); q[3] = point( 1, 3, g );
                u[0] = speed( 0, 2, s ); u[1] = speed( 0, 3, t ); u[2] = speed( 1, 2, f ); u[3] = speed( 1, 3, g );
                wedge<X>( at, { p[0], q[0], q[1], p[1], q[2], q[3] }, { w[0], u[0], u[1], w[1], u[2], u[3] },
                          { mass * s * t * ( 1. - g ), mass * s * ( 1. - f ) * g, mass * f * g } );
                wedge<X>( at, { p[2], q[0], q[2], p[3], q[1], q[3] }, { w[2], u[0], u[2], w[3], u[1], u[3] },
                          { mass * ( 1. - s ) * ( 1. - f ) * g, mass * ( 1. - s ) * t * ( 1. - g ), mass * ( 1. - t ) * ( 1. - g ) } );
            }
            else
            {   // one corner alone on its side
                int const k = nBelow == 1 ? 0 : 3, a = nBelow == 1 ? 1 : 0, b = nBelow == 1 ? 2 : 1, d = nBelow == 1 ? 3 : 2;
                double const s = part( k, a ), t = part( k, b ), f = part( k, d );
                q[0] = point( k, a, s ); q[1] = point( k, b, t ); q[2] = point( k, d, f );
                u[0] = speed( k, a, s ); u[1] = speed( k, b, t ); u[2] = speed( k, d, f );
                cut<X>( at, { p[k], q[0], q[1], q[2] }, { w[k], u[0], u[1], u[2] }, mass * s * t * f );
                wedge<X>( at, { q[0], q[1], q[2], p[a], p[b], p[d] }, { u[0], u[1], u[2], w[a], w[b], w[d] },
                          { mass * s * t * ( 1. - f ), mass * s * ( 1. - t ), mass * ( 1. - s ) } );
            }
            if constexpr ( FMO )
            {
                int from[3] = { at[0], at[1], at[2] };
                from[X] = plane - 1;
                constexpr int U = ( X + 1 ) % 3, V = ( X + 2 ) % 3;
                auto const area = [](Vec const a, Vec const b, Vec const d)
                {
                    return 0.5 * std::fabs( ( b[U] - a[U] ) * ( d[V] - a[V] ) - ( b[V] - a[V] ) * ( d[U] - a[U] ) );
                };
                section<X, 0>( from, { q[0], q[1], q[2] }, { u[0], u[1], u[2] }, density * area( q[0], q[1], q[2] ) );
                if ( nBelow == 2 ) section<X, 0>( from, { q[1], q[2], q[3] }, { u[1], u[2], u[3] }, density * area( q[1], q[2], q[3] ) );
            }
        }
    }
};

} // namespace meshFaces

#endif
