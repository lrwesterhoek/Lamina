/* The smoothest displacement and velocity fields through the particles (smooth_sheet.h). */

#include "smooth_sheet.h"

#if defined(PHASE_SPACE) && NO_DIM==3

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <omp.h>

#include "analysis/base/batch_fft.cc"      // (this unit's own copy: the programs do not link lamina's objects)
#include "env_knobs.h"

namespace smoothSheet {

namespace {

// ------------------------------------------------------------------ the method's numbers (lengths in particle spacings)
constexpr double kMesh = 2.;                      // mesh nodes a spacing
constexpr double kK0 = 0.3;                       // the prior's turn-over, of the particles' Nyquist wave number
constexpr double kNoise[2] = { 0.01, 0.03 };      // noise variance over the local scatter's: displacement, velocity
constexpr double kTrend = 1., kAmplitude = 0.6;   // the Gaussian widths of the trend and of the local scatter
constexpr int    kTrendPasses = 3;                // the trend: smoothed, then twice what the smoothing left
constexpr float  kLeast = 1e-6f;                  // the least local variance, of the mean one
constexpr double kTolerance = 1e-3;               // of the residual
constexpr int    kMaxRounds = 100;
constexpr int    kNear = 20;                      // the preconditioner's neighbours ...
constexpr double kReach = 3.5;                    // ... none of them farther than this
constexpr double kPad = 6., kBlend = 2.;          // a block's border, and half the width of the seams' blend
constexpr double kLargest = 256.;                 // the longest block, without its border

// two fields at a time: a pair's values at a particle, and its mesh as one complex field (every filter here is real and
// even, so the two never mix)
typedef float V2 __attribute__((vector_size(8)));
typedef float V8 __attribute__((vector_size(32)));

template <class T>
struct Buffer                                     // not initialised: the threads that use it touch it first
{
    std::unique_ptr<T[]> p;
    size_t n = 0;
    void resize(size_t const m) { p.reset(); p.reset( new T[m] ); n = m; }
    void clear() { p.reset(); n = 0; }
    T &operator[](size_t const i) { return p[i]; }
    T const &operator[](size_t const i) const { return p[i]; }
    T *data() { return p.get(); }
    T const *data() const { return p.get(); }
};

// the uniform cubic B-spline's weights of the nodes -1, 0, 1, 2 at 0 <= t < 1
inline void splineWeights(float const t, float w[4])
{
    float const s = 1.f - t;
    w[0] = s * s * s * ( 1.f / 6.f );
    w[1] = ( ( 3.f * t - 6.f ) * t * t + 4.f ) * ( 1.f / 6.f );
    w[3] = t * t * t * ( 1.f / 6.f );
    w[2] = 1.f - w[0] - w[1] - w[3];
}

// a random rank of its own for every particle
inline uint32_t rankOf(uint64_t x)
{
    x ^= x >> 33; x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull;
    return uint32_t( x >> 32 );
}

// the next length whose transform is quick
long quickLength(long n)
{
    for (;; ++n)
    {
        long m = n;
        for (long const p : { 2, 3, 5, 7 }) while ( m % p == 0 ) m /= p;
        if ( m == 1 and n % 2 == 0 ) return n;
    }
}

// one axis of a block: its core [c0, c1) in nodes of the box's mesh, and where its own mesh starts
struct Axis { long c0, c1, origin; };

// a site of the output lattice as a block sees it: its index along the axis, the first of its 4 nodes, their weights, its share
struct Site { size_t at; long node; float w[4], share; };

class Block
{
public:
    Block(Particles const &particles, Plan const &plan, Axis const axes[3], size_t const sites, double const unit[2], double const bulk[6])
        : P( particles ), plan_( plan ), unit_{ unit[0], unit[1] },
          bulk_{ bulk[0], bulk[1], bulk[2], bulk[3], bulk[4], bulk[5] }, M( plan.mesh ), m( plan.blockMesh ), stride( size_t( m ) + 4 ), n( sites ), fft( int( m ) )
    {
        for (int d = 0; d < 3; ++d) axis[d] = axes[d];
        nPencil = std::max( 1l, 2 * ( m / 32 ) );
    }

    void run(std::vector<float> &disp, std::vector<float> &vel, Report &report, std::function<void()> const &step);

private:
    Particles const &P;
    Plan const &plan_;
    double const unit_[2];        // the displacements' and the velocities' rms: two fields that share a transform are of one size
    double const bulk_[6];        // the six fields' means over the box: the trend where no particle is near
    long const M, m;              // the box's mesh, the block's
    size_t const stride;          // a row of the mesh with its ghost nodes: -1 before it, m and m + 1 after it
    size_t const n;               // the output lattice's side
    Axis axis[3];
    lamina::BatchFft const fft;
    long nPencil;                 // pencils of 16 nodes or more along x and y: those of a colour (even, odd) never write to one node
    size_t N = 0;                 // the block's particles, sorted by pencil, then z
    std::vector<size_t> pencil;   // each one's first
    Buffer<uint32_t> slot;        // which particle of the box
    struct Place { float t[3]; int16_t i[3]; int16_t unused; };
    Buffer<Place> place;          // the node before it and the way to the next
    Buffer<uint32_t> nearAt;      // the preconditioner: kNear a particle (the rest of a short row: kNone)
    Buffer<float> nearBy, diagonal;
    static constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();
    std::vector<Site> site[3];

    size_t nodes() const { return size_t( m ) * size_t( m ) * stride; }
    long wrap(long const i) const { return i < 0 ? i + m : i >= m ? i - m : i; }

    void takeParticles();
    void factorise();
    void precondition(V2 const *r, V2 *y, V2 *tmp) const;
    void spread(V2 const *x, V2 *mesh) const;
    void gather(V2 *mesh, V2 *y) const;
    template <class Filter> void convolve(V2 *mesh, Filter const &filter) const;
    void smooth(V2 *mesh, double const width) const;
    void prior(V2 *mesh) const;
    double priorVariance() const;
    void ghosts(V2 *mesh) const;
    void onSites(int const pair, V2 *mesh, V2 *scale, std::vector<float> &disp, std::vector<float> &vel) const;
    // body(first, last) for every pencil in parallel, those of one colour at a time
    template <class Body> void byColour(Body const &body) const
    {
        for (int colour = 0; colour < 4; ++colour)
        {
            #pragma omp parallel for collapse(2) schedule(dynamic)
            for (long a = colour / 2; a < nPencil; a += 2)
                for (long b = colour % 2; b < nPencil; b += 2)
                {
                    size_t const p = size_t( a * nPencil + b );
                    body( pencil[p], pencil[p+1] );
                }
        }
    }
    template <class Body> void byPencil(Body const &body) const
    {
        #pragma omp parallel for schedule(dynamic)
        for (long p = 0; p < nPencil * nPencil; ++p) body( pencil[size_t( p )], pencil[size_t( p ) + 1] );
    }
};

// the particles whose starting positions lie on the block's mesh, sorted
void Block::takeParticles()
{
    size_t const all = P.size();
    double const toMesh = double( M ) / 4294967296.;
    // the border beyond the seams' blend: what is left of the mesh after it stays empty
    double width[3];
    for (int d = 0; d < 3; ++d)
        width[d] = plan_.blocks == 1 ? double( M )
                 : double( axis[d].c1 - axis[d].c0 ) + 2. * ( kPad + kBlend ) * double( M ) / plan_.spacings;
    auto local = [&](size_t const i, double x[3]) {
        for (int d = 0; d < 3; ++d)
        {
            x[d] = double( P.q[3*i + size_t( d )] ) * toMesh - double( axis[d].origin );
            if ( x[d] < 0. ) x[d] += double( M );
            else if ( x[d] >= double( M ) ) x[d] -= double( M );
            if ( not ( x[d] < width[d] ) ) return false;
        }
        return true;
    };
    size_t const kChunk = size_t( 1 ) << 16, chunks = ( all + kChunk - 1 ) / kChunk;
    std::vector<size_t> first( chunks + 1, 0 );
    #pragma omp parallel for schedule(static)
    for (size_t c = 0; c < chunks; ++c)
    {
        size_t k = 0;
        double x[3];
        for (size_t i = c * kChunk; i < std::min( all, ( c + 1 ) * kChunk ); ++i) k += local( i, x );
        first[c+1] = k;
    }
    for (size_t c = 0; c < chunks; ++c) first[c+1] += first[c];
    N = first[chunks];
    Buffer<uint32_t> key, found;
    Buffer<Place> at;
    key.resize( N ); found.resize( N ); at.resize( N );
    #pragma omp parallel for schedule(static)
    for (size_t c = 0; c < chunks; ++c)
    {
        size_t k = first[c];
        double x[3];
        for (size_t i = c * kChunk; i < std::min( all, ( c + 1 ) * kChunk ); ++i)
        {
            if ( not local( i, x ) ) continue;
            Place &o = at[k];
            for (int d = 0; d < 3; ++d)
            {
                double const f = std::floor( x[d] );
                o.i[d] = int16_t( std::min( long( f ), m - 1 ) );
                o.t[d] = float( x[d] - double( o.i[d] ) );
            }
            o.unused = 0;
            long const a = long( o.i[0] ) * nPencil / m, b = long( o.i[1] ) * nPencil / m;
            key[k] = uint32_t( ( a * nPencil + b ) * m + long( o.i[2] ) );
            found[k++] = uint32_t( i );
        }
    }
    size_t const keys = size_t( nPencil * nPencil * m );
    std::vector<size_t> start( keys + 1, 0 );
    for (size_t k = 0; k < N; ++k) ++start[key[k] + 1];
    for (size_t k = 0; k < keys; ++k) start[k+1] += start[k];
    pencil.resize( size_t( nPencil * nPencil ) + 1 );
    for (size_t p = 0; p < pencil.size(); ++p) pencil[p] = start[p * size_t( m )];
    slot.resize( N ); place.resize( N );
    for (size_t k = 0; k < N; ++k)
    {
        size_t const to = start[key[k]]++;
        slot[to] = found[k];
        place[to] = at[k];
    }
}

/* The preconditioner: the kernel's inverse is about V^T V, where the row of V for a particle holds its own best estimate from
   the 20 nearest particles of lower rank (minus their weights, and 1), over the root of the variance that leaves. */
void Block::factorise()
{
    double const perNode = plan_.spacings / double( M );         // spacings a node
    // the prior's kernel (1 + x) exp(-x), x = k0 r, in a table
    double const kStep = 1. / 256.;
    std::vector<float> table( size_t( 8. / kStep ) + 2 );
    for (size_t i = 0; i < table.size(); ++i)
    {
        double const x = kK0 * M_PI * double( i ) * kStep;
        table[i] = float( ( 1. + x ) * std::exp( -x ) );
    }
    auto kernel = [&](float const r2) {
        float const r = std::min( std::sqrt( r2 ), 7.99f ) * float( 1. / kStep );
        int const i = int( r );
        float const t = r - float( i );
        return table[size_t( i )] * ( 1.f - t ) + table[size_t( i ) + 1] * t;
    };
    // the particles by cells of a spacing or more
    long const nc = std::max( 1l, long( double( m ) * perNode ) );
    struct Near { float x[3]; uint32_t rank, at; };
    std::vector<size_t> start( size_t( nc * nc * nc ) + 1, 0 );
    Buffer<Near> near;
    Buffer<uint32_t> cell;
    near.resize( N ); cell.resize( N );
    #pragma omp parallel for schedule(static)
    for (size_t p = 0; p < N; ++p)
    {
        long c[3];
        for (int d = 0; d < 3; ++d) c[d] = std::min( nc - 1, long( ( double( place[p].i[d] ) + double( place[p].t[d] ) ) * double( nc ) / double( m ) ) );
        cell[p] = uint32_t( ( c[0] * nc + c[1] ) * nc + c[2] );
    }
    for (size_t p = 0; p < N; ++p) ++start[size_t( cell[p] ) + 1];
    for (size_t c = 0; c + 1 < start.size(); ++c) start[c+1] += start[c];
    {
        std::vector<size_t> to( start.begin(), start.end() - 1 );
        for (size_t p = 0; p < N; ++p)
        {
            Near &o = near[to[cell[p]]++];
            for (int d = 0; d < 3; ++d) o.x[d] = float( ( double( place[p].i[d] ) + double( place[p].t[d] ) ) * perNode );
            o.rank = rankOf( slot[p] );
            o.at = uint32_t( p );
        }
    }
    float const L = float( double( m ) * perNode ), half = 0.5f * L;
    double const cellSize = double( L ) / double( nc );
    nearAt.resize( N * size_t( kNear ) ); nearBy.resize( N * size_t( kNear ) ); diagonal.resize( N );
    #pragma omp parallel
    {
        struct Found { float r2, x[3]; uint32_t at; };
        std::vector<Found> found;
        #pragma omp for collapse(2) schedule(dynamic)
        for (long ci = 0; ci < nc; ++ci)
        for (long cj = 0; cj < nc; ++cj)
        for (long ck = 0; ck < nc; ++ck)
        {
            size_t const here = size_t( ( ci * nc + cj ) * nc + ck );
            for (size_t e = start[here]; e < start[here+1]; ++e)
            {
                Near const &o = near[e];
                // first where 20 of lower rank are to be expected (a share rank / 2^32 of the particles has one), then all the way
                double const share = std::max( 1e-3, double( o.rank ) / 4294967296. );
                double reach = std::min( kReach, 1.1 * std::cbrt( double( kNear ) * 3. / ( 4. * M_PI * share ) ) );
                for (;;)
                {
                    found.clear();
                    long const w = std::min( long( std::ceil( reach / cellSize ) ), ( nc - 1 ) / 2 );   // (a small box: every cell once)
                    float const far2 = float( reach * reach );
                    auto take = [&](size_t const row, long const c0, long const c1) {   // cells c0 .. c1 of a row along z
                        for (size_t s = start[row + size_t( c0 )]; s < start[row + size_t( c1 ) + 1]; ++s)
                        {
                            Near const &q = near[s];
                            Found f;
                            f.r2 = 0.f;
                            for (int d = 0; d < 3; ++d)
                            {
                                float y = q.x[d] - o.x[d];
                                y -= y > half ? L : y < -half ? -L : 0.f;
                                f.x[d] = y;
                                f.r2 += y * y;
                            }
                            f.at = q.at;
                            if ( q.rank < o.rank and f.r2 < far2 ) found.push_back( f );
                        }
                    };
                    for (long a = ci - w; a <= ci + w; ++a)
                        for (long b = cj - w; b <= cj + w; ++b)
                        {
                            size_t const row = size_t( ( ( a + nc ) % nc * nc + ( b + nc ) % nc ) * nc );
                            take( row, std::max( 0l, ck - w ), std::min( nc - 1, ck + w ) );
                            if ( ck - w < 0 ) take( row, ck - w + nc, nc - 1 );
                            if ( ck + w >= nc ) take( row, 0, ck + w - nc );
                        }
                    if ( found.size() >= size_t( kNear ) or not ( reach < kReach ) ) break;
                    reach = kReach;
                }
                auto const nearer = [](Found const &p, Found const &q) { return p.r2 != q.r2 ? p.r2 < q.r2 : p.at < q.at; };
                if ( found.size() > size_t( kNear ) )
                {
                    std::nth_element( found.begin(), found.begin() + kNear, found.end(), nearer );
                    found.resize( size_t( kNear ) );
                }
                // the weights: C w = c, by Cholesky's factor, a column at a time
                int const k = int( found.size() );
                float C[kNear][kNear], c[kNear], w[kNear];
                for (int i = 0; i < k; ++i)
                {
                    c[i] = kernel( found[size_t( i )].r2 );
                    for (int j = i; j < k; ++j)
                    {
                        float r2 = 0.f;
                        for (int d = 0; d < 3; ++d) { float const y = found[size_t( i )].x[d] - found[size_t( j )].x[d]; r2 += y * y; }
                        C[i][j] = kernel( r2 );
                    }
                    C[i][i] = 1.f + float( kNoise[0] );
                }
                for (int i = 0; i < k; ++i)
                {
                    float const inv = 1.f / std::sqrt( C[i][i] );
                    for (int j = i; j < k; ++j) C[i][j] *= inv;
                    for (int l = i + 1; l < k; ++l)
                        for (int j = l; j < k; ++j) C[l][j] -= C[i][l] * C[i][j];
                }
                float left = 1.f + float( kNoise[0] );
                for (int i = 0; i < k; ++i) w[i] = c[i];
                for (int i = 0; i < k; ++i)
                {
                    w[i] /= C[i][i];
                    left -= w[i] * w[i];
                    for (int j = i + 1; j < k; ++j) w[j] -= C[i][j] * w[i];
                }
                for (int i = k - 1; i >= 0; --i)
                {
                    for (int j = i + 1; j < k; ++j) w[i] -= C[i][j] * w[j];
                    w[i] /= C[i][i];
                }
                float const scale = 1.f / std::sqrt( std::max( left, 1e-4f ) );
                size_t const row = size_t( o.at ) * size_t( kNear );
                diagonal[o.at] = scale;
                for (int i = 0; i < kNear; ++i)
                {
                    nearAt[row + size_t( i )] = i < k ? found[size_t( i )].at : kNone;
                    nearBy[row + size_t( i )] = i < k ? -w[i] * scale : 0.f;
                }
            }
        }
    }
}

void Block::precondition(V2 const *r, V2 *y, V2 *tmp) const
{
    byPencil( [&](size_t const a, size_t const b) {
        for (size_t p = a; p < b; ++p)
        {
            V2 s = r[p] * diagonal[p];
            uint32_t const *const at = &nearAt[p * size_t( kNear )];
            float const *const by = &nearBy[p * size_t( kNear )];
            for (int i = 0; i < kNear and at[i] != kNone; ++i) s += r[at[i]] * by[i];
            tmp[p] = s;
            y[p] = s * diagonal[p];
        }
    } );
    byColour( [&](size_t const a, size_t const b) {   // (a neighbour lies within 3.5 spacings, 7 nodes: less than half a pencil)
        for (size_t p = a; p < b; ++p)
        {
            uint32_t const *const at = &nearAt[p * size_t( kNear )];
            float const *const by = &nearBy[p * size_t( kNear )];
            for (int i = 0; i < kNear and at[i] != kNone; ++i) y[at[i]] += tmp[p] * by[i];
        }
    } );
}

// a particle's 4 weights along z, each twice, for the 4 complex nodes of a row
inline V8 rowWeights(float const w[4])
{
    return V8{ w[0], w[0], w[1], w[1], w[2], w[2], w[3], w[3] };
}

void Block::spread(V2 const *x, V2 *mesh) const
{
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < m; ++i) std::memset( static_cast<void *>( mesh + size_t( i * m ) * stride ), 0, size_t( m ) * stride * sizeof(V2) );
    byColour( [&](size_t const a, size_t const b) {
        for (size_t p = a; p < b; ++p)
        {
            Place const &o = place[p];
            float wx[4], wy[4], wz[4];
            splineWeights( o.t[0], wx ); splineWeights( o.t[1], wy ); splineWeights( o.t[2], wz );
            V2 const f = x[p];
            V8 const row = rowWeights( wz ) * V8{ f[0], f[1], f[0], f[1], f[0], f[1], f[0], f[1] };
            size_t line[4];
            for (int j = 0; j < 4; ++j) line[j] = size_t( wrap( long( o.i[1] ) + j - 1 ) ) * stride + size_t( o.i[2] );
            for (int i = 0; i < 4; ++i)
            {
                V2 *const plane = mesh + size_t( wrap( long( o.i[0] ) + i - 1 ) * m ) * stride;
                for (int j = 0; j < 4; ++j)
                {
                    V8 s;
                    std::memcpy( &s, plane + line[j], sizeof s );
                    s += row * ( wx[i] * wy[j] );
                    std::memcpy( static_cast<void *>( plane + line[j] ), &s, sizeof s );
                }
            }
        }
    } );
    // (node k of a row is entry k + 1)
    #pragma omp parallel for schedule(static)
    for (long r = 0; r < m * m; ++r)
    {
        V2 *const row = mesh + size_t( r ) * stride;
        row[m] += row[0];
        row[1] += row[m+1];
        row[2] += row[m+2];
    }
}

void Block::ghosts(V2 *mesh) const
{
    #pragma omp parallel for schedule(static)
    for (long r = 0; r < m * m; ++r)
    {
        V2 *const row = mesh + size_t( r ) * stride;
        row[0] = row[m];
        row[m+1] = row[1];
        row[m+2] = row[2];
    }
}

void Block::gather(V2 *mesh, V2 *y) const
{
    ghosts( mesh );
    byPencil( [&](size_t const a, size_t const b) {
        for (size_t p = a; p < b; ++p)
        {
            Place const &o = place[p];
            float wx[4], wy[4], wz[4];
            splineWeights( o.t[0], wx ); splineWeights( o.t[1], wy ); splineWeights( o.t[2], wz );
            size_t line[4];
            for (int j = 0; j < 4; ++j) line[j] = size_t( wrap( long( o.i[1] ) + j - 1 ) ) * stride + size_t( o.i[2] );
            V8 sum = {};
            for (int i = 0; i < 4; ++i)
            {
                V2 const *const plane = mesh + size_t( wrap( long( o.i[0] ) + i - 1 ) * m ) * stride;
                for (int j = 0; j < 4; ++j)
                {
                    V8 s;
                    std::memcpy( &s, plane + line[j], sizeof s );
                    sum += s * ( wx[i] * wy[j] );
                }
            }
            sum *= rowWeights( wz );
            y[p] = V2{ sum[0] + sum[2] + sum[4] + sum[6], sum[1] + sum[3] + sum[5] + sum[7] };
        }
    } );
}

// The mesh times filter( j, Y, Z ) in Fourier space (j, Y, Z the wave numbers' indices), 1 / m^3 with it: along z and y plane by
// plane, along x with the filter between the two transforms, and back.
template <class Filter>
void Block::convolve(V2 *mesh, Filter const &filter) const
{
    constexpr int W = lamina::BatchFft::W;
    constexpr int B = 4;                         // the x lines go B batches at a time (a plane's nodes lie together)
    size_t const len = size_t( 2 * W ) * size_t( m );
    #pragma omp parallel
    {
        std::vector<float> raw( ( size_t( B ) + 1 ) * len + 16 );
        float *const buf = reinterpret_cast<float *>( ( reinterpret_cast<uintptr_t>( raw.data() ) + 63 ) & ~uintptr_t( 63 ) );
        float *const work = buf + size_t( B ) * len;
        auto planeLines = [&](V2 *const plane, bool const back) {
            auto alongZ = [&] {
                for (long y = 0; y < m; y += W)
                {
                    int const k = int( std::min<long>( W, m - y ) );
                    for (int l = 0; l < k; ++l)
                    {
                        V2 const *const row = plane + size_t( y + l ) * stride + 1;
                        for (long z = 0; z < m; ++z) { buf[2*W*z + l] = row[z][0]; buf[2*W*z + W + l] = row[z][1]; }
                    }
                    for (int l = k; l < W; ++l) for (long z = 0; z < m; ++z) buf[2*W*z + l] = buf[2*W*z + W + l] = 0.f;
                    float const *const r = back ? fft.backward( buf, work ) : fft.forward( buf, work );
                    for (int l = 0; l < k; ++l)
                    {
                        V2 *const row = plane + size_t( y + l ) * stride + 1;
                        for (long z = 0; z < m; ++z) row[z] = V2{ r[2*W*z + l], r[2*W*z + W + l] };
                    }
                }
            };
            auto alongY = [&] {
                for (long z = 0; z < m; z += W)
                {
                    int const k = int( std::min<long>( W, m - z ) );
                    for (long y = 0; y < m; ++y)
                    {
                        V2 const *const row = plane + size_t( y ) * stride + 1 + z;
                        for (int l = 0; l < k; ++l) { buf[2*W*y + l] = row[l][0]; buf[2*W*y + W + l] = row[l][1]; }
                        for (int l = k; l < W; ++l) buf[2*W*y + l] = buf[2*W*y + W + l] = 0.f;
                    }
                    float const *const r = back ? fft.backward( buf, work ) : fft.forward( buf, work );
                    for (long y = 0; y < m; ++y)
                    {
                        V2 *const row = plane + size_t( y ) * stride + 1 + z;
                        for (int l = 0; l < k; ++l) row[l] = V2{ r[2*W*y + l], r[2*W*y + W + l] };
                    }
                }
            };
            if ( back ) { alongY(); alongZ(); } else { alongZ(); alongY(); }
        };
        #pragma omp for schedule(static)
        for (long x = 0; x < m; ++x) planeLines( mesh + size_t( x * m ) * stride, false );
        #pragma omp for schedule(static)
        for (long y = 0; y < m; ++y)
            for (long z0 = 0; z0 < m; z0 += B * W)
            {
                long const k = std::min<long>( B * W, m - z0 );
                int const batches = int( ( k + W - 1 ) / W );
                for (long x = 0; x < m; ++x)
                {
                    V2 const *const row = mesh + size_t( x * m + y ) * stride + 1 + z0;
                    for (int b = 0; b < batches; ++b)
                    {
                        float *const to = buf + size_t( b ) * len + size_t( 2 * W * x );
                        int const have = int( std::min<long>( W, k - b * W ) );
                        for (int l = 0; l < have; ++l) { to[l] = row[b * W + l][0]; to[W + l] = row[b * W + l][1]; }
                        for (int l = have; l < W; ++l) to[l] = to[W + l] = 0.f;
                    }
                }
                float *out[B];
                for (int b = 0; b < batches; ++b)
                {
                    float *const in = buf + size_t( b ) * len;
                    float *const f = fft.forward( in, work );
                    filter( f, y, z0 + b * W );
                    float *const r = fft.backward( f, f == in ? work : in );
                    if ( r != in ) std::memcpy( in, r, len * sizeof(float) );
                    out[b] = in;
                }
                for (long x = 0; x < m; ++x)
                {
                    V2 *const row = mesh + size_t( x * m + y ) * stride + 1 + z0;
                    for (int b = 0; b < batches; ++b)
                    {
                        float const *const r = out[b] + size_t( 2 * W * x );
                        int const have = int( std::min<long>( W, k - b * W ) );
                        for (int l = 0; l < have; ++l) row[b * W + l] = V2{ r[l], r[W + l] };
                    }
                }
            }
        #pragma omp for schedule(static)
        for (long x = 0; x < m; ++x) planeLines( mesh + size_t( x * m ) * stride, true );
    }
}

// a wave number's index along an axis, of the particles' Nyquist wave number
inline double waveOf(long const i, long const m, double const spacingsAcross) { return double( i <= m / 2 ? i : i - m ) * 2. / spacingsAcross; }

// a Gaussian of 'width' spacings
void Block::smooth(V2 *mesh, double const width) const
{
    constexpr int W = lamina::BatchFft::W;
    double const across = plan_.spacings * double( m ) / double( M );
    std::vector<float> g( size_t( m + W ), 0.f );
    for (long i = 0; i < m; ++i)
    {
        double const k = waveOf( i, m, across ) * M_PI;
        g[size_t( i )] = float( std::exp( -0.5 * k * k * width * width ) / double( m ) );
    }
    convolve( mesh, [&](float *f, long const y, long const z) {
        for (long x = 0; x < m; ++x)
        {
            float const a = g[size_t( x )] * g[size_t( y )];
            for (int l = 0; l < W; ++l)
            {
                float const s = a * g[size_t( z + l )];
                f[2*W*x + l] *= s;
                f[2*W*x + W + l] *= s;
            }
        }
    } );
}

// The prior's convolution as the spline's coefficients need it: the spectrum over the square of the spline's own transform.
void Block::prior(V2 *mesh) const
{
    constexpr int W = lamina::BatchFft::W;
    double const across = plan_.spacings * double( m ) / double( M );
    std::vector<float> g( size_t( m + W ), 0.f ), k2( size_t( m + W ), 0.f );
    for (long i = 0; i < m; ++i)
    {
        double const x = M_PI * double( i <= m / 2 ? i : i - m ) / double( m ), s = i ? std::sin( x ) / x : 1., k = waveOf( i, m, across );
        g[size_t( i )] = float( ( 1. + kK0 * kK0 ) / ( std::pow( s, 8 ) * double( m ) ) );
        k2[size_t( i )] = float( k * k );
    }
    convolve( mesh, [&](float *f, long const y, long const z) {
        for (long x = 0; x < m; ++x)
        {
            float const a = g[size_t( x )] * g[size_t( y )], k = k2[size_t( x )] + k2[size_t( y )] + float( kK0 * kK0 );
            for (int l = 0; l < W; ++l)
            {
                float const c = k + k2[size_t( z + l )];
                float const s = a * g[size_t( z + l )] / ( c * c * c );
                f[2*W*x + l] *= s;
                f[2*W*x + W + l] *= s;
            }
        }
    } );
}

// the prior's variance: the kernel at distance 0
double Block::priorVariance() const
{
    double const across = plan_.spacings * double( m ) / double( M ), top = std::pow( 1. + kK0 * kK0, 3 );
    double sum = 0.;
    #pragma omp parallel for reduction(+:sum) schedule(static)
    for (long i = 0; i < m; ++i)
    {
        double const a = waveOf( i, m, across );
        double part = 0.;
        for (long j = 0; j < m; ++j)
        {
            double const b = waveOf( j, m, across );
            for (long k = 0; k <= m / 2; ++k)
            {
                double const c = waveOf( k, m, across ), s = a * a + b * b + c * c + kK0 * kK0;
                part += ( k == 0 or 2 * k == m ? 1. : 2. ) / ( s * s * s );
            }
        }
        sum += part;
    }
    return sum * top / ( double( m ) * double( m ) * double( m ) );
}

// The splines of the pair (their coefficients on 'mesh'), times exp( those of 'scale' ), at the output's sites, by their share
// in them, added to components 2 'pair' and 2 'pair' + 1 of (displacement, velocity).
void Block::onSites(int const pair, V2 *mesh, V2 *scale, std::vector<float> &disp, std::vector<float> &vel) const
{
    ghosts( mesh );
    if ( scale ) ghosts( scale );
    float *out[2];
    V2 const unit = { float( unit_[2 * pair < 3 ? 0 : 1] ), float( unit_[2 * pair + 1 < 3 ? 0 : 1] ) };
    for (int c = 0; c < 2; ++c) out[c] = ( 2 * pair + c < 3 ? disp.data() : vel.data() ) + ( 2 * pair + c ) % 3;
    // the amplitudes: of the displacement (.re) and of the velocity (.im)
    int const amp[2] = { 2 * pair < 3 ? 0 : 1, 2 * pair + 1 < 3 ? 0 : 1 };
    size_t const plane = size_t( m ) * stride;
    #pragma omp parallel
    {
        Buffer<V2> flat, row;
        flat.resize( ( scale ? 2 : 1 ) * plane );
        row.resize( ( scale ? 2 : 1 ) * stride );
        #pragma omp for schedule(dynamic)
        for (size_t ix = 0; ix < site[0].size(); ++ix)
        {
            Site const &x = site[0][ix];
            for (int q = 0; q < ( scale ? 2 : 1 ); ++q)
            {
                V2 const *const from = q ? scale : mesh;
                V2 const *f[4];
                for (int i = 0; i < 4; ++i) f[i] = from + size_t( wrap( x.node + i ) ) * plane;
                V2 *const to = flat.data() + size_t( q ) * plane;
                for (size_t e = 0; e < plane; ++e) to[e] = f[0][e] * x.w[0] + f[1][e] * x.w[1] + f[2][e] * x.w[2] + f[3][e] * x.w[3];
            }
            for (Site const &y : site[1])
            {
                for (int q = 0; q < ( scale ? 2 : 1 ); ++q)
                {
                    V2 const *f[4];
                    for (int i = 0; i < 4; ++i) f[i] = flat.data() + size_t( q ) * plane + size_t( wrap( y.node + i ) ) * stride;
                    V2 *const to = row.data() + size_t( q ) * stride;
                    for (size_t e = 0; e < stride; ++e) to[e] = f[0][e] * y.w[0] + f[1][e] * y.w[1] + f[2][e] * y.w[2] + f[3][e] * y.w[3];
                }
                float const share = x.share * y.share;
                size_t const line = ( x.at * n + y.at ) * n;
                for (Site const &z : site[2])
                {
                    // (site.node: the first of the four, -1 at the least: entry node + 1 of the row)
                    V2 const *const f = row.data() + ( z.node + 1 );
                    V2 v = f[0] * z.w[0] + f[1] * z.w[1] + f[2] * z.w[2] + f[3] * z.w[3];
                    if ( scale )
                    {
                        V2 const *const g = f + stride;
                        V2 const a = g[0] * z.w[0] + g[1] * z.w[1] + g[2] * z.w[2] + g[3] * z.w[3];
                        if ( amp[0] == amp[1] ) v *= std::exp( a[amp[0]] );
                        else { v[0] *= std::exp( a[amp[0]] ); v[1] *= std::exp( a[amp[1]] ); }
                    }
                    v *= unit * ( share * z.share );
                    size_t const s = 3 * ( line + z.at );
                    out[0][s] += v[0];
                    out[1][s] += v[1];
                }
            }
        }
    }
}

void Block::run(std::vector<float> &disp, std::vector<float> &vel, Report &report, std::function<void()> const &step)
{
    takeParticles();
    // the output's sites this block has a share in
    double const blend = plan_.blocks == 1 ? 0. : kBlend * double( M ) / plan_.spacings;
    for (int d = 0; d < 3; ++d)
        for (size_t j = 0; j < n; ++j)
        {
            // (the node before the site and the way to the next, from integers)
            long const node = long( j * size_t( M ) / n );
            double const t = double( j * size_t( M ) % n ) / double( n );
            Site s;
            s.at = j;
            s.share = 1.f;
            double x = double( node ) + t;
            if ( plan_.blocks > 1 )
            {   // the smooth step from 0 at the seam - blend to 1 at the seam + blend; the next block has the rest
                auto rise = [&](double const seam, double const at) {
                    double const u = std::min( 1., std::max( 0., ( at - seam ) / ( 2. * blend ) + 0.5 ) );
                    return u * u * ( 3. - 2. * u );
                };
                double const lo = double( axis[d].c0 ), hi = double( axis[d].c1 );
                if ( x < lo - blend ) x += double( M );
                if ( x >= lo - blend + double( M ) ) x -= double( M );
                if ( x > hi + blend ) continue;
                s.share = float( rise( lo, x ) - rise( hi, x ) );
                if ( not ( s.share > 0.f ) ) continue;
            }
            long i = node - axis[d].origin;
            i = ( i % M + M ) % M;
            s.node = i - 1;
            splineWeights( float( t ), s.w );
            site[d].push_back( s );
        }
    if ( N == 0 or site[0].empty() ) return;

    factorise();
    step();
    Buffer<V2> mesh, scale;
    mesh.resize( nodes() );
    scale.resize( nodes() );
    Buffer<V2> res[3], x, r, z, d, y, tmp;
    for (Buffer<V2> *b : { &res[0], &res[1], &res[2], &x, &r, &z, &d, &y, &tmp }) b->resize( N );

    // the trend: what the values' Gaussian mean leaves of them, three times over; every part goes to the sites
    float const u = float( 1. / unit_[0] ), v = float( 1. / unit_[1] );
    #pragma omp parallel for schedule(static)
    for (size_t p = 0; p < N; ++p)
    {
        size_t const s = 3 * size_t( slot[p] );
        float const *const a = &P.disp[s], *const b = &P.vel[s];
        res[0][p] = V2{ a[0], a[1] } * u; res[1][p] = V2{ a[2] * u, b[0] * v }; res[2][p] = V2{ b[1], b[2] } * v;
        x[p] = V2{ 1.f, 0.f };
    }
    Buffer<float> weight;                 // one over the smoothed number of particles (0: none near)
    weight.resize( nodes() );
    auto count = [&](double const width) {
        spread( x.data(), mesh.data() );
        smooth( mesh.data(), width );
        #pragma omp parallel for schedule(static)
        for (size_t e = 0; e < nodes(); ++e) weight[e] = mesh[e][0] > 1e-4f ? 1.f / mesh[e][0] : 0.f;
    };
    count( kTrend );
    for (int pair = 0; pair < 3; ++pair)
        for (int pass = 0; pass < kTrendPasses; ++pass)
        {
            spread( res[pair].data(), mesh.data() );
            smooth( mesh.data(), kTrend );
            V2 const far = pass ? V2{ 0.f, 0.f } : V2{ float( bulk_[2*pair] ) * ( pair < 2 ? u : v ), float( bulk_[2*pair + 1] ) * ( pair < 1 ? u : v ) };
            #pragma omp parallel for schedule(static)
            for (size_t e = 0; e < nodes(); ++e) mesh[e] = weight[e] > 0.f ? mesh[e] * weight[e] : far;
            gather( mesh.data(), y.data() );
            #pragma omp parallel for schedule(static)
            for (size_t p = 0; p < N; ++p) res[pair][p] -= y[p];
            onSites( pair, mesh.data(), nullptr, disp, vel );
        }

    // the local scatter: the smoothed squares' root, as a spline of its logarithm (so that it stays above 0)
    count( kAmplitude );
    double all0 = 0., all1 = 0.;
    #pragma omp parallel for schedule(static) reduction(+:all0, all1)
    for (size_t p = 0; p < N; ++p)
    {
        V2 const a = res[0][p] * res[0][p], b = res[1][p] * res[1][p], c = res[2][p] * res[2][p];
        y[p] = V2{ a[0] + a[1] + b[0], b[1] + c[0] + c[1] };
        all0 += double( y[p][0] );
        all1 += double( y[p][1] );
    }
    // (again of one size, the displacements' scatter and the velocities')
    V2 const square = { all0 > 0. ? float( all0 / double( N ) ) : 1.f, all1 > 0. ? float( all1 / double( N ) ) : 1.f };
    #pragma omp parallel for schedule(static)
    for (size_t p = 0; p < N; ++p) y[p] /= square;
    spread( y.data(), scale.data() );
    smooth( scale.data(), kAmplitude );
    // (no less than a millionth of the block's own scatter: below that the transform's rounding takes over)
    #pragma omp parallel for schedule(static)
    for (size_t e = 0; e < nodes(); ++e)
    {
        V2 const t = scale[e] * weight[e];
        scale[e] = V2{ 0.5f * std::log( std::max( t[0], kLeast ) * square[0] ), 0.5f * std::log( std::max( t[1], kLeast ) * square[1] ) };
    }
    weight.clear();
    gather( scale.data(), y.data() );
    #pragma omp parallel for schedule(static)
    for (size_t p = 0; p < N; ++p)
    {
        float const a = std::exp( -y[p][0] ), b = std::exp( -y[p][1] );
        res[0][p] *= a;
        res[1][p] *= V2{ a, b };
        res[2][p] *= b;
    }
    step();

    double const variance = priorVariance();
    auto dot = [&](Buffer<V2> const &a, Buffer<V2> const &b, double out[2]) {
        double s0 = 0., s1 = 0.;
        #pragma omp parallel for schedule(static) reduction(+:s0, s1)
        for (size_t p = 0; p < N; ++p) { V2 const t = a[p] * b[p]; s0 += double( t[0] ); s1 += double( t[1] ); }
        out[0] = s0; out[1] = s1;
    };
    for (int pair = 0; pair < 3; ++pair)
    {
        // conjugate gradients, the two fields side by side, each with its own steps
        double const noise[2] = { variance * kNoise[2 * pair < 3 ? 0 : 1], variance * kNoise[2 * pair + 1 < 3 ? 0 : 1] };
        double sum[2] = { 0., 0. };
        {
            double s0 = 0., s1 = 0.;
            #pragma omp parallel for schedule(static) reduction(+:s0, s1)
            for (size_t p = 0; p < N; ++p) { s0 += double( res[pair][p][0] ); s1 += double( res[pair][p][1] ); }
            sum[0] = s0 / double( N ); sum[1] = s1 / double( N );
        }
        V2 const mean = { float( sum[0] ), float( sum[1] ) };
        #pragma omp parallel for schedule(static)
        for (size_t p = 0; p < N; ++p) { r[p] = res[pair][p] - mean; x[p] = V2{ 0.f, 0.f }; }
        double r0[2], rz[2], rn[2], dy[2];
        dot( r, r, r0 );
        precondition( r.data(), z.data(), tmp.data() );
        #pragma omp parallel for schedule(static)
        for (size_t p = 0; p < N; ++p) d[p] = z[p];
        dot( r, z, rz );
        int round = 0;
        double left = r0[0] > 0. or r0[1] > 0. ? 1. : 0.;
        while ( left > kTolerance and round < kMaxRounds )
        {
            ++round;
            spread( d.data(), mesh.data() );
            prior( mesh.data() );
            gather( mesh.data(), y.data() );
            V2 const own = { float( noise[0] ), float( noise[1] ) };
            #pragma omp parallel for schedule(static)
            for (size_t p = 0; p < N; ++p) y[p] += own * d[p];
            dot( d, y, dy );
            V2 const step2 = { dy[0] > 0. ? float( rz[0] / dy[0] ) : 0.f, dy[1] > 0. ? float( rz[1] / dy[1] ) : 0.f };
            #pragma omp parallel for schedule(static)
            for (size_t p = 0; p < N; ++p) { x[p] += step2 * d[p]; r[p] -= step2 * y[p]; }
            dot( r, r, rn );
            left = 0.;
            for (int c = 0; c < 2; ++c) if ( r0[c] > 0. ) left = std::max( left, std::sqrt( rn[c] / r0[c] ) );
            if ( not ( left > kTolerance ) ) break;
            precondition( r.data(), z.data(), tmp.data() );
            double was[2] = { rz[0], rz[1] };
            dot( r, z, rz );
            V2 const keep = { was[0] > 0. ? float( rz[0] / was[0] ) : 0.f, was[1] > 0. ? float( rz[1] / was[1] ) : 0.f };
            #pragma omp parallel for schedule(static)
            for (size_t p = 0; p < N; ++p) d[p] = z[p] + keep * d[p];
        }
        report.rounds = std::max( report.rounds, round );
        report.residual = std::max( report.residual, left );
        if ( not ( left <= kTolerance ) ) report.converged = false;
        spread( x.data(), mesh.data() );
        prior( mesh.data() );
        #pragma omp parallel for schedule(static)
        for (size_t e = 0; e < nodes(); ++e) mesh[e] += mean;
        onSites( pair, mesh.data(), scale.data(), disp, vel );
        step();
    }
}

} // namespace

size_t sitesPerAxis(size_t const N, double const perSpacing)
{
    return std::max<size_t>( 4, 2 * size_t( std::llround( 0.5 * perSpacing * std::cbrt( double( N ) ) ) ) );
}

Plan plan(size_t const N)
{
    Plan p;
    p.spacings = std::cbrt( double( N ) );
    p.mesh = std::max( 16l, 2 * std::lround( 0.5 * kMesh * p.spacings ) );
    long const forced = Env::integer( "LAMINA_TEST_SHEET_BLOCKS", 0 );   // (tests)
    p.blocks = forced > 0 ? forced : std::max( 1l, long( std::ceil( p.spacings / kLargest - 1e-9 ) ) );
    p.blockMesh = p.mesh;
    if ( p.blocks > 1 )
    {
        long const core = ( p.mesh + p.blocks - 1 ) / p.blocks;
        p.blockMesh = quickLength( core + 2 * long( std::ceil( ( kPad + kBlend ) * double( p.mesh ) / p.spacings ) ) );
        if ( p.blockMesh >= p.mesh ) { p.blocks = 1; p.blockMesh = p.mesh; }   // (the borders alone fill the box)
    }
    double const m3 = double( p.blockMesh ) * double( p.blockMesh ) * double( p.blockMesh ), across = double( p.blockMesh ) / double( p.mesh );
    double const particles = double( N ) * across * across * across;
    // the preconditioner, 9 pairs and the places; the two meshes and the weights
    p.blockBytes = particles * ( 8. * kNear + 4. + 72. + 24. ) + m3 * ( 16. + 4. );
    return p;
}

Report solve(Particles const &p, size_t const n, std::vector<float> &disp, std::vector<float> &vel,
             std::function<void(int, int)> const &done)
{
    Plan const cut = plan( p.size() );
    Report report;
    size_t const sites = n * n * n;
    disp.assign( 3 * sites, 0.f );
    vel.assign( 3 * sites, 0.f );
    constexpr int kSteps = 5;             // a block's: the preconditioner, the trend, the three pairs of fields
    int const total = int( cut.blocks * cut.blocks * cut.blocks ) * kSteps;
    int now = 0;
    // the fields' sizes and means
    double unit[2] = { 0., 0. }, bulk[6];
    for (int f = 0; f < 2; ++f)
    {
        float const *const x = f ? p.vel.data() : p.disp.data();
        double sum = 0.;
        #pragma omp parallel for schedule(static) reduction(+:sum)
        for (size_t i = 0; i < 3 * p.size(); ++i) sum += double( x[i] ) * double( x[i] );
        unit[f] = sum > 0. ? std::sqrt( sum / ( 3. * double( p.size() ) ) ) : 1.;
        for (int d = 0; d < 3; ++d)
        {
            double all = 0.;
            #pragma omp parallel for schedule(static) reduction(+:all)
            for (size_t i = 0; i < p.size(); ++i) all += double( x[3*i + size_t( d )] );
            bulk[3*f + d] = p.size() ? all / double( p.size() ) : 0.;
        }
    }
    long const border = long( std::ceil( ( kPad + kBlend ) * double( cut.mesh ) / cut.spacings ) );
    auto axisOf = [&](long const b) {
        Axis a = { 0, cut.mesh, 0 };
        if ( cut.blocks > 1 )
        {
            a.c0 = b * cut.mesh / cut.blocks;
            a.c1 = ( b + 1 ) * cut.mesh / cut.blocks;
            a.origin = a.c0 - border;
        }
        return a;
    };
    for (long i = 0; i < cut.blocks; ++i)
        for (long j = 0; j < cut.blocks; ++j)
            for (long k = 0; k < cut.blocks; ++k)
            {
                Axis const axes[3] = { axisOf( i ), axisOf( j ), axisOf( k ) };
                int const first = now;
                Block block( p, cut, axes, n, unit, bulk );
                block.run( disp, vel, report, [&] { done( ++now, total ); } );
                now = first + kSteps;     // (an empty block has no steps)
            }
    return report;
}

} // namespace smoothSheet

#endif
