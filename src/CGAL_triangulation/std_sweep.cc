/* Standard DTFE in one sweep (std_sweep.h). */

#include "std_sweep.h"
#include "flat_delaunay.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

#include "../gb_units.h"
#include "../thread_count.h"

namespace stdSweep
{
namespace
{
double wallNow() { return std::chrono::duration<double>( std::chrono::steady_clock::now().time_since_epoch() ).count(); }
// the thread's own time (its stages, whatever else the machine does); the wall's where there is no such clock
double now()
{
#ifdef CLOCK_THREAD_CPUTIME_ID
    timespec t;
    if ( clock_gettime( CLOCK_THREAD_CPUTIME_ID, &t ) == 0 ) return double( t.tv_sec ) + 1e-9 * double( t.tv_nsec );
#endif
    return wallNow();
}

struct Particle { double x[3]; float v[3], w; };   // (x from the box's corner, in the box)

// The particles by the cells of a grid of about four to a cell, in their own order within each
struct Bins
{
    Input const &in;
    long n[3];
    double width[3];
    std::vector<uint32_t> start, index;

    double unit, per, period[3];       // positions in whole numbers of a power of two (some 10^-13 of the box): a move by the
                                       // box's side, itself such a number, is exact, and ties are ties in every task

    explicit Bins(Input const &i) : in( i )
    {
        unit = std::ldexp( 1., std::ilogb( std::max( in.length[0], std::max( in.length[1], in.length[2] ) ) ) - 41 );
        per = 1. / unit;
        for (int d = 0; d < 3; ++d) period[d] = std::nearbyint( in.length[d] * per ) * unit;
    }
    float const *at(size_t const i, size_t const what) const { return reinterpret_cast<float const*>( in.first + i * in.stride + what ); }
    // a position from the box's corner, in the box
    double place(float const p, int const d) const
    {
        double const x = std::nearbyint( ( double( p ) - in.lo[d] ) * per ) * unit;
        return x < 0. ? x + period[d] : x >= period[d] ? x - period[d] : x;
    }
    long cellOf(double const x, int const d) const { return std::max( 0L, std::min( n[d] - 1, long( x / width[d] ) ) ); }
    size_t cell(long const i, long const j, long const k) const { return ( size_t( i ) * size_t( n[1] ) + size_t( j ) ) * size_t( n[2] ) + size_t( k ); }

    template <class F> static void ranges(size_t const m, int const threads, F const &f)
    {
        std::vector<std::thread> pool;
        for (int t = 1; t < threads; ++t) pool.emplace_back( [=, &f] { f( m * size_t( t ) / size_t( threads ), m * size_t( t + 1 ) / size_t( threads ) ); } );
        f( 0, m / size_t( threads ) );
        for (std::thread &t : pool) t.join();
    }

    void build(double const spacing)
    {
        for (int d = 0; d < 3; ++d)
        {
            n[d] = std::max( 1L, std::min( 1024L, std::lround( in.length[d] / ( 1.6 * spacing ) ) ) );
            width[d] = in.length[d] / double( n[d] );
        }
        size_t const nc = size_t( n[0] ) * size_t( n[1] ) * size_t( n[2] ), layer = size_t( n[1] ) * size_t( n[2] ), nl = size_t( n[0] );
        int const T = std::max( 1, in.threads );
        // by layers along x first, each thread a stretch of the particles, then each layer by its cells: every step keeps their order
        struct Item { uint32_t particle, cell; };
        std::vector<Item> item( in.n );
        std::vector<size_t> to( nl * size_t( T ) + 1, 0 );
        auto const stretches = [&](auto const &f)
        {
            std::vector<std::thread> pool;
            for (int t = 0; t < T; ++t)
                pool.emplace_back( [&, t] { f( size_t( t ), in.n * size_t( t ) / size_t( T ), in.n * size_t( t + 1 ) / size_t( T ) ); } );
            for (std::thread &t : pool) t.join();
        };
        stretches( [&](size_t const t, size_t const a, size_t const b)
        {
            std::vector<size_t> count( nl, 0 );
            for (size_t i = a; i < b; ++i) ++count[size_t( cellOf( place( at( i, in.position )[0], 0 ), 0 ) )];
            for (size_t l = 0; l < nl; ++l) to[l * size_t( T ) + t + 1] = count[l];
        } );
        for (size_t k = 0; k + 1 < to.size(); ++k) to[k + 1] += to[k];
        std::vector<size_t> first( nl + 1 );
        for (size_t l = 0; l <= nl; ++l) first[l] = to[l * size_t( T )];
        stretches( [&](size_t const t, size_t const a, size_t const b)
        {
            std::vector<size_t> next( nl );
            for (size_t l = 0; l < nl; ++l) next[l] = to[l * size_t( T ) + t];
            for (size_t i = a; i < b; ++i)
            {
                float const *const p = at( i, in.position );
                size_t const l = size_t( cellOf( place( p[0], 0 ), 0 ) );
                item[next[l]++] = Item{ uint32_t( i ), uint32_t( size_t( cellOf( place( p[1], 1 ), 1 ) ) * size_t( n[2] ) + size_t( cellOf( place( p[2], 2 ), 2 ) ) ) };
            }
        } );
        start.resize( nc + 1 );
        start[nc] = uint32_t( in.n );
        index.resize( in.n );
        std::atomic<size_t> layers{ 0 };
        stretches( [&](size_t, size_t, size_t)
        {
            std::vector<uint32_t> next( layer );
            for (size_t l; ( l = layers.fetch_add( 1 ) ) < nl; )
            {
                std::fill( next.begin(), next.end(), 0u );
                for (size_t k = first[l]; k < first[l + 1]; ++k) ++next[item[k].cell];
                uint32_t sum = uint32_t( first[l] );
                for (size_t c = 0; c < layer; ++c) { uint32_t const m = next[c]; start[l * layer + c] = next[c] = sum; sum += m; }
                for (size_t k = first[l]; k < first[l + 1]; ++k) index[next[item[k].cell]++] = item[k].particle;
            }
        } );
    }
};

struct Task
{
    long lo[3], hi[3];     // its box, in the bins' cells
    size_t n;
};

// The box's slabs along x, some 26 mean spacings thick; the slab of the bins' cell 'at'
long slabsOf(Bins const &B, double const spacing) { return std::max( 1L, std::min( B.n[0], std::lround( double( B.n[0] ) * B.width[0] / ( 26. * spacing ) ) ) ); }
long slabAt(Bins const &B, long const slabs, long const at) { return ( ( at + 1 ) * slabs - 1 ) / B.n[0]; }

// The box cut into slabs along x, each slab into boxes of at most 'most' particles
void makeTasks(Bins const &B, double const spacing, size_t const most, int const threads, std::vector<Task> &tasks)
{
    long const slabs = slabsOf( B, spacing );
    std::vector<std::vector<Task>> of( static_cast<size_t>( slabs ) );
    auto const inBox = [&](Task const &t)
    {
        size_t m = 0;
        for (long i = t.lo[0]; i < t.hi[0]; ++i)
            for (long j = t.lo[1]; j < t.hi[1]; ++j) m += B.start[B.cell( i, j, t.hi[2] - 1 ) + 1] - B.start[B.cell( i, j, t.lo[2] )];
        return m;
    };
    std::atomic<long> next{ 0 };
    auto const work = [&]
    {
        std::vector<size_t> along;
        for (long s; ( s = next.fetch_add( 1 ) ) < slabs; )
        {
            Task all;
            all.lo[0] = B.n[0] * s / slabs; all.hi[0] = B.n[0] * ( s + 1 ) / slabs;
            for (int d = 1; d < 3; ++d) { all.lo[d] = 0; all.hi[d] = B.n[d]; }
            all.n = inBox( all );
            std::vector<Task> todo( 1, all );
            while ( !todo.empty() )
            {
                Task const t = todo.back();
                todo.pop_back();
                if ( t.n == 0 ) continue;
                int ax = 0;
                double longest = 0.;
                for (int d = 0; d < 3; ++d)
                {
                    double const l = double( t.hi[d] - t.lo[d] ) * B.width[d];
                    if ( t.hi[d] - t.lo[d] > 1 && l > longest ) { longest = l; ax = d; }
                }
                if ( t.n <= most || longest == 0. ) { of[size_t( s )].push_back( t ); continue; }
                // cut across the longest side where it halves the particles, not nearer to an end than a quarter
                long const m = t.hi[ax] - t.lo[ax];
                along.assign( size_t( m ), 0 );
                for (long i = t.lo[0]; i < t.hi[0]; ++i)
                    for (long j = t.lo[1]; j < t.hi[1]; ++j)
                        if ( ax < 2 ) along[size_t( ax == 0 ? i - t.lo[0] : j - t.lo[1] )] += B.start[B.cell( i, j, t.hi[2] - 1 ) + 1] - B.start[B.cell( i, j, t.lo[2] )];
                        else for (long k = t.lo[2]; k < t.hi[2]; ++k) along[size_t( k - t.lo[2] )] += B.start[B.cell( i, j, k ) + 1] - B.start[B.cell( i, j, k )];
                long const least = std::max( 1L, m / 4 );
                size_t below = 0;
                long cut = 0;
                while ( cut < least || ( cut < m - least && 2 * below + along[size_t( cut )] < t.n ) ) below += along[size_t( cut++ )];
                Task a = t, b = t;
                a.hi[ax] = b.lo[ax] = t.lo[ax] + cut;
                a.n = below; b.n = t.n - below;
                todo.push_back( b );
                todo.push_back( a );
            }
        }
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < threads; ++t) pool.emplace_back( work );
    work();
    for (std::thread &t : pool) t.join();
    tasks.clear();
    for (std::vector<Task> const &s : of) tasks.insert( tasks.end(), s.begin(), s.end() );
    std::stable_sort( tasks.begin(), tasks.end(), [](Task const &a, Task const &b) { return a.lo[0] < b.lo[0]; } );
}

// The first plane of the grid that task t and those after it can reach (they start at or above it)
long firstPlane(std::vector<Task> const &tasks, size_t const t, Bins const &B, double const perLength)
{
    return std::max( 0L, long( std::floor( double( tasks[t].lo[0] ) * B.width[0] * perLength - 1e-6 ) ) );
}

// How many particles lie in the bins that meet the box of task t with 'margin' around it, their periodic copies too
size_t shellPoints(Bins const &B, Task const &t, double const margin)
{
    long lo[3], hi[3];
    for (int d = 0; d < 3; ++d)
    {
        long const m = long( std::ceil( margin / B.width[d] ) );
        lo[d] = t.lo[d] - m; hi[d] = t.hi[d] + m;
    }
    auto const at = [](long const i, long const n) { long const r = i % n; return r < 0 ? r + n : r; };
    size_t sum = 0;
    for (long i = lo[0]; i < hi[0]; ++i)
        for (long j = lo[1]; j < hi[1]; ++j)
        {
            size_t const row = B.cell( at( i, B.n[0] ), at( j, B.n[1] ), 0 );
            long const n = hi[2] - lo[2], whole = n / B.n[2], rest = n % B.n[2], from = at( lo[2], B.n[2] );
            sum += size_t( whole ) * ( B.start[row + size_t( B.n[2] )] - B.start[row] );
            long const first = std::min( rest, B.n[2] - from );
            sum += B.start[row + size_t( from + first )] - B.start[row + size_t( from )] + B.start[row + size_t( rest - first )] - B.start[row];
        }
    return sum;
}

// the most of them to begin with
size_t shellMost(Task const &t) { return std::max( 4 * t.n, size_t( 20000 ) ); }

// The particles around a task, a bin at a time as they are asked for: in a finer grid of their own where the bin is a crowded one
struct Shell
{
    Bins const &B;
    struct Place { size_t at; uint32_t n; int s; size_t sub; };   // its particles, and s^3 smaller cells (s = 1: none)
    long corner[3], dim[3];                           // the bins near the task have their places' numbers in an array,
    std::vector<uint32_t> close;
    std::unordered_map<uint64_t, uint32_t> number;    // the ones far off by their names
    std::vector<Place> place;
    std::vector<Particle> particle;
    std::vector<unsigned char> taken;
    std::vector<uint32_t> sub;
    std::vector<uint32_t> key;
    std::vector<Particle> sorted;

    explicit Shell(Bins const &b) : B( b ) {}
    void clear(Task const &t)
    {
        number.clear(); place.clear(); particle.clear(); taken.clear(); sub.clear();
        for (int d = 0; d < 3; ++d) { corner[d] = t.lo[d] - 12; dim[d] = t.hi[d] - t.lo[d] + 24; }
        close.assign( size_t( dim[0] ) * size_t( dim[1] ) * size_t( dim[2] ), ~0u );
    }

    static void fetch(Bins const &B, size_t const i, double const (&shift)[3], Particle &p)
    {
        float const *const x = B.at( i, B.in.position ), *const v = B.at( i, B.in.velocity );
        for (int d = 0; d < 3; ++d) { p.x[d] = B.place( x[d], d ) + shift[d]; p.v[d] = d < B.in.components ? v[d] : 0.f; }
        p.w = *B.at( i, B.in.weight );
    }
    static long wrap(long const i, long const n, long &period)
    {
        period = i >= 0 ? i / n : -( ( n - 1 - i ) / n );
        return i - period * n;
    }

    // the bin i, j, k (of the unwrapped grid)
    Place const &bin(long const i, long const j, long const k)
    {
        long const u[3] = { i - corner[0], j - corner[1], k - corner[2] };
        if ( u[0] >= 0 && u[0] < dim[0] && u[1] >= 0 && u[1] < dim[1] && u[2] >= 0 && u[2] < dim[2] )
        {
            uint32_t &h = close[size_t( ( u[0] * dim[1] + u[1] ) * dim[2] + u[2] )];
            if ( h != ~0u ) return place[h];
            h = uint32_t( place.size() );
        }
        else
        {
            uint64_t const name = uint64_t( i + ( 1L << 20 ) ) << 42 | uint64_t( j + ( 1L << 20 ) ) << 21 | uint64_t( k + ( 1L << 20 ) );
            auto const made = number.emplace( name, uint32_t( place.size() ) );
            if ( !made.second ) return place[made.first->second];
        }
        long period[3];
        long const at[3] = { wrap( i, B.n[0], period[0] ), wrap( j, B.n[1], period[1] ), wrap( k, B.n[2], period[2] ) };
        double const shift[3] = { double( period[0] ) * B.period[0], double( period[1] ) * B.period[1], double( period[2] ) * B.period[2] };
        size_t const c = B.cell( at[0], at[1], at[2] ), a = B.start[c], m = B.start[c + 1] - a;
        Place P;
        P.at = particle.size();
        P.n = uint32_t( m );
        P.s = m > 48 ? std::min( 64, int( std::cbrt( double( m ) / 6. ) ) ) : 1;
        P.sub = sub.size();
        particle.resize( P.at + m );
        taken.resize( P.at + m, 0 );
        Particle *const to = particle.data() + P.at;
        for (size_t q = 0; q < m; ++q)
        {
            if ( q + 8 < m ) __builtin_prefetch( B.at( B.index[a + q + 8], B.in.position ) );
            fetch( B, B.index[a + q], shift, to[q] );
        }
        if ( P.s > 1 )
        {
            long const cells[3] = { i, j, k };
            size_t const s = size_t( P.s ), s3 = s * s * s;
            sub.resize( P.sub + s3 + 1, 0 );
            uint32_t *const first = &sub[P.sub];
            key.resize( m );
            for (size_t q = 0; q < m; ++q)
            {
                size_t h = 0;
                for (int d = 0; d < 3; ++d)
                    h = h * s + size_t( std::max( 0L, std::min( long( s ) - 1, long( ( to[q].x[d] / B.width[d] - double( cells[d] ) ) * double( s ) ) ) ) );
                key[q] = uint32_t( h );
                ++first[h + 1];
            }
            for (size_t h = 0; h < s3; ++h) first[h + 1] += first[h];
            sorted.assign( to, to + m );
            std::vector<uint32_t> &next = order;
            next.assign( first, first + s3 );
            for (size_t q = 0; q < m; ++q) to[next[key[q]]++] = sorted[q];
        }
        place.push_back( P );
        return place.back();
    }
    std::vector<uint32_t> order;

    // f(particle's number) for the shell's particles in the box lo .. hi and, with r2 >= 0, in the sphere, that are not taken (1) yet.
    // The bins of the task's own box (own) are passed over, and those within the box seenLo .. seenHi, which holds none that f wants
    template <class F> void find(double const (&lo)[3], double const (&hi)[3], double const (&centre)[3], double const r2, Task const &own,
                                 double const (&seenLo)[3], double const (&seenHi)[3], F &&f)
    {
        long a[3], b[3];
        double const r = r2 >= 0. ? std::sqrt( r2 ) : 0.;
        for (int d = 0; d < 3; ++d)
        {
            double const l = r2 >= 0. ? std::max( lo[d], centre[d] - r ) : lo[d], h = r2 >= 0. ? std::min( hi[d], centre[d] + r ) : hi[d];
            if ( !( l <= h ) ) return;
            a[d] = long( std::floor( l / B.width[d] - 1e-9 ) );
            b[d] = long( std::floor( h / B.width[d] + 1e-9 ) );
        }
        long c[3], e[3];                    // the bins seen: c .. e - 1
        for (int d = 0; d < 3; ++d) { c[d] = long( std::ceil( seenLo[d] / B.width[d] + 1e-9 ) ); e[d] = long( std::floor( seenHi[d] / B.width[d] - 1e-9 ) ); }
        auto const apart = [&](double const (&cl)[3], double const (&cs)[3])   // is the cell (corner, side) out of the sphere?
        {
            double s = 0.;
            for (int d = 0; d < 3; ++d) { double const g = std::max( 0., std::max( cl[d] - centre[d], centre[d] - cl[d] - cs[d] ) ); s += g * g; }
            return s > r2 * ( 1. + 1e-9 );
        };
        double const most = r2 * ( 1. + 1e-9 );
        auto const off = [&](long const i, int const d)      // how far the bins i along axis d are from the sphere's centre
        { return std::max( 0., std::max( double( i ) * B.width[d] - centre[d], centre[d] - double( i + 1 ) * B.width[d] ) ); };
        for (long i = a[0]; i <= b[0]; ++i) for (long j = a[1]; j <= b[1]; ++j)
        {
            long from = a[2], to = b[2];
            if ( r2 >= 0. )
            {
                double const p = off( i, 0 ), q = off( j, 1 ), rest = most - p * p - q * q;
                if ( rest < 0. ) continue;
                double const h = std::sqrt( rest );
                from = std::max( from, long( std::floor( ( centre[2] - h ) / B.width[2] - 1e-9 ) ) );
                to = std::min( to, long( std::floor( ( centre[2] + h ) / B.width[2] + 1e-9 ) ) );
            }
            bool const through = i >= c[0] && i < e[0] && j >= c[1] && j < e[1], owned = i >= own.lo[0] && i < own.hi[0] && j >= own.lo[1] && j < own.hi[1];
        for (long k = from; k <= to; ++k)
        {
            if ( through && k >= c[2] && k < e[2] ) { k = e[2] - 1; continue; }
            if ( owned && k >= own.lo[2] && k < own.hi[2] ) { k = own.hi[2] - 1; continue; }
            double const corner[3] = { double( i ) * B.width[0], double( j ) * B.width[1], double( k ) * B.width[2] };
            double const side[3] = { B.width[0], B.width[1], B.width[2] };
            Place const P = bin( i, j, k );
            auto const test = [&](size_t const from, size_t const to)
            {
                for (size_t q = from; q < to; ++q)
                {
                    if ( taken[q] == 1 ) continue;
                    double const *const x = particle[q].x;
                    if ( x[0] < lo[0] || x[0] > hi[0] || x[1] < lo[1] || x[1] > hi[1] || x[2] < lo[2] || x[2] > hi[2] ) continue;
                    if ( r2 >= 0. )
                    {
                        double const p = x[0] - centre[0], s = x[1] - centre[1], t = x[2] - centre[2];
                        if ( p * p + s * s + t * t > r2 ) continue;
                    }
                    f( q );
                }
            };
            if ( P.s == 1 ) { test( P.at, P.at + P.n ); continue; }
            double const small[3] = { side[0] / P.s, side[1] / P.s, side[2] / P.s };
            long u[3], v[3];
            for (int d = 0; d < 3; ++d)
            {
                double const l = r2 >= 0. ? std::max( lo[d], centre[d] - r ) : lo[d], h = r2 >= 0. ? std::min( hi[d], centre[d] + r ) : hi[d];
                u[d] = std::max( 0L, std::min( long( P.s ) - 1, long( std::floor( ( l - corner[d] ) / small[d] - 1e-6 ) ) ) );
                v[d] = std::max( 0L, std::min( long( P.s ) - 1, long( std::floor( ( h - corner[d] ) / small[d] + 1e-6 ) ) ) );
            }
            for (long p = u[0]; p <= v[0]; ++p) for (long q = u[1]; q <= v[1]; ++q) for (long t = u[2]; t <= v[2]; ++t)
            {
                if ( r2 >= 0. )
                {
                    double const c[3] = { corner[0] + ( double( p ) - 1e-6 ) * small[0], corner[1] + ( double( q ) - 1e-6 ) * small[1], corner[2] + ( double( t ) - 1e-6 ) * small[2] };
                    double const w[3] = { small[0] * ( 1. + 2e-6 ), small[1] * ( 1. + 2e-6 ), small[2] * ( 1. + 2e-6 ) };
                    if ( apart( c, w ) ) continue;
                }
                size_t const h = ( size_t( p ) * size_t( P.s ) + size_t( q ) ) * size_t( P.s ) + size_t( t );
                test( P.at + sub[P.sub + h], P.at + sub[P.sub + h + 1] );
            }
        }
        }
    }
};

// What one thread keeps from task to task
struct Maker
{
    Bins const &B;
    double const spacing;
    Shell shell;
    flatDelaunay::Tessellation T;
    std::vector<double> x, more;            // the points, three doubles each, numbered as the tessellation does
    std::vector<float> v, w;
    std::vector<unsigned char> need;
    std::vector<uint32_t> stack;
    std::vector<int32_t> around;
    std::vector<size_t> waiting;            // the shell's particles that go into the tessellation next
    std::vector<double> star;
    std::vector<float> along;               // the points' x, in single precision
    std::vector<uint32_t> again;            // cells that wait for new points
    std::vector<double> det;                // of the mesh's tetrahedra: six times the volume
    meshDeposit::Mesh mesh;
    size_t points = 0, cells = 0, tets = 0, looked = 0, rounds = 0, merged = 0, flat = 0;
    double selectSec = 0., delaunaySec = 0., certifySec = 0., densitySec = 0., depositSec = 0., rowSec = 0.;
    std::vector<float> rowDensity, rowVelocity, rowGradient;

    Maker(Bins const &b, double const s) : B( b ), spacing( s ), shell( b ) {}

    // is vertex a below b (x, then y, then z)?
    bool below(int32_t const a, int32_t const b) const
    {
        if ( along[size_t( a )] != along[size_t( b )] ) return along[size_t( a )] < along[size_t( b )];
        double const *const p = &x[3 * size_t( a )], *const q = &x[3 * size_t( b )];
        return p[0] != q[0] ? p[0] < q[0] : p[1] != q[1] ? p[1] < q[1] : p[2] < q[2];
    }
    int32_t lowest(flatDelaunay::Cell const &C) const
    {
        int32_t const a = below( C.v[0], C.v[1] ) ? C.v[0] : C.v[1], b = below( C.v[2], C.v[3] ) ? C.v[2] : C.v[3];
        return below( a, b ) ? a : b;
    }
    bool atOuter(flatDelaunay::Cell const &C) const { return T.isOuter( C.v[0] ) || T.isOuter( C.v[1] ) || T.isOuter( C.v[2] ) || T.isOuter( C.v[3] ); }

    // The task's tetrahedra into 'mesh' (positions in grid cells); its volume and mass sums
    void make(Task const &t, double &volume, double &mass)
    {
        double t0 = now(), t1;
        // its own particles, then a shell of some of their mean spacings around the box
        shell.clear( t );
        x.clear(); v.clear(); w.clear(); along.clear();
        x.reserve( 3 * t.n * 2 ); v.reserve( 3 * t.n * 2 ); w.reserve( t.n * 2 ); along.reserve( t.n * 2 );
        double const none[3] = { 0., 0., 0. };
        auto const push = [&](Particle const &p)
        {
            x.insert( x.end(), p.x, p.x + 3 );
            v.insert( v.end(), p.v, p.v + 3 );
            w.push_back( p.w );
            along.push_back( float( p.x[0] ) );
        };
        for (long i = t.lo[0]; i < t.hi[0]; ++i)
            for (long j = t.lo[1]; j < t.hi[1]; ++j)
            {
                size_t const a = B.start[B.cell( i, j, t.lo[2] )], b = B.start[B.cell( i, j, t.hi[2] - 1 ) + 1];
                for (size_t q = a; q < b; ++q)
                {
                    if ( q + 12 < b ) __builtin_prefetch( B.at( B.index[q + 12], B.in.position ) );
                    Particle p;
                    Shell::fetch( B, B.index[q], none, p );
                    push( p );
                }
            }
        int32_t const own = int32_t( w.size() );
        double lo[3], hi[3], size = 1.;
        for (int d = 0; d < 3; ++d) { lo[d] = double( t.lo[d] ) * B.width[d]; hi[d] = double( t.hi[d] ) * B.width[d]; size *= hi[d] - lo[d]; }
        double const local = std::cbrt( size / double( t.n ) );
        double margin = 2.5 * local;
        // (a sparse task beside a crowd: a thinner shell to begin with, and the certificate asks for what it needs of the crowd)
        while ( margin > 0.01 * local && shellPoints( B, t, margin ) > shellMost( t ) ) margin *= 0.7;
        double inner[3], outer[3];           // the box all of whose particles are in
        auto const widen = [&](double const m, double (&l)[3], double (&h)[3]) { for (int d = 0; d < 3; ++d) { l[d] = lo[d] - m; h[d] = hi[d] + m; } };
        widen( margin, inner, outer );
        shell.find( inner, outer, none, -1., t, hi, lo, [&](size_t const q) { shell.taken[q] = 1; push( shell.particle[q] ); } );
        double const most = *std::max_element( B.in.length, B.in.length + 3 );
        double box[6];
        for (int d = 0; d < 3; ++d) { box[d] = lo[d] - most; box[3 + d] = hi[d] + most; }
        t1 = now(); selectSec += t1 - t0; t0 = t1;

        T.build( x.data(), w.size(), box );
        // (the outer tetrahedron's four numbers)
        for (int k = 0; k < 4; ++k) { x.insert( x.end(), none, none + 3 ); v.insert( v.end(), 3, 0.f ); w.push_back( 0.f ); along.push_back( 0.f ); }
        t1 = now(); delaunaySec += t1 - t0; t0 = t1;

        // THE CERTIFICATE. Of the tetrahedra around the wanted vertices each one's sphere must be free of particles
        need.assign( w.size(), 0 );
        std::fill_n( need.begin(), size_t( own ), 1 );
        auto const owned = [&](flatDelaunay::Cell const &C)
        {
            return ( C.v[0] < own || C.v[1] < own || C.v[2] < own || C.v[3] < own ) && !atOuter( C ) && lowest( C ) < own;
        };
        auto const wanted = [&](flatDelaunay::Cell const &C) { return ( need[size_t( C.v[0] )] | need[size_t( C.v[1] )] | need[size_t( C.v[2] )] | need[size_t( C.v[3] )] ) != 0; };
        // a cell whose sphere is found free stays. One of the task's own makes its vertices wanted ones, with all the cells around them
        auto const settle = [&](uint32_t const c)
        {
            T.note( c ) = 1;
            flatDelaunay::Cell const &C = T.at( c );
            if ( !owned( C ) ) return;
            for (int k = 0; k < 4; ++k)
            {
                int32_t const p = C.v[k];
                if ( need[size_t( p )] ) continue;
                need[size_t( p )] = 1;
                around.assign( 1, int32_t( c ) );
                for (size_t a = 0; a < around.size(); ++a)
                {
                    flatDelaunay::Cell const &D = T.at( size_t( around[a] ) );
                    if ( D.spare[0] != 1 ) stack.push_back( uint32_t( around[a] ) );
                    for (int i = 0; i < 4; ++i)
                        if ( D.v[i] != p && D.n[i] >= 4 && std::find( around.begin(), around.end(), D.n[i] >> 2 ) == around.end() ) around.push_back( D.n[i] >> 2 );
                }
            }
        };
        stack.clear();
        for (size_t c = 0, nc = T.cells(); c < nc; ++c) if ( T.at( c ).v[0] >= 0 && wanted( T.at( c ) ) ) stack.push_back( uint32_t( c ) );
        for (;;)
        {
            ++rounds;
            again.clear();
            more.clear();
            waiting.clear();
            while ( !stack.empty() )
            {
                uint32_t const c = stack.back();
                stack.pop_back();
                flatDelaunay::Cell const &C = T.at( c );
                if ( C.v[0] < 0 || T.note( c ) == 1 ) continue;
                double centre[3], r2;
                T.sphereBound( c, centre, r2 );
                bool const vague = !std::isfinite( r2 );
                if ( vague )
                {
                    double r, e;
                    vagueSphere( c, centre, r, e );
                    if ( !( e < 1e-3 * r ) )
                    {   // a sliver, its four points all but on one circle: its sphere lies in those of its neighbours
                        settle( c );
                        for (int k = 0; k < 4; ++k) if ( C.n[k] >= 4 && T.note( size_t( C.n[k] >> 2 ) ) != 1 ) stack.push_back( uint32_t( C.n[k] >> 2 ) );
                        continue;
                    }
                    r2 = ( r + 2. * e ) * ( r + 2. * e );
                }
                bool in = true;
                for (int d = 0; d < 3; ++d)
                {
                    double const a = centre[d] - inner[d], b = outer[d] - centre[d];
                    in = in && a > 0. && b > 0. && a * a > r2 && b * b > r2;
                }
                // a box around the task that grows by steps: the sphere's nearest particles are enough to do away with it
                bool found = false;
                double m = margin, seen[2][3];
                std::copy( inner, inner + 3, seen[0] ); std::copy( outer, outer + 3, seen[1] );
                double const r = std::sqrt( r2 );
                while ( !in && !found )
                {
                    m *= 1.5;
                    double l[3], h[3];
                    widen( m, l, h );
                    ++looked;
                    shell.find( l, h, centre, r2, t, seen[0], seen[1], [&](size_t const q)
                    {
                        found = true;
                        if ( shell.taken[q] ) return;        // (another sphere's already)
                        shell.taken[q] = 2;
                        waiting.push_back( q );
                        more.insert( more.end(), shell.particle[q].x, shell.particle[q].x + 3 );
                        push( shell.particle[q] );
                    } );
                    in = true;
                    for (int d = 0; d < 3; ++d) { in = in && centre[d] - r > l[d] && centre[d] + r < h[d]; seen[0][d] = l[d]; seen[1][d] = h[d]; }
                    if ( m > 2. * most ) { if ( !found ) throw std::runtime_error( "a tetrahedron as large as the box" ); break; }
                }
                if ( found ) again.push_back( c ); else settle( c );
            }
            if ( more.empty() ) break;
            for (size_t const q : waiting) shell.taken[q] = 1;
            t1 = now(); certifySec += t1 - t0; t0 = t1;
            T.add( more.data(), more.size() / 3 );
            t1 = now(); delaunaySec += t1 - t0; t0 = t1;
            need.resize( w.size(), 0 );
            stack.clear();
            for (uint32_t const c : again) if ( T.at( c ).v[0] >= 0 && wanted( T.at( c ) ) ) stack.push_back( c );   // (it may be another cell now)
            for (int32_t const c : T.made) if ( T.at( size_t( c ) ).v[0] >= 0 && wanted( T.at( size_t( c ) ) ) ) stack.push_back( uint32_t( c ) );
        }
        t1 = now(); certifySec += t1 - t0; t0 = t1;
        if ( !T.left.empty() ) merge();

        // THE DENSITIES of the wanted vertices, and the task's own tetrahedra
        size_t const nc = T.cells(), np = w.size();
        star.assign( np, 0. );
        mesh.tet.clear();
        det.clear();
        double sum = 0.;
        for (size_t c = 0; c < nc; ++c)
        {
            flatDelaunay::Cell const &C = T.at( c );
            if ( C.v[0] < 0 ) continue;
            size_t const i0 = size_t( C.v[0] ), i1 = size_t( C.v[1] ), i2 = size_t( C.v[2] ), i3 = size_t( C.v[3] );
            if ( !( need[i0] | need[i1] | need[i2] | need[i3] ) || atOuter( C ) ) continue;
            double const *const p = &x[3 * i0], *const q = &x[3 * i1], *const r = &x[3 * i2], *const s = &x[3 * i3];
            double const ax = q[0] - p[0], ay = q[1] - p[1], az = q[2] - p[2], bx = r[0] - p[0], by = r[1] - p[1], bz = r[2] - p[2];
            double const cx = s[0] - p[0], cy = s[1] - p[1], cz = s[2] - p[2];
            double const D = ax * ( by * cz - bz * cy ) + ay * ( bz * cx - bx * cz ) + az * ( bx * cy - by * cx );
            star[i0] += D; star[i1] += D; star[i2] += D; star[i3] += D;
            if ( !owned( C ) ) continue;
            sum += D;
            det.push_back( D );
            uint32_t const tet[4] = { uint32_t( i0 ), uint32_t( i1 ), uint32_t( i2 ), uint32_t( i3 ) };
            mesh.tet.insert( mesh.tet.end(), tet, tet + 4 );
        }
        volume = sum / 6.;
        double const factor = 24. / B.in.meanDensity;      // (4 m / the star's volume, det / 6 each)
        mesh.rho.resize( np );
        for (size_t i = 0; i < np; ++i) mesh.rho[i] = need[i] && star[i] > 0. ? factor * double( w[i] ) / star[i] : 0.;
        // the mass that its own tetrahedra carry: in the mean, a quarter of each vertex's per unit of its star.
        // One without a volume that arithmetic can tell holds nothing, and its slopes are noise: it goes no further
        mass = 0.;
        size_t const nTets = det.size();
        size_t kept = 0;
        for (size_t k = 0; k < nTets; ++k)
        {
            uint32_t const *const q = &mesh.tet[4 * k];
            mass += det[k] * ( mesh.rho[q[0]] + mesh.rho[q[1]] + mesh.rho[q[2]] + mesh.rho[q[3]] );
            double l2 = 0.;
            for (int a = 1; a < 4; ++a)
            {
                double s = 0.;
                for (size_t d = 0; d < 3; ++d) { double const l = x[3 * size_t( q[a] ) + d] - x[3 * size_t( q[0] ) + d]; s += l * l; }
                l2 = std::max( l2, s );
            }
            if ( !( det[k] > 1e-9 * l2 * std::sqrt( l2 ) ) ) { ++flat; continue; }
            if ( kept < k ) std::copy( q, q + 4, &mesh.tet[4 * kept] );
            ++kept;
        }
        mesh.tet.resize( 4 * kept );
        mass *= B.in.meanDensity / 24.;
        mesh.x.resize( 3 * np );
        double const f[3] = { double( B.in.grid[0] ) / B.in.length[0], double( B.in.grid[1] ) / B.in.length[1], double( B.in.grid[2] ) / B.in.length[2] };
        for (size_t i = 0; i < np; ++i) for (int d = 0; d < 3; ++d) mesh.x[3 * i + size_t( d )] = x[3 * i + size_t( d )] * f[d] + meshDeposit::GENERIC[d];
        mesh.v.swap( v );
        points += np - 4; cells += nc; tets += nTets;
        densitySec += now() - t0;
    }

    // the circumsphere in double precision, and a bound of its error
    void vagueSphere(size_t const c, double (&centre)[3], double &r, double &e) const
    {
        T.circumsphere( c, centre, r );
        int32_t const *const q = T.at( c ).v;
        double const *const p = &x[3 * size_t( q[0] )];
        double L2 = 0., t[3][3];
        for (int a = 0; a < 3; ++a)
            for (int d = 0; d < 3; ++d) { t[a][d] = T.point( size_t( q[a + 1] ) )[d] - T.point( size_t( q[0] ) )[d]; L2 += 3. * t[a][d] * t[a][d]; }
        (void)p;
        double const det = std::fabs( t[0][0] * ( t[1][1] * t[2][2] - t[1][2] * t[2][1] ) + t[0][1] * ( t[1][2] * t[2][0] - t[1][0] * t[2][2] )
                                      + t[0][2] * ( t[1][0] * t[2][1] - t[1][1] * t[2][0] ) );
        double const L = std::sqrt( L2 );
        e = 16. * 1.1102230246251565e-16 * L2 * L * ( L + r ) / det;
        if ( !std::isfinite( r ) || !std::isfinite( e ) ) { r = 1.; e = 1.; }
    }

    // Particles at one place: one vertex, with their mass together and their mean velocity
    void merge()
    {
        auto const hash = [&](size_t const i)
        {
            uint64_t h = 0;
            for (int d = 0; d < 3; ++d) { uint64_t u; double const p = x[3 * i + size_t( d )] + 0.; std::memcpy( &u, &p, 8 ); h = ( h ^ u ) * 0x9E3779B97F4A7C15ull; h ^= h >> 29; }
            return h;
        };
        std::unordered_map<uint64_t, std::vector<uint32_t>> at;
        std::vector<unsigned char> isLeft( w.size(), 0 );
        for (uint32_t const i : T.left) { at[hash( i )]; isLeft[i] = 1; }
        for (size_t i = 0; i < w.size(); ++i)
        {
            if ( T.isOuter( int32_t( i ) ) ) continue;
            auto const f = at.find( hash( i ) );
            if ( f != at.end() ) f->second.push_back( uint32_t( i ) );
        }
        for (auto &g : at)
        {
            // (one hash, one place, but for a chance in 2^40)
            std::vector<uint32_t> &l = g.second;
            // summed in an order that every task finds: by weight and velocity
            std::sort( l.begin(), l.end(), [&](uint32_t const a, uint32_t const b)
            {
                if ( w[a] != w[b] ) return w[a] < w[b];
                for (size_t d = 0; d < 3; ++d) if ( v[3 * size_t( a ) + d] != v[3 * size_t( b ) + d] ) return v[3 * size_t( a ) + d] < v[3 * size_t( b ) + d];
                return a < b;
            } );
            double m = 0., p[3] = { 0., 0., 0. };
            uint32_t keep = l[0];
            for (uint32_t const i : l)
            {
                m += double( w[i] );
                for (size_t d = 0; d < 3; ++d) p[d] += double( w[i] ) * double( v[3 * size_t( i ) + d] );
                if ( !isLeft[i] ) keep = i;
            }
            w[keep] = float( m );
            for (size_t d = 0; d < 3; ++d) v[3 * size_t( keep ) + d] = float( p[d] / m );
            merged += l.size() - 1;
        }
    }
};

/* The planes of the grid that are in the making. A plane is one block of words; each is read twice, for itself and as the plane above
   the one before it. */
struct Store
{
    meshDeposit::Planes planes;
    size_t words;
    struct Free { void operator()(int64_t *const p) const { std::free( p ); } };
    std::vector<std::unique_ptr<int64_t, Free>> kept;
    std::vector<int64_t*> pool;
    std::vector<unsigned char> uses;
    size_t held = 0, most = 0;

    void make(long const u)
    {
        if ( u < 0 || planes.at[size_t( u )] ) return;
        int64_t *p;
        if ( pool.empty() )
        {
            p = static_cast<int64_t*>( std::calloc( words, sizeof( int64_t ) ) );
            if ( !p ) throw std::bad_alloc();
            kept.emplace_back( p );
        }
        else { p = pool.back(); pool.pop_back(); }
        planes.at[size_t( u )] = p;
        most = std::max( most, ++held );
    }
    // one of the plane's two readers is through: the last one gets it, to be set to zero for the pool
    int64_t *used(long const u)
    {
        if ( ++uses[size_t( u )] < 2 ) return nullptr;
        int64_t *const p = planes.at[size_t( u )];
        planes.at[size_t( u )] = nullptr;
        --held;
        return p;
    }
};
} // namespace

bool run(Input const &in, Row const &row, Progress const &progress, Report &R, std::string &why)
{
    double const t0 = wallNow();
    R = Report();
    if ( in.n < 10000 ) { why = "too few particles"; return false; }
    if ( in.n >= size_t( 0xfffffff0u ) ) { why = "more than 2^32 particles"; return false; }
    double volume = 1.;
    for (int d = 0; d < 3; ++d) volume *= in.length[d];
    double const spacing = std::cbrt( volume / double( in.n ) );
    for (int d = 0; d < 3; ++d)
        if ( !( in.length[d] > 20. * spacing ) || in.grid[d] < 2 ) { why = "a box too thin"; return false; }
    int const threads = std::max( 1, in.threads );
    Bins B( in );

    // what the particles add up to; a weight of zero or a number that is none is not for the sweep
    double massSum = 0., vMost = 0.;
    {
        std::mutex m;
        bool good = true;
        Bins::ranges( in.n, threads, [&](size_t const a, size_t const b)
        {
            double top = 0.;
            bool ok = true;
            for (size_t i = a; i < b; ++i)
            {
                float const *const p = B.at( i, in.position ), *const u = B.at( i, in.velocity ), q = *B.at( i, in.weight );
                double s = 0.;
                for (int d = 0; d < 3; ++d)
                {
                    double const y = double( p[d] ) - in.lo[d];
                    ok = ok && y >= -in.length[d] && y <= 2. * in.length[d];
                    if ( d < in.components ) s += std::fabs( double( u[d] ) );
                }
                top = std::max( top, s );
                ok = ok && q > 0.f && std::isfinite( q ) && std::isfinite( s );
            }
            std::lock_guard<std::mutex> const lock( m );
            good = good && ok;
            vMost = std::max( vMost, top );
        } );
        if ( !good ) { why = "a particle without weight, outside the box or with a value that is not a number"; return false; }
        for (size_t i = 0; i < in.n; ++i) massSum += double( *B.at( i, in.weight ) );
    }
    B.build( spacing );
    std::vector<Task> tasks;
    makeTasks( B, spacing, in.taskPoints ? in.taskPoints : size_t( 200000 ), threads, tasks );
    R.tasks = tasks.size();
    if ( in.taskBytes > 0. )
    {   // the largest tasks side by side: some 700 bytes to a particle, its tetrahedra and what they ask for
        std::vector<size_t> with( tasks.size() );
        Bins::ranges( tasks.size(), threads, [&](size_t const a, size_t const b)
        {
            for (size_t k = a; k < b; ++k)
            {
                Task const &t = tasks[k];
                double size = 1.;
                for (int d = 0; d < 3; ++d) size *= double( t.hi[d] - t.lo[d] ) * B.width[d];
                with[k] = std::min( shellPoints( B, t, 2.5 * std::cbrt( size / double( t.n ) ) ), shellMost( t ) );
            }
        } );
        size_t const side = std::min( with.size(), size_t( threads ) );
        std::partial_sort( with.begin(), with.begin() + long( side ), with.end(), std::greater<size_t>() );
        double bytes = 0.;
        for (size_t k = 0; k < side; ++k) bytes += 700. * double( with[k] );
        if ( bytes > in.taskBytes )
        {
            why = "its unevenly spread particles want " + std::to_string( long( bytes / gb::kMemory + 0.5 ) ) + " GB of tessellations at once, more than the memory budget leaves";
            return false;
        }
    }

    // the words' units: a cell's density is far below the most that a bin's particles make of it (checked: a sum near the end of its
    // word shows), the velocities' sums are at most the largest velocity
    Store S;
    S.planes.fields = in.withGradient ? 13 : in.withVelocity ? 4 : 1;
    long const nx = in.grid[0], ny = in.grid[1], nz = in.grid[2];
    for (int d = 0; d < 3; ++d) S.planes.n[d] = in.grid[d];
    S.words = size_t( S.planes.fields ) * size_t( ny ) * size_t( nz );
    S.planes.at.assign( size_t( 2 * nx + 4 ), nullptr );
    S.uses.assign( S.planes.at.size(), 0 );
    {
        size_t crowd = 0;
        for (size_t c = 0; c + 1 < B.start.size(); ++c) crowd = std::max( crowd, size_t( B.start[c + 1] - B.start[c] ) );
        double const cellVolume = volume / ( double( nx ) * double( ny ) * double( nz ) );
        double const top = 256. * double( crowd ) * ( massSum / double( in.n ) ) / ( in.meanDensity * cellVolume );
        S.planes.densityScale = std::ldexp( 1., 61 - std::max( 0, int( std::ceil( std::log2( std::max( 1., top ) ) ) ) ) );
        S.planes.velocityScale = std::ldexp( 1., 60 - int( std::ceil( std::log2( std::max( vMost, 1e-30 ) ) ) ) );
    }
    R.planSec = wallNow() - t0;
    if ( progress ) progress( 0, tasks.size() );

    meshDeposit::LinearDeposit deposit( S.planes, threads );
    std::vector<std::unique_ptr<Maker>> makers;
    for (int i = 0; i < threads; ++i) makers.emplace_back( new Maker( B, spacing ) );
    std::vector<double> taskVolume( tasks.size() ), taskMass( tasks.size() );
    std::vector<unsigned char> done( tasks.size(), 0 );

    /* The planes 0 .. early - 1 wait for the end: the last tasks' tetrahedra reach over the box's face into them (as the planes nx ..).
       What such a one gives a plane beyond those is added to its words, or to its rows where they are handed out already (early .. gone - 1). */
    long const early = std::min( nx, long( std::ceil( 10. * spacing * double( nx ) / in.length[0] ) ) + 4 );
    std::mutex m;
    std::condition_variable cv;
    size_t next = 0, front = 0, finished = 0;
    long out = early, gone = early;            // the next plane to hand out; ... when the last task was done
    size_t running = 0;                        // tasks being made
    size_t const mostPlanes = in.mostPlanes ? in.mostPlanes : 2 * S.planes.at.size();
    long const slabs = slabsOf( B, spacing );
    size_t const slabPlanes = size_t( nx / slabs + 1 );
    std::vector<long> ready;
    size_t inHand = 0;                         // rows being handed out
    std::exception_ptr error;
    std::atomic<uint64_t> full{ 0 };
    enum { SWEEP, LAST, END } phase = SWEEP;
    double const dx[3] = { double( nx ) / in.length[0], double( ny ) / in.length[1], double( nz ) / in.length[2] };

    // plane u's rows, from the words of the planes 'at' and 'above'
    auto const handOut = [&](Maker &M, long const u, int64_t const *const at, int64_t const *const above, bool const add)
    {
        int const F = S.planes.fields;
        double const fR = 1. / S.planes.densityScale, fV = 1. / S.planes.velocityScale;
        M.rowDensity.resize( size_t( nz ) );
        M.rowVelocity.resize( size_t( F >= 4 ? 3 * nz : 0 ) );
        M.rowGradient.resize( size_t( F == 13 ? 9 * nz : 0 ) );
        uint64_t seen = 0;
        uint64_t const bias = uint64_t( 1 ) << 40;
        for (long j = 0; j < ny; ++j)
        {
            int64_t const *const w = at + size_t( j ) * size_t( nz ) * size_t( F );
            for (long k = 0; k < nz; ++k)
            {
                int64_t const d = w[k * F];
                seen |= uint64_t( d ) + bias;
                M.rowDensity[size_t( k )] = float( double( d ) * fR );
                if ( F >= 4 ) for (long a = 0; a < 3; ++a) M.rowVelocity[size_t( 3 * k + a )] = float( double( w[k * F + 1 + a] ) * fV );
            }
            if ( F == 13 )
            {
                int64_t const *const up[3] = { above + size_t( j ) * size_t( nz * F ), at + size_t( j + 1 < ny ? j + 1 : 0 ) * size_t( nz * F ), w };
                for (long k = 0; k < nz; ++k)
                    for (long b = 0; b < 3; ++b)
                    {
                        long const k1 = b < 2 ? k : k + 1 < nz ? k + 1 : 0;
                        for (long a = 0; a < 3; ++a)
                            M.rowGradient[size_t( 9 * k + 3 * a + b )] = float( double( up[b][k1 * F + 4 + 3 * b + a] - w[k * F + 4 + 3 * b + a] ) * fV * dx[b] );
                    }
            }
            row( u, j, M.rowDensity.data(), F >= 4 ? M.rowVelocity.data() : nullptr, F == 13 ? M.rowGradient.data() : nullptr, add );
        }
        full.fetch_or( seen );
    };
    auto const work = [&](int const id)
    {
        Maker &M = *makers[size_t( id )];
        std::unique_lock<std::mutex> lock( m );
        for (;;)
        {
            if ( error ) return;
            if ( !ready.empty() )
            {
                long const u = ready.back();
                ready.pop_back();
                ++inHand;
                int64_t const *const at = S.planes.at[size_t( u )], *const above = S.planes.at[size_t( u + 1 < nx ? u + 1 : 0 )];
                lock.unlock();
                double const t1 = now();
                try { handOut( M, u, at, above, false ); }
                catch (...) { lock.lock(); if ( !error ) error = std::current_exception(); cv.notify_all(); return; }
                lock.lock();
                int64_t *const through[2] = { S.used( u ), S.used( u + 1 < nx ? u + 1 : 0 ) };
                lock.unlock();
                for (int64_t *const p : through) if ( p ) std::memset( p, 0, S.words * sizeof( int64_t ) );
                M.rowSec += now() - t1;
                lock.lock();
                for (int64_t *const p : through) if ( p ) S.pool.push_back( p );
                --inHand;
                cv.notify_all();
                continue;
            }
            // (no task of a further slab while the planes that wait for a slow one leave no room for that slab's)
            if ( phase == SWEEP && next < tasks.size() && ( S.held + slabPlanes <= mostPlanes || running == 0
                                                            || slabAt( B, slabs, tasks[next].lo[0] ) == slabAt( B, slabs, tasks[front].lo[0] ) ) )
            {
                size_t const t = next++;
                ++running;
                lock.unlock();
                try
                {
                    M.make( tasks[t], taskVolume[t], taskMass[t] );
                    double const t1 = now();
                    double a = 1e300, b = -1e300;
                    for (uint32_t const p : M.mesh.tet) { double const y = M.mesh.x[3 * size_t( p )]; a = std::min( a, y ); b = std::max( b, y ); }
                    if ( b >= double( 2 * nx - 1 ) ) throw std::runtime_error( "a tetrahedron as large as the box" );
                    if ( a <= b )
                    {
                        // (its box may touch the plane below its first one, which may be handed out already: nothing goes there)
                        long const first = std::max( firstPlane( tasks, t, B, dx[0] ), long( std::ceil( a ) ) - 1 ), last = long( std::floor( b ) ) + 1;
                        lock.lock();
                        for (long u = first; u <= last; ++u) S.make( u );
                        lock.unlock();
                        deposit.mesh( id, M.mesh, first );
                    }
                    M.mesh.v.swap( M.v );
                    M.depositSec += now() - t1;
                    lock.lock();
                }
                catch (...)
                {
                    if ( !lock.owns_lock() ) lock.lock();
                    if ( !error ) error = std::current_exception();
                    cv.notify_all();
                    return;
                }
                done[t] = 1;
                ++finished;
                --running;
                while ( front < tasks.size() && done[front] ) ++front;
                if ( progress ) progress( finished, tasks.size() );
                if ( front < tasks.size() )
                {
                    long const floor = firstPlane( tasks, front, B, dx[0] ) - 1;
                    for (; out < std::min( floor, nx - 1 ); ++out)
                    {   // (planes that only tetrahedra from beyond the box's face reach have no words yet)
                        try { S.make( out ); S.make( out + 1 ); }
                        catch (...) { if ( !error ) error = std::current_exception(); break; }
                        ready.push_back( out );
                    }
                }
                else
                {   // the last one: the planes past the box's face onto those they are images of, and the rest is ready
                    phase = LAST;
                }
                cv.notify_all();
                continue;
            }
            if ( phase == LAST && ready.empty() && inHand == 0 )
            {
                phase = END;
                size_t const words = S.words;
                gone = out;
                try
                {
                    for (long e = 0; e < nx; ++e)
                    {
                        if ( e > early && e < gone ) continue;     // (plane 'early' has words in any case: it is the one above early - 1)
                        S.make( e );
                        if ( int64_t const *const from = S.planes.at[size_t( nx + e )] )
                        {
                            int64_t *const to = S.planes.at[size_t( e )];
                            for (size_t k = 0; k < words; ++k) to[k] += from[k];
                        }
                    }
                }
                catch (...) { if ( !error ) error = std::current_exception(); cv.notify_all(); return; }
                for (long u = 0; u < early; ++u) ready.push_back( u );
                for (; out < nx; ++out) ready.push_back( out );
                cv.notify_all();
                continue;
            }
            if ( phase == END && ready.empty() && inHand == 0 ) return;
            cv.wait( lock );
        }
    };
    {
        CorePool::Hold const hold( threads - 1 );
        std::vector<std::thread> team;
        for (int t = 1; t < threads; ++t) team.emplace_back( work, t );
        work( 0 );
        for (std::thread &t : team) t.join();
    }
    for (auto const &M : makers)
    {
        R.points += M->points; R.cells += M->cells; R.tets += M->tets; R.looked += M->looked; R.rounds += M->rounds; R.merged += M->merged; R.flat += M->flat;
        R.selectSec += M->selectSec; R.delaunaySec += M->delaunaySec; R.certifySec += M->certifySec; R.densitySec += M->densitySec;
        R.depositSec += M->depositSec; R.rowSec += M->rowSec;
    }
    R.deposit = deposit.report();
    R.planesHeld = S.most;
    R.planeBytes = double( S.words ) * sizeof( int64_t );
    if ( error )
    {
        try { std::rethrow_exception( error ); }
        catch (std::runtime_error const &e) { why = e.what(); return false; }
    }
    // what reaches the planes handed out before the last task was done
    std::vector<int64_t> const zero( gone > early ? S.words : 0, 0 );
    for (long e = early; e < gone; ++e)
    {
        int64_t const *const from = S.planes.at[size_t( nx + e )], *const above = S.planes.at[size_t( nx + e + 1 )];
        try { if ( from || above ) handOut( *makers[0], e, from ? from : zero.data(), above ? above : zero.data(), true ); }
        catch (std::runtime_error const &x) { why = x.what(); return false; }
    }
    if ( full.load() >> 62 != 0 ) { why = "a density beyond the range of its word"; return false; }
    double vol = 0., mass = 0.;
    for (size_t t = 0; t < tasks.size(); ++t) { vol += taskVolume[t]; mass += taskMass[t]; }
    R.volumeError = vol / volume - 1.;
    R.massError = mass / massSum - 1.;
    if ( !( std::fabs( R.volumeError ) < 1e-9 ) || !( std::fabs( R.massError ) < 1e-6 ) )
    {
        why = "the tetrahedra's volumes add up to the box's times 1 + " + std::to_string( R.volumeError ) + ", their mass to the particles' times 1 + "
              + std::to_string( R.massError );
        return false;
    }
    return true;
}

} // namespace stdSweep
