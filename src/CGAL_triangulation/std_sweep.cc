/* Standard DTFE in one sweep (std_sweep.h). */

#include "std_sweep.h"
#include "flat_delaunay.h"
#include "point_raster.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

#include "../gb_units.h"
#include "../sweep_only.h"
#include "../thread_count.h"

namespace stdSweep
{
Cells::Cells(double const (&from)[3], double const (&length)[3], double const particles)
{
    double const spacing = std::cbrt( length[0] * length[1] * length[2] / particles );
    unit = std::ldexp( 1., std::ilogb( std::max( length[0], std::max( length[1], length[2] ) ) ) - 41 );
    per = 1. / unit;
    for (int d = 0; d < 3; ++d)
    {
        lo[d] = from[d];
        period[d] = std::nearbyint( length[d] * per ) * unit;
        n[d] = std::max( 1L, std::min( 1024L, std::lround( length[d] / ( 1.6 * spacing ) ) ) );
        width[d] = length[d] / double( n[d] );
    }
}

inline double Cells::place(float const p, int const d) const
{
    double const x = std::nearbyint( ( double( p ) - lo[d] ) * per ) * unit;
    return x < 0. ? x + period[d] : x >= period[d] ? x - period[d] : x;
}

void Cells::of(char const *const x, size_t const stride, size_t const m, uint32_t *const to) const
{
    for (size_t i = 0; i < m; ++i)
    {
        float const *const p = reinterpret_cast<float const*>( x + i * stride );
        to[i] = uint32_t( cell( cellOf( place( p[0], 0 ), 0 ), cellOf( place( p[1], 1 ), 1 ), cellOf( place( p[2], 2 ), 2 ) ) );
    }
}

std::string faultOf(size_t const number, float const *const position, double const (&lo)[3], double const (&length)[3], float const weight, float const *const velocity,
                    int const components, float const *const scalar, int const scalars)
{
    std::string const who = "particle " + std::to_string( number ) + " (counted from 0, as they are read)";
    char b[160];
    bool inside = true, finite = true;
    for (int d = 0; d < 3; ++d)
    {
        double const y = double( position[d] ) - lo[d];
        inside = inside && y >= -length[d] && y <= 2. * length[d];
        finite = finite && ( d >= components || std::isfinite( velocity[d] ) );
    }
    if ( !inside )
    {
        std::snprintf( b, sizeof b, " lies at (%g, %g, %g), more than the box's length outside the box", double( position[0] ), double( position[1] ), double( position[2] ) );
        return who + b;
    }
    if ( !( weight > 0.f && std::isfinite( weight ) ) )
    {
        std::snprintf( b, sizeof b, " has the mass %g", double( weight ) );
        return who + b;
    }
    if ( !finite ) return who + " has a velocity that is not a number";
    for (int d = 0; d < scalars; ++d) finite = finite && std::isfinite( scalar[d] );
    return finite ? "" : who + " has a scalar that is not a number";
}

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

// Bin i of the unwrapped grid, of n round the box: which one it is, and how many turns away
long wrapped(long const i, long const n, long &period)
{
    period = i >= 0 ? i / n : -( ( n - 1 - i ) / n );
    return i - period * n;
}

// Where the particles of one layer of cells lie: the q-th of all in the order of the cells
struct Records
{
    char const *first;
    size_t stride, before;          // (the particles before the first one)
    uint32_t const *index;          // null: they lie in that order
    char const *at(size_t const q) const { return first + ( index ? size_t( index[q] ) : q - before ) * stride; }
};

/* The groups of a Source that are in memory, sorted by cells: those used last, within in.sourceBytes, and one ahead of the tasks, read by a
   thread of its own */
class Window
{
public:
    struct Group
    {
        std::unique_ptr<char[]> records;
        size_t before = 0;
        long from = 0, to = 0;      // its layers
    };
    using Held = std::shared_ptr<Group const>;

    // (the tasks go from layer 'from' over 'layers' of them, round the box)
    Window(Input const &i, Cells const &c, long const from, long const layers) : in( i ), cells( c ), source( *i.source ), slot( i.source->layers.size() - 1 ), groupOf( size_t( c.n[0] ) )
    {
        for (size_t g = 0; g < slot.size(); ++g)
            for (long l = source.layers[g]; l < source.layers[g + 1]; ++l) groupOf[size_t( l )] = g;
        front = ahead = groupOf[size_t( from )];
        for (long l = from + 1; l < from + layers; ++l) toCome += groupOf[size_t( l % c.n[0] )] != groupOf[size_t( ( l - 1 ) % c.n[0] )];
        reader = std::thread( [this] { readAhead(); } );
    }
    ~Window()
    {
        { std::lock_guard<std::mutex> const lock( m ); ends = true; }
        cv.notify_all();
        reader.join();
    }
    double readBytes() { std::lock_guard<std::mutex> const lock( m ); return all; }
    Held layer(long const l)
    {
        size_t const g = groupOf[size_t( l )];
        std::unique_lock<std::mutex> lock( m );
        if ( g == front && toCome > 0 ) { --toCome; front = ( front + 1 ) % slot.size(); cv.notify_all(); }
        for (;;)
        {
            if ( error ) std::rethrow_exception( error );
            Slot &s = slot[g];
            if ( s.held ) { s.used = ++clock; return s.held; }
            if ( s.reading ) cv.wait( lock ); else read( g, lock );
        }
    }

private:
    struct Slot { Held held; uint64_t used = 0; bool reading = false; };
    Input const &in;
    Cells const &cells;
    Source const &source;
    std::vector<Slot> slot;
    std::vector<size_t> groupOf;    // by layer
    std::mutex m;
    std::condition_variable cv;
    uint64_t clock = 0;
    double bytes = 0.;              // of the groups held, and in the reading
    double all = 0.;                // ... and of every one that was read, again and again
    size_t front = 0, ahead = 0;    // the group that is read ahead of the tasks; the last one that was
    size_t toCome = 0;              // the groups after 'front' that the tasks will come to
    bool ends = false;
    std::exception_ptr error;
    std::thread reader;

    size_t firstOf(size_t const g) const { return source.start[size_t( source.layers[g] ) * cells.layer()]; }
    double bytesOf(size_t const g) const { return double( firstOf( g + 1 ) - firstOf( g ) ) * double( in.stride ); }
    void readAhead()
    {
        std::unique_lock<std::mutex> lock( m );
        for (;;)
        {
            cv.wait( lock, [this] { return ends || error || ahead != front; } );
            if ( ends || error ) return;
            ahead = front;
            if ( !slot[ahead].held && !slot[ahead].reading ) read( ahead, lock );
        }
    }
    void read(size_t const g, std::unique_lock<std::mutex> &lock)
    {
        slot[g].reading = true;
        bytes += bytesOf( g );
        all += bytesOf( g );
        while ( bytes > in.sourceBytes )
        {   // (not one that a task still looks at: nothing is won by letting go of it, and the next task would read it again)
            size_t old = slot.size();
            for (size_t k = 0; k < slot.size(); ++k)
                if ( slot[k].held && slot[k].held.use_count() == 1 && ( old == slot.size() || slot[k].used < slot[old].used ) ) old = k;
            if ( old == slot.size() ) break;
            slot[old].held.reset();
            bytes -= bytesOf( old );
        }
        lock.unlock();
        Held made;
        std::exception_ptr bad;
        try { made = sorted( g ); }
        catch (...) { bad = std::current_exception(); }
        lock.lock();
        slot[g].held = made;
        slot[g].used = ++clock;
        slot[g].reading = false;
        if ( bad && !error ) error = bad;
        cv.notify_all();
    }
    Held sorted(size_t const g) const
    {
        std::shared_ptr<Group> const G = std::make_shared<Group>();
        G->from = source.layers[g]; G->to = source.layers[g + 1];
        G->before = firstOf( g );
        size_t const n = firstOf( g + 1 ) - G->before, c0 = size_t( G->from ) * cells.layer(), c1 = size_t( G->to ) * cells.layer();
        std::unique_ptr<char[]> const raw( new char[n * in.stride + 1] );
        G->records.reset( new char[n * in.stride + 1] );
        source.read( g, raw.get() );
        std::vector<uint32_t> cell( n ), next( source.start.begin() + long( c0 ), source.start.begin() + long( c1 ) );
        cells.of( raw.get() + in.position, in.stride, n, cell.data() );
        for (size_t i = 0; i < n; ++i)
        {
            size_t const c = cell[i];
            if ( c < c0 || c >= c1 || next[c - c0] >= source.start[c + 1] ) throw SourceLost{ "The particles that the run keeps on disk are not those that it wrote there: start it again, with '--particle-store' in a folder of another disk." };
            std::memcpy( G->records.get() + ( next[c - c0]++ - G->before ) * in.stride, raw.get() + i * in.stride, in.stride );
        }
        return G;
    }
};

// The particles by those cells, in their own order within each
struct Bins : Cells
{
    Input const &in;
    std::vector<uint32_t> starts, index;
    uint32_t const *start = nullptr;        // by cell the number of its first particle, and that of all
    std::unique_ptr<Window> window;         // (the particles on disk)
    double origin[3], perLength[3];         // the grid's corner from the box's, and its cells to a unit of length
    long first[3], last[3];                 // the bins of the unwrapped grid whose particles the tasks are made of, last - 1 the last: once round the
                                            // box at most

    double reach = 0.;                      // of a part of the box: how far beyond it they lie

    explicit Bins(Input const &i) : Cells( i.lo, i.length, double( std::max( i.n, i.inBox ) ) ), in( i )
    {
        for (int d = 0; d < 3; ++d)
        {
            origin[d] = i.window ? i.from[d] : 0.;
            perLength[d] = double( i.grid[d] ) / ( i.window ? i.side[d] : i.length[d] );
            first[d] = 0; last[d] = n[d];
        }
    }
    float const *at(size_t const i, size_t const what) const { return reinterpret_cast<float const*>( in.first + i * in.stride + what ); }
    // those of layer l; 'held' keeps them in memory
    Records records(long const l, Window::Held &held) const
    {
        if ( !window ) return Records{ in.first, in.stride, 0, index.data() };
        if ( !held || l < held->from || l >= held->to ) held = window->layer( l );
        return Records{ held->records.get(), in.stride, held->before, nullptr };
    }

    template <class F> static void ranges(size_t const m, int const threads, F const &f)
    {
        std::vector<std::thread> pool;
        for (int t = 1; t < threads; ++t) pool.emplace_back( [=, &f] { f( m * size_t( t ) / size_t( threads ), m * size_t( t + 1 ) / size_t( threads ) ); } );
        f( 0, m / size_t( threads ) );
        for (std::thread &t : pool) t.join();
    }

    void build()
    {
        if ( in.source )
        {
            start = in.source->start.data();
            around();
            long period;
            window.reset( new Window( in, *this, wrapped( first[0], n[0], period ), last[0] - first[0] ) );
            return;
        }
        sort();
        around();
    }

    // how many particles lie in the bins i, j, k0 .. k1 - 1 of the unwrapped grid (no more of them than go round the box)
    size_t inRow(long const i, long const j, long const k0, long const k1) const
    {
        long period;
        size_t const row = cell( wrapped( i, n[0], period ), wrapped( j, n[1], period ), 0 );
        long const a = wrapped( k0, n[2], period ), b = a + k1 - k0;
        return size_t( start[row + size_t( std::min( b, n[2] ) )] - start[row + size_t( a )] ) + ( b > n[2] ? start[row + size_t( b - n[2] )] - start[row] : 0u );
    }

    Near nearTo(uint32_t const *const starts)
    {
        start = starts;
        Near N;
        double const far = farthest( 0. );
        N.reach = far + farthest( far );
        for (int d = 0; d < 3; ++d)
        {
            long const a = long( std::floor( ( origin[d] - N.reach ) / width[d] - 1e-6 ) ), b = long( std::floor( ( origin[d] + in.side[d] + N.reach ) / width[d] + 1e-6 ) );
            N.along[d].assign( size_t( n[d] ), 0 );
            long period;
            for (long i = a; i <= std::min( b, a + n[d] - 1 ); ++i) N.along[d][size_t( wrapped( i, n[d], period ) )] = 1;
        }
        return N;
    }

private:
    // Of a part of the box: the tasks' bins, and the image of it that begins in the box after the first of them
    void around()
    {
        if ( !in.window ) return;
        double const far = reach = farthest( 0. );
        for (int d = 0; d < 3; ++d)
        {
            origin[d] -= std::floor( ( origin[d] - far ) / period[d] ) * period[d];
            first[d] = long( std::floor( ( origin[d] - far ) / width[d] - 1e-6 ) );
            // (along x a tetrahedron goes with its lowest corner, which lies below the part's end if the tetrahedron meets it)
            last[d] = std::min( first[d] + n[d], long( std::floor( ( origin[d] + in.side[d] + ( d == 0 ? 0. : far ) ) / width[d] + 1e-6 ) ) + 1 );
        }
    }

    /* No tetrahedron that meets the part of the box, or comes as near to it as 'beyond', has a corner farther from there than this: twice
       the radius of the largest ball without a particle that meets it (a larger sphere around a tetrahedron, shrunk towards a point that
       this has in the part, would be one). A ball around a place in one bin has all of another in it whose far corner is no farther than
       its radius: for each bin the nearest one with particles in it, by the squares of the distances along z, then y, then x. */
    double farthest(double const beyond) const
    {
        double corner[3], side[3];
        for (int d = 0; d < 3; ++d) { corner[d] = origin[d] - beyond; side[d] = in.side[d] + 2. * beyond; }
        int const threads = std::max( 1, in.threads );
        double radius = std::sqrt( width[0] * width[0] + width[1] * width[1] + width[2] * width[2] );
        for (;;)
        {
            // the bins within the radius of the part, and how far from them the search goes: twice as far, or round the box
            long lo[3], m[3], to[3];
            for (int d = 0; d < 3; ++d)
            {
                lo[d] = long( std::floor( ( corner[d] - radius ) / width[d] ) );
                m[d] = std::min( n[d], long( std::floor( ( corner[d] + side[d] + radius ) / width[d] ) ) + 1 - lo[d] );
                to[d] = std::min( n[d] / 2, long( std::ceil( 2. * radius / width[d] ) ) );
            }
            auto const away = [&](long const steps, int const d) { double const l = double( std::labs( steps ) + 1 ) * width[d]; return float( l * l ); };
            size_t const nz = size_t( m[2] ), rows = size_t( m[1] + 2 * to[1] );
            std::vector<float> along( size_t( m[0] + 2 * to[0] ) * rows * nz ), across( size_t( m[0] + 2 * to[0] ) * size_t( m[1] ) * nz );
            float const none = std::numeric_limits<float>::infinity();
            ranges( size_t( m[0] + 2 * to[0] ), threads, [&](size_t const a, size_t const b)
            {
                for (size_t i = a; i < b; ++i)
                {
                    for (size_t j = 0; j < rows; ++j)
                        for (long k = 0; k < m[2]; ++k)
                        {
                            float &best = along[( i * rows + j ) * nz + size_t( k )] = none;
                            for (long u = 0; u <= to[2] && best == none; ++u)
                                for (long const at : { k - u, k + u })
                                    if ( inRow( lo[0] - to[0] + long( i ), lo[1] - to[1] + long( j ), lo[2] + at, lo[2] + at + 1 ) ) best = away( u, 2 );
                        }
                    for (long j = 0; j < m[1]; ++j)
                        for (size_t k = 0; k < nz; ++k)
                        {
                            float &best = across[( i * size_t( m[1] ) + size_t( j ) ) * nz + k] = none;
                            for (long u = 0; u <= to[1] && away( u, 1 ) < best; ++u)
                                for (long const at : { j + to[1] - u, j + to[1] + u }) best = std::min( best, along[( i * rows + size_t( at ) ) * nz + k] + away( u, 1 ) );
                        }
                }
            } );
            std::mutex lock;
            float most = 0.f;
            ranges( size_t( m[0] ), threads, [&](size_t const a, size_t const b)
            {
                float top = 0.f;
                for (size_t i = a; i < b; ++i)
                    for (size_t c = 0; c < size_t( m[1] ) * nz; ++c)
                    {
                        float best = none;
                        for (long u = 0; u <= to[0] && away( u, 0 ) < best; ++u)
                            for (long const at : { long( i ) + to[0] - u, long( i ) + to[0] + u }) best = std::min( best, across[size_t( at ) * size_t( m[1] ) * nz + c] + away( u, 0 ) );
                        top = std::max( top, best );
                    }
                std::lock_guard<std::mutex> const guard( lock );
                most = std::max( most, top );
            } );
            double const found = most < none ? std::sqrt( double( most ) ) * ( 1. + 1e-6 ) : 2. * radius;
            if ( found <= radius * ( 1. + 1e-5 ) ) return 2. * radius * ( 1. + 1e-5 );
            radius = found;
        }
    }

    void sort()
    {
        size_t const nc = count(), layer = this->layer(), nl = size_t( n[0] );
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
        std::vector<size_t> layerFirst( nl + 1 );
        for (size_t l = 0; l <= nl; ++l) layerFirst[l] = to[l * size_t( T )];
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
        starts.resize( nc + 1 );
        starts[nc] = uint32_t( in.n );
        start = starts.data();
        index.resize( in.n );
        std::atomic<size_t> layers{ 0 };
        stretches( [&](size_t, size_t, size_t)
        {
            std::vector<uint32_t> next( layer );
            for (size_t l; ( l = layers.fetch_add( 1 ) ) < nl; )
            {
                std::fill( next.begin(), next.end(), 0u );
                for (size_t k = layerFirst[l]; k < layerFirst[l + 1]; ++k) ++next[item[k].cell];
                uint32_t sum = uint32_t( layerFirst[l] );
                for (size_t c = 0; c < layer; ++c) { uint32_t const m = next[c]; starts[l * layer + c] = next[c] = sum; sum += m; }
                for (size_t k = layerFirst[l]; k < layerFirst[l + 1]; ++k) index[next[item[k].cell]++] = item[k].particle;
            }
        } );
    }
};

struct Task
{
    long lo[3], hi[3];     // its box, in the bins' cells (of the unwrapped grid)
    size_t n;
};

// The tasks' slabs along x, some 26 mean spacings thick; the slab of the bins' cell 'at'
long slabsOf(Bins const &B, double const spacing)
{
    long const m = B.last[0] - B.first[0];
    return std::max( 1L, std::min( m, std::lround( double( m ) * B.width[0] / ( 26. * spacing ) ) ) );
}
long slabAt(Bins const &B, long const slabs, long const at) { return ( ( at - B.first[0] + 1 ) * slabs - 1 ) / ( B.last[0] - B.first[0] ); }

// The box cut into slabs along x, each slab into boxes of at most 'most' particles
void makeTasks(Bins const &B, double const spacing, size_t const most, int const threads, std::vector<Task> &tasks)
{
    long const slabs = slabsOf( B, spacing );
    std::vector<std::vector<Task>> of( static_cast<size_t>( slabs ) );
    auto const inBox = [&](Task const &t)
    {
        size_t m = 0;
        for (long i = t.lo[0]; i < t.hi[0]; ++i)
            for (long j = t.lo[1]; j < t.hi[1]; ++j) m += B.inRow( i, j, t.lo[2], t.hi[2] );
        return m;
    };
    std::atomic<long> next{ 0 };
    auto const work = [&]
    {
        std::vector<size_t> along;
        for (long s; ( s = next.fetch_add( 1 ) ) < slabs; )
        {
            Task all;
            long const m = B.last[0] - B.first[0];
            all.lo[0] = B.first[0] + m * s / slabs; all.hi[0] = B.first[0] + m * ( s + 1 ) / slabs;
            for (int d = 1; d < 3; ++d) { all.lo[d] = B.first[d]; all.hi[d] = B.last[d]; }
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
                        if ( ax < 2 ) along[size_t( ax == 0 ? i - t.lo[0] : j - t.lo[1] )] += B.inRow( i, j, t.lo[2], t.hi[2] );
                        else for (long k = t.lo[2]; k < t.hi[2]; ++k) along[size_t( k - t.lo[2] )] += B.inRow( i, j, k, k + 1 );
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
long firstPlane(std::vector<Task> const &tasks, size_t const t, Bins const &B)
{
    return std::max( 0L, long( std::floor( ( double( tasks[t].lo[0] ) * B.width[0] - B.origin[0] ) * B.perLength[0] - 1e-6 ) ) );
}

// A bin with more particles than this is a crowded one: a task beside it begins with its rim, the particles within three of the
// spacings that they themselves have, and not with all of the bin
uint32_t const crowded = 48;
double rimOf(Bins const &B, uint32_t const m) { return 3. * std::cbrt( B.width[0] * B.width[1] * B.width[2] / double( std::max( 1u, m ) ) ); }

// About how many particles task t begins with besides its own: those of the bins that meet its box with 'margin' around it, their
// periodic copies too; with 'rims' only the rims of the crowded ones. No need to go on beyond 'most'
size_t shellPoints(Bins const &B, Task const &t, double const margin, bool const rims, size_t const most)
{
    long lo[3], hi[3];
    for (int d = 0; d < 3; ++d) { long const m = long( std::ceil( margin / B.width[d] ) ); lo[d] = t.lo[d] - m; hi[d] = t.hi[d] + m; }
    auto const at = [](long const i, long const n) { long period; return wrapped( i, n, period ); };
    // how much of the bins i along axis d lies within r of the box
    auto const part = [&](long const i, int const d, double const r)
    {
        double const gap = i < t.lo[d] ? double( t.lo[d] - i - 1 ) : i >= t.hi[d] ? double( i - t.hi[d] ) : -1.;
        return gap < 0. ? 1. : std::max( 0., std::min( 1., r / B.width[d] - gap ) );
    };
    double sum = 0.;
    for (long i = lo[0]; i < hi[0] && sum <= double( most ); ++i)
        for (long j = lo[1]; j < hi[1] && sum <= double( most ); ++j)
        {
            bool const own = i >= t.lo[0] && i < t.hi[0] && j >= t.lo[1] && j < t.hi[1];
            size_t const row = B.cell( at( i, B.n[0] ), at( j, B.n[1] ), 0 );
            long k = at( lo[2], B.n[2] );
            for (long u = lo[2]; u < hi[2]; ++u, k = k + 1 < B.n[2] ? k + 1 : 0)
            {
                if ( own && u >= t.lo[2] && u < t.hi[2] ) continue;
                uint32_t const m = B.start[row + size_t( k ) + 1] - B.start[row + size_t( k )];
                if ( !rims || m <= crowded ) { sum += double( m ); continue; }
                double const r = std::min( margin, rimOf( B, m ) );
                sum += double( m ) * part( i, 0, r ) * part( j, 1, r ) * part( u, 2, r );
            }
        }
    return size_t( std::min( sum, double( most ) + 1. ) );
}

// the most of them
size_t shellMost(Task const &t) { return std::max( 3 * t.n, size_t( 20000 ) ); }

// The particles around a task, a bin at a time as they are asked for: in a finer grid of their own where the bin is a crowded one
struct Shell
{
    Bins const &B;
    // Its particles, and s^3 smaller cells (s = 1: none) of side 'step' from 'corner' on: where each begins, and the place that one is
    // of its own where it is crowded in turn, as the core of a steep halo (0: none)
    struct Place { size_t at; uint32_t n; int s; size_t sub; double corner[3], step[3]; };
    long corner[3], dim[3];                           // the bins near the task have their places' numbers in an array, and how many
    struct Near { uint32_t place, left; };            // of their particles are not in the tessellation yet;
    std::vector<Near> close;
    std::unordered_map<uint64_t, uint32_t> number;    // the ones far off have them by their names
    std::vector<Place> place;
    std::vector<Particle> particle;
    std::vector<unsigned char> taken;
    std::vector<uint32_t> home;                       // the particle's bin in 'close' (~0: a far one)
    std::vector<uint32_t> sub, inner;
    std::vector<uint32_t> key;
    std::vector<Particle> sorted;
    std::vector<uint32_t> source, sources;            // (with scalars: the particles' numbers in the input)
    Window::Held held;                                // (particles on disk: the group of the layer looked at last)

    explicit Shell(Bins const &b) : B( b ) {}
    void clear(Task const &t)
    {
        number.clear(); place.clear(); particle.clear(); taken.clear(); home.clear(); sub.clear(); inner.clear(); source.clear();
        for (int d = 0; d < 3; ++d) { corner[d] = t.lo[d] - 12; dim[d] = t.hi[d] - t.lo[d] + 24; }
        close.resize( size_t( dim[0] ) * size_t( dim[1] ) * size_t( dim[2] ) );
        Near *to = close.data();
        for (long i = corner[0]; i < corner[0] + dim[0]; ++i)
            for (long j = corner[1]; j < corner[1] + dim[1]; ++j)
            {
                long period;
                size_t const row = B.cell( wrapped( i, B.n[0], period ), wrapped( j, B.n[1], period ), 0 );
                bool const own = i >= t.lo[0] && i < t.hi[0] && j >= t.lo[1] && j < t.hi[1];
                long k = wrapped( corner[2], B.n[2], period );
                for (long u = corner[2]; u < corner[2] + dim[2]; ++u, ++to)
                {
                    to->place = ~0u;
                    to->left = own && u >= t.lo[2] && u < t.hi[2] ? 0u : B.start[row + size_t( k ) + 1] - B.start[row + size_t( k )];
                    k = k + 1 < B.n[2] ? k + 1 : 0;
                }
            }
    }
    // the bin's place in 'close', or -1
    long near(long const i, long const j, long const k) const
    {
        long const u = i - corner[0], v = j - corner[1], w = k - corner[2];
        return u >= 0 && u < dim[0] && v >= 0 && v < dim[1] && w >= 0 && w < dim[2] ? ( u * dim[1] + v ) * dim[2] + w : -1;
    }
    void take(size_t const q) { taken[q] = 1; if ( home[q] != ~0u ) --close[home[q]].left; }

    static void fetch(Bins const &B, char const *const record, double const (&shift)[3], Particle &p)
    {
        float const *const x = reinterpret_cast<float const*>( record + B.in.position ), *const v = reinterpret_cast<float const*>( record + B.in.velocity );
        for (int d = 0; d < 3; ++d) { p.x[d] = B.place( x[d], d ) + shift[d]; p.v[d] = d < B.in.components ? v[d] : 0.f; }
        p.w = B.in.weightOfAll > 0.f ? B.in.weightOfAll : *reinterpret_cast<float const*>( record + B.in.weight );
    }

    // the number of the place that is the bin i, j, k (of the unwrapped grid)
    uint32_t bin(long const i, long const j, long const k)
    {
        long const by = near( i, j, k );
        if ( by >= 0 )
        {
            uint32_t &h = close[size_t( by )].place;
            if ( h != ~0u ) return h;
            h = uint32_t( place.size() );
        }
        else
        {
            uint64_t const name = uint64_t( i + ( 1L << 20 ) ) << 42 | uint64_t( j + ( 1L << 20 ) ) << 21 | uint64_t( k + ( 1L << 20 ) );
            auto const made = number.emplace( name, uint32_t( place.size() ) );
            if ( !made.second ) return made.first->second;
        }
        long period[3];
        long const at[3] = { wrapped( i, B.n[0], period[0] ), wrapped( j, B.n[1], period[1] ), wrapped( k, B.n[2], period[2] ) };
        double const shift[3] = { double( period[0] ) * B.period[0], double( period[1] ) * B.period[1], double( period[2] ) * B.period[2] };
        size_t const c = B.cell( at[0], at[1], at[2] ), a = B.start[c], m = B.start[c + 1] - a;
        uint32_t const its = uint32_t( place.size() );
        Place P;
        P.at = particle.size();
        P.n = uint32_t( m );
        P.s = 1;
        P.sub = 0;
        for (int d = 0; d < 3; ++d) { P.step[d] = B.width[d]; P.corner[d] = double( d == 0 ? i : d == 1 ? j : k ) * B.width[d]; }
        particle.resize( P.at + m );
        taken.resize( P.at + m, 0 );
        home.resize( P.at + m, by >= 0 ? uint32_t( by ) : ~0u );
        Particle *const to = particle.data() + P.at;
        if ( m > 0 )
        {
            Records const R = B.records( at[0], held );
            for (size_t q = 0; q < m; ++q)
            {
                if ( q + 8 < m ) __builtin_prefetch( R.at( a + q + 8 ) + B.in.position );
                fetch( B, R.at( a + q ), shift, to[q] );
            }
            if ( B.in.scalars ) source.insert( source.end(), B.index.begin() + long( a ), B.index.begin() + long( a + m ) );
        }
        place.push_back( P );
        if ( m > crowded ) split( its );
        return its;
    }

    // The particles of a crowded place into smaller cells, some six to each if they were spread evenly
    void split(uint32_t const which)
    {
        Place P = place[which];
        Particle *const to = particle.data() + P.at;
        P.s = std::min( 64, int( std::cbrt( double( P.n ) / 6. ) ) );
        P.sub = sub.size();
        for (double &l : P.step) l /= P.s;
        place[which] = P;
        size_t const s = size_t( P.s ), s3 = s * s * s;
        sub.resize( P.sub + s3 + 1, 0 );
        inner.resize( P.sub + s3 + 1, 0 );
        uint32_t *const first = &sub[P.sub];
        key.resize( P.n );
        for (size_t q = 0; q < P.n; ++q)
        {
            size_t h = 0;
            for (int d = 0; d < 3; ++d) h = h * s + size_t( std::max( 0L, std::min( long( s ) - 1, long( ( to[q].x[d] - P.corner[d] ) / P.step[d] ) ) ) );
            key[q] = uint32_t( h );
            ++first[h + 1];
        }
        for (size_t h = 0; h < s3; ++h) first[h + 1] += first[h];
        sorted.assign( to, to + P.n );
        order.assign( first, first + s3 );
        for (size_t q = 0; q < P.n; ++q) to[order[key[q]]++] = sorted[q];
        if ( B.in.scalars )
        {
            sources.assign( source.begin() + long( P.at ), source.begin() + long( P.at + P.n ) );
            order.assign( first, first + s3 );
            for (size_t q = 0; q < P.n; ++q) source[P.at + order[key[q]]++] = sources[q];
        }
        // (not on and on: particles at one place cannot be told apart)
        if ( P.step[0] < 1e-4 * B.width[0] ) return;
        for (size_t h = 0; h < s3; ++h)
        {
            uint32_t const from = sub[P.sub + h], m = sub[P.sub + h + 1] - from;
            if ( m <= crowded ) continue;
            Place Q = P;
            Q.at += from;
            Q.n = m;
            size_t const c[3] = { h / ( s * s ), h / s % s, h % s };
            for (int d = 0; d < 3; ++d) Q.corner[d] += double( c[d] ) * P.step[d];
            uint32_t const its = inner[P.sub + h] = uint32_t( place.size() );
            place.push_back( Q );
            split( its );
        }
    }
    std::vector<uint32_t> order;
    size_t tried = 0;                                 // particles that the searches looked at, over all tasks

    // f(particle's number) for the particles to begin with: the bins within 'margin' of the task's box lo .. hi, and of the crowded ones
    // their rims. Whole bins: a sphere that meets no bin with particles left is free without a look at any
    template <class F> void around(Task const &t, double const margin, double const (&lo)[3], double const (&hi)[3], F &&f)
    {
        long a[3], b[3];
        for (int d = 0; d < 3; ++d) { long const m = long( std::ceil( margin / B.width[d] ) ); a[d] = t.lo[d] - m; b[d] = t.hi[d] + m; }
        auto const gap = [&](long const i, int const d) { return i < t.lo[d] ? double( t.lo[d] - i - 1 ) * B.width[d] : i >= t.hi[d] ? double( i - t.hi[d] ) * B.width[d] : 0.; };
        for (long i = a[0]; i < b[0]; ++i) for (long j = a[1]; j < b[1]; ++j)
        {
            double const p = gap( i, 0 ), q = gap( j, 1 ), pq = p * p + q * q;
            if ( pq > margin * margin ) continue;
            long period;
            size_t const row = B.cell( wrapped( i, B.n[0], period ), wrapped( j, B.n[1], period ), 0 );
            bool const own = i >= t.lo[0] && i < t.hi[0] && j >= t.lo[1] && j < t.hi[1];
            long at = wrapped( a[2], B.n[2], period );
            for (long k = a[2]; k < b[2]; ++k, at = at + 1 < B.n[2] ? at + 1 : 0)
            {
                if ( own && k >= t.lo[2] && k < t.hi[2] ) continue;
                uint32_t const m = B.start[row + size_t( at ) + 1] - B.start[row + size_t( at )];
                double const w = gap( k, 2 ), far = m > crowded ? std::min( margin, rimOf( B, m ) ) : margin, far2 = far * far;
                if ( m == 0 || pq + w * w > far2 ) continue;
                Place const P = place[bin( i, j, k )];
                for (size_t q = P.at; q < P.at + P.n; ++q)
                {
                    double const *const x = particle[q].x;
                    double s = 0.;
                    if ( m > crowded ) for (int d = 0; d < 3; ++d) { double const g = std::max( 0., std::max( lo[d] - x[d], x[d] - hi[d] ) ); s += g * g; }
                    if ( s <= far2 ) f( q );
                }
            }
        }
    }

    // The steps a .. b along an axis, the nearest to a place p first (all in steps; step i reaches from i to i + 1), and the squares of
    // their distances from it, in the unit in which a step is 'side'. A step counts as 'slack' wider than it is, for the rounding
    struct Steps
    {
        int n;
        long at[64];
        double far[64];
        void set(long const a, long const b, double const p, double const side, double const slack)
        {
            auto const off = [&](long const i) { return std::max( 0., std::max( double( i ) - p, p - double( i + 1 ) ) - slack ); };
            n = 0;
            long down = p < double( a ) ? a : p >= double( b ) ? b : long( std::floor( p ) ), up = down + 1;
            while ( down >= a || up <= b )
            {
                double const l = down >= a ? off( down ) : 1e300, h = up <= b ? off( up ) : 1e300, g = std::min( l, h ) * side;
                far[n] = g * g;
                at[n++] = l <= h ? down-- : up++;
            }
        }
    };

    // What a search asks of a particle, and of a cell (its corner and its sides), besides the distance: nothing ...
    struct Any
    {
        bool operator()(double const *) const { return true; }
        bool meets(double const (&)[3], double const (&)[3]) const { return true; }
    };
    // ... or to lie in a sphere and in the box lo .. hi
    struct Inside
    {
        double const (&centre)[3], r2, (&lo)[3], (&hi)[3];
        bool operator()(double const *const x) const
        {
            double const p = x[0] - centre[0], s = x[1] - centre[1], t = x[2] - centre[2];
            return p * p + s * s + t * t <= r2 && x[0] >= lo[0] && x[0] <= hi[0] && x[1] >= lo[1] && x[1] <= hi[1] && x[2] >= lo[2] && x[2] <= hi[2];
        }
        bool meets(double const (&corner)[3], double const (&side)[3]) const
        {
            double s = 0.;
            for (int d = 0; d < 3; ++d)
            {
                double const slack = 1e-6 * side[d], a = corner[d] - slack, b = corner[d] + side[d] + slack, g = std::max( 0., std::max( a - centre[d], centre[d] - b ) );
                if ( b < lo[d] || a > hi[d] ) return false;
                s += g * g;
            }
            return s <= r2;
        }
    };

    // The particles of a place that are not in the tessellation yet and lie no farther from a point than 'reach' (a square, as all
    // distances here), the smaller cells of a crowded one from the nearest on: f(its number, its distance) for each one that 'in'
    // takes. f may lower 'reach', and so only a few cells are looked into for the nearest one
    template <class In, class F> void inPlace(uint32_t const which, double const (&from)[3], double &reach, In const &in, F &&f)
    {
        Place const &P = place[which];
        auto const test = [&](size_t const a, size_t const b)
        {
            tried += b - a;
            for (size_t q = a; q < b; ++q)
            {
                double const *const x = particle[q].x, u = x[0] - from[0], v = x[1] - from[1], w = x[2] - from[2], far = u * u + v * v + w * w;
                if ( far <= reach && taken[q] != 1 && in( x ) ) f( q, far );
            }
        };
        if ( P.s == 1 ) { test( P.at, P.at + P.n ); return; }
        double const r = std::sqrt( reach );
        Steps to[3];
        for (int d = 0; d < 3; ++d)
        {
            double const p = ( from[d] - P.corner[d] ) / P.step[d], e = r / P.step[d] + 1e-6;
            long const a = long( std::max( 0., std::floor( std::min( p - e, 64. ) ) ) ), b = long( std::min( double( P.s - 1 ), std::floor( std::max( p + e, -1. ) ) ) );
            if ( a > b ) return;
            to[d].set( a, b, p, P.step[d], 1e-6 );
        }
        for (int p = 0; p < to[0].n && to[0].far[p] <= reach; ++p)
            for (int q = 0; q < to[1].n && to[0].far[p] + to[1].far[q] <= reach; ++q)
                for (int t = 0; t < to[2].n && to[0].far[p] + to[1].far[q] + to[2].far[t] <= reach; ++t)
                {
                    double const corner[3] = { P.corner[0] + double( to[0].at[p] ) * P.step[0], P.corner[1] + double( to[1].at[q] ) * P.step[1], P.corner[2] + double( to[2].at[t] ) * P.step[2] };
                    if ( !in.meets( corner, P.step ) ) continue;
                    size_t const h = P.sub + ( size_t( to[0].at[p] ) * size_t( P.s ) + size_t( to[1].at[q] ) ) * size_t( P.s ) + size_t( to[2].at[t] );
                    if ( inner[h] ) inPlace( inner[h], from, reach, in, f ); else test( P.at + sub[h], P.at + sub[h + 1] );
                }
    }

    // The same for all bins that a sphere of radius r, no more than a few of them across, meets, with the distances from its centre and
    // its square to begin with. False: the sphere reaches over the bins near the task
    template <class F> bool inSphere(double const (&centre)[3], double const r, double &reach, F &&f)
    {
        long a[3], b[3];
        double at[3];
        for (int d = 0; d < 3; ++d)
        {
            at[d] = centre[d] / B.width[d] - double( corner[d] );       // (in bins, from the first one near the task)
            double const s = r / B.width[d] + 1e-9, l = at[d] - s, h = at[d] + s;
            if ( !( l >= 0. && h < double( dim[d] ) ) ) return false;
            a[d] = long( l ); b[d] = long( h );
        }
        // nothing left in any of them, as a rule
        uint32_t any = 0;
        for (long i = a[0]; i <= b[0]; ++i)
            for (long j = a[1]; j <= b[1]; ++j)
            {
                Near const *const row = &close[size_t( ( i * dim[1] + j ) * dim[2] )];
                for (long k = a[2]; k <= b[2]; ++k) any |= row[k].left;
            }
        if ( any == 0 ) return true;
        Steps to[3];
        for (int d = 0; d < 3; ++d) to[d].set( a[d], b[d], at[d], B.width[d], 1e-9 );
        for (int p = 0; p < to[0].n && to[0].far[p] <= reach; ++p)
            for (int q = 0; q < to[1].n && to[0].far[p] + to[1].far[q] <= reach; ++q)
            {
                Near const *const row = &close[size_t( ( to[0].at[p] * dim[1] + to[1].at[q] ) * dim[2] )];
                for (int t = 0; t < to[2].n && to[0].far[p] + to[1].far[q] + to[2].far[t] <= reach; ++t)
                    if ( row[to[2].at[t]].left )
                        inPlace( bin( corner[0] + to[0].at[p], corner[1] + to[1].at[q], corner[2] + to[2].at[t] ), centre, reach, Any(), f );
            }
        return true;
    }

    // ... for the particles in the sphere and the box lo .. hi, however far off, with the distances from a place 'from' in the box;
    // the bins within the box seenLo .. seenHi are passed over
    template <class F> void inBox(double const (&lo)[3], double const (&hi)[3], double const (&centre)[3], double const r2,
                                  double const (&seenLo)[3], double const (&seenHi)[3], double const (&from)[3], double &reach, F &&f)
    {
        long a[3], b[3], c[3], e[3];        // (the bins seen: c .. e - 1)
        double const r = std::sqrt( r2 ), most = r2 * ( 1. + 1e-9 );
        for (int d = 0; d < 3; ++d)
        {
            double const l = std::max( lo[d], centre[d] - r ), h = std::min( hi[d], centre[d] + r );
            if ( !( l <= h ) ) return;
            a[d] = long( std::floor( l / B.width[d] - 1e-9 ) );
            b[d] = long( std::floor( h / B.width[d] + 1e-9 ) );
            c[d] = long( std::ceil( seenLo[d] / B.width[d] + 1e-9 ) );
            e[d] = long( std::floor( seenHi[d] / B.width[d] - 1e-9 ) );
        }
        auto const off = [&](long const i, int const d, double const (&p)[3])      // how far the bins i along axis d are from the place p
        { return std::max( 0., std::max( double( i ) * B.width[d] - p[d], p[d] - double( i + 1 ) * B.width[d] ) - 1e-9 * B.width[d] ); };
        Inside const in{ centre, r2, lo, hi };
        for (long i = a[0]; i <= b[0]; ++i) for (long j = a[1]; j <= b[1]; ++j)
        {
            double const p = off( i, 0, centre ), q = off( j, 1, centre ), rest = most - p * p - q * q, u = off( i, 0, from ), v = off( j, 1, from );
            if ( rest < 0. || u * u + v * v > reach ) continue;
            double const h = std::sqrt( rest );
            long const first = std::max( a[2], long( std::floor( ( centre[2] - h ) / B.width[2] - 1e-9 ) ) );
            long const last = std::min( b[2], long( std::floor( ( centre[2] + h ) / B.width[2] + 1e-9 ) ) );
            if ( last < first ) continue;
            // (a box that is empty over long stretches: past them a row, or a bin, at a time)
            long period;
            size_t const row = B.cell( wrapped( i, B.n[0], period ), wrapped( j, B.n[1], period ), 0 );
            auto const none = [&](long const k, long const n) { return B.start[row + size_t( k )] == B.start[row + size_t( k + n )]; };
            long const start = wrapped( first, B.n[2], period ), n = std::min( last - first + 1, B.n[2] ), one = std::min( n, B.n[2] - start );
            if ( none( start, one ) && none( 0, n - one ) ) continue;
            bool const through = i >= c[0] && i < e[0] && j >= c[1] && j < e[1];
            long at = start;
            for (long k = first; k <= last; ++k, at = at + 1 < B.n[2] ? at + 1 : 0)
            {
                if ( through && k >= c[2] && k < e[2] ) { k = e[2] - 1; at = wrapped( k, B.n[2], period ); continue; }
                if ( none( at, 1 ) ) continue;
                double const w = off( k, 2, from );
                if ( u * u + v * v + w * w > reach ) continue;
                if ( long const by = near( i, j, k ); by >= 0 && close[size_t( by )].left == 0 ) continue;
                inPlace( bin( i, j, k ), from, reach, in, f );
            }
        }
    }
};

// What one thread keeps from task to task
struct Counts
{
    size_t points = 0, cells = 0, tets = 0, looked = 0, rounds = 0, merged = 0, flat = 0;
    flatDelaunay::Signs signs;
    double selectSec = 0., delaunaySec = 0., certifySec = 0., densitySec = 0., depositSec = 0., rowSec = 0.;
};
struct Maker : Counts
{
    Bins const &B;
    double const spacing;
    Shell shell;
    flatDelaunay::Tessellation T;
    std::vector<double> x, more;            // the points, three doubles each, numbered as the tessellation does
    std::vector<float> v, w;
    std::vector<uint32_t> source;           // (with scalars: the points' numbers in the input)
    std::vector<unsigned char> need;
    std::vector<uint32_t> stack;
    std::vector<int32_t> around;
    std::vector<size_t> waiting;            // the shell's particles that go into the tessellation next
    std::vector<double> star;
    std::vector<float> along;               // the points' x, in single precision
    std::vector<uint32_t> again, later;     // cells that wait for new points; the first round's that hold none of the task's own
    std::vector<double> det;                // of the mesh's tetrahedra: six times the volume
    meshDeposit::Mesh mesh;
    size_t kept = 0;                        // ... behind so many of them those without a volume, for the centres alone
    std::vector<uint32_t> flats;
    struct RowRoom { std::vector<float> density, velocity, gradient, densityGradient, momentum, scalar, scalarGradient; } cellRow, centreRow;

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
        x.clear(); v.clear(); w.clear(); along.clear(); source.clear();
        x.reserve( 3 * t.n * 2 ); v.reserve( 3 * t.n * 2 ); w.reserve( t.n * 2 ); along.reserve( t.n * 2 );
        auto const push = [&](Particle const &p)
        {
            x.insert( x.end(), p.x, p.x + 3 );
            v.insert( v.end(), p.v, p.v + 3 );
            w.push_back( p.w );
            along.push_back( float( p.x[0] ) );
        };
        for (long i = t.lo[0]; i < t.hi[0]; ++i)
        {
            long turns[3];
            long const layer = wrapped( i, B.n[0], turns[0] );
            Records const R = B.records( layer, shell.held );
            for (long j = t.lo[1]; j < t.hi[1]; ++j)
            {
                size_t const row = B.cell( layer, wrapped( j, B.n[1], turns[1] ), 0 );
                for (long k = t.lo[2], end; k < t.hi[2]; k = end)
                {   // (a stretch of bins that lie in the box one after the other)
                    long const at = wrapped( k, B.n[2], turns[2] );
                    end = std::min( t.hi[2], k + B.n[2] - at );
                    size_t const a = B.start[row + size_t( at )], b = B.start[row + size_t( at + end - k )];
                    double const shift[3] = { double( turns[0] ) * B.period[0], double( turns[1] ) * B.period[1], double( turns[2] ) * B.period[2] };
                    for (size_t q = a; q < b; ++q)
                    {
                        if ( q + 12 < b ) __builtin_prefetch( R.at( q + 12 ) + B.in.position );
                        Particle p;
                        Shell::fetch( B, R.at( q ), shift, p );
                        push( p );
                    }
                    if ( B.in.scalars ) source.insert( source.end(), B.index.begin() + long( a ), B.index.begin() + long( b ) );
                }
            }
        }
        int32_t const own = int32_t( w.size() );
        double lo[3], hi[3], size = 1.;
        for (int d = 0; d < 3; ++d) { lo[d] = double( t.lo[d] ) * B.width[d]; hi[d] = double( t.hi[d] ) * B.width[d]; size *= hi[d] - lo[d]; }
        double const local = std::cbrt( size / double( t.n ) );
        double margin = 2.5 * local;
        // (a sparse task beside a crowd: a thinner shell to begin with, and the certificate asks for what it needs of the crowd)
        while ( margin > 0.01 * local && shellPoints( B, t, margin, true, shellMost( t ) ) > shellMost( t ) ) margin *= 0.7;
        auto const pushShell = [&](size_t const q) { push( shell.particle[q] ); if ( B.in.scalars ) source.push_back( shell.source[q] ); };
        shell.around( t, margin, lo, hi, [&](size_t const q) { shell.take( q ); pushShell( q ); } );
        double const most = *std::max_element( B.in.length, B.in.length + 3 );
        double box[6];
        for (int d = 0; d < 3; ++d) { box[d] = lo[d] - most; box[3 + d] = hi[d] + most; }
        t1 = now(); selectSec += t1 - t0; t0 = t1;

        T.build( x.data(), w.size(), box );
        // (a bin's images begin at its wall but for the rounding of a coordinate)
        for (int d = 0; B.in.window && d < 3; ++d) { lo[d] += 1e-9 * B.width[d]; hi[d] -= 1e-9 * B.width[d]; }
        flatDelaunay::Tessellation::Walls const home = T.walls( lo, hi );
        // (the outer tetrahedron's four numbers)
        for (int k = 0; k < 4; ++k) { x.insert( x.end(), 3, 0. ); v.insert( v.end(), 3, 0.f ); w.push_back( 0.f ); along.push_back( 0.f ); if ( B.in.scalars ) source.push_back( 0 ); }
        t1 = now(); delaunaySec += t1 - t0; t0 = t1;

        /* THE CERTIFICATE. Of the tetrahedra around the wanted vertices each one's sphere must be free of particles. One whose sphere is
           stays, and is counted at once: its volume in the stars of its vertices, itself in the mesh if it is the task's own, whose
           vertices are then wanted ones, with all the cells around them */
        need.assign( w.size(), 0 );
        std::fill_n( need.begin(), size_t( own ), 1 );
        star.assign( w.size(), 0. );
        mesh.tet.clear();
        det.clear();
        double sum = 0.;
        auto const mine = [&](flatDelaunay::Cell const &C) { return C.v[0] < own || C.v[1] < own || C.v[2] < own || C.v[3] < own; };
        auto const wanted = [&](flatDelaunay::Cell const &C) { return ( need[size_t( C.v[0] )] | need[size_t( C.v[1] )] | need[size_t( C.v[2] )] | need[size_t( C.v[3] )] ) != 0; };
        bool first = true;                   // the first round goes through all cells in their order, twice; the later ones from cell to cell
        auto const settle = [&](uint32_t const c)
        {
            T.note( c ) = 1;
            flatDelaunay::Cell const &C = T.at( c );
            if ( atOuter( C ) ) return;
            size_t const i0 = size_t( C.v[0] ), i1 = size_t( C.v[1] ), i2 = size_t( C.v[2] ), i3 = size_t( C.v[3] );
            double const *const p = &x[3 * i0], *const q = &x[3 * i1], *const r = &x[3 * i2], *const s = &x[3 * i3];
            double const ax = q[0] - p[0], ay = q[1] - p[1], az = q[2] - p[2], bx = r[0] - p[0], by = r[1] - p[1], bz = r[2] - p[2];
            double const cx = s[0] - p[0], cy = s[1] - p[1], cz = s[2] - p[2];
            double const D = ax * ( by * cz - bz * cy ) + ay * ( bz * cx - bx * cz ) + az * ( bx * cy - by * cx );
            star[i0] += D; star[i1] += D; star[i2] += D; star[i3] += D;
            if ( !mine( C ) || lowest( C ) >= own ) return;
            sum += D;
            det.push_back( D );
            uint32_t const tet[4] = { uint32_t( i0 ), uint32_t( i1 ), uint32_t( i2 ), uint32_t( i3 ) };
            mesh.tet.insert( mesh.tet.end(), tet, tet + 4 );
            for (int k = 0; k < 4; ++k)
            {
                int32_t const p = C.v[k];
                if ( need[size_t( p )] ) continue;
                need[size_t( p )] = 1;
                if ( first ) continue;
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
        auto const ask = [&](size_t const q)
        {
            if ( shell.taken[q] ) return;        // (another sphere's already)
            shell.taken[q] = 2;
            waiting.push_back( q );
            more.insert( more.end(), shell.particle[q].x, shell.particle[q].x + 3 );
            pushShell( q );
        };
        auto const check = [&](uint32_t const c)
        {
            flatDelaunay::Cell const &C = T.at( c );
            // (within the task's box, all of whose particles are in the tessellation)
            if ( flatDelaunay::Tessellation::within( C, home ) ) { settle( c ); return; }
            double centre[3], r2;
            T.sphereBound( c, centre, r2 );
            if ( !( C.out < 1.001f * C.in ) )
            {
                double r, e;
                vagueSphere( c, centre, r, e );
                if ( !( e < 1e-3 * r ) )
                {   // a sliver, its four points all but on one circle: its sphere lies in those of its neighbours. (Should one of
                    // their particles do away with it, what it has added is some 10^-12 of its size, and it goes no further)
                    settle( c );
                    for (int k = 0; k < 4; ++k) if ( C.n[k] >= 4 && T.note( size_t( C.n[k] >> 2 ) ) != 1 ) stack.push_back( uint32_t( C.n[k] >> 2 ) );
                    return;
                }
                r2 = ( r + 2. * e ) * ( r + 2. * e );
            }
            /* One particle for a sphere: the deepest one inside (or all of those on its surface, where they are on a lattice). A sphere
               far larger than the bins is one of the tessellation's hull: of those in it one near the cell, looked for in a box around
               the cell that grows by steps */
            bool found = false;
            double const r = std::sqrt( r2 );
            size_t which = 0;
            double best = 1e300;
            ++looked;
            double reach = r2;
            if ( !( r < 3. * B.width[0] && shell.inSphere( centre, r, reach, [&](size_t const q, double const far)
            {
                if ( far < best ) { best = far; which = q; }
                if ( far > r2 * ( 1. - 1e-6 ) ) ask( q ); else reach = best;
                found = true;
            } ) ) )
            {
                double g[3] = { 0., 0., 0. }, k = 0., seen[2][3], l[3], h[3];
                for (int32_t const v : C.v)
                    if ( !T.isOuter( v ) ) { for (int d = 0; d < 3; ++d) g[d] += x[3 * size_t( v ) + size_t( d )]; k += 1.; }
                for (double &a : g) a /= k;
                std::copy( g, g + 3, seen[0] ); std::copy( g, g + 3, seen[1] );
                bool all = false;
                for (double m = 2. * B.width[0]; !all && !found; m *= 2.)
                {
                    for (int d = 0; d < 3; ++d) { l[d] = g[d] - m; h[d] = g[d] + m; }
                    reach = 4. * m * m;                  // (all of the box)
                    shell.inBox( l, h, centre, r2, seen[0], seen[1], g, reach, [&](size_t const q, double const far) { reach = far; which = q; found = true; } );
                    all = true;
                    for (int d = 0; d < 3; ++d) { all = all && centre[d] - r > l[d] && centre[d] + r < h[d]; seen[0][d] = l[d]; seen[1][d] = h[d]; }
                    if ( m > 4. * most ) { if ( !found ) throw std::runtime_error( "a tetrahedron larger than the box" ); break; }
                }
            }
            if ( found ) ask( which );
            if ( found ) again.push_back( c ); else settle( c );
        };
        auto const drain = [&]
        {
            while ( !stack.empty() )
            {
                uint32_t const c = stack.back();
                stack.pop_back();
                if ( T.at( c ).v[0] >= 0 && T.note( c ) != 1 ) check( c );
            }
        };
        stack.clear(); again.clear(); more.clear(); waiting.clear(); later.clear();
        ++rounds;
        for (size_t c = 0, nc = T.cells(); c < nc; ++c)
        {
            flatDelaunay::Cell const &C = T.at( c );
            if ( C.v[0] < 0 ) continue;
            if ( mine( C ) ) check( uint32_t( c ) ); else later.push_back( uint32_t( c ) );
        }
        for (uint32_t const c : later) if ( wanted( T.at( c ) ) ) check( c );
        first = false;
        drain();
        while ( !more.empty() )
        {
            for (size_t const q : waiting) shell.take( q );
            t1 = now(); certifySec += t1 - t0; t0 = t1;
            T.add( more.data(), more.size() / 3 );
            t1 = now(); delaunaySec += t1 - t0; t0 = t1;
            ++rounds;
            need.resize( w.size(), 0 );
            star.resize( w.size(), 0. );
            more.clear(); waiting.clear();
            for (uint32_t const c : again) if ( T.at( c ).v[0] >= 0 && T.note( c ) != 1 && wanted( T.at( c ) ) ) stack.push_back( c );   // (it may be another cell now)
            again.clear();
            for (int32_t const c : T.made) if ( T.at( size_t( c ) ).v[0] >= 0 && wanted( T.at( size_t( c ) ) ) ) stack.push_back( uint32_t( c ) );
            drain();
        }
        t1 = now(); certifySec += t1 - t0; t0 = t1;
        shell.held.reset();
        mesh.values = size_t( B.in.scalars );
        mesh.more.resize( w.size() * mesh.values );
        if ( B.in.scalars )
            for (size_t i = 0; i < w.size(); ++i) std::copy_n( B.at( source[i], B.in.scalar ), mesh.values, &mesh.more[i * mesh.values] );
        if ( !T.left.empty() ) merge();

        // THE DENSITIES of the wanted vertices
        size_t const nc = T.cells(), np = w.size();
        volume = sum / 6.;
        double const factor = 24. / B.in.meanDensity;      // (4 m / the star's volume, det / 6 each)
        mesh.rho.resize( np );
        for (size_t i = 0; i < np; ++i) mesh.rho[i] = need[i] && star[i] > 0. ? factor * double( w[i] ) / star[i] : 0.;
        // the mass that its own tetrahedra carry: in the mean, a quarter of each vertex's per unit of its star.
        // One without a volume that arithmetic can tell holds nothing, and its slopes are noise: it goes no further than to a centre
        // that may lie in it
        mass = 0.;
        size_t const nTets = det.size();
        kept = 0;
        flats.clear();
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
            if ( !( det[k] > 1e-9 * l2 * std::sqrt( l2 ) ) ) { ++flat; if ( B.in.centres.any() ) flats.insert( flats.end(), q, q + 4 ); continue; }
            if ( kept < k ) std::copy( q, q + 4, &mesh.tet[4 * kept] );
            ++kept;
        }
        mesh.tet.resize( 4 * kept );
        mesh.tet.insert( mesh.tet.end(), flats.begin(), flats.end() );
        mass *= B.in.meanDensity / 24.;
        double const asItLies[3] = { 0., 0., 0. };
        toGrid( asItLies );
        mesh.v.swap( v );
        points += np - 4; cells += nc; tets += nTets; signs += T.signs;
        densitySec += now() - t0;
    }

    // The mesh's corners in cells of the grid, moved by 'shift' before
    void toGrid(double const (&shift)[3])
    {
        size_t const np = x.size() / 3;
        mesh.x.resize( 3 * np );
        for (size_t i = 0; i < np; ++i)
            for (int d = 0; d < 3; ++d) mesh.x[3 * i + size_t( d )] = ( x[3 * i + size_t( d )] + shift[d] - B.origin[d] ) * B.perLength[d] + meshDeposit::GENERIC[d];
    }

    /* f() for each image of the task's tetrahedra that meets the part of the box, with those of them in the mesh that do. (None from
       below: the tasks begin so far before the part that no tetrahedron's image a period further down reaches it) */
    std::vector<uint32_t> all;
    template <class F> void eachImage(F &&f)
    {
        size_t const np = x.size() / 3, solid = kept;
        double least[3] = { 1e300, 1e300, 1e300 };
        for (uint32_t const p : mesh.tet) for (size_t d = 0; d < 3; ++d) least[d] = std::min( least[d], mesh.x[3 * size_t( p ) + d] );
        long turns[3], k[3];
        for (int d = 0; d < 3; ++d)
        {
            double const beyond = ( double( B.in.grid[d] ) - least[d] ) / ( B.period[d] * B.perLength[d] );
            if ( !( beyond >= 0. ) ) return;
            turns[d] = long( beyond );
        }
        all.swap( mesh.tet );
        for (k[0] = 0; k[0] <= turns[0]; ++k[0]) for (k[1] = 0; k[1] <= turns[1]; ++k[1]) for (k[2] = 0; k[2] <= turns[2]; ++k[2])
        {
            if ( k[0] + k[1] + k[2] > 0 )
            {   // (what the deposit of the last image added to the mesh goes)
                double const shift[3] = { double( k[0] ) * B.period[0], double( k[1] ) * B.period[1], double( k[2] ) * B.period[2] };
                toGrid( shift );
                mesh.v.resize( 3 * np ); mesh.rho.resize( np ); mesh.more.resize( np * mesh.values );
            }
            mesh.tet.clear();
            for (size_t i = 0; i < all.size(); i += 4)
            {
                if ( i == 4 * solid ) kept = mesh.tets();
                bool meets = true;
                for (int d = 0; d < 3 && meets; ++d)
                {
                    double a = 1e300, b = -1e300;
                    for (size_t c = 0; c < 4; ++c) { double const y = mesh.x[3 * size_t( all[i + c] ) + size_t( d )]; a = std::min( a, y ); b = std::max( b, y ); }
                    meets = b >= 0. && a <= double( B.in.grid[d] );
                }
                if ( meets ) mesh.tet.insert( mesh.tet.end(), &all[i], &all[i] + 4 );
            }
            if ( all.size() == 4 * solid ) kept = mesh.tets();
            if ( !mesh.tet.empty() ) f();
        }
    }

    // the circumsphere in double precision, and a bound of its error
    void vagueSphere(size_t const c, double (&centre)[3], double &r, double &e) const
    {
        T.circumsphere( c, centre, r );
        int32_t const *const q = T.at( c ).v;
        double L2 = 0., t[3][3];
        for (int a = 0; a < 3; ++a)
            for (int d = 0; d < 3; ++d) { t[a][d] = T.point( size_t( q[a + 1] ) )[d] - T.point( size_t( q[0] ) )[d]; L2 += 3. * t[a][d] * t[a][d]; }
        double const det = std::fabs( t[0][0] * ( t[1][1] * t[2][2] - t[1][2] * t[2][1] ) + t[0][1] * ( t[1][2] * t[2][0] - t[1][0] * t[2][2] )
                                      + t[0][2] * ( t[1][0] * t[2][1] - t[1][1] * t[2][0] ) );
        double const L = std::sqrt( L2 );
        e = 16. * 1.1102230246251565e-16 * L2 * L * ( L + r ) / det;
        if ( !std::isfinite( r ) || !std::isfinite( e ) ) { r = 1.; e = 1.; }
    }

    // Particles at one place: one vertex, with their mass together and their mean velocity and scalars
    void merge()
    {
        size_t const S = mesh.values;
        std::vector<float> &s = mesh.more;
        std::vector<double> mean;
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
                for (size_t d = 0; d < S; ++d) if ( s[a * S + d] != s[b * S + d] ) return s[a * S + d] < s[b * S + d];
                return a < b;
            } );
            double m = 0., p[3] = { 0., 0., 0. };
            mean.assign( S, 0. );
            uint32_t keep = l[0];
            for (uint32_t const i : l)
            {
                m += double( w[i] );
                for (size_t d = 0; d < 3; ++d) p[d] += double( w[i] ) * double( v[3 * size_t( i ) + d] );
                for (size_t d = 0; d < S; ++d) mean[d] += double( w[i] ) * double( s[i * S + d] );
                if ( !isLeft[i] ) keep = i;
            }
            w[keep] = float( m );
            for (size_t d = 0; d < 3; ++d) v[3 * size_t( keep ) + d] = float( p[d] / m );
            for (size_t d = 0; d < S; ++d) s[keep * S + d] = float( mean[d] / m );
            merged += l.size() - 1;
        }
    }
};

/* How much of a part of the box its tetrahedra fill, all together: 1 if none is missing and none counted twice. The volume of those that lie
   inside, and of the others what the deposit cuts out of a grid whose one cell the part is. */
class Filled
{
public:
    Filled(Input const &i, int const threads) : in( i ), words( 1, 0 ), room( size_t( threads ) )
    {
        for (long &n : one.n) n = 1;
        one.periodic = false;
        one.fields = 1;
        one.velocity = one.faces = false;
        one.at.assign( 1, words.data() );
        one.densityScale = std::ldexp( 1., 60 );
        one.velocityScale = one.faceScale = one.momentumScale = 1.;
        cut.reset( new meshDeposit::LinearDeposit( one, threads ) );
    }
    void add(int const thread, meshDeposit::Mesh const &m)
    {
        Room &R = room[size_t( thread )];
        R.across.tet.clear();
        double sum = 0.;
        for (size_t i = 0; i < m.tet.size(); i += 4)
        {
            double const *p[4];
            for (size_t c = 0; c < 4; ++c) p[c] = &m.x[3 * size_t( m.tet[i + c] )];
            bool inside = true;
            for (int c = 0; c < 4; ++c) for (int d = 0; d < 3; ++d) inside = inside && p[c][d] > 0. && p[c][d] < double( in.grid[d] );
            if ( !inside ) { R.across.tet.insert( R.across.tet.end(), &m.tet[i], &m.tet[i] + 4 ); continue; }
            double a[3], b[3], c[3];
            for (int d = 0; d < 3; ++d) { a[d] = p[1][d] - p[0][d]; b[d] = p[2][d] - p[0][d]; c[d] = p[3][d] - p[0][d]; }
            sum += a[0] * ( b[1] * c[2] - b[2] * c[1] ) + a[1] * ( b[2] * c[0] - b[0] * c[2] ) + a[2] * ( b[0] * c[1] - b[1] * c[0] );
        }
        R.inside += sum / 6. / ( double( in.grid[0] ) * double( in.grid[1] ) * double( in.grid[2] ) );
        if ( R.across.tet.empty() ) return;
        R.across.x.resize( m.x.size() );
        for (size_t i = 0; i < m.x.size(); ++i) R.across.x[i] = m.x[i] / double( in.grid[i % 3] );
        R.across.v.assign( m.x.size(), 0.f );
        R.across.rho.assign( m.x.size() / 3, 1. );
        cut->mesh( thread, R.across, 0 );
    }
    double share() const
    {
        double all = double( words[0] ) / one.densityScale;
        for (Room const &R : room) all += R.inside;
        return all;
    }

private:
    struct Room { meshDeposit::Mesh across; double inside = 0.; };
    Input const &in;
    meshDeposit::Planes one;
    std::vector<int64_t> words;
    std::vector<Room> room;                 // each thread's
    std::unique_ptr<meshDeposit::LinearDeposit> cut;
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
    // one of the plane's two readers is through (the first plane of a part of the box has one: 'uses' of it begins at 1): the last one gets it, to be set to zero for the pool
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

Near near(Input const &in, uint32_t const *const start) { return Bins( in ).nearTo( start ); }

bool run(Input const &in, Row const &row, Progress const &progress, Report &R, std::string &why)
{
    double const t0 = wallNow();
    R = Report();
    why = in.n == 0 ? "no particles" : tooMany( in.n );
    if ( !why.empty() ) return false;
    double volume = 1.;
    for (int d = 0; d < 3; ++d) volume *= in.length[d];
    double const spacing = std::cbrt( volume / double( std::max( in.n, in.inBox ) ) );
    int const threads = std::max( 1, in.threads );
    Bins B( in );

    // what the particles add up to; a weight of zero or a number that is none is not for the sweep
    double massSum = 0., vMost = 0., sMost = 0.;     // (the largest velocity and scalars, as sums of their components' sizes)
    if ( in.source ) { massSum = in.source->mass; vMost = in.source->fastest; }     // (looked at when they were written)
    else
    {
        std::mutex m;
        size_t bad = in.n;               // the first one that it cannot take
        Bins::ranges( in.n, threads, [&](size_t const a, size_t const b)
        {
            double top = 0., topScalar = 0.;
            size_t mine = in.n;
            for (size_t i = a; i < b && mine == in.n; ++i)
            {
                bool ok = true;
                float const *const p = B.at( i, in.position ), *const u = B.at( i, in.velocity ), q = in.weightOfAll > 0.f ? in.weightOfAll : *B.at( i, in.weight );
                double s = 0.;
                for (int d = 0; d < 3; ++d)
                {
                    double const y = double( p[d] ) - in.lo[d];
                    ok = ok && y >= -in.length[d] && y <= 2. * in.length[d];
                    if ( d < in.components ) s += std::fabs( double( u[d] ) );
                }
                top = std::max( top, s );
                ok = ok && q > 0.f && std::isfinite( q ) && std::isfinite( s );
                double e = 0.;
                for (int d = 0; d < in.scalars; ++d) e += std::fabs( double( B.at( i, in.scalar )[d] ) );
                topScalar = std::max( topScalar, e );
                if ( !( ok && std::isfinite( e ) ) ) mine = i;
            }
            std::lock_guard<std::mutex> const lock( m );
            bad = std::min( bad, mine );
            vMost = std::max( vMost, top );
            sMost = std::max( sMost, topScalar );
        } );
        if ( bad < in.n )
        {
            why = faultOf( bad, B.at( bad, in.position ), in.lo, in.length, in.weightOfAll > 0.f ? in.weightOfAll : *B.at( bad, in.weight ), B.at( bad, in.velocity ), in.components,
                           B.at( bad, in.scalar ), in.scalars );
            return false;
        }
        for (size_t i = 0; i < in.n; ++i) massSum += double( in.weightOfAll > 0.f ? in.weightOfAll : *B.at( i, in.weight ) );
    }
    B.build();
    std::vector<Task> tasks;
    std::vector<double> taskBytes;
    double room = in.taskBytes;
    for (R.taskPoints = in.taskPoints ? in.taskPoints : taskPoints;; R.taskPoints /= 2)
    {
        makeTasks( B, spacing, R.taskPoints, threads, tasks );
        taskBytes.assign( tasks.size(), 0. );
        if ( not ( room > 0. ) ) break;
        // some 700 bytes to a particle, its tetrahedra and what they ask for
        Bins::ranges( tasks.size(), threads, [&](size_t const a, size_t const b)
        {
            for (size_t k = a; k < b; ++k)
            {
                Task const &t = tasks[k];
                double size = 1.;
                for (int d = 0; d < 3; ++d) size *= double( t.hi[d] - t.lo[d] ) * B.width[d];
                taskBytes[k] = 700. * double( t.n + std::min( shellPoints( B, t, 2.5 * std::cbrt( size / double( t.n ) ), false, shellMost( t ) ), shellMost( t ) ) );
            }
        } );
        double const largest = *std::max_element( taskBytes.begin(), taskBytes.end() );
        if ( largest > room and in.moreRoom ) room = in.moreRoom();
        if ( largest <= room ) break;
        if ( R.taskPoints >= 10000 ) continue;       // (smaller than some 5000 none gets by itself: one bin of a crowd)
        R.wanted = largest;
        break;
    }
    R.tasks = tasks.size();

    // the words' units: a cell's density is far below 256 times what the fullest bin's particles make of it (checked: a sum near the
    // end of its word shows, but one of four times that is small again), unless the cell and the bins around it are more than twice as
    // many bins. Then it is at most all the mass there is. The velocities' sums are at most the largest velocity
    Store S;
    S.planes.fields = wordsOf( in.cells, in.scalars );
    S.planes.faces = in.cells.gradient;
    S.planes.velocity = in.cells.velocity || in.cells.gradient;
    int const ofScalars = scalarNumbers( in.cells, in.scalars );
    S.planes.momentum = in.cells.momentum ? S.planes.fields - ofScalars - 3 : 0;
    S.planes.densityFaces = in.cells.densityGradient ? S.planes.fields - ofScalars - 3 * int( in.cells.momentum ) - 3 : 0;
    int const doubles = doublesOf( in.centres, in.scalars );        // (behind the plane's words)
    long const nx = in.grid[0], ny = in.grid[1], nz = in.grid[2];
    // (a part of the box has a plane, a row and a column more, for the upper faces of its last cells)
    for (int d = 0; d < 3; ++d) S.planes.n[d] = in.grid[d] + ( in.window && d > 0 ? 1 : 0 );
    S.planes.periodic = !in.window;
    long const deep = S.planes.n[2];
    size_t const cells = size_t( ny ) * size_t( nz ), words = size_t( S.planes.fields ) * size_t( S.planes.n[1] ) * size_t( deep );
    S.words = words + size_t( doubles ) * cells;
    S.planes.at.assign( size_t( in.window ? nx + 1 : 2 * nx + 4 ), nullptr );
    S.uses.assign( S.planes.at.size(), 0 );
    if ( in.window ) S.uses[0] = 1;
    double densest = 1e300, met = 0.;       // no density at a corner may be higher; the highest one there is
    {
        size_t crowd = 0;
        for (size_t c = 0; c < B.count(); ++c) crowd = std::max( crowd, size_t( B.start[c + 1] - B.start[c] ) );
        double cellVolume = volume / ( double( nx ) * double( ny ) * double( nz ) );
        if ( in.window ) cellVolume = 1. / ( B.perLength[0] * B.perLength[1] * B.perLength[2] );
        double const one = ( massSum / double( in.n ) ) / ( in.meanDensity * cellVolume );
        double bins = 1.;
        for (int d = 0; d < 3; ++d) bins *= std::ceil( in.window ? 1. / ( B.perLength[d] * B.width[d] ) : double( B.n[d] ) / double( in.grid[d] ) ) + 3.;
        double top = one * ( bins <= 512. ? 256. * double( crowd ) : std::max( 256. * double( crowd ), double( in.n ) ) );
        double const own = std::max( in.densest, std::ldexp( 1., 32 ) );
        bool const finest = in.window && top > own;
        if ( finest ) top = densest = own;
        S.planes.densityScale = std::ldexp( 1., 61 - std::max( 0, int( std::ceil( std::log2( std::max( 1., top ) ) ) ) ) );
        // (a face across the core of a halo has far more than the cell's mean)
        S.planes.faceScale = std::ldexp( S.planes.densityScale, finest ? 0 : -10 );
        auto const wide = [](double const most) { return std::ldexp( 1., 60 - int( std::ceil( std::log2( std::max( most, 1e-30 ) ) ) ) ); };
        S.planes.velocityScale = wide( vMost );
        S.planes.momentumScale = std::ldexp( S.planes.densityScale * S.planes.velocityScale, -60 );
        size_t word = size_t( S.planes.fields - ofScalars );
        for (size_t s = 0; ofScalars && s < size_t( in.scalars ); s += 3)     // (three at a time)
        {
            size_t const lanes = std::min<size_t>( 3, size_t( in.scalars ) - s );
            S.planes.parts.push_back( meshDeposit::Part{ s, lanes, word, in.cells.scalarGradient, wide( sMost ) } );
            word += lanes * ( in.cells.scalarGradient ? 4 : 1 );
        }
    }
    R.planSec = wallNow() - t0;
    if ( progress ) progress( 0, tasks.size() );

    meshDeposit::LinearDeposit deposit( S.planes, threads );
    double const (&dx)[3] = B.perLength;
    std::unique_ptr<Filled> filled( in.window ? new Filled( in, threads ) : nullptr );
    pointRaster::Planes centres;
    centres.at = S.planes.at.data();
    centres.from = words;
    centres.lanes = in.centres.velocity || in.centres.gradient ? 3 : 0;
    centres.slopes = in.centres.gradient;
    centres.periodic = !in.window;
    for (int d = 0; d < 3; ++d)
    {
        centres.n[d] = centres.cells[d] = d == 0 && !in.window ? long( S.planes.at.size() ) : in.grid[d];
        centres.first[d] = 0;
        centres.stride[d] = d == 0 ? 0 : d == 1 ? size_t( nz ) : 1;
        centres.perCell[d] = dx[d];
        centres.moved[d] = meshDeposit::GENERIC[d];
        centres.slack = std::max( centres.slack, 2e-15 * double( in.grid[d] ) );
    }
    // (the scalars three at a time, in the velocity's place)
    std::vector<pointRaster::Planes> centreParts;
    size_t const scalarCentres = words + size_t( doubles - scalarNumbers( in.centres, in.scalars ) ) * cells;
    for (int s = 0; in.centres.scalars() && s < in.scalars; s += 3)
    {
        pointRaster::Planes P = centres;
        P.counts = false;
        P.lanes = std::min( 3, in.scalars - s );
        P.slopes = in.centres.scalarGradient;
        P.from = scalarCentres + size_t( s ) * ( P.slopes ? 4 : 1 ) * cells;
        centreParts.push_back( P );
    }
    pointRaster::Locks locks;
    std::vector<pointRaster::Raster> rasters( size_t( threads ), pointRaster::Raster( centres, locks ) );
    std::vector<std::vector<unsigned char>> holes( size_t( doubles ? nx : 0 ) );      // the centres of a plane handed out that wait for the last tasks
    std::atomic<size_t> missing{ 0 };                                                 // ... and those that nothing has reached
    std::vector<std::unique_ptr<Maker>> makers;
    for (int i = 0; i < threads; ++i) makers.emplace_back( new Maker( B, spacing ) );
    std::vector<double> taskVolume( tasks.size() ), taskMass( tasks.size() );
    std::vector<unsigned char> done( tasks.size(), 0 );

    /* The planes 0 .. early - 1 wait for the end: the last tasks' tetrahedra reach over the box's face into them (as the planes nx ..).
       What such a one gives a plane beyond those is added to its words, or to its rows where they are handed out already (early .. gone - 1).
       A part of the box has none: whatever is left of the tasks reaches no plane below it, and its last plane has one above it. */
    long const early = in.window ? 0 : std::min( nx, long( std::ceil( 10. * spacing * double( nx ) / in.length[0] ) ) + 4 );
    std::mutex m;
    std::condition_variable cv;
    size_t next = 0, front = 0, finished = 0;
    long out = early, gone = early;            // the next plane to hand out; ... before the last task's own
    size_t running = 0;                        // tasks being made
    std::vector<double> holds( size_t( threads ), 0. );      // the bytes of each thread's tessellation, which stay with it for the next one ...
    double inTasks = 0.;                       // ... and of all
    size_t const mostPlanes = in.mostPlanes ? in.mostPlanes : 2 * S.planes.at.size();
    long const slabs = slabsOf( B, spacing );
    size_t const slabPlanes = size_t( std::min( double( nx ), double( B.last[0] - B.first[0] ) * B.width[0] * dx[0] ) / double( slabs ) ) + 1;
    auto const above = [&](long const u) { return in.window || u + 1 < nx ? u + 1 : 0; };
    std::deque<long> ready;                    // (from the first on: the copies of the grids are made of planes that lie together, grid_copies.h)
    size_t inHand = 0;                         // rows being handed out
    std::exception_ptr error;
    std::atomic<uint64_t> full{ 0 };
    enum { SWEEP, LAST, END } phase = SWEEP;

    // The rows of a plane at y = j, from the words of the planes 'at' and 'over'
    auto const cellRows = [&](Maker::RowRoom &to, long const j, int64_t const *const at, int64_t const *const over) -> Rows
    {
        int const F = S.planes.fields, D = S.planes.densityFaces;
        bool const V = S.planes.velocity, G = S.planes.faces;
        double const fR = 1. / S.planes.densityScale, fV = 1. / S.planes.velocityScale, fD = 1. / S.planes.faceScale;
        to.density.resize( size_t( nz ) );
        to.velocity.resize( size_t( V ? 3 * nz : 0 ) );
        to.gradient.resize( size_t( G ? 9 * nz : 0 ) );
        to.densityGradient.resize( size_t( D ? 3 * nz : 0 ) );
        long const s = in.cells.scalars() ? in.scalars : 0, M = S.planes.momentum;
        to.momentum.resize( size_t( M ? 3 * nz : 0 ) );
        to.scalar.resize( size_t( s * nz ) );
        to.scalarGradient.resize( size_t( in.cells.scalarGradient ? 3 * s * nz : 0 ) );
        uint64_t seen = 0;
        uint64_t const bias = uint64_t( 1 ) << 40;
        int64_t const *const w = at + size_t( j ) * size_t( deep ) * size_t( F );
        for (long k = 0; k < nz; ++k)
        {
            int64_t const d = w[k * F];
            seen |= uint64_t( d ) + bias;
            to.density[size_t( k )] = float( double( d ) * fR );
            if ( V ) for (long a = 0; a < 3; ++a) to.velocity[size_t( 3 * k + a )] = float( double( w[k * F + 1 + a] ) * fV );
            if ( M ) for (long a = 0; a < 3; ++a) to.momentum[size_t( 3 * k + a )] = float( double( w[k * F + M + a] ) / S.planes.momentumScale );
        }
        for (meshDeposit::Part const &part : S.planes.parts)
            for (long k = 0; k < nz; ++k)
                for (size_t a = 0; a < part.lanes; ++a) to.scalar[size_t( k * s ) + part.first + a] = float( double( w[k * F + long( part.word + a )] ) / part.scale );
        if ( G || D || in.cells.scalarGradient )
        {
            int64_t const *const up[3] = { over + size_t( j ) * size_t( deep * F ), at + size_t( j + 1 < S.planes.n[1] ? j + 1 : 0 ) * size_t( deep * F ), w };
            for (long k = 0; k < nz; ++k)
                for (long b = 0; b < 3; ++b)
                {
                    long const k1 = b < 2 ? k : k + 1 < deep ? k + 1 : 0;
                    if ( G )
                        for (long a = 0; a < 3; ++a)
                            to.gradient[size_t( 9 * k + 3 * a + b )] = float( double( up[b][k1 * F + 4 + 3 * b + a] - w[k * F + 4 + 3 * b + a] ) * fV * dx[b] );
                    if ( D )
                    {
                        seen |= uint64_t( w[k * F + D + b] ) + bias;
                        to.densityGradient[size_t( 3 * k + b )] = float( double( up[b][k1 * F + D + b] - w[k * F + D + b] ) * fD * dx[b] );
                    }
                    if ( in.cells.scalarGradient )
                        for (meshDeposit::Part const &part : S.planes.parts)
                            for (size_t a = 0; a < part.lanes; ++a)
                            {
                                long const at = long( part.word + part.lanes * size_t( 1 + b ) + a );
                                to.scalarGradient[3 * ( size_t( k * s ) + part.first + a ) + size_t( b )] = float( double( up[b][k1 * F + at] - w[k * F + at] ) / part.scale * dx[b] );
                            }
                }
        }
        full.fetch_or( seen );
        return Rows{ to.density.data(), V ? to.velocity.data() : nullptr, G ? to.gradient.data() : nullptr, D ? to.densityGradient.data() : nullptr, M ? to.momentum.data() : nullptr,
                     s ? to.scalar.data() : nullptr, in.cells.scalarGradient ? to.scalarGradient.data() : nullptr };
    };
    // ... and of the centres: the mean over the tetrahedra there, one but where it lies on their face to the last digits. 'late': what the
    // last tasks give a plane that is handed out, for those of its centres that had none
    auto const centreRows = [&](Maker::RowRoom &to, long const u, long const j, double const *const sums, bool const late) -> Rows
    {
        to.density.assign( size_t( nz ), 0.f );
        bool const V = centres.lanes > 0, G = centres.slopes;
        size_t const s = in.centres.scalars() ? size_t( in.scalars ) : 0;
        to.velocity.assign( size_t( V ? 3 * nz : 0 ), 0.f );
        to.gradient.assign( size_t( G ? 9 * nz : 0 ), 0.f );
        to.scalar.assign( s * size_t( nz ), 0.f );
        to.scalarGradient.assign( in.centres.scalarGradient ? 3 * s * size_t( nz ) : 0, 0.f );
        std::vector<unsigned char> &holes1 = holes[size_t( u )];
        for (long k = 0; k < nz; ++k)
        {
            size_t const c = size_t( j ) * size_t( nz ) + size_t( k );
            if ( late && ( holes1.empty() || !holes1[c] ) ) continue;
            double const *const own = sums + 2 * c, *const v = sums + 2 * cells + 3 * c, *const g = sums + 5 * cells + 9 * c;
            if ( !( own[1] > 0. ) )
            {
                if ( late ) { ++missing; continue; }
                if ( holes1.empty() ) holes1.assign( cells, 0 );
                holes1[c] = 1;
                continue;
            }
            to.density[size_t( k )] = float( own[0] / own[1] );
            if ( V ) for (long a = 0; a < 3; ++a) to.velocity[size_t( 3 * k + a )] = float( v[a] / own[1] );
            if ( G ) for (long a = 0; a < 9; ++a) to.gradient[size_t( 9 * k + a )] = float( g[a] / own[1] );
            for (size_t p = 0; p < centreParts.size(); ++p)
            {
                size_t const n = size_t( centreParts[p].lanes );
                double const *const f = sums + ( centreParts[p].from - words );
                for (size_t a = 0; a < n; ++a) to.scalar[size_t( k ) * s + 3 * p + a] = float( f[n * c + a] / own[1] );
                if ( centreParts[p].slopes ) for (size_t a = 0; a < 3 * n; ++a) to.scalarGradient[3 * ( size_t( k ) * s + 3 * p ) + a] = float( f[n * cells + 3 * n * c + a] / own[1] );
            }
        }
        return Rows{ to.density.data(), V ? to.velocity.data() : nullptr, G ? to.gradient.data() : nullptr, nullptr, nullptr,
                     s ? to.scalar.data() : nullptr, in.centres.scalarGradient ? to.scalarGradient.data() : nullptr };
    };
    auto const handOut = [&](Maker &M, long const u, int64_t const *const at, int64_t const *const over, bool const add)
    {
        for (long j = 0; j < ny; ++j)
            row( u, j, words ? cellRows( M.cellRow, j, at, over ) : Rows(),
                 doubles ? centreRows( M.centreRow, u, j, reinterpret_cast<double const*>( at + words ), add ) : Rows(), add );
    };
    // Task t's tetrahedra into the planes that they reach
    auto const place = [&](int const id, Maker &M, size_t const t)
    {
        double a = 1e300, b = -1e300, top = 0.;
        for (uint32_t const p : M.mesh.tet) { double const y = M.mesh.x[3 * size_t( p )]; a = std::min( a, y ); b = std::max( b, y ); top = std::max( top, M.mesh.rho[p] ); }
        // (no edge is longer than the box along any axis: a sphere through its ends would hold an image of one of them)
        if ( !in.window && b >= double( 2 * nx + 1 ) ) throw std::runtime_error( "a tetrahedron larger than the box" );
        if ( a > b ) return;
        // (its box may touch the plane below its first one, which may be handed out already: nothing goes there)
        long const first = std::max( firstPlane( tasks, t, B ), long( std::ceil( a ) ) - 1 ), last = std::min( long( std::floor( b ) ) + 1, long( S.planes.at.size() ) - 1 );
        {
            std::lock_guard<std::mutex> const lock( m );
            met = std::max( met, top );
            if ( met > densest ) return;       // (nothing is deposited any more: the tasks that are left tell how high they are)
            for (long u = first; u <= last; ++u) S.make( u );
        }
        if ( filled ) filled->add( id, M.mesh );
        double const asTheyAre[3] = { 1., 1., 1. };
        if ( doubles ) rasters[size_t( id )].mesh( M.mesh, 0, M.mesh.tets(), asTheyAre );
        for (size_t p = 0; p < centreParts.size(); ++p)
        {
            M.mesh.asVelocity( 3 * p, size_t( centreParts[p].lanes ), M.v );
            M.mesh.v.swap( M.v );
            pointRaster::Raster( centreParts[p], locks ).mesh( M.mesh, 0, M.mesh.tets(), asTheyAre );
            M.mesh.v.swap( M.v );
        }
        M.mesh.tet.resize( 4 * M.kept );
        if ( words ) deposit.mesh( id, M.mesh, first );
    };
    auto const work = [&](int const id)
    {
        std::unique_ptr<Maker> &maker = makers[size_t( id )];
        double &mine = holds[size_t( id )];
        std::unique_lock<std::mutex> lock( m );
        auto const besides = [&](size_t const t) { return room <= 0. || inTasks - mine + std::max( mine, taskBytes[t] ) <= room; };
        // (no task of a further slab while the planes that wait for a slow one leave no room for that slab's, and none beside
        // others that leave its tessellation no room: around a large halo's core fewer threads work, and those that wait keep nothing)
        auto const mayStart = [&]()
        {
            return phase == SWEEP && next < tasks.size()
                   && ( running == 0 || ( ( S.held + slabPlanes <= mostPlanes || slabAt( B, slabs, tasks[next].lo[0] ) == slabAt( B, slabs, tasks[front].lo[0] ) )
                                          && besides( next ) ) );
        };
        auto const afresh = [&]()              // the thread's memory given back; the lock is held
        {
            lock.unlock();
            Counts const sofar = *maker;
            size_t const tried = maker->shell.tried;
            maker.reset();
            maker.reset( new Maker( B, spacing ) );
            static_cast<Counts &>( *maker ) = sofar;
            maker->shell.tried = tried;
            lock.lock();
            inTasks -= mine;
            mine = 0.;
        };
        for (;;)
        {
            if ( error ) return;
            Maker &M = *maker;
            if ( !ready.empty() )
            {
                long const u = ready.front();
                ready.pop_front();
                ++inHand;
                int64_t const *const at = S.planes.at[size_t( u )], *const over = S.planes.at[size_t( above( u ) )];
                lock.unlock();
                double const t1 = now();
                try { handOut( M, u, at, over, false ); }
                catch (...) { lock.lock(); if ( !error ) error = std::current_exception(); cv.notify_all(); return; }
                lock.lock();
                int64_t *const through[2] = { S.used( u ), S.used( above( u ) ) };
                lock.unlock();
                for (int64_t *const p : through) if ( p ) std::memset( p, 0, S.words * sizeof( int64_t ) );
                M.rowSec += now() - t1;
                lock.lock();
                for (int64_t *const p : through) if ( p ) S.pool.push_back( p );
                --inHand;
                cv.notify_all();
                continue;
            }
            if ( mayStart() )
            {
                size_t const t = next++;
                ++running;
                inTasks += std::max( mine, taskBytes[t] ) - mine;
                mine = std::max( mine, taskBytes[t] );
                if ( room > 0. && inTasks > room ) cv.notify_all();      // (alone: the others give up theirs)
                lock.unlock();
                try
                {
                    M.make( tasks[t], taskVolume[t], taskMass[t] );
                    sweepOnly::taskMade( long( t ) + 1, [&]()
                    { std::lock_guard<std::mutex> const look( m ); return error || ( running == 1 && ready.empty() && inHand == 0 && !mayStart() ); } );
                    double const t1 = now();
                    if ( in.window ) M.eachImage( [&] { place( id, M, t ); } );
                    else place( id, M, t );
                    M.mesh.v.swap( M.v );
                    M.depositSec += now() - t1;
                    lock.lock();
                    if ( room > 0. && taskBytes[t] * double( threads ) > room ) afresh();      // (a large one's is not kept for the next)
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
                // (up to the last task's, whichever ends last: which planes get the images' words in the file, and are rounded twice,
                // does not depend on the clock)
                long const floor = firstPlane( tasks, std::min( front, tasks.size() - 1 ), B ) - 1;
                for (; out < std::min( floor, in.window ? nx : nx - 1 ); ++out)
                {   // (planes that only tetrahedra from beyond the box's face reach have no words yet)
                    try { S.make( out ); S.make( out + 1 ); }
                    catch (...) { if ( !error ) error = std::current_exception(); break; }
                    ready.push_back( out );
                }
                // the last one: the planes past the box's face onto those they are images of, and the rest is ready
                if ( front == tasks.size() ) phase = LAST;
                cv.notify_all();
                continue;
            }
            if ( phase == LAST && ready.empty() && inHand == 0 )
            {
                phase = END;
                gone = out;
                try
                {
                    for (long e = out; in.window && e <= nx; ++e) S.make( e );
                    for (long e = 0; !in.window && e < nx; ++e)
                    {
                        if ( e > early && e < gone ) continue;     // (plane 'early' has words in any case: it is the one above early - 1)
                        S.make( e );
                        for (size_t p = size_t( nx + e ); p < S.planes.at.size(); p += size_t( nx ))
                        {
                            int64_t const *const from = S.planes.at[p];
                            if ( !from ) continue;
                            int64_t *const to = S.planes.at[size_t( e )];
                            for (size_t k = 0; k < words; ++k) to[k] += from[k];
                            double *const centre = reinterpret_cast<double*>( to + words );
                            double const *const image = reinterpret_cast<double const*>( from + words );
                            for (size_t k = 0; k < S.words - words; ++k) centre[k] += image[k];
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
            if ( room > 0. && mine > 0. && ( inTasks > room || ( phase == SWEEP && next < tasks.size() && !besides( next ) ) ) )
            {
                afresh();
                cv.notify_all();
                continue;
            }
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
        R.points += M->points; R.cells += M->cells; R.tets += M->tets; R.looked += M->looked; R.tried += M->shell.tried; R.rounds += M->rounds; R.merged += M->merged; R.flat += M->flat; R.signs += M->signs;
        R.selectSec += M->selectSec; R.delaunaySec += M->delaunaySec; R.certifySec += M->certifySec; R.densitySec += M->densitySec;
        R.depositSec += M->depositSec; R.rowSec += M->rowSec;
    }
    R.deposit = deposit.report();
    R.planesHeld = S.most;
    if ( B.window ) R.readBack = B.window->readBytes() / ( double( in.n ) * double( in.stride ) );
    R.planeBytes = double( S.words ) * sizeof( int64_t );
    if ( error )
    {
        try { std::rethrow_exception( error ); }
        catch (std::runtime_error const &e) { why = e.what(); R.ownFault = true; return false; }
    }
    if ( met > densest ) { R.densest = met; why = "a density beyond the range of its word"; return false; }
    // what reaches the planes handed out before the last task's own
    std::vector<int64_t> const zero( !in.window && gone > early ? S.words : 0, 0 );
    for (long e = early; !in.window && e < gone; ++e)
    {
        int64_t const *const from = S.planes.at[size_t( nx + e )], *const over = S.planes.at[size_t( nx + e + 1 )];
        try { if ( from || over || ( doubles && !holes[size_t( e )].empty() ) ) handOut( *makers[0], e, from ? from : zero.data(), over ? over : zero.data(), true ); }
        catch (std::runtime_error const &x) { why = x.what(); return false; }
    }
    if ( full.load() >> 62 != 0 ) { why = "a density beyond the range of its word"; R.ownFault = true; return false; }
    for (long e = 0; e < long( holes.size() ); ++e)
        if ( in.window || e < early || e >= gone ) missing += size_t( std::count( holes[size_t( e )].begin(), holes[size_t( e )].end(), 1 ) );
    if ( missing > 0 ) { why = std::to_string( missing.load() ) + " cell centres in no tetrahedron"; R.ownFault = true; return false; }
    double vol = 0., mass = 0.;
    for (size_t t = 0; t < tasks.size(); ++t) { vol += taskVolume[t]; mass += taskMass[t]; }
    R.volumeError = in.window ? filled->share() - 1. : vol / volume - 1.;
    R.massError = in.window ? 0. : mass / massSum - 1.;
    R.reach = B.reach;
    if ( !( std::fabs( R.volumeError ) < 1e-9 ) || !( std::fabs( R.massError ) < 1e-6 ) )
    {
        R.ownFault = true;
        why = "the tetrahedra's volumes add up to the box's times 1 + " + std::to_string( R.volumeError ) + ", their mass to the particles' times 1 + "
              + std::to_string( R.massError );
        return false;
    }
    return true;
}

} // namespace stdSweep
