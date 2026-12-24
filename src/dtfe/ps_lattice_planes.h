/* The cells' sums of a lattice run (ps_lattice_run.cc), a plane of the window at a time. A plane of sums has its place in memory from the
   first group of elements that reaches it to the last: the groups come in the order of their first plane, so only the planes around the
   place where the threads are, and those at the start of a periodic box, which its last groups reach too, are there at once. */

#ifndef PS_LATTICE_PLANES_HEADER
#define PS_LATTICE_PLANES_HEADER

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <vector>

namespace psLattice {

/* The planes [s0, s1) of a pass, the items of work that reach them (groups of elements, by their raw cells [lo, hi) along x) and the
   places of the planes' sums, 'places' of them. take() hands out the items in their order and gives their planes a place, waiting for one
   where there is none left; done() gives an item's planes back that no other will reach. An item that waits needs at most the planes
   open at its turn in the order, need(): with that many places the wait always ends */
class PlaneRing
{
public:
    std::vector<std::atomic<int>> slot;       // of plane s0 + i: its place, -1: none

    PlaneRing(long const start, long const period) : W0( start ), G( period ) {}

    // ... 'span' of item i: its raw cells
    template <typename SpanOf>
    void plan(size_t const from, size_t const to, size_t const items, SpanOf const &span)
    {
        s0 = long( from ); s1 = long( to );
        size_t const n = to - from;
        slot = std::vector<std::atomic<int>>( n );
        left = std::vector<std::atomic<int>>( n );
        for (size_t p = 0; p < n; ++p) { slot[p] = -1; left[p] = 0; }
        next = 0;
        // the items by their first plane, those of one plane as they come
        std::vector<int> key( items );
        std::vector<size_t> at( n + 1, 0 );
        #pragma omp parallel for schedule(static)
        for (long i = 0; i < long( items ); ++i)
        {
            long r[2][2];
            auto const c = span( size_t( i ) );
            key[size_t( i )] = ranges( c.first, c.second, r ) ? int( r[0][0] - s0 ) : -1;
        }
        for (int const k : key) if ( k >= 0 ) ++at[size_t( k ) + 1];
        for (size_t p = 0; p < n; ++p) at[p+1] += at[p];
        order.resize( at[n] );
        for (size_t i = 0; i < items; ++i) if ( key[i] >= 0 ) order[at[size_t( key[i] )]++] = i;
        // the planes open at each one's turn
        std::vector<size_t> first( n, size_t( -1 ) ), last( n, 0 );
        for (size_t o = 0; o < order.size(); ++o)
        {
            long r[2][2];
            auto const c = span( order[o] );
            int const k = ranges( c.first, c.second, r );
            for (int q = 0; q < k; ++q)
                for (long p = r[q][0] - s0; p < r[q][1] - s0; ++p)
                {
                    left[size_t( p )].fetch_add( 1, std::memory_order_relaxed );
                    first[size_t( p )] = std::min( first[size_t( p )], o );
                    last[size_t( p )] = o;
                }
        }
        std::vector<int> change( order.size() + 1, 0 );
        reached.assign( n, 0 );
        for (size_t p = 0; p < n; ++p)
        {
            if ( first[p] == size_t( -1 ) ) continue;
            reached[p] = 1;
            ++change[first[p]]; --change[last[p] + 1];
        }
        long open = 0;
        most = 1;
        for (int const c : change) { open += c; most = std::max( most, open ); }
    }
    size_t need() const { return size_t( most ); }
    size_t items() const { return order.size(); }
    size_t item(size_t const o) const { return order[o]; }
    // the planes of the pass before those that the next item reaches; 'span' as in plan()
    template <typename SpanOf>
    size_t before(SpanOf const &span) const
    {
        long r[2][2];
        if ( next >= order.size() ) return size_t( s1 - s0 );
        auto const c = span( order[next] );
        ranges( c.first, c.second, r );
        return size_t( r[0][0] - s0 );
    }

    // the places; 'stay': every plane keeps the one of its number until the pass is over (there are as many as planes)
    void places(size_t const n, bool const stay)
    {
        keep = stay;
        spare.clear();
        if ( stay ) for (size_t p = 0; p < slot.size(); ++p) slot[p] = int( p );
        else for (size_t s = n; s-- > 0; ) spare.push_back( int( s ) );
    }

    // up to 'many' items, order[from .. to), or false: there are no more
    template <typename SpanOf>
    bool take(size_t const many, size_t &from, size_t &to, SpanOf const &span)
    {
        std::lock_guard<std::mutex> const turn( claim );
        if ( next >= order.size() ) return false;
        from = to = next;
        while ( to < order.size() && to - from < many )
        {
            long r[2][2];
            auto const c = span( order[to] );
            int const k = ranges( c.first, c.second, r );
            bool all = true;
            for (int q = 0; q < k && all; ++q)
                for (long p = r[q][0] - s0; p < r[q][1] - s0 && all; ++p)
                    if ( slot[size_t( p )].load( std::memory_order_relaxed ) < 0 ) all = give( size_t( p ), to == from );
            if ( !all ) break;                                // (what it did get waits for it: it is the next to be taken)
            ++to;
        }
        next = to;
        return true;
    }
    // item order[o] is done; finish(plane of the window, place): its sums are whole, and are to be zero again
    template <typename SpanOf, typename Finish>
    void done(size_t const o, SpanOf const &span, Finish const &finish)
    {
        if ( keep ) return;
        long r[2][2];
        auto const c = span( order[o] );
        int const k = ranges( c.first, c.second, r );
        for (int q = 0; q < k; ++q)
            for (long p = r[q][0] - s0; p < r[q][1] - s0; ++p)
                if ( left[size_t( p )].fetch_sub( 1, std::memory_order_acq_rel ) == 1 ) close( size_t( p ), finish );
    }
    // the planes that no item reaches, one by one
    template <typename Finish>
    void untouched(Finish const &finish)
    {
        if ( keep ) return;
        for (size_t p = 0; p < slot.size(); ++p)
            if ( !reached[p] ) { give( p, true ); close( p, finish ); }
    }

    // the planes [r[q][0], r[q][1]) of the pass that the raw cells [lo, hi) reach, in the order of the raw cells: how many ranges
    int ranges(long const lo, long const hi, long r[2][2]) const
    {
        if ( hi - lo >= G ) { r[0][0] = s0; r[0][1] = s1; return s0 < s1; }
        long a = ( lo - W0 ) % G;
        if ( a < 0 ) a += G;
        long const b = a + ( hi - lo );
        int k = 0;
        for (long image = 0; image <= G; image += G)
        {
            long const f = std::max( a - image, s0 ), t = std::min( b - image, s1 );
            if ( f < t ) { r[k][0] = f; r[k][1] = t; ++k; }
        }
        return k;
    }

private:
    long const W0, G;
    long s0 = 0, s1 = 0, most = 1;
    bool keep = false;
    std::vector<std::atomic<int>> left;       // the items that have yet to add to a plane
    std::vector<char> reached;                // a plane: by any item
    std::vector<size_t> order;
    size_t next = 0;
    std::vector<int> spare;
    std::mutex claim, m;
    std::condition_variable freed;

    bool give(size_t const p, bool const wait)
    {
        std::unique_lock<std::mutex> lock( m );
        if ( wait ) freed.wait( lock, [&]() { return !spare.empty(); } );
        else if ( spare.empty() ) return false;
        slot[p].store( spare.back(), std::memory_order_relaxed );
        spare.pop_back();
        return true;
    }
    template <typename Finish>
    void close(size_t const p, Finish const &finish)
    {
        int const at = slot[p].load( std::memory_order_relaxed );
        finish( size_t( s0 ) + p, size_t( at ) );
        slot[p].store( -1, std::memory_order_relaxed );
        { std::lock_guard<std::mutex> const lock( m ); spare.push_back( at ); }
        freed.notify_one();
    }
};

} // namespace psLattice

#endif
