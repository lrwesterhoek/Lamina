/* Where a run's particles start, coarsely: which cells of a grid of some 1.6 mean spacings over one period hold one at all. PS-DTFE's sweep bounds
   from that how far a tetrahedron can reach (dtfe/ps_flat_select.cc PSStartGaps). The particle store marks them as it reads the snapshot. */
#ifndef PS_START_MARKS_HEADER
#define PS_START_MARKS_HEADER

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

struct PSStartMarks
{
    static constexpr long EACH = 4;        // so many of these cells a side to one of 'cells', whose 64 bits are one number
    long cells = 0;                        // per axis: some 250 particles each
    std::vector<uint64_t> bits;            // (z fastest, the numbers and the bits in them)

    static long perAxis(size_t const N) { return std::max( 1L, std::min( 512L, std::lround( std::cbrt( double( N ) / 250. ) ) ) ); }
    void empty(size_t const N) { cells = perAxis( N ); bits.assign( size_t( cells * cells * cells ), 0 ); }
    // a particle that starts at q, in a box from 'from' on with sides 'len'; 'marked': the bits in the making, any thread's
    void mark(double const (&q)[3], double const (&from)[3], double const (&len)[3], std::vector<std::atomic<uint64_t>> &marked) const
    {
        size_t c = 0;
        long b = 0;
        for (int d = 0; d < 3; ++d)
        {
            double const t = ( q[d] - from[d] ) / len[d];
            long const i = std::max( 0L, std::min( EACH * cells - 1, long( ( t - std::floor( t ) ) * double( EACH * cells ) ) ) );
            c = c * size_t( cells ) + size_t( i / EACH );
            b = b * EACH + i % EACH;
        }
        uint64_t const bit = uint64_t( 1 ) << b;
        if ( not ( marked[c].load( std::memory_order_relaxed ) & bit ) ) marked[c].fetch_or( bit, std::memory_order_relaxed );
    }
};

#endif
