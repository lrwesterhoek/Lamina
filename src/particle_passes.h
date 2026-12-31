/* Passes over the run's particle list, on every thread. Each gives what one thread going through the list gives, bit for
   bit, whatever the number of threads: the sum of the masses in the list's order, the largest velocity and scalar, and the
   smallest and largest initial position per axis. */

#ifndef PARTICLE_PASSES_HEADER
#define PARTICLE_PASSES_HEADER

#include "define.h"
#include "particle_data.h"
#include "thread_count.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

// 0 + m + m + ..., n times, each addition rounded: the sum a loop over n equal masses ends with. Between two powers of two
// every addition moves the sum by the same amount (from the second on: a tie goes to an even sum, and stays with even ones).
inline double sumOfEqual(double const m, size_t n)
{
    double s = 0.;
    if ( not ( m > 0. ) or not std::isfinite( m ) )
    {
        if ( m < 0. and std::isfinite( m ) and n > 0 ) return -sumOfEqual( -m, n );
        return n > 0 ? s + m : s;                              // (0, infinite or not a number, however often)
    }
    while ( n > 0 )
    {
        double const before = s;
        s += m;
        --n;
        if ( not ( before > 0. ) or std::ilogb( before ) != std::ilogb( s ) ) continue;
        double const step = ( s + m ) - s, top = std::ldexp( 1., std::ilogb( s ) + 1 );
        if ( not ( step > 0. ) ) return s;                     // (a mass below the sum's last digit)
        double const room = std::floor( ( top - s ) / step ) - 2.;
        if ( not ( room >= 1. ) ) continue;
        size_t const j = room < double( n ) ? size_t( room ) : n;
        s += double( j ) * step;                               // (exact: a multiple of the last digit, below 'top')
        n -= j;
    }
    return s;
}

// The first particle, in the snapshot's order, with a number that nothing can be made of
struct ParticleFault
{
    char const *what = nullptr;                                // 'velocity', 'position', ... (null: it has no mass)
    size_t row = std::numeric_limits<size_t>::max();
    uint64_t id = 0;

    // particle 'at': 'number' is not finite (null: all are), or it is without mass
    void add(char const *const number, bool const massless, size_t const at, uint64_t const itsID)
    {
        if ( ( number or massless ) and at < row ) { what = number; row = at; id = itsID; }
    }
    void add(ParticleFault const &other) { if ( other.row < row ) *this = other; }
    // "": no particle has one
    std::string text(bool const haveIDs) const
    {
        if ( row == std::numeric_limits<size_t>::max() ) return "";
        std::string const name = haveIDs ? "the particle with ID " + std::to_string( id ) : "particle " + std::to_string( row + 1 ) + " of the snapshot";
        return what ? "the " + std::string( what ) + " of " + name + " is no finite number" : name + " has no mass";
    }
};

// What the setup needs of the list, from one pass.
struct ParticleFacts
{
    size_t n = 0;                                              // the particles (0: not measured)
    double totalMass = 0.;                                     // added in the list's order
    double vmax = 0., smax = 0.;                               // the largest |velocity component| and |scalar component|
#ifdef PHASE_SPACE
    Real   lagExtent[2*NO_DIM] = {};                           // the smallest and largest lagPos per axis (xMin, xMax, yMin, ...)
    bool   lagOrdered = false;                                 // every lagPos is a number
#endif

    static ParticleFacts of(std::vector<Particle_data> &p, int const threads)
    {
        ParticleFacts F;
        F.n = p.size();
        if ( p.empty() ) return F;
        Real const m0 = p[0].weight();
        bool equal = true;
        std::mutex one;
#ifdef PHASE_SPACE
        for (int d=0; d<NO_DIM; ++d) F.lagExtent[2*d] = F.lagExtent[2*d+1] = p[0].lagPos[d];
        F.lagOrdered = true;
#endif
        parallelRanges( p.size(), threads, [&](size_t const i0, size_t const i1)
        {
            ParticleFacts f;
            bool same = true;
#ifdef PHASE_SPACE
            for (int d=0; d<NO_DIM; ++d) f.lagExtent[2*d] = f.lagExtent[2*d+1] = p[i0].lagPos[d];
            f.lagOrdered = true;
#endif
            for (size_t i = i0; i < i1; ++i)
            {
                Particle_data &q = p[i];
                same = same and q.weight() == m0;
#ifdef PHASE_SPACE
                for (int d=0; d<NO_DIM; ++d)
                {
                    Real const x = q.lagPos[d];
                    if ( x < f.lagExtent[2*d] )   f.lagExtent[2*d]   = x;
                    if ( x > f.lagExtent[2*d+1] ) f.lagExtent[2*d+1] = x;
                    if ( not ( x == x ) ) f.lagOrdered = false;
                }
#else
                for (size_t j = 0; j < noVelComp; ++j) f.vmax = std::max( f.vmax, std::fabs( double( q.velocity( int(j) ) ) ) );
                for (size_t j = 0; j < noScalarComp; ++j) f.smax = std::max( f.smax, std::fabs( double( q.scalar( int(j) ) ) ) );
#endif
            }
            std::lock_guard<std::mutex> const turn( one );
            equal = equal and same;
            F.vmax = std::max( F.vmax, f.vmax );
            F.smax = std::max( F.smax, f.smax );
#ifdef PHASE_SPACE
            for (int d=0; d<NO_DIM; ++d)
            {
                if ( f.lagExtent[2*d] < F.lagExtent[2*d] )     F.lagExtent[2*d]   = f.lagExtent[2*d];
                if ( f.lagExtent[2*d+1] > F.lagExtent[2*d+1] ) F.lagExtent[2*d+1] = f.lagExtent[2*d+1];
            }
            F.lagOrdered = F.lagOrdered and f.lagOrdered;
#endif
        } );
        F.totalMass = equal ? sumOfEqual( double( m0 ), p.size() ) : sumInOrder( p, threads );
        return F;
    }

private:
    // masses that differ: collected by every thread and added by one, in the list's order (sums of parts round otherwise)
    static double sumInOrder(std::vector<Particle_data> &p, int const threads)
    {
        size_t const block = size_t( 1 ) << 22;
        std::vector<Real> w( std::min( block, p.size() ) );
        double sum = 0.;
        for (size_t at = 0; at < p.size(); at += block)
        {
            size_t const m = std::min( block, p.size() - at );
            parallelRanges( m, threads, [&](size_t const a, size_t const b) { for (size_t i = a; i < b; ++i) w[i] = p[at + i].weight(); } );
            for (size_t i = 0; i < m; ++i) sum += double( w[i] );
        }
        return sum;
    }
};

#endif
