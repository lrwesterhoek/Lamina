/* Whole numbers of many words, for the signs of determinants that rounding leaves open (flat_predicates.cc, ps_exact_inside.h).
   Doubles are whole numbers of any power of two that divides them all, so a determinant of their differences is one too. A number
   stands in two's complement, in as many words of 64 bits as the determinant at hand can take: sums and products are those modulo
   2^(64 words), whose highest bit is the sign. */

#ifndef WHOLE_NUMBERS_HEADER
#define WHOLE_NUMBERS_HEADER

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace wholeNumbers
{
inline uint64_t bitsOf(double const x) { uint64_t b; std::memcpy( &b, &x, 8 ); return b; }
inline int exponentOf(uint64_t const b) { return std::max( int( b >> 52 & 0x7ff ), 1 ); }     // of the last of its 53 bits, the smallest double's being 1

// What the numbers of one determinant share: the unit (the exponent of the lowest bit among the points), and the words that a sum
// of at most 100 products of 'degree' differences can take: 26 for any five points of single precision, 165 for any doubles
struct Measure
{
    static constexpr int MOST = ( 5 * 2100 + 8 + 63 ) / 64;
    int low = 1 << 12, words = 1;
    Measure(double const *const *const points, int const n, int const dim, int const degree)
    {
        int high = 0;
        for (int i = 0; i < n; ++i)
            for (int d = 0; d < dim; ++d)
            {
                uint64_t const b = bitsOf( points[i][d] );
                if ( b << 1 == 0 ) continue;
                low = std::min( low, exponentOf( b ) );
                high = std::max( high, exponentOf( b ) );
            }
        if ( high > 0 ) words = ( degree * ( high - low + 53 + 1 ) + 8 + 63 ) / 64;
    }
};

struct Whole
{
    __extension__ typedef unsigned __int128 Two;
    int n;
    uint64_t w[Measure::MOST];

    explicit Whole(int const words) : n( words ) { std::fill_n( w, n, uint64_t( 0 ) ); }
    Whole(double const x, Measure const &by) : Whole( by.words )
    {
        uint64_t const b = bitsOf( x );
        if ( b << 1 == 0 ) return;
        uint64_t const digits = ( b & ( ( uint64_t( 1 ) << 52 ) - 1 ) ) | ( ( b >> 52 & 0x7ff ) != 0 ? uint64_t( 1 ) << 52 : 0 );
        int const at = exponentOf( b ) - by.low, word = at / 64, by64 = at % 64;
        w[word] = digits << by64;
        if ( by64 > 11 ) w[word+1] = digits >> ( 64 - by64 );
        if ( b >> 63 ) *this = Whole( n ) - *this;
    }
    Whole(Whole const &o) : n( o.n ) { std::copy_n( o.w, n, w ); }
    Whole &operator=(Whole const &o) { n = o.n; std::copy_n( o.w, n, w ); return *this; }

    int sign() const { return w[n-1] >> 63 ? -1 : std::any_of( w, w + n, [](uint64_t const x) { return x != 0; } ); }
    friend Whole operator+(Whole a, Whole const &b)
    {
        Two carry = 0;
        for (int i = 0; i < a.n; ++i) { carry += Two( a.w[i] ) + b.w[i]; a.w[i] = uint64_t( carry ); carry >>= 64; }
        return a;
    }
    friend Whole operator-(Whole a, Whole const &b)
    {
        Two carry = 1;
        for (int i = 0; i < a.n; ++i) { carry += Two( a.w[i] ) + ~b.w[i]; a.w[i] = uint64_t( carry ); carry >>= 64; }
        return a;
    }
    friend Whole operator*(Whole const &a, Whole const &b)
    {
        Whole r( a.n );
        for (int i = 0; i < a.n; ++i)
        {
            if ( a.w[i] == 0 ) continue;
            Two carry = 0;
            for (int j = 0; i + j < a.n; ++j) { carry += Two( a.w[i] ) * b.w[j] + r.w[i+j]; r.w[i+j] = uint64_t( carry ); carry >>= 64; }
        }
        return r;
    }
};

// The exact sign of the orientation of a b c d, of det[ b - a, c - a, d - a ]: the determinant's own when it exceeds its error (and no
// product of it leaves the range of the doubles)
inline int orientation(double const *const a, double const *const b, double const *const c, double const *const d)
{
    double u[3], v[3], w[3], e = 1e-14;
    bool safe = true;
    for (int k = 0; k < 3; ++k)
    {
        u[k] = b[k] - a[k]; v[k] = c[k] - a[k]; w[k] = d[k] - a[k];
        double const most = std::max( std::fabs( u[k] ), std::max( std::fabs( v[k] ), std::fabs( w[k] ) ) );
        if ( most == 0. ) return 0;
        safe = safe && most > 1e-90 && most < 1e90;
        e *= most;
    }
    double const det = u[0] * ( v[1] * w[2] - v[2] * w[1] ) + u[1] * ( v[2] * w[0] - v[0] * w[2] ) + u[2] * ( v[0] * w[1] - v[1] * w[0] );
    if ( safe && std::fabs( det ) > e ) return det > 0. ? 1 : -1;
    double const *const at[4] = { a, b, c, d };
    Measure const by( at, 4, 3, 3 );
    auto const edge = [&](int const i, int const k) { return Whole( at[i][k], by ) - Whole( a[k], by ); };
    Whole const U[3] = { edge( 1, 0 ), edge( 1, 1 ), edge( 1, 2 ) }, V[3] = { edge( 2, 0 ), edge( 2, 1 ), edge( 2, 2 ) }, W[3] = { edge( 3, 0 ), edge( 3, 1 ), edge( 3, 2 ) };
    return ( U[0] * ( V[1] * W[2] - V[2] * W[1] ) + U[1] * ( V[2] * W[0] - V[0] * W[2] ) + U[2] * ( V[0] * W[1] - V[1] * W[0] ) ).sign();
}
// ... and in the plane, of a b c
inline int orientation(double const *const a, double const *const b, double const *const c)
{
    double const ux = b[0] - a[0], uy = b[1] - a[1], vx = c[0] - a[0], vy = c[1] - a[1], det = ux * vy - uy * vx;
    double const x = std::max( std::fabs( ux ), std::fabs( vx ) ), y = std::max( std::fabs( uy ), std::fabs( vy ) );
    if ( x == 0. || y == 0. ) return 0;
    if ( x > 1e-140 && x < 1e140 && y > 1e-140 && y < 1e140 && std::fabs( det ) > 2e-15 * x * y ) return det > 0. ? 1 : -1;
    double const *const at[3] = { a, b, c };
    Measure const by( at, 3, 2, 2 );
    auto const edge = [&](int const i, int const k) { return Whole( at[i][k], by ) - Whole( a[k], by ); };
    return ( edge( 1, 0 ) * edge( 2, 1 ) - edge( 1, 1 ) * edge( 2, 0 ) ).sign();
}
}  // namespace wholeNumbers

#endif
