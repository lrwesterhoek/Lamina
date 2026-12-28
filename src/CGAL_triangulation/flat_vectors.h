/* Four numbers of single precision at a time, a register on every machine the programs run on (the vector extensions of gcc and
   clang), for the flat tessellation (flat_delaunay.cc) and what is made of it (ps_interpolation/flat_partition.cc). */

#ifndef FLAT_VECTORS_HEADER
#define FLAT_VECTORS_HEADER

#include <cmath>
#include <cstdint>
#include <cstring>
#if defined( __SSE__ )
#include <xmmintrin.h>
#elif defined( __ARM_NEON )
#include <arm_neon.h>
#endif

#define FLAT_INLINE inline __attribute__(( always_inline ))
// the lanes i, j, k, l of a (0 .. 3) and b (4 .. 7)
#if defined( __clang__ ) || __GNUC__ >= 12
#define FLAT_PICK( a, b, i, j, k, l ) __builtin_shufflevector( a, b, i, j, k, l )
#else
#define FLAT_PICK( a, b, i, j, k, l ) __builtin_shuffle( a, b, flatDelaunay::I4{ i, j, k, l } )
#endif

namespace flatDelaunay
{
typedef float F4 __attribute__(( vector_size( 16 ), may_alias ));
typedef int32_t I4 __attribute__(( vector_size( 16 ), may_alias ));

FLAT_INLINE F4 four(float const f) { return F4{ f, f, f, f }; }
FLAT_INLINE F4 load(float const *const p) { return *reinterpret_cast<F4 const*>( p ); }      // (at a multiple of 16 bytes)
// the larger and the smaller of two, each a single instruction (that a comparison and a choice do not always become)
#if defined( __SSE__ )
FLAT_INLINE F4 larger(F4 const a, F4 const b) { return F4( _mm_max_ps( __m128( a ), __m128( b ) ) ); }
FLAT_INLINE F4 smaller(F4 const a, F4 const b) { return F4( _mm_min_ps( __m128( a ), __m128( b ) ) ); }
#elif defined( __ARM_NEON )
FLAT_INLINE F4 larger(F4 const a, F4 const b) { return F4( vmaxq_f32( float32x4_t( a ), float32x4_t( b ) ) ); }
FLAT_INLINE F4 smaller(F4 const a, F4 const b) { return F4( vminq_f32( float32x4_t( a ), float32x4_t( b ) ) ); }
#else
FLAT_INLINE F4 larger(F4 const a, F4 const b) { return a > b ? a : b; }
FLAT_INLINE F4 smaller(F4 const a, F4 const b) { return a < b ? a : b; }
#endif
FLAT_INLINE F4 root(F4 v)
{
    float f[4];
    std::memcpy( f, &v, 16 );
    for (float &s : f) s = std::sqrt( s );
    std::memcpy( &v, f, 16 );
    return v;
}
// four records of four numbers, turned round: a the first ones, b the second ones ...
FLAT_INLINE void turn(F4 &a, F4 &b, F4 &c, F4 &d)
{
    F4 const p = FLAT_PICK( a, b, 0, 4, 1, 5 ), q = FLAT_PICK( a, b, 2, 6, 3, 7 ), r = FLAT_PICK( c, d, 0, 4, 1, 5 ), s = FLAT_PICK( c, d, 2, 6, 3, 7 );
    a = FLAT_PICK( p, r, 0, 1, 4, 5 ); b = FLAT_PICK( p, r, 2, 3, 6, 7 );
    c = FLAT_PICK( q, s, 0, 1, 4, 5 ); d = FLAT_PICK( q, s, 2, 3, 6, 7 );
}
}

#endif
