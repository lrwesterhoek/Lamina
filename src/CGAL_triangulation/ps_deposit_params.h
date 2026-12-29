#ifndef PS_DEPOSIT_PARAMS_H
#define PS_DEPOSIT_PARAMS_H

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "../env_knobs.h"
#if defined(__x86_64__) && defined(__SSE2__)
#include <emmintrin.h>
#endif

// The MOMENT grids are exact 64-bit fixed-point sums like the mass grid: float sums would depend on the thread count. Each
// share becomes rint(share * scale[g]) (scale = 2^k, exact product: psFixedShareOk) and the integers add in any order.
enum PSFxGrid { PS_FX_MOM = 0, PS_FX_M2, PS_FX_GRAD, PS_FX_MOMW, PS_FX_SV, PS_FX_DV, PS_FX_DW, PS_FX_SCAL, PS_FX_SG,
                PS_FX_RM, PS_FX_N };
// MOM sum(wm v_j) (3); M2 sum(w v_i v_j) (6); GRAD sum(wm dv_i/dx_j) (9); MOMW sum(wm), the normalizer; SV sum(V_int)/V_cell;
// DV sum(w v_j) (3); DW sum(w), not deposited when the mass grid is fixed (the mass words serve); SCAL sum(wm s); SG
// sum(wm ds/dx_i) (3); RM sum(V_tet)/V_cell (--ps-halo-release). w = mass share, wm = moment weight (volume share, or w).

// The unit of each moment grid: scale[g] = 2^k from a bound B of the sum of |share| into grid g (PSFixedBounds::addTet);
// 2B sits at 2^61..2^62 units (psMassFixedScale), a factor 4 below 2^63.
// False for a bound that is not finite or gives no power of two; an empty bound gets unit 1.
inline bool psMassFixedScale(double totalMass, float &scale);   // (below)
inline bool psMomentFixedScale(double bound, float &scale)
{
    scale = 1.f;
    if ( !std::isfinite( bound ) || bound < 0. ) return false;
    if ( bound == 0. ) return true;
    return psMassFixedScale( 2. * bound, scale );
}

// The bounds B[g] of one pass, summed per tetrahedron: w = its mass, V = Eulerian volume, wm = V; vMax, gMax, sMax, sgMax =
// largest |v|, |dv/dx|, |s|, |ds/dx| there (a sample or centroid lies in the tet, so the linear profile is bounded by the
// vertex values); cellVol = the grid cell's volume.
struct PSFixedBounds
{
    double B[PS_FX_N] = {};
    void addTet(double w, double V, double wm, double vMax, double gMax, double sMax, double sgMax, double cellVol)
    {
        B[PS_FX_MOM]  += wm * vMax;
        B[PS_FX_M2]   += w * vMax * vMax;
        B[PS_FX_GRAD] += wm * gMax;
        B[PS_FX_MOMW] += wm;
        B[PS_FX_SV]   += V / cellVol;
        B[PS_FX_DV]   += w * vMax;
        B[PS_FX_DW]   += w;
        B[PS_FX_SCAL] += wm * sMax;
        B[PS_FX_SG]   += wm * sgMax;
        B[PS_FX_RM]   += V / cellVol;
    }
    // --face-gradient (not a PSFxGrid): face sums of the streams' velocity and covered area. S = an upper bound
    // on the tet's section area over the grid planes it crosses.
    double faceS = 0., faceN = 0., faceP = 0., faceR = 0.;
    double openTerm = 0.;   // the largest tet's vMax * S: what one open face's term of the shared-face deposit may come to (gradBound)
    // rho = the tet's uniform density in rho/rho_bar (its mass over its Eulerian volume): the normal momentum's bound, and
    // the face density's (faceR, 'densityGradient_a')
    void addFace(double vMax, double S, double rho)
    {
        faceS += vMax * S; faceN += S; faceP += rho * vMax * S; faceR += rho * S;
        if ( vMax * S > openTerm ) openTerm = vMax * S;
    }
    // the velocity gradient's bound where the shared-face deposit makes it: its words hold velocities times areas as they come, which
    // in a uniform stream are far larger than their sums (mesh_faces.h, OpenFace)
    double gradBound() const { return B[PS_FX_GRAD] > 64. * openTerm ? B[PS_FX_GRAD] : 64. * openTerm; }
    void add(PSFixedBounds const &o)
    {
        for (int g = 0; g < PS_FX_N; ++g) B[g] += o.B[g];
        faceS += o.faceS; faceN += o.faceN; faceP += o.faceP; faceR += o.faceR;
        if ( o.openTerm > openTerm ) openTerm = o.openTerm;
    }
};

// Non-finite guard of the fixed-point shares: rint(share * scale) -> int64 is UNSPECIFIED for a NaN, an infinity or a product
// beyond 2^63 (arm64 and x86-64 differ). So a share whose product is not below 2^63 in magnitude adds NOTHING and is COUNTED
// per slot (reported once, fixedShareDropsReact in DTFE.cpp); in-range shares are unaffected. The 128-bit run-wide words
// (src/fixed_units.h) use their share cap 2^capLog2 in place of 2^63. Slots: g = PSFxGrid, the mass grid, the face sums;
// standard DTFE 0..4 = its grids, 5 = face pass.
enum FixedShareSlot { FX_DROP_MASS = 10, FX_DROP_FACE_S, FX_DROP_FACE_N, FX_DROP_FACE_P, FX_DROP_FACE_R, FX_DROP_SLOTS };
static_assert( int(PS_FX_N) <= int(FX_DROP_MASS), "a moment grid's slot would be the mass grid's" );
// The run's dropped shares by slot: every pass adds its counts here
inline std::atomic<unsigned long long> fixedShareDrops[FX_DROP_SLOTS] = {};
// Counts n dropped shares of a slot (the cold path of the guard)
inline void fixedShareDropped(int const slot, unsigned long long const n = 1)
{
    fixedShareDrops[slot].fetch_add( n, std::memory_order_relaxed );
}
// std::llrint for |x| < 2^63 (the guards' range below): the integer in the current rounding mode. On x86-64 the
// instruction glibc's llrint itself runs (cvtsd2si), without the library call GCC keeps while math sets errno;
// elsewhere std::llrint, which clang inlines.
inline int64_t psRint64(double const x)
{
#if defined(__x86_64__) && defined(__SSE2__)
    return _mm_cvtsd_si64( _mm_set_sd( x ) );
#else
    return int64_t( std::llrint( x ) );
#endif
}
// The guard: the share's integer in q, or false (q = 0, counted in 'slot'). The share times the 2^k unit is exact, so the grid
// is ONE exact integer sum independent of order and thread count.
inline bool psFixedShareOk(double const product, int const slot, int64_t &q)
{
    if ( !( std::fabs( product ) < 9223372036854775808.0 ) )   // 2^63; false for a NaN too
    {
        fixedShareDropped( slot );
        q = 0;
        return false;
    }
    q = psRint64( product );
    return true;
}

// Test hook LAMINA_TEST_NAN_SHARE=<k>: the deposit's input is NaN for about one tet in k (picked by a hash of its first vertex,
// so every path agrees). Units and bounds leave those out, so the rest stays exact and the guard drops and counts them. 0 = off.
inline unsigned long fixedShareTestNanEvery()
{
    static unsigned long const k = [] { long const v = Env::integer( "LAMINA_TEST_NAN_SHARE", 0 );
                                        return v > 0 ? (unsigned long)v : 0ul; }();
    return k;
}
inline bool fixedShareTestNan(double const x, double const y, double const z)
{
    unsigned long const k = fixedShareTestNanEvery();
    if ( k == 0 ) return false;
    uint64_t h = 0x9e3779b97f4a7c15ull;
    for (double const c : { x, y, z })
    {
        uint64_t b;
        std::memcpy( &b, &c, sizeof b );
        h = ( h ^ b ) * 0xbf58476d1ce4e5b9ull;
        h ^= h >> 31;
    }
    return h % k == 0;
}

// The unit of the mass grid's fixed-point sum: scale = 2^k with the partition's mass at 2^61..2^62 units, the finest unit
// at which no cell overflows the signed 64-bit sum. It must be fine: zoom cells hold tiny pieces of a tet. False when
// the mass gives no usable power of two (the caller keeps the float grid).
inline bool psMassFixedScale(double totalMass, float &scale)
{
    if ( !(totalMass > 0.) || !std::isfinite( totalMass ) ) return false;
    int eTotal = 0;
    std::frexp( totalMass, &eTotal );                   // total < 2^eTotal
    int const k = 62 - eTotal;
    if ( k < -120 || k > 120 ) return false;           // far outside any mass unit: float range
    scale = std::ldexp( 1.f, k );
    return true;
}

// The mass of one cell from its fixed-point sum.
inline double psMassFixedMass(int64_t q, float scale)
{
    return double(q) / double(scale);
}

#endif
