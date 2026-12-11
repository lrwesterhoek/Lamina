/* DTFE_CPU_PROFILE=1: where the CPU deposit loop's time goes, per pass and over the run (a diagnostic; it changes no output).
   Every tetrahedron the loop visits is counted at each stage it reaches; one in eight (by visit order, per thread) is also
   timed stage by stage, and the stage times are scaled by visited / timed. The stages:
     filter   psFilterCell: ownership, hull, wrap, (early window cull), edge matrix, degeneracy, inverse
     mass     the tet mass, the caustic analysis (cusp ring included), the halo-release test, markFlipped
     span     the bbox, the grid/window span tests, the velocity gradient, the clip window and r3d's tet
     clip     exactSweep (r3d clipping and the moments of every piece)
     flip     a folded tet's flipped-cell flags near its pieces (DTFE_FLIP_NEAR; the full walk stays in 'mass')
     shares   the normalization and the fixed-point adds of the shares (and the face sums)
     sampled  the sampled path (a tet with no clipped piece outside --grid-window, --ps-halo-release)
   "other" is the threads' loop time not in a stage: the cell iteration and block claims, and the timer itself.
   DTFE_EARLY_WINDOW_REJECT (default 1) culls a --grid-window run's tetrahedra on their wrapped span before the edge matrix;
   DTFE_FLIP_NEAR (default 1) tests a clipped folded tetrahedron's flips only near its pieces. */

#ifndef PS_CPU_PROFILE_H
#define PS_CPU_PROFILE_H

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>

#include "../env_knobs.h"

namespace PSCpuProfile
{
enum Stage { FILTER, MASS, SPAN, CLIP, FLIP, SHARES, SAMPLED, NSTAGE };
enum Count { WALKED, KEPT, EARLY_OUT, SPAN_REACH, CLIPPED, BBOX_CELLS, PIECES, INTERIOR, EMPTY, NCOUNT };
char const *const stageName[NSTAGE] = { "filter", "mass+caustic", "span", "clip", "flip", "shares", "sampled" };

inline bool on() { static bool const v = Env::integer( "DTFE_CPU_PROFILE", 0 ) != 0; return v; }
inline bool earlyWindowReject() { static bool const v = Env::integer( "DTFE_EARLY_WINDOW_REJECT", 1 ) != 0; return v; }
// DTFE_FLIP_NEAR (default 1): a folded tetrahedron the exact deposit clips tests only the cells near its pieces for
// '.hidden_streams' bit 1 / the caustic parity (psMarkFlippedNear), not its whole bbox hull (=0: the full walk, as before)
inline bool flipNear() { static bool const v = Env::integer( "DTFE_FLIP_NEAR", 1 ) != 0; return v; }
// DTFE_FLIP_TABLE (default 1): psMarkFlippedNear finds its cells by tables (the columns' z ranges, each axis's local
// indices once per tet), the same cells, tests and flags as cell by cell (=0, as before)
inline bool flipTable() { static bool const v = Env::integer( "DTFE_FLIP_TABLE", 1 ) != 0; return v; }
// DTFE_EXACT_PROJ (default 1): the exact deposit takes its cell volumes and moments from the tetrahedron's faces in projection
// (exact_proj.h: 3-5x faster per piece for the volume alone, 2-3x with the velocity moments; closer to the exact values than
// r3d in the tetrahedron's frame, not bit-identical to it); =0: every exact deposit clips with r3d (exact_sweep.h), as before
inline bool projVolumes() { static bool const v = Env::integer( "DTFE_EXACT_PROJ", 1 ) != 0; return v; }
unsigned long const SAMPLE_MASK = 7;   // one tet in 8 is timed

inline double now() { return std::chrono::duration<double>( std::chrono::steady_clock::now().time_since_epoch() ).count(); }
// the cost of one now() (the best of 5 x 1000 calls): taken off every timed interval, which spans about one call
inline double overhead()
{
    static double const v = []
    {
        double best = 1.;
        for (int r = 0; r < 5; ++r)
        {
            double const a = now();
            double b = a;
            for (int i = 0; i < 1000; ++i) b = now();
            best = std::min( best, ( b - a ) / 1000. );
        }
        return best;
    }();
    return v;
}

struct Acc
{
    double t[NSTAGE] = { 0., 0., 0., 0., 0., 0., 0. };
    uint64_t n[NCOUNT] = { 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    uint64_t timed = 0;
    double loopSec = 0.;
    void add(Acc const &o)
    {
        for (int k = 0; k < NSTAGE; ++k) t[k] += o.t[k];
        for (int k = 0; k < NCOUNT; ++k) n[k] += o.n[k];
        timed += o.timed;
        loopSec += o.loopSec;
    }
};

// one timed tet: mark(s) closes the running stage and opens s; the destructor closes the last one (a 'continue' included)
struct Guard
{
    Acc *acc;
    int cur = FILTER;
    double t = 0.;
    double oh = 0.;
    explicit Guard(Acc *a) : acc( a ) { if ( acc ) { ++acc->timed; oh = overhead(); t = now(); } }
    void mark(int const s) { if ( !acc ) return; double const x = now(); acc->t[cur] += x - t - oh; t = x; cur = s; }
    ~Guard() { if ( acc ) acc->t[cur] += now() - t - oh; }
    Guard(Guard const &) = delete;
    Guard &operator=(Guard const &) = delete;
};

inline std::string line(char const *what, Acc const &a, int const threads)
{
    char buf[1400];
    double const W = double( a.n[WALKED] );
    double const scale = a.timed ? W / double( a.timed ) : 0.;
    double est[NSTAGE], inStages = 0.;
    for (int k = 0; k < NSTAGE; ++k) { est[k] = a.t[k] * scale; inStages += est[k]; }
    double const L = a.loopSec > 0. ? a.loopSec : 1e-30;
    auto pc = [](double x, double y) { return y > 0. ? 100. * x / y : 0.; };
    int o = std::snprintf( buf, sizeof buf,
        "PS-DTFE CPU profile (%s): %d thread(s), %.2f thread-s in the loop; tets visited %llu, kept %llu (%.1f%%), "
        "early window cull %llu, reach the window %llu (%.2f%%), clipped %llu; bbox cells %.1f and pieces %.1f per clipped tet, "
        "interior (whole-cell) pieces %.1f%%, no piece %llu; thread-s:",
        what, threads, a.loopSec, (unsigned long long)a.n[WALKED], (unsigned long long)a.n[KEPT], pc( double(a.n[KEPT]), W ),
        (unsigned long long)a.n[EARLY_OUT], (unsigned long long)a.n[SPAN_REACH], pc( double(a.n[SPAN_REACH]), W ),
        (unsigned long long)a.n[CLIPPED],
        a.n[CLIPPED] ? double(a.n[BBOX_CELLS]) / double(a.n[CLIPPED]) : 0.,
        a.n[CLIPPED] ? double(a.n[PIECES]) / double(a.n[CLIPPED]) : 0.,
        pc( double(a.n[INTERIOR]), double(a.n[PIECES]) ), (unsigned long long)a.n[EMPTY] );
    for (int k = 0; k < NSTAGE && o > 0 && o < int(sizeof buf); ++k)
        o += std::snprintf( buf + o, sizeof buf - size_t(o), " %s %.2f (%.0f%%)", stageName[k], est[k], pc( est[k], L ) );
    if ( o > 0 && o < int(sizeof buf) )
        std::snprintf( buf + o, sizeof buf - size_t(o), " other %.2f (%.0f%%)", L - inStages, pc( L - inStages, L ) );
    return std::string( buf );
}

// the pass's line and the run's totals so far
inline std::string report(Acc const &pass, int const threads)
{
    static std::mutex m;
    static Acc run;
    static int passes = 0;
    std::lock_guard<std::mutex> lock( m );
    run.add( pass );
    ++passes;
    char what[64];
    std::snprintf( what, sizeof what, "run total over %d pass(es)", passes );
    return line( "this pass", pass, threads ) + "\n" + line( what, run, threads ) + "\n";
}
}

#endif
