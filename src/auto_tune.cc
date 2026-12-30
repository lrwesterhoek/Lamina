/* The auto-tuner's model (interface and machine queries: auto_tune.h): the memory model of a PS-DTFE and a standard-DTFE
   run, the planners choosing --partition / --max-concurrent and the '--serve' split. Seen outside: autoTunePartitioning,
   autoTuneServe. The parts in auto_tune/ are included below. */

#include "auto_tune.h"

#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <limits>
#include "posix_compat.h"
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <functional>
#include <sstream>
#include <optional>
#include "cache_key_lines.h"
#include "ps_point_eval.h"
#include "message.h"
#include "run_mode.h"
#include "thread_count.h"
// real width rather than a literal that would drift the next time a bit is added
#include "CGAL_triangulation/ps_caustic_class.h"
#include "CGAL_triangulation/ps_flat_partition.h"

#ifndef PHASE_SPACE
// the run's own split rules, defined in subpartition.h (compiled into DTFE.cpp, the only caller of the tuner)
void optimalSplit(std::vector<size_t> &counts, size_t const noPartitions, size_t *partitionIndices);
void parallelGrid(size_t const noAvailableProcessors, User_options const &userOptions, size_t *grid);
#endif

#include "auto_tune/model.cc"

#if defined(PHASE_SPACE) && NO_DIM==3
// What a server without a cache keeps of its flat partitions: per particle the tetrahedra and the search tree over them, and per point
// of the padded box its numbers (ps_serve.cc holdFlatMesh)
constexpr double kFlatServeCellBytes = 330., kFlatServePointBytes = 92.;
#endif

void autoTuneServe(User_options &u, size_t const nParticles)
{
    if ( u.partitionOn or u.partitionGiven or u.partNo >= 0 )
        return;
    double const N = double(nParticles);
#if defined(PHASE_SPACE) && NO_DIM==3
    // '--flat-mesh': the split whose flat meshes are kept, all or most of them (a grid run writes its own split's), whatever this
    // rule would choose: they are mapped, not held in memory, and only the missing ones are built, one at a time
    if ( u.psServeFlat )
    {
        std::array<int,3> split{};
        int const have = autoTuneKeptSplit( u, split ), all = split[0] * split[1] * split[2];
        if ( have > 0 )
        {
            u.partition = std::vector<size_t>( split.begin(), split.end() );
            u.partitionOn = true;
            if ( not u.maxConcurrentOn ) u.maxConcurrent = 1;
            MESSAGE::Message message( u.verboseLevel );
            message << "AUTO-TUNE (serve): serving a composite of " << split[0] << " x " << split[1] << " x " << split[2] << " partitions, "
                    << std::min( have, all ) << " of them kept as compact copies in the tessellation cache.\n" << MESSAGE::Flush;
            return;
        }
    }
#endif
    std::string budgetWhy;
    double const budget = autoTuneBudget( autoTunePhysicalRAM(), budgetWhy );
    double const partBytes = double(sizeof(Particle_data));
#if defined(PHASE_SPACE) && NO_DIM==3
    /* Without a cache: flat partitions in memory (ps_flat_partition.h), made on every core at once, in place of one CGAL tessellation,
       which takes several times as long and more memory. Of the splits that fit, the one whose rounds of partitions tessellate the
       fewest points one after another; as many at a time as fit beside the particles and the meshes already made */
    if ( u.tessellationCacheDir.empty() and psFlatServeWanted( u ) and N >= kFlatMinN )
    {
        int const cores = u.maxConcurrentOn and u.maxConcurrent > 0 ? std::min( u.maxConcurrent, autoTuneCores() ) : autoTuneCores();
        int best = 0, bestConc = 1;
        double least = 0., bestGB = 0.;
        for (int n = 2; n <= 8; ++n)
        {
            double const parts = double( n * n * n ), padded = std::pow( 1. + 2. * std::min( kFlatKeepPadding, double(u.psLagPadding) ) * double(n) / std::cbrt( N ), 3 ),
                         made = N / parts * padded * ( kFlatBuildBytes + kFlatKeepBytes ), kept = N * ( kFlatServeCellBytes + kFlatServePointBytes * padded );
            int const conc = std::min( { cores, int( parts ), int( std::floor( ( budget - N * partBytes - kept ) / made ) ) } );
            if ( conc < 1 ) continue;
            double const time = std::ceil( parts / double(conc) ) * padded / parts;
            if ( best > 0 and time >= 0.9 * least ) continue;
            best = n; bestConc = conc; least = time;
            bestGB = ( N * partBytes + kept + double(conc) * made ) / 1.e9;
        }
        if ( best > 0 )
        {
            u.partition = std::vector<size_t>( 3, size_t(best) );
            u.partitionOn = true;
            if ( not u.maxConcurrentOn ) u.maxConcurrent = bestConc;
            char text[400];
            std::snprintf( text, sizeof text, "AUTO-TUNE (serve): a composite of %d x %d x %d partitions held in memory, %d made at a time; about %.3g GB at its peak "
                           "('--partition 1 1 1' for one tessellation).\n", best, best, best, bestConc, bestGB );
            MESSAGE::Message message( u.verboseLevel );
            message << text << MESSAGE::Flush;
            return;
        }
    }
#endif
    // transient of the build: the particle copy that coexists with the growing tessellation, or
    // (TBB parallel insertion, PS-DTFE) the sorted point+payload copy plus CGAL's own copy of it
    // while the particles are already freed -- triangulation.cpp
#if defined(PARALLEL_TRIANGULATION) && NO_DIM==3
    double const kBuild = memory_budget::kParallelBuildBytes;
#else
    double const kBuild = memory_budget::kBuildBytes;
#endif
#ifdef PHASE_SPACE
    double const kDT = kPSVertexBytes + kBuild;
    double const singlePadFloor = 0.10;             // PS: Lagrangian padding floor (DTFE.cpp)
#else
    double const kDT = kStdVertexBytes + kBuild;
    double const singlePadFloor = 0.;
#endif
    double padFrac = 0.;
    for (int d=0; d<NO_DIM; ++d)
    {
        double const boxLen = double(u.boxCoordinates[2*d+1] - u.boxCoordinates[2*d]);
        if ( boxLen > 0. )
            padFrac = std::max( padFrac, double(u.paddingLength[2*d] + u.paddingLength[2*d+1]) / (2.*boxLen) );
    }
    double padAxes[NO_DIM];                         // the widest axis's padding, on every axis
    for (int d=0; d<NO_DIM; ++d) padAxes[d] = padFrac;
    auto tessBytes = [&](int n) -> double
    {
        double const f = autoTunePadFactor( u, padAxes, n, N, (n == 1) ? singlePadFloor : kPartitionPadFloor );
        return N / std::pow( double(n), NO_DIM ) * f * kDT;
    };
    double const single = N*partBytes + tessBytes(1);
    if ( single <= budget )
        return;

    MESSAGE::Message message( u.verboseLevel );
    char buf[640];
    if ( u.tessellationCacheDir.empty() )
    {
        MESSAGE::Warning warning( u.verboseLevel );
        warning << "AUTO-TUNE (serve): one tessellation of these " << nParticles << " particles needs ~"
                << single/gb::kMemory << " GB, over the memory budget of " << budget/gb::kMemory << " GB (" << budgetWhy
                << "). Pass '--tessellation-cache DIR' (a local directory) and the server becomes a composite of "
                << "partition tessellations of which only a few are held in memory at once; continuing with "
                << "one tessellation.\n" << MESSAGE::EndWarning;
        return;
    }
    // the coarsest split that leaves room for two partitions next to the particles while they are built
    int nMin = 2;
    while ( nMin < 8 and 2.*tessBytes(nMin) > budget - N*partBytes ) ++nMin;
    /* Which split. A split this snapshot already has in the cache is reused -- the finest complete one, else
       the one with the most cached partitions -- since any other means building (and storing) every
       partition again. With nothing cached, the split that holds ~8 partitions in memory at once, the number a
       zoom touches. */
    std::map<int,int> const cached = cachedServeSplits( u );
    int n = -1;
    char const *why = "";
    for (auto it = cached.rbegin(); it != cached.rend() and n < 0; ++it)
        if ( it->first >= nMin and it->second >= int( std::pow( double(it->first), NO_DIM ) ) )
        { n = it->first; why = "the finest split fully in the tessellation cache"; }
    if ( n < 0 )
    {
        int best = 0;
        for (auto const &kv : cached)
            if ( kv.first >= nMin and kv.second > best ) { best = kv.second; n = kv.first; why = "the split with the most cached partitions"; }
    }
    if ( n < 0 )
    {
        // once built the particles are gone, so the budget holds partitions only; stop where a finer split
        // no longer shrinks them (on a small set the padding shells dominate, and 8^3 would only cost)
        n = nMin;
        while ( n < 8 and 8.*tessBytes(n) > budget and tessBytes(n+1) < 0.75 * tessBytes(n) ) ++n;
        why = cached.empty() ? "nothing cached yet: about 8 partitions held in memory, as many as a zoom touches"
                             : "the cached splits are too coarse for the memory budget: about 8 partitions held in memory";
    }
    double const room = std::max( 0., budget - N*partBytes );
    int conc = int( std::floor( room / std::max( tessBytes(n), 1. ) ) );
    conc = std::max( 1, std::min( conc, autoTuneCores() ) );
    u.partition = std::vector<size_t>( NO_DIM, size_t(n) );
    u.partitionOn = true;
    if ( not u.maxConcurrentOn )
        u.maxConcurrent = conc;
    snprintf( buf, sizeof(buf),
              "AUTO-TUNE (serve): one tessellation would need ~%.1f GB, over the %.1f GB budget -> serving a "
              "composite of %d^3 partitions (%s; ~%.1f GB each, %d built at a time); the resident set is sized "
              "once they are built\n", single/gb::kMemory, budget/gb::kMemory, n, why, tessBytes(n)/gb::kMemory,
              u.maxConcurrentOn ? u.maxConcurrent : conc );
    message << buf << MESSAGE::Flush;
}

#include "auto_tune/std_plan.cc"

#ifdef PHASE_SPACE
namespace {

// LAMINA_AUTO_TUNE_DEBUG, but not for a plan made only to look at (psInMemoryPlan, dtfe/setup.cc)
inline bool tuneDebug(User_options const &u) { return not u.tunePlanOnly and Env::flag( "LAMINA_AUTO_TUNE_DEBUG" ); }

#include "auto_tune/ps_inputs.cc"
#include "auto_tune/ps_planner.cc"

// '--sample-points': how many points there are, or will be; whether with the velocity's gradient
inline size_t pointsPlanned(User_options const &u, bool &velocityGradient)
{
    velocityGradient = u.psPtsVelGrad or Env::flag( "LAMINA_AUTO_PTS_VEL_GRAD" );
    double const v = Env::real( "LAMINA_AUTO_PTS_N", -1. );
    return v >= 0. ? size_t( v ) : autoTuneSamplePointCount( u.psSamplePointsFile );
}
// ... and the streams of each where the particles cannot be asked: what they said before they went to disk, else 4
inline void pointStreamsUnasked(User_options const &u, double &streams, char (&why)[200])
{
    streams = u.psPlannedStreams > 0. ? u.psPlannedStreams : 4.;
    snprintf( why, sizeof(why), u.psPlannedStreams > 0. ? "%.2f streams/point budgeted, estimated before the particles went to disk"
                                                        : "%.0f streams/point assumed, not estimated from the particles", streams );
}

}  // namespace

int autoTuneKeptSplit(User_options const &u, std::array<int, 3> &split)
{
    split = std::array<int, 3>{};
    int const have = cachedFlatSplit( u, split );
    return 2 * have >= split[0] * split[1] * ( NO_DIM == 3 ? split[2] : 1 ) ? have : 0;
}

AutoTunePoints autoTunePoints(User_options &u, double const N, std::vector<Particle_data> const *const particles)
{
    AutoTunePoints out;
    bool velocityGradient;
    size_t const n = pointsPlanned( u, velocityGradient );
    if ( n == 0 ) return out;
    AutoTuneReport asked;
    char why[200] = "";
    pointStreamsUnasked( u, out.streams, why );
    autoTunePSPointStreams( u, N, n, particles, asked, out.streams, why );
    out.bytes = autoTunePSPointBytes( u, n, velocityGradient, out.streams );
    out.estimate = asked.streamsEstimate;
    out.why = why;
    return out;
}
#endif

AutoTuneReport autoTunePartitioning(User_options &u,
                                    size_t const nParticles,
                                    bool const userSampling,
                                    std::vector<Particle_data> const *particles)
{
    if ( u.psServe )
    {
        autoTuneServe( u, nParticles );   // the grid/partition model below does not apply to a server
        return AutoTuneReport();
    }
    // partitionGiven, not only partitionOn: '--partition 1 1 1' asks for one triangulation, which
    // leaves partitionOn false -- reading that as "not given" would split the data anyway
    bool const autoPart = not (u.partitionOn or u.partitionGiven);
    bool const autoConc = not u.maxConcurrentOn;
    AutoTuneReport report;
    // a plan given in full still gets its prediction: the run's memory gate and RAM parking room come from this
    // report; the planners change only the knobs left to them
    if ( u.partNo>=0 or u.redshiftConeOn or userSampling or u.psServe )
        return report;  // a mode where partitioning is unavailable
                        // (--serve keeps its single triangulation alive for every request)

    double const N = double(nParticles);
    double const ramBytes = autoTunePhysicalRAM();
    std::string budgetWhy;
    double const budget = autoTuneBudget( ramBytes, budgetWhy );   // see the header comment
    int const cores = autoTuneCores();

    // the cells actually allocated and written: with --grid-window its cells, not the (virtual) full grid
    size_t outGrid[NO_DIM];
    u.outputGridSize( outGrid );
    double gridTotal = 1.;
    for (int d=0; d<NO_DIM; ++d)
        gridTotal *= double(outGrid[d]);

    AutoTunePS ps;
#ifdef PHASE_SPACE
    ps.phaseSpace     = true;
    ps.exactDeposit   = u.psExactDeposit;   // resolved (readOptions: '--exact', '--sampled', the pin or the default)
    ps.caustics       = u.psCaustics;
    ps.haloRelease    = u.psHaloRelease > Real(0.);
#endif
    ps.faceGradient   = u.faceGradient;
    ps.meanFlowField  = &u.aField;
#ifdef PHASE_SPACE
    ps.faceCompact      = u.periodic and not u.psWindowOn;   // (ps_interpolation.cc fx.faceCompact)
    ps.noMassFlux       = u.psNoMassFlux;
    ps.noDiagnostics    = u.psNoDiagnostics;
    ps.tetTouch         = u.psTetTouchOut();
    ps.noStreamAverage  = u.psNoStreamAverage;
    ps.streamTwins      = u.psStreamTwinsAllowed;
#endif
    // uField and aField each allocate their OWN full grids and coexist (two reserveMemory calls in DTFE.cpp), so
    // summing both is right. The deposit and post phases are disjoint peaks -> max, not sum.
    double const bCellDeposit = autoTuneBytesPerCell(u.uField, ps, 0) + autoTuneBytesPerCell(u.aField, ps, 0);
    double const bCellPost    = autoTuneBytesPerCell(u.uField, ps, 1) + autoTuneBytesPerCell(u.aField, ps, 1);
    double const bCell        = std::max( bCellDeposit, bCellPost );

    // padding fraction of the box per axis (paddingLength was resolved to Mpc by updateEntries)
    double padFrac[NO_DIM];
    for (int d=0; d<NO_DIM; ++d)
    {
        double const boxLen = double(u.boxCoordinates[2*d+1] - u.boxCoordinates[2*d]);
        padFrac[d] = boxLen>0. ? double(u.paddingLength[2*d] + u.paddingLength[2*d+1]) / (2.*boxLen) : 0.;
    }

    MESSAGE::Message message( u.verboseLevel );

#ifdef PHASE_SPACE
    // the largest pre-sized full grid, for the --scratch-dir start-up peak (AutoTunePSPlanner::reserveZeroFillPeak)
    double const largestGridBytes = std::max( autoTuneLargestGridBytesPerCell(u.uField, ps),
                                              autoTuneLargestGridBytesPerCell(u.aField, ps) ) * gridTotal;
    // ---- PS-DTFE: Lagrangian partitions run in PARALLEL; concurrency is the throughput knob
    // and each concurrent partition holds a full padded triangulation (the dominant cost). ----
    // per padded vertex: the tessellation (kPSVertexBytes) and, beside it while it grows, the particle copy
    double const partBytes = double(sizeof(Particle_data));
    // '--parallel-triangulation' (TBB; PS-DTFE's default): the sorted point+payload copy and CGAL's own copy outlive the
    // particle copy during the insert (kParInsertBytes per vertex in flight; autoTuneServe's kBuild 330 holds it there).
    // It runs in parallel only where cores / concurrency leave >= 2 threads (triangulation.cpp), so it is booked per count
    // in flight (parInsertBytes: the split search, finishReport), not per vertex.
    double const kParInsert = 0.;
    // --scratch-dir (already armed by DTFE_setup when set): the full-grid accumulators live in
    // mmap'ed files, so they leave the RAM model -- the kernel pages them against the disk and
    // RSS stays bounded. The RAM check then covers only the particles + per-partition terms,
    // and the grid term is checked against the scratch volume's FREE SPACE instead.
    bool const scratchOn = not u.scratchDir.empty();

    // ---- '--sample-points' point evaluation (ps_point_eval.cc) ---------------------------
    // Also IRREDUCIBLE: the query points and their per-point stream records are GLOBAL
    // structures shared by every partition (each partition appends its hits), so --partition
    // does not shrink them. Without this a points-only run (tiny --grid, so the grid term
    // vanishes) could pick a coarse split against a budget that ignores tens of GB.
    bool ptsVelGrad;
    size_t const nPts = pointsPlanned( u, ptsVelGrad );
    // Mean streams (containing tetrahedra) per point. No fixed number fits: it grows with the mass resolution. So it is
    // ESTIMATED from the particles themselves (psEstimateMeanStreams: Eulerian over Lagrangian volume of the
    // tessellation, on random Lagrangian patches) and budgeted above the estimate (autoTunePSPointStreams): the
    // estimate is the box mean, while one plane varies around it.
    double ptsMeanStreams = 2.0;
    char ptsStreamsWhy[200] = "2 streams/point assumed";
    // (particles on disk, ps_particle_store.h: the estimate needs whole patches, not the sample; its runs are large boxes at
    // a fine mass resolution, whose late snapshots reach 3 and more)
    if ( u.psParticlesOnDisk ) pointStreamsUnasked( u, ptsMeanStreams, ptsStreamsWhy );
    autoTunePSPointStreams( u, N, nPts, u.psParticlesOnDisk or u.tunePlanSample ? nullptr : particles, report, ptsMeanStreams, ptsStreamsWhy );
    double ptsRecordBytes = 0., ptsOutputBytes = 0.;
    double const ptsBytes = autoTunePSPointBytes( u, nPts, ptsVelGrad, ptsMeanStreams, &ptsRecordBytes, &ptsOutputBytes );

    // IRREDUCIBLE in RAM unless scratch-backed: originals + the full-grid accumulators
    // + the point-evaluation structures.
    // --partition does NOT reduce this -- partitions sum into the SHARED full grid.
    // a --grid-window run that started without its particles (ps_globals_record.h) holds none; a late read adds them back
    // (at most the particles' bytes over budget)
    double const particleBytes = u.psParticlesDeferred ? 0. : partBytes*N;
    // (what the input reader frees goes back to the system: main.cpp dtfeAllocatorReexec)
    double const fixed = particleBytes + (scratchOn ? 0. : gridTotal*bCell) + ptsBytes;
    report.fixed = fixed;
    report.budget = budget;
    report.pts = ptsBytes;
    report.streamsBudgeted = nPts > 0 ? ptsMeanStreams : 0.;
    // NOTE: the over-budget check (auto_tune/ps_planner.cc irreducibleCase) must run BEFORE the small-N early return --
    // the grid term does not depend on N, so a small snapshot on a huge --grid is exactly the case that must not slip
    // through to a silent 60+ GB allocation.

    // the regular part's twins and each face pass's stream-average divergence: made
    // beside the deposit phase's grids in the normalization (whose mass flux grid bCellDeposit books already:
    // autoTuneFaceOutputBytes), so the scratch volume holds bCellDeposit + normR there (the larger of that and bCell)
    double const normR = autoTuneStreamsTwinBytes(u.uField, ps) + autoTuneStreamsTwinBytes(u.aField, ps)
                       + autoTuneFaceOutputBytes(u.uField, ps, false) + autoTuneFaceOutputBytes(u.aField, ps, false)
                       + autoTuneExactExtrasBytes(u.uField, ps) + autoTuneExactExtrasBytes(u.aField, ps);
    autoTuneScratchSpaceCheck( u, scratchOn, gridTotal, std::max( bCell, bCellDeposit + normR ) );
    report.scratch = scratchOn ? gridTotal * std::max( bCell, bCellDeposit + normR ) : 0.;

    // ---- Is the IRREDUCIBLE term alone over budget? ---- If so ('fixed > budget', ps_planner.cc irreducibleCase), no
    // --partition value can help: partitions sum into the shared full grid, and the search would end at its first
    // candidate (the COARSEST split), blaming the split.

    bool const psExact = ps.exactDeposit;

    // The single build's fixed-point MASS grid (ps_interpolation.cc 'massFx'): a pass with density selected accumulates 8 B
    // words per sub-grid cell in place of the 4 B float density (atomics, no private copies) and converts once after the
    // loop, when both coexist. The double build keeps its double sums. fxCell = the extra bytes per sub-grid cell while
    // the words live (the passes run one after the other: one grid).
    bool const psDensity = u.uField.density or u.aField.density;
    double const fxCell  = ( ps.phaseSpace and sizeof(Real) == 4 and psDensity ) ? 4. : 0.;
    // '--ps-map' (map_sweep.h): 32 B per sub-grid cell in place of the density's and the multiplicity's 8 B words, and their
    // floats made beside them
#ifdef PHASE_SPACE
    double const mapCell = u.psMap ? 24. : 0.;
#else
    double const mapCell = 0.;
#endif
    // ... and the moment grids the same way: fxMom = the extra bytes per sub-grid cell while one pass's
    // words live (as many again as its Real moment grids: the larger pass), which also leave the private copies
    double const fxMom   = ( ps.phaseSpace and sizeof(Real) == 4 )
                         ? std::max( autoTuneFxMomentBytes(u.uField, ps), autoTuneFxMomentBytes(u.aField, ps) ) : 0.;
    // ... and the face sums ('--face-gradient'), int64 words in EVERY build: faceR = their Real grids per sub-grid
    // cell (the larger pass; in bCellDeposit), fxFace = what the words take beyond those (as many again in the
    // single build, nothing in the double build, whose grids are as wide as the words)
    double const faceR   = std::max( autoTuneFaceBytes(u.uField, ps), autoTuneFaceBytes(u.aField, ps) );
    double const fxFace  = faceR * ( 8./double(sizeof(Real)) - 1. );
    // One private copy of the CPU deposit's copy mode, per sub-grid cell: the Real accumulators of ONE pass (the passes
    // run one after the other, each copying only its grids that are not fixed-point sums: ps_interpolation.cc accBytes).
    // Subtracting the fixed-point and shared terms from both passes would be wrong both ways with u and a selected, and
    // predict SLAB mode where the run uses the copy mode.
    double copyCell = autoTunePSCopyCell( u, ps );

    // ... and each deposit thread's per-tetrahedron sample lists (DepositThread insideFlat/insideRel, 16 B per sample of
    // the largest tetrahedron it meets), visible on a very fine grid over few particles: up to ~50x the samples of a mean
    // owned tetrahedron (grid x nSub^3 / 6 N) on crossed waves. Booked at 128x that mean; negligible at production densities.
    int const nSubScratch = std::max( 1, psExact ? 3 : int(u.psAvgSubsamples) );
    double const sampleCube = ( u.aField.selected() or psExact ) ? std::pow( double(nSubScratch), double(NO_DIM) ) : 1.;
    double const threadScratch = double(cores) * 16. * 128. * gridTotal * sampleCube / ( 6. * std::max( 1., N ) );

    AutoTunePSInputs in;
    in.autoPart        = autoPart;
    // a user's split that is not one domain on every axis ('--partition 1 2 2': partition[0] is 1, but it runs the
    // partition path): the model's n == 1 is the single-domain path only without it (partitionBytes)
    in.userPartitionOn = u.partitionOn;
    in.autoConc        = autoConc;
    double const minN  = Env::real( "LAMINA_AUTO_MINN", 0. );
    in.minN            = minN > 0. ? minN : kAutoMinN;
    in.N               = N;
    in.ramBytes        = ramBytes;
    in.budgetWhy       = budgetWhy;
    in.budget          = budget;
    in.cores           = cores;
    for (int d=0; d<NO_DIM; ++d)
    {
        in.outGrid[d] = outGrid[d];
        in.padFrac[d] = padFrac[d];
    }
    in.gridTotal       = gridTotal;
    if ( not autoPart and not u.partition.empty() )
    {
        for (int d=0; d<NO_DIM; ++d) in.userK[d] = int( u.partition[ size_t(d) < u.partition.size() ? size_t(d) : 0 ] );
        for (int d=1; d<NO_DIM; ++d) in.userNonCubic = in.userNonCubic or in.userK[d] != in.userK[0];
    }
    /* --grid-window: a split's partitions crop their grids to the part of the window they reach (ps_partitioned_run.cc,
       psOccupancyWindowCrop from the cached maps, psOccupancyAfterBuild from the map a tessellation makes: with
       '--tessellation-cache', or for a window of 4M cells or more), so each books its crop (psPartitionSpans' window
       mode), not the whole window: ~1.2 instead of 17.7 GB a partition for a 44-slice 4096^2 window in 4^3 */
    in.windowCrop = u.psWindowOn and Env::integer( "LAMINA_TEST_NO_WINDOW_CROP", 0 ) == 0
                    and ( not u.tessellationCacheDir.empty() or gridTotal >= double( 1 << 22 )
                          or Env::flag( "LAMINA_TEST_LATE_CROP_ALL" ) );
    in.nFinest = psFinestSplit( u, N );
    in.nLast = psLastSplit( u, N );
    // the splits measured: those it may take, and the user's own
    // (a finer cubic one of a run in memory is booked by G/n+40, as ever)
    int const nMeasured = std::max( in.nLast, in.userNonCubic or not ( u.psParticlesOnDisk or u.tunePlanOnly )
                                              ? 0 : std::min( in.userK[0], kPSSpanSplits ) );
    if ( particles != nullptr and ( not u.psWindowOn or in.windowCrop ) )
    {
        auto const t0 = std::chrono::steady_clock::now();
        psPartitionSpans( *particles, u, padFrac, in.userNonCubic ? in.userK : nullptr, in.spanCells, in.spanUser,
                          in.windowCrop, N, nMeasured );
        if ( tuneDebug( u ) )
        {
            std::fprintf( stderr, "AUTO-TUNE-DEBUG PS sub-grid spans (%.3f s), largest partition's cells per n^3 split "
                          "(measured / G/n+40):", std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count() );
            for (int n=1; n<=nMeasured; ++n)
            {
                double c = 1.;
                for (int d=0; d<NO_DIM; ++d) c *= std::min( double(outGrid[d]), double(u.gridSize[d])/double(n) + 40. );
                std::fprintf( stderr, " %d: %.4g / %.4g", n, in.spanCells[n], c );
            }
            if ( in.userNonCubic ) std::fprintf( stderr, " user split: %.4g", in.spanUser );
            std::fprintf( stderr, "\n" );
        }
    }
    in.ps              = ps;
    in.bCellDeposit    = bCellDeposit;
    in.bCell           = bCell;
    in.partBytes       = partBytes;
    in.kParInsert      = kParInsert;
    in.scratchOn       = scratchOn;
    in.largestGridBytes = largestGridBytes;
    in.scratchMinBytes = u.scratchThresholdBytes();   // the route's own (user_options.cc)
    in.nPts            = nPts;
    in.ptsStreamsWhy   = ptsStreamsWhy;
    in.ptsBytes        = ptsBytes;
    in.ptsRecordBytes  = ptsRecordBytes;
    in.ptsOutputBytes  = ptsOutputBytes;
    in.particleBytes   = particleBytes;
    // (a window's planes, thin beside the tetrahedra, leave the threads' own blocks of the mesh's deposit as large as its grids)
    in.fixed           = fixed + ( u.psWindowOn and psExact and not ps.tetTouch and NO_DIM == 3 ? double(cores) * kMeshThreadBytes : 0. );
    in.psExact         = psExact;
    in.fxCell          = fxCell;
    in.mapCell         = mapCell;
    in.fxMom           = fxMom;
    in.faceR           = faceR;
    in.fxFace          = fxFace;
    in.normR           = normR;
    in.copyCell        = copyCell;
    in.threadScratch   = threadScratch;
#if NO_DIM == 3
    // (with a padding set below 3 spacings most partitions go to CGAL: ps_flat_partition.h)
    in.flat            = u.psLagPadding >= Real(3.) and psFlatWanted( u );
    if ( N >= kFlatMinN and u.psLagPadding >= Real(3.) ) report.slower = psSlowerBecause( u );
#endif
    AutoTunePSPlanner const planner{ in, u, report, message };
    return planner.choose();

#else
    // ---- standard DTFE: partitions are processed SERIALLY (memory knob); inside one partition
    // the box is split across up to --max-concurrent threads (throughput knob). ----
    // A '--region' run is planned as what it triangulates: DTFE_setup crops first and passes options whose box IS the
    // region, N = the particles inside it, so 'padFrac' is the padding over the region's length. The padded copies the
    // crop holds are left out of 'fixed': the triangulation term counts them (36 B each next to ~700 B per vertex).
    double const partBytes = double(sizeof(Particle_data));

    /* '--sample-points' (the PS model's term, for the standard point evaluation): the query points and their records are
       GLOBAL (every partition appends its answers until psPointEvalFinalize), so a split does not shrink them: 'fixed'. Standard
       DTFE answers each point ONCE. The STORED record is packed (RecLayout): both densities + the velocity in doubles + the 2-B
       caustic mask, + the optional gradients/scalars (--pts-den-grad / --pts-vel-grad / --pts-scalar), + a point index and a
       locator; plus per point its position, bucket entry, offsets and the finalized outputs. KEEP IN SYNC with ps_point_eval.cc. */
    size_t nPts = autoTuneSamplePointCount( u.psSamplePointsFile );
    if ( double const v = Env::real( "LAMINA_AUTO_PTS_N", -1. ); v >= 0. )
        nPts = size_t( v );
    bool const ptsVelGrad = u.psPtsVelGrad or Env::flag( "LAMINA_AUTO_PTS_VEL_GRAD" );
    double bPtsVar = ( u.psPtsDenGrad ? 3. * double(sizeof(double)) : 0. ) + ( ptsVelGrad ? 9. * double(sizeof(double)) : 0. )
                   + ( u.psPtsScalar ? double(noScalarComp) * double(sizeof(double)) : 0. );
    double const bStreamRec = 5. * double(sizeof(double)) + 2. + bPtsVar + 4. + 8.;
    double const bPerPoint  = 3. * double(sizeof(double)) + 4. + 2. * 8.;
    double const bPtsOut    = double(sizeof(double)) + 3. * double(sizeof(double)) + 6. * double(sizeof(double)) + 4. + bPtsVar;
    double const ptsBytes   = double(nPts) * ( bPerPoint + bPtsOut + bStreamRec );
    // ... and each point-walk thread fills one 16 MB block of records before it hands it over (HitSink), per partition
    double const ptsWalkBytes = nPts > 0 ? double(dtfeHardwareThreads()) * kHitSinkBlockBytes : 0.;

    /* --scratch-dir: an allocation of at least LAMINA_SCRATCH_MIN_GB (1 GB) is an mmap'ed file (scratch_alloc.cc), so full
       grids leave the RAM model one by one: a smaller grid stays on the heap (heapGrids), the largest file-backed one
       sets the start-up peak (scratchZeroFill), and after the loop the derived grids under it join them (heapPost). A
       partition's own blocks stay booked in full, files or not: they are its working memory, in the page cache (fitted on
       a 256^3 Zel'dovich box at 512^3, 2^3 partitions, and in one domain on a team of 4). The process itself is left out. */
    double const scratchMinBytes = u.scratchThresholdBytes();   // (0: no --scratch-dir)
    bool const scratchOn = scratchMinBytes > 0.;
    double heapGrids = 0., heapPost = 0., largestScratchGrid = 0.;
    if ( scratchOn )
    {
        for (Field *f : { &u.uField, &u.aField })
            for (double const perCell : autoTuneStdGridsPerCell( *f ))
            {
                double const bytes = perCell * gridTotal;
                if ( bytes < scratchMinBytes ) heapGrids += bytes;
                else largestScratchGrid = std::max( largestScratchGrid, bytes );
            }
        heapPost = heapGrids;
        for (Field *f : { &u.uField, &u.aField })
            for (double const perCell : autoTuneStdDerivedPerCell( *f ))
                if ( perCell * gridTotal < scratchMinBytes ) heapPost += perCell * gridTotal;
    }
    double const fixed = partBytes*N + (scratchOn ? heapPost : gridTotal*bCell) + ptsBytes;
    // ... and while the partition loop runs: its own grids only, the derived ones come after it (stdPeak)
    double const fixedLoop = partBytes*N + (scratchOn ? heapGrids : gridTotal*bCellDeposit) + ptsBytes;
    // the count grid of the particles (StdTuneDensity: one pass); without particles in memory, the uniform count
    auto const tuneStart = std::chrono::steady_clock::now();
    StdTuneDensity dens;
    // (LAMINA_TEST_TUNE_UNIFORM=1, tests: the uniform count, as for a call without the particles, which the binaries
    // never make: tests/dtfe_auto_tune_check.sh M)
    if ( particles != nullptr and not particles->empty() and not Env::flag( "LAMINA_TEST_TUNE_UNIFORM" ) )
        dens.build( *particles, u );
    double const countSec = std::chrono::duration<double>( std::chrono::steady_clock::now() - tuneStart ).count();
    // '--sample-points' evaluates ONE tessellation per partition (DTFE_parallel runs no thread split for it)
    bool const oneTessellation = not u.psSamplePointsFile.empty();
    double origin[NO_DIM], dxGrid[NO_DIM];
    for (int d=0; d<NO_DIM; ++d)
    {
        origin[d] = double( u.boxCoordinates[2*d] );
        dxGrid[d] = ( double( u.boxCoordinates[2*d+1] ) - origin[d] ) / double( u.gridSize[d] );
    }
    std::vector<size_t> const userSplit = ( not autoPart and u.partition.size() == size_t(NO_DIM) )
                                        ? u.partition : std::vector<size_t>( NO_DIM, 1 );

    AutoTuneStdInputs in;
    in.autoPart          = autoPart;
    in.autoConc          = autoConc;
    in.N                 = N;
    in.ramBytes          = ramBytes;
    in.budgetWhy         = budgetWhy;
    in.budget            = budget;
    in.cores             = cores;
    in.gridTotal         = gridTotal;
    in.bCellDeposit      = bCellDeposit;
    for (int d=0; d<NO_DIM; ++d)
    {
        in.padFrac[d] = padFrac[d];
        in.origin[d]  = origin[d];
        in.dxGrid[d]  = dxGrid[d];
    }
    in.partBytes         = partBytes;
    in.nPts              = nPts;
    in.ptsBytes          = ptsBytes;
    in.ptsWalkBytes      = ptsWalkBytes;
    in.fixed             = fixed;
    in.fixedLoop         = fixedLoop;
    // the face pass (averaged_interpolation_1.cc avg1FacePass): its accumulator over the cells of the sub-domain the
    // '_a' interpolation runs on, one per concurrent sub-domain call, which together cover the partition
    in.faceCell = ( NO_DIM == 3 and u.faceGradient and u.aField.selected()
                    and ( u.aField.velocity_gradient or u.aField.velocity_divergence or u.aField.velocity_shear
                          or u.aField.velocity_vorticity ) ) ? 9. * double(sizeof(double)) : 0.;
    /* The exact average's run-wide words (averaged_interpolation_1.cc Avg1Words): 8 B per component of each grid its loop
       deposits, over the cells of the sub-domain, beside the Real grids until the loop ends; one set per concurrent sub-domain
       call (together covering the partition, as faceCell). Only for a grid with a run-wide unit (RunUnits::has: not the scalar
       and its gradient under '--approx-phase-space-density'); the gradient only where the face pass does not supply it. 0 in
       the double build. */
    bool const cpuWords = u.DTFE and u.method == 1 and u.exactAverage and sizeof(Real) == 4
                          and u.aField.selected();
    // (the gradient's words under '--per-tet-gradient', for the warning's way out below: the loop's own test)
    bool const cpuGradWords = cpuWords and u.runUnits.has( RU_GRADIENT );
    if ( cpuWords )
    {
        RunUnits const &ru = u.runUnits;
        bool const den = u.aField.density and ru.has( RU_DENSITY );
        bool const vel = u.aField.velocity and ru.has( RU_VELOCITY );
        bool const grad = ( u.aField.velocity_gradient or u.aField.selectedVelocityDerivatives() )
                          and not ( NO_DIM == 3 and u.faceGradient and not Env::flag( "LAMINA_FACE_CHECK" ) )
                          and ru.has( RU_GRADIENT );
        bool const scal = u.aField.scalar and ru.has( RU_SCALAR );
        bool const sgrad = u.aField.scalar_gradient and ru.has( RU_SCALAR_GRADIENT );
        bool const mom = u.aField.momentum and ru.has( RU_MOMENTUM );
        bool const dgrad = u.aField.density_gradient and ru.has( RU_DENSITY_GRADIENT );
        in.bCpuWordCell = 8. * ( ( den ? 1. : 0. ) + ( vel ? double(noVelComp) : 0. )
                                 + ( grad ? double(noGradComp) : 0. ) + ( scal ? double(noScalarComp) : 0. )
                                 + ( sgrad ? double(noScalarGradComp) : 0. ) + ( mom ? double(noVelComp) : 0. )
                                 + ( dgrad ? double(NO_DIM) : 0. ) );
    }
    // ... and what '--per-tet-gradient' would book less per sub-domain cell, for the 'no split fits' warning's way out
    // (text only): the face sums, less the gradient words that route deposits in their place (the face default without
    // LAMINA_FACE_CHECK=1 skips them)
    in.faceWayOutCell = in.faceCell - ( ( in.faceCell > 0. and cpuGradWords and not Env::flag( "LAMINA_FACE_CHECK" ) )
                                        ? 8. * double(noGradComp) : 0. );
    /* The start-up peak under --scratch-dir (macOS): Quantities::reserveMemory sizes each full grid at the loop's start
       and ScratchAlloc::zeroResize zero-fills a scratch-backed one in anonymous memory before its file is mapped over it
       (ZeroFillScope), one grid at a time: the particles, the grids left on the heap and the largest file-backed grid
       (the gradient's 36 B a cell where a velocity derivative is asked) are held at once, before any partition. Checked
       on TNG100-3-Dark z=0 at 1024^3 and a 256^3 Zel'dovich box at 512^3. Linux: none. PS-DTFE books the same. */
#ifdef __APPLE__
    if ( largestScratchGrid > 0. )   // (beside the heap grids, which are sized as well)
        in.scratchZeroFill = partBytes * N + heapGrids + largestScratchGrid;
#endif
    in.tuneStart         = tuneStart;
    in.countSec          = countSec;
    in.oneTessellation   = oneTessellation;
    in.userSplit         = userSplit;
    User_options pgOptions = u;                     // parallelGrid reads the partition's own grid from it
    pgOptions.verboseLevel = 0;                     // (and would say so for every plan)
    AutoTuneStdPlanner const planner{ in, u, report, message, dens, {}, std::move( pgOptions ) };
    return planner.chooseSplit();
#endif
}
