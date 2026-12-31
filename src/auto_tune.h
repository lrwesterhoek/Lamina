/* Auto-selection of --partition and --max-concurrent from the simulation (particle count, grid, fields) and the
   machine (RAM, cores); it fills only values the user did NOT give. The peak-memory model is calibrated on measured
   runs and deliberately errs HIGH. Budget (autoTuneBudget): 60% of RAM, capped at what other programs leave free less 4 GB. */

/* Environment overrides (tests, unusual machines): LAMINA_RAM_GB physical RAM in GB (skips the live free-memory term);
   LAMINA_MEM_FRACTION share of RAM for the budget (default 0.60; 0.1..0.95); LAMINA_MEM_BUDGET_GB the budget itself, still
   capped by the free memory less the headroom unless LAMINA_RAM_GB simulates a machine; LAMINA_FREE_GB the free memory the
   other programs leave (the gate and the cap read it instead of the OS); LAMINA_AUTO_MINN minimum particle count before
   auto-partitioning (default 2e6); LAMINA_CACHED_PARTITION_GB the most the PS memory gate books per partition in flight when
   every partition a --grid-window run needs is cached (dtfe/ps_partitioned_run.cc). */

/* The tuner's interface: machine queries (RAM, free memory, budget, cores), the report, the partition memory gate and
   the entry points. The model (bytes per cell and vertex, planners, constants) is in auto_tune.cc, so a model edit
   rebuilds that file only. */

#ifndef AUTO_TUNE_HEADER
#define AUTO_TUNE_HEADER

// (what this interface itself uses; the model's own includes are in auto_tune.cc)
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <array>
#include <iterator>
#include <string>
#include <vector>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <set>
#include <atomic>

#ifdef _WIN32
#include "posix_compat.h"   // (the working set, from src/win_compat.cc)
#endif
#ifdef OPEN_MP
#include <omp.h>
#endif

#include "user_options.h"
#include "particle_data.h"
#include "env_knobs.h"
#include "memory_budget.h"
#include "message.h"
#include "machine_limits.h"
#include "run_mode.h"
#include "auto_tune/budget.h"


// What the tuner decided and predicted, for '--auto-tune-report' (one machine-readable line; the
// GUI's memory check parses it). valid = false in the modes the tuner does not handle.
struct AutoTuneReport
{
    bool   valid = false;
    int    partition = 1, maxConcurrent = 1;
    double predicted = 0., fixed = 0., budget = 0., pts = 0.;   // bytes
    double perPartition = 0.;   // bytes each partition in flight adds
    double streamsEstimate = -1., streamsBudgeted = 0.;
    // PS-DTFE, for the partition loop's dynamic concurrency: whether the tuner chose the concurrency (a
    // user's --max-concurrent is kept as given), and what the run still allocates once its partitions are in flight --
    // after the loop (the derived grids, the finalized point outputs) and as the partitions merge (the point stream
    // records, budgeted: their unmerged share is still to come)
    bool   concChosen = false;
    double reserveEnd = 0., reserveFirstMerge = 0., reserveRecords = 0.;
    // PS-DTFE under --scratch-dir on macOS: the start-up peak of
    // psReserveGrids, which zero-fills each scratch-backed full grid in anonymous memory before its file is mapped
    // over it (ScratchAlloc::ZeroFillScope): the particles + the grids on the heap + the largest pre-sized grid.
    // 'predicted' is at least this (0: no scratch-backed grid, or Linux, where the scope is a no-op)
    double reservePeak = 0.;
    // PS-DTFE: the bytes of the full-size grids, in memory or under '--scratch-dir': all of them at their most, the ones of
    // the partition loop (a checkpoint's size), and what the partitions in flight add under '--scratch-dir'
    double fullGrids = 0., loopGrids = 0., scratchLanes = 0.;
    double scratch = 0.;        // PS-DTFE: what '--scratch-dir' has to hold, in bytes
    std::string slower;         // PS-DTFE: the settings that alone keep the run off the partitions without CGAL's structures
    std::string line() const
    {
        if ( not valid ) return "AUTO-TUNE-REPORT unsupported";
        // (the scratch folder's bytes only where there are any; the parsers read key=value pairs, and over_budget stays last)
        char file[64] = "", slow[240] = "";
        if ( scratch > 0. ) snprintf( file, sizeof(file), "scratch_b=%.0f ", scratch );
        if ( not slower.empty() ) snprintf( slow, sizeof(slow), "slower=%s ", slower.c_str() );
        char b[800];
        snprintf( b, sizeof(b), "AUTO-TUNE-REPORT partition=%d mc=%d predicted_gb=%.2f budget_gb=%.2f "
                  "fixed_gb=%.2f pts_gb=%.3f streams_est=%.3f streams_budget=%.3f %s%sover_budget=%d",
                  partition, maxConcurrent, predicted/gb::kMemory, budget/gb::kMemory, fixed/gb::kMemory, pts/gb::kMemory,
                  streamsEstimate, streamsBudgeted, file, slow, predicted > budget ? 1 : 0 );
        return b;
    }
};

// Chooses --partition / --max-concurrent when the user did not give them (auto_tune.cc). Mutates userOptions.
AutoTuneReport autoTunePartitioning(User_options &u,
                                    size_t const nParticles,
                                    bool const userSampling,
                                    std::vector<Particle_data> const *particles = nullptr);

/* The partitions of a '--serve' server (ps_point_eval.cc). Those of a periodic PS-DTFE box are tessellated without CGAL's structures, in
   memory or as compact copies in '--tessellation-cache': as many as fit are made at once. Of other data ONE tessellation where it fits; else
   n^3 partitions, when '--tessellation-cache' lets them live on disk (without it the tuner only warns). Its model (auto_tune.cc): kPSVertexBytes / kStdVertexBytes per vertex plus ~160 B
   per vertex for the cell index. Picks the smallest n (2..8) leaving room for two partitions beside the particles,
   then as many concurrent builds as fit. A user-given --partition is never touched. */
void autoTuneServe(User_options &u, size_t const nParticles);

#ifdef PHASE_SPACE
// The split whose flat meshes ('--flat-mesh') the tessellation cache holds, at least half of them, and how many (0: none)
int autoTuneKeptSplit(User_options const &u, std::array<int, 3> &split);
// Whether it holds CGAL's tessellation of this snapshot, whole ('split': 0) or as all partitions of a cube
bool autoTuneKeptTessellation(User_options const &u, std::array<int, 3> &split);

// What the points of '--sample-points' and their streams take in the sweep of the box: the streams a point estimated from the
// 'particles' as for a run in partitions; without them (null) as they were estimated before the particles went to disk, else 4
struct AutoTunePoints { double bytes = 0., estimate = 0., streams = 0.; std::string why; };     // (estimate 0: none)
AutoTunePoints autoTunePoints(User_options &u, double N, std::vector<Particle_data> const *particles);
#endif

/* The partition MEMORY GATE: a partition waits (2 s steps) while the free memory minus the headroom is below what one
   partition adds (AutoTuneReport::perPartition) AND another is in flight; with none in flight it always starts, so
   the gate delays, never deadlocks. need = 0 (a user-given --partition) disables it. ORDERED (the default): a finished
   partition may wait to merge in order while holding memory, so a partition waits only for LOWER-numbered ones in
   flight. A STAGED partition has left the gate; one whose sub-grids the free memory cannot hold is SPILLED (ps_merge_spill.h). */
struct PartitionMemoryGate
{
    double need = 0., headroom = kAutoTuneHeadroom;
    bool ordered = false;
    std::mutex m;
    std::condition_variable cv;
    int inFlight = 0, held = 0;
    /* DYNAMIC CONCURRENCY (DTFE.cpp starts more loop threads than the plan's mc; single build only). Up to 'floor'
       partitions pass by the rule above; one more only while the LEDGER holds it: the free memory at loop start less
       the headroom, the reserve (what the run still allocates: reserveEnd, the first merge's grids, the unmerged
       point records) and the run's growth beside its partitions holds 'need' for every partition in flight plus this
       one, within the budget, and the live free memory still holds one 'need'. 'live': partitions in flight. */
    bool dynamic = false;
    int floor = 1, total = 1, finished = 0, maxInFlight = 0;
    double reserveEnd = 0., reserveFirstMerge = 0., reserveRecords = 0., budget = 0.;
    double startFree = -1., startOwn = -1.;
    double (*footprint)() = nullptr;
    std::atomic<int> *live = nullptr;
    double reserve() const
    {
        double const left = total > 0 ? double( std::max( 0, total - finished ) ) / double(total) : 0.;
        return reserveEnd + ( finished == 0 ? reserveFirstMerge : 0. ) + reserveRecords * left;
    }
    bool roomForOneMore(double const free) const
    {
        if ( not ( free >= 0. ) or free - headroom < need ) return false;       // the machine now (other programs)
        double const own = footprint != nullptr ? footprint() : -1.;
        if ( startFree < 0. or startOwn < 0. or own < 0. ) return false;
        double const other = std::max( 0., ( own - startOwn ) - double(inFlight) * need );   // the run's growth beside its partitions
        double const all = double( inFlight + 1 ) * need;
        if ( startFree - headroom - reserve() - other < all ) return false;
        if ( budget > 0. and startOwn + other + all + reserve() > budget ) return false;
        return true;
    }
    std::multiset<int> waiting;  // the partitions waiting in enter(): admitted strictly in index order
    std::multiset<int> flying;   // the in-flight partition indices (the ordered mode's blockers)
    bool saidAlone = false;
    explicit PartitionMemoryGate(double needBytes, bool orderedMerge = false) : need(needBytes), ordered(orderedMerge) {}

    // the in-flight partitions whose finishing this one may wait for
    int blockers(int partition) const
    {
        if ( not ordered ) return inFlight;
        return int( std::distance( flying.begin(), flying.lower_bound( partition ) ) );
    }

    // (for the whole log alone)
    template <typename... T>
    static void say(int const verbose, char const *const format, T const... of)
    {
        char line[256];
        std::snprintf( line, sizeof line, format, of... );
        MESSAGE::Message( verbose ) << line << MESSAGE::Flush;
    }
    void enter(int partition, int verbose)
    {
        std::unique_lock<std::mutex> lock( m );
        if ( need > 0. )
        {
            bool waited = false;
            double free = autoTuneSystemFree();
            waiting.insert( partition );
            // the rule a partition waits by: behind a lower-numbered one waiting here (strict index order, so every
            // partition in flight is lower-numbered and blockers() counts them all); then the floor's (above), or
            // beyond the floor the dynamic ledger
            auto mustWait = [&]() {
                if ( *waiting.begin() < partition ) return true;
                if ( blockers( partition ) == 0 ) return false;
                if ( dynamic and inFlight >= floor ) return not roomForOneMore( free );
                return free >= 0. and free - headroom < need;
            };
            while ( mustWait() )
            {
                if ( not waited and *waiting.begin() == partition )
                {
                    ++held;
                    if ( not ( dynamic and inFlight >= floor ) )
                        say( verbose, "PS-DTFE memory gate: partition %d waits (%.1f GB free, minus %.0f GB "
                                      "headroom, < the %.1f GB it adds; %d in flight)\n", partition, free/gb::kMemory,
                                      headroom/gb::kMemory, need/gb::kMemory, inFlight );
                    waited = true;
                }
                cv.wait_for( lock, std::chrono::seconds(2) );
                free = autoTuneSystemFree();
            }
            waiting.erase( waiting.find( partition ) );
            if ( free >= 0. and free - headroom < need and blockers( partition ) == 0 and not saidAlone )
            {
                saidAlone = true;
                say( verbose, "PS-DTFE memory gate: %.1f GB free, minus %.0f GB headroom, is below the "
                              "%.1f GB a partition adds -- running one partition at a time from now on\n",
                              free/gb::kMemory, headroom/gb::kMemory, need/gb::kMemory );
            }
        }
        ++inFlight;
        maxInFlight = std::max( maxInFlight, inFlight );
        if ( dynamic and live != nullptr ) live->store( std::max( 1, inFlight ), std::memory_order_relaxed );
        flying.insert( partition );
        if ( not waiting.empty() )
        {
            lock.unlock();
            cv.notify_all();   // the next one in index order may check now
        }
    }
    void leave(int partition)
    {
        {
            std::lock_guard<std::mutex> lock( m );
            --inFlight;
            ++finished;
            if ( dynamic and live != nullptr ) live->store( std::max( 1, inFlight ), std::memory_order_relaxed );
            auto const it = flying.find( partition );
            if ( it != flying.end() ) flying.erase( it );
        }
        cv.notify_all();
    }
};

#endif
