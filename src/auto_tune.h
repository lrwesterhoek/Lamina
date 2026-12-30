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


// The free memory the tuner leaves untouched: the budget is capped at what the other programs leave free minus this,
// and the partition memory gate waits while the free memory minus this is below one partition's need
constexpr double kAutoTuneHeadroom = memory_budget::kHeadroom;

// Physical RAM in bytes, or the smaller memory a batch job or container allows (free_memory.h; LAMINA_RAM_GB overrides
// it); 8 GB when the system cannot tell.
inline double autoTunePhysicalRAM()
{
    double const ram = memory_now::installed();
    return ram > 0. ? ram : 8. * gb::kMemory;
}

// The memory the PS-DTFE CPU deposit threads' private accumulator copies may take per partition: 20% of physical RAM,
// at least 2 GB. ps_interpolation.cc lowers its thread count to fit; the partition model budgets the same amount (the
// single build copies nothing, so it binds only the double build's Real sums).
inline double psDepositThreadBytes()
{
    return std::max( 2.e9, 0.2 * autoTunePhysicalRAM() );
}

// This process's own memory now, as the budget counts it: the physical footprint on macOS (the ledger the SUMMARY
// and autoTuneSystemFree read), the resident set on Linux; < 0 when unknown. The dynamic memory gate's ledger.
inline double autoTuneOwnFootprint()
{
#ifdef __APPLE__
    task_vm_info_data_t ti;
    mach_msg_type_number_t c = TASK_VM_INFO_COUNT;
    return task_info( mach_task_self(), TASK_VM_INFO, (task_info_t)&ti, &c ) == KERN_SUCCESS ? double(ti.phys_footprint) : -1.;
#elif defined(_WIN32)
    return resident_bytes_self();   // the working set, as VmRSS on Linux
#else
    double kb = -1., value;
    if ( FILE *f = std::fopen( "/proc/self/status", "r" ) )
    {
        char line[256];
        while ( std::fgets( line, sizeof(line), f ) )
            if ( std::sscanf( line, "VmRSS: %lf kB", &value ) == 1 ) { kb = value; break; }
        std::fclose( f );
    }
    return kb < 0. ? -1. : kb * 1024.;
#endif
}

// Bytes free for NEW allocations right now (free_memory.h; what every program, this one included, leaves free);
// < 0 when the OS cannot tell. LAMINA_FREE_GB overrides it (tests).
inline double autoTuneSystemFree(double *ownBytes = nullptr)
{
    if ( ownBytes ) *ownBytes = Env::real( "LAMINA_FREE_GB", 0. ) > 0. ? 0. : std::max( 0., autoTuneOwnFootprint() );
    return memory_now::available();
}

// Bytes the OTHER programs leave free right now, plus what this process already holds (its
// particles etc., which the run's model counts itself); < 0 when the OS cannot tell.
inline double autoTuneFreeForRun()
{
    double own = 0.;
    double const free = autoTuneSystemFree( &own );
    return free < 0. ? -1. : free + own;
}

// The live free-memory figure behind a budget it did not cut: '' on a simulated machine (LAMINA_RAM_GB,
// the tests: their lines stay fixed), else what the other programs leave free and the headroom, or that the OS
// did not say. A budget the free memory cuts says so itself.
inline std::string autoTuneFreeNote(bool simulated, double freeForRun, double headroom)
{
    if ( simulated ) return "";
    if ( freeForRun < 0. ) return " (the free memory is unknown: the OS did not say)";
    char buf[160];
    snprintf( buf, sizeof(buf), " (the other programs leave %.3g GB free: %.3g GB after the %.3g GB headroom)",
              freeForRun/gb::kMemory, (freeForRun - headroom)/gb::kMemory, headroom/gb::kMemory );
    return buf;
}

// The memory budget the tuner plans against, and a one-line account of how it was set: the knob or the RAM share,
// and the live free memory the run started with.
inline double autoTuneBudget(double ramBytes, std::string &why)
{
    char buf[256];
    bool const simulated = Env::real( "LAMINA_RAM_GB", 0. ) > 0.;
    double const headroom = kAutoTuneHeadroom;
    {
        double const v = Env::real( "LAMINA_MEM_BUDGET_GB", 0. );
        if ( v > 0. )
        {
            snprintf( buf, sizeof(buf), "%.3g GB set by LAMINA_MEM_BUDGET_GB", v );
            why = buf;
            // ... but never more than the other programs leave free minus the headroom. Only a cut of more than 0.5 GB
            // counts (44 GB free less 4 against 40 asked is the same budget)
            double const freeForRun = simulated ? -1. : autoTuneFreeForRun();
            if ( freeForRun > 0. and freeForRun - headroom < ( v - 0.5 ) * gb::kMemory )
            {
                double const capped = std::max( freeForRun - headroom, std::min( v, 1. ) * gb::kMemory );
                snprintf( buf, sizeof(buf), "%.3g GB: LAMINA_MEM_BUDGET_GB asks %.3g GB, but the other programs leave "
                          "%.3g GB free, minus %.3g GB headroom", capped/gb::kMemory, v, freeForRun/gb::kMemory, headroom/gb::kMemory );
                why = buf;
                return capped;
            }
            why += autoTuneFreeNote( simulated, freeForRun, headroom );
            return v * gb::kMemory;
        }
    }
    double frac = memory_budget::kShare;
    bool fracSet = false;
    if ( double const v = Env::real( "LAMINA_MEM_FRACTION", frac ); v >= 0.1 and v <= 0.95 )
        { fracSet = v != frac; frac = v; }
    double budget = frac * ramBytes;
    snprintf( buf, sizeof(buf), "%.3g GB = %.0f%% of %.3g GB RAM%s", budget/gb::kMemory, 100.*frac, ramBytes/gb::kMemory,
              fracSet ? " (LAMINA_MEM_FRACTION)" : "" );
    why = buf;
    double const freeForRun = simulated ? -1. : autoTuneFreeForRun();
    if ( freeForRun > 0. and freeForRun - headroom < budget )
    {
        budget = std::max( freeForRun - headroom, gb::kMemory );
        snprintf( buf, sizeof(buf), "%.3g GB: other programs leave %.3g GB free, minus %.3g GB headroom "
                  "(%.0f%% of RAM would be %.3g GB)", budget/gb::kMemory, freeForRun/gb::kMemory, headroom/gb::kMemory,
                  100.*frac, frac*ramBytes/gb::kMemory );
        why = buf;
    }
    else
        why += autoTuneFreeNote( simulated, freeForRun, headroom );
    return budget;
}

// the threads the tuner plans for: the run mode's core budget (run_mode.h), the OpenMP maximum unless it was lowered
inline int autoTuneCores()
{
#ifdef OPEN_MP
    return dtfeOmpMax();
#else
    return 1;
#endif
}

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

/* '--serve' on data too large for ONE tessellation: turn it into a composite server (ps_point_eval.cc) of n^3
   partitions, when '--tessellation-cache' lets them live on disk (without it a composite holds more than one
   tessellation, so the tuner only warns). Model (auto_tune.cc): kPSVertexBytes / kStdVertexBytes per vertex plus ~160 B
   per vertex for the cell index. Picks the smallest n (2..8) leaving room for two partitions beside the particles,
   then as many concurrent builds as fit. A user-given --partition is never touched. */
void autoTuneServe(User_options &u, size_t const nParticles);

#ifdef PHASE_SPACE
// The split whose flat meshes ('--flat-mesh') the tessellation cache holds, at least half of them, and how many (0: none)
int autoTuneKeptSplit(User_options const &u, std::array<int, 3> &split);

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
