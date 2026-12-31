/* The memory a run may take: this machine's, what other programs leave free of it, and the budget that every plan keeps to
   (environment overrides: auto_tune.h). */
#ifndef AUTO_TUNE_BUDGET_HEADER
#define AUTO_TUNE_BUDGET_HEADER

#include <algorithm>
#include <cstdio>
#include <string>

#ifdef _WIN32
#include "../posix_compat.h"   // (the working set, from src/win_compat.cc)
#endif
#include "../env_knobs.h"
#include "../machine_limits.h"
#include "../memory_budget.h"
#include "../run_mode.h"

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

#endif
