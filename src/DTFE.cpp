/*
 *  Copyright (c) 2011       Marius Cautun
 *
 *                           Kapteyn Astronomical Institute
 *                           University of Groningen, the Netherlands
 *
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program.  If not, see <http://www.gnu.org/licenses/>.
 *
 */

/* DTFE driver: data setup, padding, partitioning (standard and PS-DTFE), and velocity-derivative post-processing.
   The derived velocity fields themselves are in web_fields.cc.
   The unit is split: the parts in the folder dtfe/ are included below in order and compiled only as part of this
   one object. */

#include <vector>
#include <cmath>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <chrono>
#include <thread>
#include <exception>
#include <memory>
#include <map>
#include <unordered_set>
#include <functional>
#ifdef OPEN_MP
    #include <omp.h>
#endif
#include <boost/math/special_functions/fpclassify.hpp>


#include "define.h"
#include "particle_data.h"
#include "user_options.h"
#include "quantities.h"
#include "subpartition.h"
#include "particle_passes.h"
#include "miscellaneous.h"
#include "phase_totals.h"
#include <limits>

#include "message.h"
#include "env_knobs.h"
#include "run_mode.h"
#include "thread_count.h"
#include "auto_tune.h"
#include "ps_lattice_plan.h"
#include "scratch_alloc.h"
#include "ps_point_eval.h"
#include "ps_globals_record.h"
#include "fixed_units.h"
#include "run_progress.h"
#include "engine_note.h"
#include "sweep_only.h"
#include "incomplete_cells.h"
#include "partition_checkpoint.h"
#include "output_plan.h"
#include "output_planes.h"
#include "web_fields.h"
#ifdef PHASE_SPACE
#include "CGAL_triangulation/ps_mass_audit.h"
#include "ps_merge_spill.h"
#include "ps_particle_store.h"
#include "ps_start_marks.h"
#endif
#include "io/io.h"
#include "CGAL_triangulation/ps_deposit_params.h"
#include "CGAL_triangulation/ps_flat_partition.h"
#include "CGAL_triangulation/whole_numbers.h"


using namespace std;

#include "interpolations.h"
void DTFE_parallel(vector<Particle_data> *allParticles,
                   vector<Sample_point> &samples,
                   User_options & userOptions,
                   Quantities *uQuantities,
                   Quantities *aQuantities);

// A partition loop announces how many tessellations it builds at once and how many it has left
// (triangulation.cpp divides the cores of its parallel insertion by the smaller of the two);
// each partition counts itself off when it is done with its build and deposit.
struct ConcurrentTriangulationPlan
{
    ConcurrentTriangulationPlan(int const concurrency, int const total)
    { dtfeTriangulationConcurrency = concurrency; dtfeTriangulationsRemaining = total; }
    ~ConcurrentTriangulationPlan() { dtfeTriangulationConcurrency = 0; dtfeTriangulationsRemaining = 0; }
};
struct ConcurrentTriangulationGuard
{
    ~ConcurrentTriangulationGuard() { --dtfeTriangulationsRemaining; }
};

// The '[partitions k/N | p%]  elapsed ..., ETA ~...' line of both partition loops. The caller rounds the percentage:
// the two loops form it in different orders (100*(k/N) and (100*k)/N), which round apart at exact halves (23 of 40),
// and each keeps its own.
static void partitionProgress(int const verboseLevel, int const done, int const total, int const percent,
                              double const elapsed, double const eta)
{
    // the short log: one line drawn over on a terminal, else a line for each per cent
    static int said = -1;
    bool const last = done >= total, over = verboseLevel == 1 and isatty( STDOUT_FILENO ) == 1;
    bool const more = not over and not last and percent == said;       // (another line of the same per cent)
    if ( verboseLevel == 1 and more ) return;
    said = last ? -1 : percent;
    std::ostringstream line;       // (written in one piece: another partition's thread may be writing a line of its own)
    line << ( over ? "\r\033[K" : "" )
         << MESSAGE::cGreen() << "  [partitions " << done << "/" << total
         << " | " << percent << "%]" << MESSAGE::cReset()
         << MESSAGE::cDim() << "  elapsed " << MESSAGE::formatDuration(elapsed)
         << ( done<total ? ", ETA ~" + MESSAGE::formatDuration(eta) : ", done" )
         << MESSAGE::cReset() << ( over and not last ? "" : "\n" );
    MESSAGE::Message prog( more ? verboseLevel : MESSAGE::brief( verboseLevel ) );
    prog << line.str() << MESSAGE::Flush;
}

// The split, for the summary too, and in the short log the expected memory (a budget of 0: not planned, the user set the split and
// the number at once).
static bool shortSplitSaid = false;    // (standard DTFE makes some fields in a second pass)
static void shortSplitLines(User_options const &u, std::string const &split, double const peak, double const budget)
{
    if ( shortSplitSaid ) return;
    shortSplitSaid = true;
    engineNote::notes().split = split;
    MESSAGE::Message message( MESSAGE::shortOnly( u.verboseLevel ) );
    if ( not split.empty() ) message << MESSAGE::cYellowD() << "   partitions        : " << MESSAGE::cReset() << split << "\n";
    if ( peak > 0. )
    {
        auto const inGB = [](double const bytes)       // (digits and a point only: 'lamina run' reads the budget back)
        {
            char b[32];
            std::snprintf( b, sizeof b, bytes < 99.95 * gb::kMemory ? "%.2f GB" : "%.0f GB", bytes/gb::kMemory );
            return std::string( b );
        };
        message << MESSAGE::cYellowD() << "   memory            : " << MESSAGE::cReset() << "about " << inGB( peak )
                << ( budget > 0. ? ", memory budget: " + inGB( budget ) : std::string() ) << "\n";
    }
    message << MESSAGE::Flush;
}

// Particle data plus the resolved per-run options produced by the common DTFE setup.
struct DTFE_State {
    vector<Particle_data> particles;
    User_options options;
    ParticleFacts facts;   // of the particles as they were read (n 0: of other ones, a region's or one partition's)
};

#include "dtfe/ps_partition_plan.cc"
static int dtfeParallelThreads(User_options const &userOptions);
#include "dtfe/std_sweep_run.cc"
#include "dtfe/setup.cc"

#ifdef PHASE_SPACE
#include "dtfe/ps_flat_select.cc"
#include "dtfe/ps_partition_setup.cc"
#include "dtfe/ps_serve_run.cc"
#include "dtfe/ps_plane_sweep.cc"
#include "dtfe/ps_stack_run.cc"
#include "dtfe/ps_annihilation_run.cc"
#include "dtfe/ps_partition_loop.cc"
#include "dtfe/ps_partitioned_run.cc"
#include "dtfe/ps_cell_stream_maps.cc"
#include "dtfe/ps_cell_streams_sweep.cc"
#include "dtfe/ps_grid_sweep.cc"
#include "dtfe/ps_lattice_run.cc"
#include "dtfe/ps_cell_streams_finish.cc"
#endif // PHASE_SPACE

#include "dtfe/std_partitioned_run.cc"

// After the interpolation: the point records reduced, the masks finalized, the velocity derivatives made, the counts reported.
static void dtfeFinishFields(DTFE_State &state, User_options &userOptions, Quantities *uQuantities,
                             Quantities *aQuantities)
{
    // all partitions (or the single triangulation) have contributed their streams: reduce the
    // per-point records to the final density/velocity/dispersion/stream-count outputs
    if ( psPointEvalActive() )
        psPointEvalFinalize( state.options );

#ifdef PHASE_SPACE
    // --ps-caustics: by now every partition has OR-merged its orientation bits (a fold straddling a boundary gets its two
    // orientations from different partitions). The mask is deliberately NOT collapsed here: writeOutputData
    // (input_output.cc) writes '.causticClass' from it and only then collapses it in place to the 0/1 fold flag for
    // '.caustic' (one grid instead of two). That write order is load-bearing: the collapse is not idempotent and runs
    // once per invocation (--interlace is rejected with this flag).

    // '.hidden_streams' bit 1: only now, after the merge, with '.streams' summed over every partition
    uQuantities->finalizeHiddenStreams();
    aQuantities->finalizeHiddenStreams();
#endif

    // post-processing: derive the velocity divergence, shear and vorticity from the gradient
    runProgressNoteLoopPeak();   // the SUMMARY's 'before post-proc' figure: which phase set the peak
    runProgressPhase( "post-processing" );
    postProcessWebFields( userOptions, uQuantities, aQuantities );

    incompleteCells::report( userOptions.verboseLevel, userOptions.periodic );

    // the run's phase totals (phase_totals.h): every stage printComputationTime timed, summed over all threads and
    // sub-domains -- what each phase cost the machine
    PhaseTotals::report( userOptions.verboseLevel );

    // the shares the non-finite guard of the exact sums dropped in this DTFE() call, by grid
    fixedShareDropsReact( userOptions );
}

#include "dtfe/mass_scheme_run.cc"

// Top-level DTFE interpolation onto a grid; dispatches to the standard, partitioned, or PS-DTFE path. Clears allParticles.
void DTFE(vector<Particle_data> *allParticles,
          vector<Sample_point> &samples,
          User_options & userOptions,
          Quantities *uQuantities,
          Quantities *aQuantities)
{
    sweepOnly::begins( userOptions.programOptions );
#if NO_DIM==3
    if ( userOptions.massScheme() and samples.empty() ) return massSchemeRun( allParticles, userOptions, uQuantities, aQuantities );
#endif
    std::string noSweep;                                       // why the run leaves the sweep of the box
    bool sampled = false;                                      // the particles are the '--particle-fraction' already
#if NO_DIM==2
    noSweep = "the sweep is three-dimensional";
#elif !defined(PHASE_SPACE)
    noSweep = samples.empty() ? userOptions.sweepRefuses() : "the values are asked for at given points";
    if ( not noSweep.empty() )
        MESSAGE::Message( userOptions.verboseLevel ) << MESSAGE::cBold() << "DTFE:" << MESSAGE::cReset() << " not in one sweep of the box (" << noSweep << ").\n" << MESSAGE::Flush;
    else sampled = drawParticles( allParticles, userOptions );       // (what the sweep needs depends on how many they are)
    if ( noSweep.empty() and stdSweepFits( userOptions, userOptions.tunePlanOnly or userOptions.stdParticleStore ? userOptions.psPresetN : allParticles->size(), noSweep ) )
    {   // the whole box in one sweep, no partitions
        userOptions.stdSweep = true;
        Real const fraction = userOptions.randomSample;
        if ( sampled ) userOptions.randomSample = Real(-1.);
        DTFE_State sweep = DTFE_setup( allParticles, samples, userOptions );
        bool const made = stdSweepRun( sweep, userOptions, uQuantities, aQuantities, noSweep );
        userOptions.stdSweep = false;
        userOptions.randomSample = fraction;
        if ( made )
        {
            dtfeFinishFields( sweep, userOptions, uQuantities, aQuantities );
            return;
        }
        *allParticles = std::move( sweep.particles );
        if ( userOptions.stdParticleStore )         // (partitions take them from memory)
        {
            userOptions.stdParticleStore.reset();
            userOptions.psParticlesDeferred = false;
            User_options readOpts = userOptions;
            readOpts.boxCoordinates = userOptions.psBoxAsGiven;
            readInputData( allParticles, &samples, &readOpts );
        }
    }
#endif
#if defined(PHASE_SPACE) && NO_DIM==3
    bool const atCentres = userOptions.psPointValues and userOptions.psElements == "delaunay";
    bool const plain = userOptions.uField.selected() and not userOptions.psPointValues;     // (fields without '_a', the values at the cell centres)
    if ( not samples.empty() ) noSweep = "the values are asked for at given points";
    else if ( plain and psPlainAtCentres( userOptions, noSweep ) )
    {
        if ( psCentresFirst( allParticles, samples, userOptions, uQuantities, aQuantities, noSweep ) ) return;
        sampled = true;
    }
    if ( atCentres or ( samples.empty() and not plain and psGridSweepTakes( userOptions, noSweep ) ) )   // a whole grid in one sweep, no partitions
    {
        User_options const asGiven = userOptions;
        userOptions.psGridSweep = true;
        DTFE_State sweep = DTFE_setup( allParticles, samples, userOptions );
        Box lagBox;
        lagBox.assign( Real(0.) );
        bool periodicCopies = false;
        psCloudNormalization( sweep, userOptions );
        psLagrangianPeriodicSetup( sweep, userOptions, lagBox, periodicCopies );
        if ( userOptions.tunePlanOnly ) { lagBox = sweep.options.boxCoordinates; periodicCopies = userOptions.periodic; }   // (no particles)
        psResolveWindow( sweep, userOptions );
        if ( not userOptions.psSamplePointsFile.empty() and not userOptions.tunePlanOnly and not userOptions.autoTuneReport )
            psPointEvalInit( sweep.options );                  // (each partition answers the points in its tetrahedra on the way)
        User_options wayOut = asGiven;                         // the run in partitions, where the sweep cannot make it
        if ( psSweepKeeps( userOptions ) )
        {   // (its files are the sweep's: those that are written already count)
            wayOut.partition = userOptions.partition;
            wayOut.partitionOn = wayOut.partitionGiven = true;
        }
        PSSwept const end = psGridSweepRun( sweep, userOptions, atCentres ? *uQuantities : *aQuantities, lagBox, periodicCopies, noSweep, atCentres ? nullptr : &wayOut );
        if ( end == PSSwept::MADE )
        {
            userOptions.psGridSweep = false;
            dtfeFinishFields( sweep, userOptions, uQuantities, aQuantities );
            userOptions.partition = asGiven.partition;         // (the sweep's own cut: a second pass, '--interlace', makes its choice anew)
            userOptions.partitionOn = asGiven.partitionOn;
            userOptions.partitionGiven = asGiven.partitionGiven;
            userOptions.partNo = asGiven.partNo;
            if ( userOptions.psKeepsParticles ) *allParticles = std::move( sweep.particles );
            return;
        }
        if ( end != PSSwept::LEAVES )                          // (once more, another way)
        {
            int const unit = userOptions.psSweepUnit;
            userOptions = asGiven;
            userOptions.psSweepUnit = unit;
            userOptions.randomSample = Real(-1.);              // (they are the '--particle-fraction' already)
            ( atCentres ? *uQuantities : *aQuantities ) = Quantities();
            *allParticles = std::move( sweep.particles );
            sweep = DTFE_State();
            psOnceMore( userOptions, *allParticles, end, noSweep );
            shortSplitSaid = false;
            DTFE( allParticles, samples, userOptions, uQuantities, aQuantities );
            userOptions.randomSample = asGiven.randomSample;
            userOptions.psSweepUnit = 0;
            return;
        }
        if ( atCentres and not userOptions.psCentresPass ) throwError( "'--point-values' cannot make this grid: ", noSweep, ". '--sample-points' takes a list of the cell centres." );
        if ( psSweepKeeps( wayOut ) ) wayOut.partition = sweep.options.partition;      // (cut finer on the way, for very many particles)
        userOptions = wayOut;
        if ( userOptions.psParticleStore and userOptions.psParticleStore->sample.empty() )     // (split for the sweep, or used up: opened anew)
        {
            sweep.options.psParticleStore.reset();
            psStoreAgain( userOptions, sweep.particles );
        }
        ( atCentres ? *uQuantities : *aQuantities ) = Quantities();      // (the grids it had made room for)
        *allParticles = std::move( sweep.particles );
        shortSplitSaid = false;                // (the split and the memory are others)
        if ( atCentres ) { userOptions.psCentresRefused = noSweep; return; }
        sampled = true;
        MESSAGE::Message message( MESSAGE::brief( userOptions.verboseLevel ) );
        message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << " not in one sweep of the box (" << noSweep << "): in partitions instead.\n" << MESSAGE::Flush;
    }
    else if ( not noSweep.empty() )
    {   // ('sampled': found out on the way, after a header that has the cell centres)
        MESSAGE::Message message( sampled ? MESSAGE::brief( userOptions.verboseLevel ) : userOptions.verboseLevel );
        message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << " not in one sweep of the box (" << noSweep
                << ( sampled ? "): in partitions instead.\n" : userOptions.DTFE and not psSweepKeeps( userOptions ) ? "): in partitions.\n" : ").\n" );
        if ( sampled ) message << MESSAGE::cYellowD() << "   plain fields      : " << MESSAGE::cReset() << psPlainValues( userOptions, noSweep ) << "\n";
        message << MESSAGE::Flush;
    }
#endif
#if defined(PHASE_SPACE) && NO_DIM==3
    std::string stays;
    if ( not userOptions.psStackFile.empty() and not userOptions.psParticleStore and allParticles->size() >= PSLagrangianBins::most() )
    {   // (a stack has no way but the sweep)
        std::string const why = psTooMany( userOptions, allParticles->size(), stays );
        if ( stays.empty() ) psOnceMore( userOptions, *allParticles, PSSwept::TO_DISK, why );
    }
#endif
    sweepOnly::chosen( noSweep );
    Real const fraction = userOptions.randomSample;
    if ( sampled ) userOptions.randomSample = Real(-1.);
    DTFE_State state = DTFE_setup( allParticles, samples, userOptions );
    userOptions.randomSample = fraction;                       // (a second pass, '--interlace', takes its own)

    // approxPSD: compute velocity-space density g_i for all particles before
    // partitioning/padding so the velocity tessellation uses the global distribution
#ifndef PHASE_SPACE
    if ( state.options.approxPSD && !state.particles.empty() )
        computeVelocitySpaceDensity( state.particles, state.options );
#endif

#ifdef PHASE_SPACE
    // PS-DTFE periodic padding: triangulation is built in Lagrangian space, so periodic
    // copies use shifted Lagrangian (not Eulerian) positions.
    Box lagBoxGlobal;  // saved for later use by partitioning
    lagBoxGlobal.assign(Real(0.));
    bool hasLagrangianPeriodicCopies = false;
    psCloudNormalization( state, userOptions );
#if NO_DIM==3
    // lattice elements (--ps-elements quadratic / lattice-linear): no tessellation, the lattice's own cells
    if ( userOptions.psElements != "delaunay" )
    {
        psResolveWindow( state, userOptions );   // --grid-window's cell range (the header's box is final here)
        psLatticeRun( state, userOptions, uQuantities, aQuantities );
        if ( userOptions.psAnnihilation ) return;   // (its two files are written)
        dtfeFinishFields( state, userOptions, uQuantities, aQuantities );
        return;
    }
    psCellStreamsBegin( state, userOptions );   // --ps-cell-streams on the Delaunay path (before the periodic copies)
#endif
    psLagrangianPeriodicSetup( state, userOptions, lagBoxGlobal, hasLagrangianPeriodicCopies );
#endif

#if defined(PHASE_SPACE) && NO_DIM==3
    if ( not userOptions.psStackFile.empty() )   // --ps-stack: slices into a stack's files, no grid of the run's own
    {
        userOptions.psStackStatus = psStackRun( state, userOptions, lagBoxGlobal, hasLagrangianPeriodicCopies );
        return;
    }
    if ( userOptions.psAnnihilation )            // --ps-annihilation: the density squared, in files of its own
    {
        psAnnihilationRun( state, userOptions, lagBoxGlobal, hasLagrangianPeriodicCopies );
        return;
    }
#endif

    // arbitrary-point evaluation (--sample-points), both binaries: load the query points and
    // build their bucket index, now that region/periodic/averageDensity are final (anew after a
    // sweep that gave up, whose tessellations have answered some of them). Each
    // triangulation then contributes its streams; psPointEvalFinalize() reduces them at the end.
    // --serve arms the same context without points; each request supplies its own.
    if ( not state.options.psSamplePointsFile.empty() or state.options.psServe )
        psPointEvalInit( state.options );

#ifdef PHASE_SPACE
    psResolveWindow( state, userOptions );
#endif

#ifdef PHASE_SPACE
    if ( userOptions.psServe and userOptions.partitionOn and userOptions.partNo<0 )
        psServeRun( state, userOptions, lagBoxGlobal, hasLagrangianPeriodicCopies );       // (no return)
    if ( userOptions.partitionOn and userOptions.partNo<0 )
    {
        // PS-DTFE partitions in Lagrangian space (Eulerian partitioning fails because Lagrangian cells
        // map to arbitrary Eulerian locations). Each partition writes the full grid; results are summed.
        psPartitionedRun( state, samples, userOptions, uQuantities, aQuantities, lagBoxGlobal,
                          hasLagrangianPeriodicCopies );
    }
    else
#endif // PHASE_SPACE

    // standard DTFE: process the spatial partitions one at a time to bound peak memory on large data
    if ( userOptions.partitionOn and userOptions.partNo<0 )
    {
        dtfePartitionedRun( state, samples, userOptions, uQuantities, aQuantities );
    }
    else
    {
        // single triangulation over the whole (padded) box
        DTFE_preparePadding( state, userOptions );
        DTFE_parallel( &state.particles, samples, state.options, uQuantities, aQuantities );
        dtfeReleaseTessellationMemory();   // before the derived fields: the tessellations are gone
    }

    dtfeFinishFields( state, userOptions, uQuantities, aQuantities );
#if defined(PHASE_SPACE) && NO_DIM==3
    psCellStreamsFinish( userOptions, aQuantities );
#endif
}



// Dispatches to the interpolation method selected in userOptions (DTFE, NGP, CIC, TSC, PCS, SPH).
void interpolate(vector<Particle_data> *allParticles,
                 vector<Sample_point> &samples,
                 User_options & userOptions,
                 Quantities *uQuantities,
                 Quantities *aQuantities)
{
    if ( userOptions.DTFE )
        DTFE_interpolation( allParticles, samples, userOptions, uQuantities, aQuantities );
    else if ( userOptions.NGP )
        NGP_interpolation( allParticles, samples, userOptions, aQuantities );
    else if ( userOptions.CIC )
        CIC_interpolation( allParticles, samples, userOptions, aQuantities );
    else if ( userOptions.TSC )
        TSC_interpolation( allParticles, samples, userOptions, aQuantities );
    else if ( userOptions.PCS )
        PCS_interpolation( allParticles, samples, userOptions, aQuantities );
    else if ( userOptions.SPH )
        SPH_interpolation( allParticles, samples, userOptions, aQuantities );
    else
        throwError( "Unknown interpolation method in function 'interpolate'." );
}




// Splits the data into spatial partitions computed in parallel via OpenMP.
void DTFE_parallel(vector<Particle_data> *allParticles,
                   vector<Sample_point> &samples,
                   User_options & userOptions,
                   Quantities *uQuantities,
                   Quantities *aQuantities)
{
#ifndef OPEN_MP
    interpolate( allParticles, samples, userOptions, uQuantities, aQuantities );  // deletes allParticles
#else
    // cap concurrent sub-triangulations to bound peak memory (--max-concurrent); 0 = all threads
    int const noAvailableProcessors = dtfeParallelThreads( userOptions );

    // fall back to a single triangulation when spatial partitioning does not apply (dtfeParallelSingle: 1 thread,
    // user sampling, redshift cone, --sample-points point evaluation, PS-DTFE)
    if ( dtfeParallelSingle( userOptions, samples, noAvailableProcessors ) )
    {
        interpolate( allParticles, samples, userOptions, uQuantities, aQuantities );
        return;
    }


    // more than 1 thread: split the data into spatial partitions, one per thread
    std::vector<size_t> pGrid(NO_DIM,0); // the parallel grid
    parallelGrid( noAvailableProcessors, userOptions, &(pGrid[0]) );
    int noProcessors = 1;
    for (int d=0; d<NO_DIM; ++d) noProcessors *= pGrid[d];    //number of processors actually used (may differ from 'noAvailableProcessors')

    uQuantities->reserveMemory( &(userOptions.gridSize[0]), userOptions.uField );
    aQuantities->reserveMemory( &(userOptions.gridSize[0]), userOptions.aField );
    MESSAGE::Message message( userOptions.verboseLevel );
    message << "From now on only the master thread will show messages on how the computation is going. Not all threads take the same execution time, so there may be a discrepancy between the messages displayed to the user and the computations across all threads.\n\n" << MESSAGE::Flush;
    std::vector<size_t> processorParticles(noProcessors);    // number of particles associated to each processor
    std::vector<Real> processorTime(noProcessors);           // the actual runtime of each thread
    size_t const noTotalParticles = allParticles->size();
    

    // choose the partition geometry that balances the particle load across threads
    std::vector< std::vector<size_t> > subgridList;
    std::vector< Box > subgridCoords;
    optimalPartitionSplit( *allParticles, userOptions, pGrid, &subgridList, &subgridCoords );


    // the team's concurrency, for the parallel insertion's thread budget (triangulation.cpp divides the cores by it,
    // as in the PS partition loops; without it each of the noProcessors sub-boxes would insert on 6 threads at once)
    ConcurrentTriangulationPlan triangulationPlan( noProcessors, noProcessors );
#pragma omp parallel num_threads( noProcessors )
    {
        int const threadNo = omp_get_thread_num();
        ConcurrentTriangulationGuard concurrentTriangulation;
        // region allocated to this thread (dtfeSubdomainOptions: its sub-grid, box and padded box)
        User_options tempOptions = dtfeSubdomainOptions( userOptions, threadNo, noProcessors, pGrid, subgridList, subgridCoords );


        Quantities temp_uQuantities, temp_aQuantities;
        vector<Particle_data> particles;
        findParticlesInBox( *allParticles, &particles, tempOptions );
        processorParticles[ threadNo ] = particles.size();
        interpolate( &particles, samples, tempOptions, &temp_uQuantities, &temp_aQuantities ); //this function deletes the vector 'particles'
        processorTime[ threadNo ] = tempOptions.totalTime;


        // copy this partition's results to the main grid
        copySubgridResultsToMain( temp_uQuantities, userOptions.gridSize, tempOptions.uField, tempOptions, subgridList, uQuantities );
        copySubgridResultsToMain( temp_aQuantities, userOptions.gridSize, tempOptions.aField, tempOptions, subgridList, aQuantities );
        if ( threadNo==0 )
            message << "\nWaiting for all threads to finish the computations ... " << MESSAGE::Flush;
    }
    message << "Done.\n";
    allParticles->clear();


    // total runtime is the slowest thread's CPU time, since the run finishes only when all threads do
    userOptions.totalTime += maximum( processorTime.data(), noProcessors );
    approximativeThreadTime( processorTime.data(), noProcessors );
    message << "Statistics of the execution across the " << noProcessors << " threads:\n";
    for (int i=0; i<noProcessors; ++i)
        message << "\t Thread " << i << " had " << processorParticles[i] << " particles (which represent " << setprecision(4) <<  Real(processorParticles[i])/noTotalParticles*100. << "\%) and took " << processorTime[i] << " sec. \n";
    message << MESSAGE::Flush;
    
#endif
}


#ifdef TRIANGULATION
#include "DTFE.h"
#include "CGAL_triangulation/triangulation.h"

// DTFE interpolation that also hands back the Delaunay triangulation (single-triangulation only). Clears allParticles.
void DTFE(vector<Particle_data> *allParticles,
          vector<Sample_point> &samples,
          User_options & userOptions,
          Quantities *uQuantities,
          Quantities *aQuantities,
          DT &delaunay_triangulation)
{
    DTFE_State state = DTFE_setup( allParticles, samples, userOptions );

    if ( userOptions.partitionOn and userOptions.partNo<0 )
    {
        throwError( "There is no implementation of the option '--partition' in the absence of option '--partition-index' when requering that the 'DTFE' function returns the Delaunay triangulation." );
    }
    else
    {
        DTFE_preparePadding( state, userOptions );
        DTFE_interpolation( &state.particles, samples, state.options, uQuantities, aQuantities, delaunay_triangulation );
    }

    postProcessWebFields( userOptions, uQuantities, aQuantities );
    fixedShareDropsReact( userOptions );   // the non-finite guard's dropped shares, as at the end of DTFE() above
}
#endif

