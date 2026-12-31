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

#include <vector>
#include <iomanip>
#include <chrono>
#include "posix_compat.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "allocator_cache.h"
#include "DTFE.h"
#include "io/io.h"
#include "interlacing.h"
#include "ps_point_eval.h"
#include "CGAL_triangulation/ps_cell_streams.h"
#include "ps_globals_record.h"
#include "sweep_only.h"
#include "ps_lattice_cache.h"
#include "ps_lattice_plan.h"
#include "ps_particle_store.h"
#include "std_particle_store.h"
#include "run_progress.h"
#include "engine_note.h"
#include "auto_tune.h"
#include "grid_copies.h"
#include "output_staging.h"
#include "output_plan.h"
#include "env_knobs.h"
#ifdef HDF5
#include <H5Cpp.h>
#endif

using namespace std;

// build provenance (build_info.cc, recompiled on every link with the git revision and time)
char const *dtfeBuildRevision();
char const *dtfeBuildTime();

// the binary's file name (Makefile BIN_SUFFIX): a DIM=2 or DOUBLE=1 set carries its dimension and
// precision in its name, e.g. PS-DTFE-2d-double
#ifdef PHASE_SPACE
#define DTFE_BINARY_BASE "PS-DTFE"
#else
#define DTFE_BINARY_BASE "DTFE"
#endif
#if NO_DIM == 2
#define DTFE_BINARY_DIM "-2d"
#else
#define DTFE_BINARY_DIM ""
#endif
#ifdef DOUBLE
#define DTFE_BINARY_PRECISION "-double"
#else
#define DTFE_BINARY_PRECISION ""
#endif
static char const *const BINARY_NAME = DTFE_BINARY_BASE DTFE_BINARY_DIM DTFE_BINARY_PRECISION;


// Reads options/input, runs the interpolation (with optional interlacing), writes output, prints a run summary. An
// HDF5 read that fails in this thread (a file cut short or damaged) ends the run with an error, not an abort.
int main( int argc, char *argv[] )
#ifdef HDF5
try
#endif
{
    restartWithoutAllocatorCache( argv );   // first: before anything is printed or opened

    // stderr line-buffered: each diagnostic line leaves in ONE write (unbuffered, glibc stages an fprintf in 128-byte pieces,
    // so a long line from one partition thread could be cut by another thread's output in a log holding both streams).
#ifdef _WIN32
    // (Windows' C runtime takes _IOLBF as full buffering: every diagnostic would wait for the exit. Unbuffered, its
    // fprintf still writes a call's text in one piece: a temporary buffer per call)
    std::setvbuf( stderr, nullptr, _IONBF, 0 );
#else
    static char stderrBuffer[1 << 16];
    std::setvbuf( stderr, stderrBuffer, _IOLBF, sizeof stderrBuffer );
#endif
    // both logs in one stream: a buffer larger than any message, so that a line of stderr never lands between its marks
    static char stdoutBuffer[1 << 16];
    if ( Env::splitLog() ) std::setvbuf( stdout, stdoutBuffer, _IOFBF, sizeof stdoutBuffer );

    // '--version': the build stamp only (checked before option parsing, which needs an input file)
    for (int i = 1; i < argc; ++i)
        if ( std::strcmp( argv[i], "--version" ) == 0 )
        {
            std::printf( "%s %s (built %s)\n", BINARY_NAME, dtfeBuildRevision(), dtfeBuildTime() );
            return 0;
        }

    // --serve speaks a binary protocol on stdout: divert all logging to stderr before the
    // first line is printed (option parsing already prints)
    for (int i = 1; i < argc; ++i)
        if ( std::strcmp( argv[i], "--serve" ) == 0 ) { psServeRedirectStdout(); break; }

    User_options userOptions;		// program options plus program-wide constants
    userOptions.readOptions( argc, argv );
#if defined(PHASE_SPACE) && NO_DIM==3
    if ( not userOptions.listOutputs ) psKeepsCompactCopies( userOptions );
#endif
    sweepOnly::begins( userOptions.programOptions );   // (a particle store plans its run before DTFE() begins it)

    // '--list-outputs': the files this run would write (output_plan.h), before anything is read or written
    if ( userOptions.listOutputs )
    {
        printOutputPlan( userOptions );
        return 0;
    }

    // one parseable provenance line per run: the binary, its git revision and its link time, so the run log
    // names the exact code that made the outputs
    {
        MESSAGE::Message build( MESSAGE::brief( userOptions.verboseLevel ) );
        build << "Build: " << BINARY_NAME << " " << dtfeBuildRevision() << " (built " << dtfeBuildTime()
              << ")\n" << MESSAGE::Flush;
    }

    // the progress sidecar, and the partial outputs a killed earlier run of this output name left behind
    runProgressInit( userOptions );
    MESSAGE::atErrorEnd = [] { runProgressFinish(); gridCopies::place( false ); };      // (the copies that wait for the grids go too)
    if ( not userOptions.psServe and not userOptions.autoTuneReport and not userOptions.outputFilename.empty() )
    {
        outputStageCleanStale( userOptions.outputFilename );
        gridCopies::cleanStale( userOptions.outputFilename );
        std::string const outDir = outputStageDirOf( userOptions.outputFilename );
        if ( not outputStageDirWritable( outDir ) )
        {
            MESSAGE::Warning warning( userOptions.verboseLevel );
            warning << "The output folder '" << outDir << "' cannot be written now. The run goes on; at the end it waits "
                    << "for the folder (LAMINA_OUTPUT_WAIT seconds, default 300) and otherwise writes the results to a "
                    << "rescue folder under $TMPDIR/lamina-rescue.\n" << MESSAGE::EndWarning;
        }
    }

    // wall-clock (not CPU) timer for the run summary, so it reflects elapsed time across all threads
    auto const wallStart = std::chrono::steady_clock::now();
    MESSAGE::Message phase( userOptions.verboseLevel );



    phase << MESSAGE::banner("READING INPUT") << MESSAGE::Flush;
    runProgressPhase( "reading" );
    vector<Particle_data> particles;
    vector<Sample_point> samplingCoordinates; // sampling coords for non-regular-grid interpolation
    // --grid-window with a tessellation cache (the launcher's exact zoom): when the snapshot's particle-
    // derived globals are recorded beside the cached partitions, start without reading the particles --
    // DTFE() reads them late only if a partition the window needs is not cached (ps_globals_record.h)
    bool particlesDeferred = false;
    userOptions.psBoxAsGiven = userOptions.boxCoordinates;
    userOptions.outputsAsMade = not userOptions.interlace;      // (interlacing takes the grids of two runs)
#if defined(PHASE_SPACE) && NO_DIM==3
    userOptions.psGlobalsKey = PSGlobals::key( userOptions );   // before the read changes the box's units
    if ( PSGlobals::eligible( userOptions ) )
    {
        PSGlobals::Record rec;
        if ( PSGlobals::read( userOptions, rec ) )
        {
            for (int i = 0; i < 2*NO_DIM; ++i)
            {
                userOptions.boxCoordinates.coords[i] = Real( rec.box[i] );
                userOptions.psPresetLagBox.coords[i] = Real( rec.lagBox[i] );
            }
            if ( userOptions.hubbleParam < Real(0.) ) userOptions.hubbleParam = Real( rec.hubble );
            if ( userOptions.scaleFactor < Real(0.) ) userOptions.scaleFactor = Real( rec.scaleFactor );
            userOptions.averageDensity = Real( rec.averageDensity );
            if ( rec.averageDensityExact > 0. ) userOptions.averageDensityExact = rec.averageDensityExact;
            userOptions.psPresetN = rec.n;
            userOptions.psParticlesDeferred = true;
            particlesDeferred = true;
            MESSAGE::Message message( MESSAGE::brief( userOptions.verboseLevel ) );
            message << "Particles deferred: " << rec.n << " particles (read only if the window needs a partition that is not "
                    << "in the tessellation cache).\n" << MESSAGE::Flush;
        }
    }
    // a lattice run ('--ps-elements') whose placed lattice an earlier run kept in the tessellation cache: no particles
    // to read at all (ps_lattice_cache.h; the lattice run reads the sites from the file)
    if ( not particlesDeferred and PSLatticeCache::eligible( userOptions ) )
    {
        PSLatticeCache::Header h;
        std::string const file = PSLatticeCache::path( userOptions );
        if ( PSLatticeCache::readHeader( userOptions, file, h ) )
        {
            for (int i = 0; i < 2*NO_DIM; ++i) userOptions.boxCoordinates.coords[i] = Real( h.box[i] );
            if ( userOptions.hubbleParam < Real(0.) ) userOptions.hubbleParam = Real( h.hubble );
            if ( userOptions.scaleFactor < Real(0.) ) userOptions.scaleFactor = Real( h.scaleFactor );
            if ( not ( userOptions.averageDensity > Real(0.) ) )
            {
                userOptions.averageDensity = Real( h.averageDensity );
                if ( h.averageDensityExact > 0. ) userOptions.averageDensityExact = h.averageDensityExact;
            }
            userOptions.psPresetN = h.N;
            userOptions.psParticlesDeferred = true;
            userOptions.psLatticeCacheFile = file;
            userOptions.psSiteBytes = h.raw ? 24. : 36.;
            particlesDeferred = true;
            MESSAGE::Message message( MESSAGE::brief( userOptions.verboseLevel ) );
            message << "Lattice cached: the " << h.N << ( h.moved ? " sites of the smooth sheet" : " particles' sites, displacements and velocities" )
                    << " are read from '" << file << "'; the snapshot is not read.\n" << MESSAGE::Flush;
        }
    }
    // a lattice run with '--ps-lattice-ids': the snapshot straight onto the sites, no particle list (io/lattice_sites.cc)
    if ( not particlesDeferred and readLatticeSites( &userOptions ) ) particlesDeferred = true;
    // ... or, with '--ps-elements smooth', the smooth sheet through its particles on a finer lattice's (io/smooth_sites.cc)
    if ( not particlesDeferred and readSmoothSites( &userOptions ) ) particlesDeferred = true;
    // the memory check of a lattice run ('--auto-tune-report'): its own plan, from the headers where they tell enough
    if ( userOptions.autoTuneReport and particlesDeferred and userOptions.psElements != "delaunay" )
    {
        if ( userOptions.gridSize.size() != NO_DIM )   // (updateEntries says so in a run; this comes before it)
            throwError( "The array storing the interpolation grid should have ", NO_DIM, " values, but it has ",
                        userOptions.gridSize.size(), ": give '--grid'." );
        if ( userOptions.psWindowOn ) userOptions.computePsWindow();
        std::cout << psLatticePlan( userOptions, double( userOptions.psPresetN ), userOptions.psSiteBytes, false ).line() << "\n" << std::flush;
        return 0;
    }
#endif
#ifdef PHASE_SPACE
    // a list of particles the memory does not hold stays on disk: each partition's share is loaded as its turn comes
    // (ps_particle_store.h)
    if ( not particlesDeferred and psOpenParticleStore( &userOptions ) ) particlesDeferred = true;
    // (a stack has another way, by a few slices each: 'lamina stack')
    if ( not particlesDeferred and userOptions.psStoreNoRoom and not userOptions.psStackFile.empty() )
    {
        std::printf( "PS-DTFE stack: refused: neither the memory nor a folder has the room for the particles\n" );
        return 4;
    }
#endif
#if NO_DIM==3 && !defined(PHASE_SPACE)
    if ( stdOpenParticleStore( &userOptions ) ) particlesDeferred = true;     // ... or each group of layers' for the sweep (std_particle_store.h)
#endif
    if ( not particlesDeferred and userOptions.planFromHeader ) planInputHeader( &userOptions );
    else if ( not particlesDeferred )
        readInputData( &particles, &samplingCoordinates, &userOptions ); // may also set box dimensions / grid size
#ifdef PHASE_SPACE
    if ( not particlesDeferred ) psMoveToStore( &userOptions, &particles );
#endif



    Quantities uQuantities;	// unaveraged fields, sampled at the grid points
    Quantities aQuantities;     // fields volume-averaged over each sampling cell

    phase << MESSAGE::banner("DTFE COMPUTATION") << MESSAGE::Flush;
    runProgressPhase( "computing" );
    if ( userOptions.interlace )
    {
        // Interlacing: interpolate twice (original + half-cell offset), average in Fourier space.
        // without '--periodic' the second pass grids the region moved by half a cell (below): without a region
        // that leaves the data box, so refuse before the first pass rather than after it
        if ( !userOptions.periodic and !userOptions.regionOn )
#ifdef PHASE_SPACE
            throwError( "'--interlace' needs '--periodic' in PS-DTFE: without it the second pass grids a region moved "
                        "by half a cell, and PS-DTFE takes no '--region' or '--region-mpc'." );
#else
            throwError( "'--interlace' without '--periodic' needs a '--region' or '--region-mpc' at least half a cell "
                        "inside the data box: the second pass grids that region moved by half a cell." );
#endif
        // the Fourier average takes the grid as periodic: a region that is not the whole box is a cut-out
        bool cutOut = false;
        for (int d = 0; d < NO_DIM and userOptions.regionOn; ++d)
        {
            Box &box = userOptions.boxCoordinates, &r = userOptions.region;
            Real const length = userOptions.regionMpcOn ? box[2*d+1] - box[2*d] : Real(1.);
            cutOut = cutOut or r[2*d+1] - r[2*d] < Real(0.999) * length;
        }
        if ( cutOut or !userOptions.periodic )
        {
            MESSAGE::Warning warning( userOptions.verboseLevel );
            warning << "'--interlace' averages the grid as that of a periodic box, and a cut-out region is none: its density is off, most "
                    << "near the region's faces. Interlace the whole box ('--periodic') and cut the region out of its grid." << MESSAGE::EndWarning;
        }

        // DTFE clears the particles, so keep a copy for the second (offset) pass
        vector<Particle_data> particlesCopy = particles;

        DTFE( &particles, samplingCoordinates, userOptions, &uQuantities, &aQuantities );

        // first-pass density; prefer the averaged field, fall back to the unaveraged one
        vector<Real> density1;
        if ( !aQuantities.density.empty() )
            density1 = aQuantities.density;
        else if ( !uQuantities.density.empty() )
            density1 = uQuantities.density;

        if ( !density1.empty() )
        {
            // second pass: the grid moved by half a cell along every axis. Shifting 'region' alone is not enough: the pass-2
            // setup resets it to the box when no '--region' was given, so pass 2 would grid the SAME cells.
            //   periodic: move the PARTICLES by -dx/2 instead (wrapped into the box): the same grid for every estimator,
            //     no region needed (PS-DTFE refuses '--region', and its displacements are unwrapped modulo the box)
            //   non-periodic: a '--region' is required (checked above); shift it, it survives the setup
            User_options shiftedOptions = userOptions;
            shiftedOptions.interlace = false;  // guard against future re-entrant refactoring
            size_t const *nGrid = &(shiftedOptions.gridSize[0]);
            if ( userOptions.periodic )
            {
                Real half[NO_DIM], lo[NO_DIM], len[NO_DIM];
                for (int d = 0; d < NO_DIM; ++d)
                {
                    half[d] = (userOptions.region[2*d+1] - userOptions.region[2*d]) / nGrid[d] / Real(2.);
                    lo[d]   = userOptions.boxCoordinates[2*d];
                    len[d]  = userOptions.boxCoordinates[2*d+1] - lo[d];
                }
                for (Particle_data &p : particlesCopy)
                    for (int d = 0; d < NO_DIM; ++d)
                    {
                        p.pos[d] -= half[d];
                        if ( p.pos[d] < lo[d] ) p.pos[d] += len[d];
                    }
                // the moved particles are another tessellation: never load (or overwrite) pass 1's cached one
                shiftedOptions.tessellationCacheDir.clear();
            }
            else
                for (int d = 0; d < NO_DIM; ++d)
                {
                    Real cellSize = (shiftedOptions.region[2*d+1] - shiftedOptions.region[2*d]) / nGrid[d];
                    shiftedOptions.region[2*d]   += cellSize / Real(2.);
                    shiftedOptions.region[2*d+1] += cellSize / Real(2.);
                }

            Quantities uQ2, aQ2;
            DTFE( &particlesCopy, samplingCoordinates, shiftedOptions, &uQ2, &aQ2 );

            // second-pass density, matched to whichever field the first pass used
            vector<Real> &density2 = !aQ2.density.empty() ? aQ2.density : uQ2.density;

            // cell size per axis, needed for the half-cell phase shift in Fourier space
            Real dx[NO_DIM];
            for (int d = 0; d < NO_DIM; ++d)
                dx[d] = (userOptions.region[2*d+1] - userOptions.region[2*d]) / nGrid[d];

            MESSAGE::Message message( userOptions.verboseLevel );
            message << "\nApplying interlacing (Fourier-space averaging) ... " << MESSAGE::Flush;
            applyInterlacing( density1, density2, nGrid, dx );
            message << "Done.\n" << MESSAGE::Flush;

            // write the interlaced density back into whichever field held the first pass
            if ( !aQuantities.density.empty() )
                aQuantities.density = density1;
            else
                uQuantities.density = density1;
        }
    }
    else
    {
        DTFE( &particles, samplingCoordinates, userOptions, &uQuantities, &aQuantities );  // clears 'particles'
    }



    int exitStatus = userOptions.psStackStatus;
    if ( userOptions.psStackFile.empty() )   // ('--ps-stack' has written its slices)
    {
        phase << MESSAGE::banner("WRITING OUTPUT") << MESSAGE::Flush;
        runProgressPhase( "writing" );
        // every file goes to '<file>.part.<pid>' (or the rescue folder) and the set is renamed into place only
        // after the last one is written: a kill here leaves the previous set intact (output_staging.h)
        if ( not userOptions.outputsWritten )   // (some runs write their own as they go: output_planes.h)
        {
            outputStageBegin( userOptions.outputFilename );
            writeOutputData( uQuantities, aQuantities, userOptions );
        }
        else psPointEvalWriteOutputs( userOptions );
        writeExtent( userOptions );
        exitStatus = outputStageCommit();   // 3: the outputs are in the rescue folder
        if ( std::string const copies = gridCopies::place( exitStatus == 0 ); not copies.empty() )
            MESSAGE::Message( MESSAGE::brief( userOptions.verboseLevel ) ) << copies << "\n" << MESSAGE::Flush;
        if ( exitStatus == 0 )
        {
            outputStageCleanStale( userOptions.outputFilename );   // (what a killed run had made whole of these: its sweep of the cell centres)
            dropExtent( userOptions );
            runProgressFinish();
        }
        else runProgressPhase( "rescued" );      // (its sidecar stays)
    }
    else runProgressFinish();


    // report peak RSS (to tune --max-concurrent / --partition to fit RAM) and total wall time
    if ( userOptions.verboseLevel >= 1 )
    {
        double const wallSec = std::chrono::duration<double>( std::chrono::steady_clock::now() - wallStart ).count();
        MESSAGE::Message( MESSAGE::brief( userOptions.verboseLevel ) ) << MESSAGE::banner("SUMMARY");
        MESSAGE::Message whole( userOptions.verboseLevel ), shorter( MESSAGE::shortOnly( userOptions.verboseLevel ) );
        if ( std::string const files = outputStageWritten( userOptions.outputFilename ); not files.empty() )
            std::cout << MESSAGE::cYellowD() << "   files written     : " << MESSAGE::cReset() << files << "\n";
        std::cout << MESSAGE::cYellowD() << "   engine            : " << MESSAGE::cReset() << engineNote::engine() << "\n"
                  << MESSAGE::cYellowD() << "   machine           : " << MESSAGE::cReset()
                  << engineNote::machine( dtfeHardwareThreads(), autoTunePhysicalRAM() ) << "\n" << std::flush;
        if ( std::string const &split = engineNote::notes().split; not split.empty() )       // (the short log has it at the top)
            whole << MESSAGE::cYellowD() << "   partitions        : " << MESSAGE::cReset() << split << "\n" << MESSAGE::Flush;

        // ru_maxrss units differ by platform (bytes on macOS, kilobytes on Linux); convert to GB accordingly
        struct rusage ru;
        if ( getrusage( RUSAGE_SELF, &ru ) == 0 )
        {
#ifdef __APPLE__
            double const peakGB = double(ru.ru_maxrss) / gb::kMemory;  // ru_maxrss is BYTES on macOS
#else
            double const peakGB = double(ru.ru_maxrss) / (1024.0*1024.0);          // ru_maxrss is KILOBYTES on Linux
#endif
            // (the short log names the auto-tuner's figure here, the whole one in the line of its own below)
            char planned[48] = "";
            if ( runProgressPredicted() > 0. )
                std::snprintf( planned, sizeof planned, ", %.2f GB planned", runProgressPredicted()/gb::kMemory );
            std::cout << MESSAGE::cYellowD() << "   peak memory (RSS) : " << MESSAGE::cReset()
                      << MESSAGE::cMagenta() << std::setprecision(4) << peakGB << " GB" << MESSAGE::cReset();
            shorter << planned << MESSAGE::Flush;
            std::cout << "\n" << std::flush;
        }
        // the auto-tuner's predicted peak against the measured one: a model that drifts low shows up in every runlog
        // instead of only when someone reads two logs side by side (run_progress.h)
        double const predicted = runProgressPredicted();
        double maxRss = -1.;
        double const measured = runProgressPeak( &maxRss );
        if ( predicted > 0. and measured > 0. )
        {
            char line[256];
            std::snprintf( line, sizeof(line), "%.2f GB predicted (auto-tune) vs %.2f GB measured (%s; max RSS %.2f GB): "
                           "%+.2f GB, %+.0f%%", predicted/gb::kMemory, measured/gb::kMemory,
#ifdef __APPLE__
                           "peak footprint",
#else
                           "max RSS",
#endif
                           maxRss/gb::kMemory, (measured - predicted)/gb::kMemory, 100.*(measured - predicted)/predicted );
            whole << MESSAGE::cYellowD() << "   memory model      : " << MESSAGE::cReset() << line << "\n" << MESSAGE::Flush;
            // --scratch-dir: both plans book a partition's blocks of the threshold or more as memory, though they are
            // scratch files, and leave the full grids out (auto_tune.cc): the footprint counts neither file, the max
            // RSS their resident pages
            if ( double const thr = userOptions.scratchThresholdBytes(); thr > 0. )
                whole << "                       (--scratch-dir: the partitions' blocks of " << thr/1.e9
                          << " GB or more are in the prediction but in scratch files, which the "
#ifdef __APPLE__
                          << "footprint leaves out; the full grids are in neither"
#else
                          << "max RSS counts while their pages are resident, as it does the full grids, which the "
                             "prediction leaves out"
#endif
                          << ")\n" << MESSAGE::Flush;
        }
        // ... and the peak when the post-processing began: equal to the run's peak when the partition loop set it,
        // or the start-up before it (the full grids' sizing: their zero fill under --scratch-dir, run_progress.h)
        if ( double const loopPeak = runProgressLoopPeak(); loopPeak > 0. and measured > 0. )
        {
            double const startPeak = runProgressStartPeak(), preGrids = runProgressPreGridsPeak();
            char const *who = loopPeak < measured ? "the post-processing raised it"
                            : ( preGrids > 0. and preGrids >= measured ) ? "set before the partition loop, before its "
                                                                           "grids were sized"
                            : ( startPeak > 0. and startPeak >= measured ) ? "set before the partition loop: the full "
                                                                             "grids' sizing"
                            : "the loop set the run's peak";
            char peak[32];
            std::snprintf( peak, sizeof peak, "%.2f", loopPeak/gb::kMemory );
            whole << MESSAGE::cYellowD() << "   before post-proc  : " << MESSAGE::cReset() << peak << " GB peak (" << who << ")\n" << MESSAGE::Flush;
        }
        std::cout << MESSAGE::cYellowD() << "   total wall time   : " << MESSAGE::cReset()
                  << MESSAGE::cGreen() << MESSAGE::formatDuration(wallSec) << MESSAGE::cReset() << "\n"
                  << MESSAGE::cCyan() << MESSAGE::hrule() << MESSAGE::cReset() << "\n" << std::flush;
    }
    // '--ps-cell-streams' could not write a spill file: the grids are written, the per-stream files are not
    if ( exitStatus == 0 and psCellStreams::state().failed ) return EXIT_FAILURE;
    return exitStatus;
}
#ifdef HDF5
catch ( H5::Exception const &e )
{
    throwError( "HDF5 failed while reading an input file (" + e.getFuncName() + ": " + e.getDetailMsg() + "): the file "
                "may be cut short or damaged (an interrupted download? fetch it again). HDF5's own messages above name "
                "the cause." );
    return EXIT_FAILURE;
}
#endif
