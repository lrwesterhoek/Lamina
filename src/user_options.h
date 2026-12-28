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


/* Declares the Field selector and the User_options class that hold every command-line/config program option. */


#ifndef USER_OPTIONS_HEADER
#define USER_OPTIONS_HEADER

#include <algorithm>
#include <memory>
#include <string>
#include <vector>
#include <cstdlib>
#include <ctime> 

#include <boost/program_options.hpp>
namespace po = boost::program_options;

#include "define.h"
#include "miscellaneous.h"
#include "box.h"
#include "message.h"
#include "run_mode.h"
#include "ps_lattice_sites.h"
class PSParticleStore;   // ps_particle_store.h
class StdParticleStore;  // std_particle_store.h

// 'list:', sorted and without repeats; false for anything else than non-negative integers (an empty list is valid: no
// partition on the GPU)
inline bool psParseGpuList(std::string const &body, std::vector<int> &out)
{
    out.clear();
    size_t at = 0;
    while ( at < body.size() )
    {
        size_t const comma = body.find( ',', at );
        std::string const tok = body.substr( at, comma == std::string::npos ? std::string::npos : comma - at );
        if ( tok.empty() or tok.size() > 9 or tok.find_first_not_of( "0123456789" ) != std::string::npos ) return false;
        out.push_back( std::atoi( tok.c_str() ) );
        if ( comma == std::string::npos ) break;
        at = comma + 1;
        if ( at == body.size() ) return false;   // (a trailing comma)
    }
    std::sort( out.begin(), out.end() );
    out.erase( std::unique( out.begin(), out.end() ), out.end() );
    return true;
}
#include "fixed_units.h"
struct Field
{
    bool triangulation;
    bool density;
    bool velocity;
    bool velocity_gradient;
    bool velocity_divergence;
    bool velocity_shear;
    bool velocity_vorticity;
    bool velocity_std;
    bool velocity_dispersion;   // PS-DTFE: multi-stream velocity dispersion tensor (trace + full sigma_ij)
    bool scalar;
    bool scalar_gradient;
    // the exact cell averages of the momentum (rho/rho_bar) v and of the density gradient grad(rho/rho_bar), '_a' only:
    // 'momentum_a', 'densityGradient_a' (3D, the exact CPU deposit; field_table.h "momentum", "density_gradient")
    bool momentum;
    bool density_gradient;
    // PS-DTFE's DENSITY-WEIGHTED velocity and its derivatives, '_a' only (3D, the exact CPU deposit; field_table.h
    // "velocity_rho" ...): the streams weighted by their density, sum_s rho_s v_s / sum_s rho_s (Hahn, Angulo & Abel
    // 2015), where 'velocity_a' weights them equally. The velocity is the cell's momentum over its mass; the
    // divergence, shear and vorticity come from the face sums of the momentum and the density ('--face-gradient'):
    // the face-averaged density-weighted velocity's difference across the cell, as the mean flow's from its own face sums.
    // 'velocityRho_a', 'divergenceRho_a', 'shearRho_a', 'vorticityRho_a'
    bool velocity_rho;
    bool divergence_rho;
    bool shear_rho;
    bool vorticity_rho;

    Field()
    { triangulation = false; density = false; velocity = false; velocity_gradient = false; velocity_divergence = false; velocity_shear = false; velocity_vorticity = false; velocity_std = false; velocity_dispersion = false; scalar = false; scalar_gradient = false; momentum = false; density_gradient = false;
      velocity_rho = false; divergence_rho = false; shear_rho = false; vorticity_rho = false; }

    // Enables the field whose name matches 'choice'; returns false if 'choice' is none of the given names.
    bool updateChoices(std::string choice,
                       std::string str_triang, std::string str_den, std::string str_vel, std::string str_grad, std::string str_div, std::string str_shear, std::string str_vort, std::string str_velstd, std::string str_scalar, std::string str_scalarGrad, std::string str_veldisp="")
    {
        if ( choice.compare(str_triang)==0 ) triangulation = true;
        else if ( choice.compare(str_den)==0 ) density = true;
        else if ( choice.compare(str_vel)==0 ) velocity = true;
        else if ( choice.compare(str_grad)==0 ) velocity_gradient = true;
        else if ( choice.compare(str_div)==0 ) velocity_divergence = true;
        else if ( choice.compare(str_shear)==0 ) velocity_shear = true;
        else if ( choice.compare(str_vort)==0 ) velocity_vorticity = true;
        else if ( choice.compare(str_velstd)==0 ) velocity_std = true;
        else if ( not str_veldisp.empty() and choice.compare(str_veldisp)==0 ) velocity_dispersion = true;
        else if ( choice.compare(str_scalar)==0 ) scalar = true;
        else if ( choice.compare(str_scalarGrad)==0 ) scalar_gradient = true;
        else return false;
        return true;
    }
    // the '_a' words of the exact extras (they have no unaveraged form): the two of both binaries, and PS-DTFE's
    // density-weighted velocity and derivatives
    bool updateExactExtras(std::string const &choice)
    {
        if ( choice == "momentum_a" ) momentum = true;
        else if ( choice == "densityGradient_a" ) density_gradient = true;
        else if ( choice == "velocityRho_a" ) velocity_rho = true;
        else if ( choice == "divergenceRho_a" ) divergence_rho = true;
        else if ( choice == "shearRho_a" ) shear_rho = true;
        else if ( choice == "vorticityRho_a" ) vorticity_rho = true;
        else return false;
        return true;
    }
    // the density-weighted fields; those of them made from the face sums (the derivatives)
    bool selectedDensityWeighted() const { return velocity_rho or divergence_rho or shear_rho or vorticity_rho; }
    bool selectedDensityWeightedDerivatives() const { return divergence_rho or shear_rho or vorticity_rho; }
    void deselectDensityWeighted() { velocity_rho = divergence_rho = shear_rho = vorticity_rho = false; }
    bool selectedExactExtras() const { return momentum or density_gradient or selectedDensityWeighted(); }
    // the '--field' words of the selected exact extras, quoted and joined ("'momentum_a' and 'densityGradient_a'")
    std::string exactExtrasWords() const
    {
        std::string out;
        char const *names[6] = { "momentum_a", "densityGradient_a", "velocityRho_a", "divergenceRho_a", "shearRho_a",
                                 "vorticityRho_a" };
        bool const on[6] = { momentum, density_gradient, velocity_rho, divergence_rho, shear_rho, vorticity_rho };
        int n = 0, total = 0;
        for (bool const b : on) total += b ? 1 : 0;
        for (int k = 0; k < 6; ++k)
        {
            if ( not on[k] ) continue;
            ++n;
            if ( n > 1 ) out += n == total ? " and " : ", ";
            out += std::string( "'" ) + names[k] + "'";
        }
        return out;
    }

    // True if any field at all is selected.
    bool selected()
    { return ( density or velocity or velocity_gradient or velocity_divergence or velocity_shear or velocity_vorticity or velocity_std or velocity_dispersion or scalar or scalar_gradient or momentum or density_gradient or selectedDensityWeighted() ); }

    // True if any field derived from the velocity gradient (divergence/shear/vorticity) is selected.
    bool selectedVelocityDerivatives()
    { return ( velocity_divergence or velocity_shear or velocity_vorticity ); }
    void deselectVelocityDerivatives()
    { velocity_divergence = false; velocity_shear = false; velocity_vorticity = false; }
    // True if any velocity-related field is selected.
    bool selectedVelocity()
    { return ( velocity or velocity_gradient or velocity_divergence or velocity_shear or velocity_vorticity or velocity_std or velocity_dispersion or momentum or selectedDensityWeighted() ); }
    void deselectVelocity()
    { velocity = false; velocity_gradient = false; velocity_divergence = false; velocity_shear = false; velocity_vorticity = false; velocity_std = false; velocity_dispersion = false; momentum = false; deselectDensityWeighted(); }

    // True if any scalar-related field is selected.
    bool selectedScalar()
    { return ( scalar or scalar_gradient ); }
    void deselectScalar()
    { scalar = false; scalar_gradient = false; }
};


// All user-specified program options plus a few values derived at runtime.
struct User_options
{
    std::string inputFilename; // input particle positions file
    std::string outputFilename;// output file/files (root) name
#ifdef PHASE_SPACE
    std::string lagrangianInputFilename; // file with Lagrangian (initial condition) positions for PS-DTFE
#endif
    std::string tessellationCacheDir;    // --tessellation-cache: directory of the reusable on-disk tessellation (empty = off); both binaries use it (CGAL_triangulation/tessellation_cache.h)


    std::vector<size_t> gridSize;// grid size along each direction
    // the grid the output files hold: the --grid-window cells (PS-DTFE), the --partition-index partition's (standard DTFE)
    // or the full grid, and its box
    void   outputGridSize(size_t out[NO_DIM]) const;
    void   outputBox(Box &out) const;
    size_t partLo[NO_DIM], partDims[NO_DIM];   // --partition-index: the partition's cells in the full grid ('region' is their box); 0 cells: no such run
    // --grid-window x0 x1 y0 y1 z0 z1 (output coordinates, Mpc; PS-DTFE only, the standard binary refuses it but carries the
    // members so the writers compile once): deposit, allocate and write ONLY the cells of the full '--grid' in this box. The
    // tessellation and normalization are the full run's, so a window run equals the full run's window cells (bit for bit for
    // the sampled deposit, to float rounding for the exact one). For a fine look at a region of a periodic box (the launcher's zoom).
    bool   psWindowOn;
    std::vector<Real> psWindow;        // the box as given
    size_t psWindowLo[NO_DIM];         // its cell range in the full grid, set by computePsWindow() once the box is final
    size_t psWindowDims[NO_DIM];
    void   computePsWindow();          // from psWindow, the grid box (region/boxCoordinates) and gridSize
    // A partition's crop of the window (ps_partitioned_run.cc, from its occupancy map: psOccupancyWindowCrop): its sub-grid
    // is this box of the full grid, inside the window (it may wrap a periodic axis), in place of the whole window. Off: the
    // window. Set on a partition's own options only; the run's window (psWindowLo/Dims) is unchanged.
    bool   psWindowCropOn;
    size_t psWindowCropLo[NO_DIM];
    size_t psWindowCropDims[NO_DIM];
    // ... and when the partition had no occupancy map to crop by (the run that builds its cache, or one without
    // '--tessellation-cache'): the map its tessellation makes once built gives the crop (psOccupancyAfterBuild)
    bool   psWindowCropLate = false;
    // (both binaries compile the setup that reads them; only PS-DTFE sets them)
    // ps_globals_record.h: a --grid-window run that started WITHOUT reading its particles (their globals come
    // from the record in the tessellation cache); they are read late if a needed partition is not cached
    std::string psGlobalsKey;           // its key, computed in main() BEFORE the input is read (the box as given)
    bool   psParticlesDeferred = false;
    size_t psPresetN = 0;               // the recorded particle count (padding, auto-tune)
    double psSiteBytes = 24.;           // a lattice run's particles straight on their sites: bytes a site (ps_lattice_plan.h)
    double psReadPeak = 0.;             // ... and the bytes the smooth sheet's solver takes at its peak, the sites with it
    Box    psPresetLagBox;              // the recorded bounding box of the initial positions
    // ps_lattice_cache.h: a '--ps-elements' run whose placed lattice is in the tessellation cache (main() checked its
    // header): the lattice run reads the sites' displacements and velocities from this file instead of particles
    std::string psLatticeCacheFile;
    // ps_lattice_sites.h: the particles of a '--ps-elements --ps-lattice-ids' run, read straight onto their sites by
    // main(); the lattice run takes them from here (null: the particle list or the cache file holds them)
    std::shared_ptr<PSLatticeSites> psLatticeSites;
    bool   psAverageDensityFromParticles = false;   // set when the run computed the mean density from its particles
    // ps_particle_store.h: '--particle-store <auto|off|DIR>', and the store of a run that keeps its particles on disk (null:
    // the particle list, or the record or cache above)
    std::string psParticleStoreMode = "auto";
    std::shared_ptr<PSParticleStore> psParticleStore;
    std::shared_ptr<StdParticleStore> stdParticleStore;   // ... and standard DTFE's, for its sweep of the box
    bool   psParticlesOnDisk = false;   // the run has (or for '--auto-tune-report' would have) the store
    bool   psStoreNoRoom = false;       // '--particle-store auto' wanted the store and no folder had room: not asked again
    bool   tunePlanOnly = false;        // the tuner plans on these options and nothing runs (psInMemoryPlan's copy, '--auto-tune-plan')
    bool   tunePlanSample = false;      // ... with a sample of the particles, not all of them
    Box    psBoxAsGiven;                // the box as main() found it before any read: a late read starts from it
    bool   periodic;      // true if the particle data is in a periodic box
    bool   periodicInput; // the user's '--periodic' as given, never reset by the partition/padding code (which turns 'periodic' off once the copies exist); the tessellation cache keys on it
    Box    boxCoordinates;// coordinates of the full particle data box
    bool   userGivenBoxCoordinates;// true if the user supplied the box coordinates
    int    inputFileType;   // input file type
    std::vector<int>   readParticleData;       // which particle properties to read
    std::vector<int>   readParticleSpecies;    // which particle species to read
    int    outputFileType;  // output file type


    Field  uField;        // unaveraged field: interpolated at the sampling points
    Field  aField;        // averaged field: volume average over the grid cell
    
    
    bool   partitionOn;   // true if the data IS split into several partitions (user- or auto-selected)
    bool   partitionGiven;  // true if the user passed '--partition' at all, including '1 1 1' (ONE triangulation; partitionOn stays false): keeps the auto-tuner from choosing a split
    std::vector<size_t> partition;// grid along which to split the particle data so the Delaunay triangulation runs on parts (time/memory)
    // The run's GRID FRAME, the same in every partition and thread sub-domain: the full grid's size, this sub-grid's origin in
    // it and the grid box in double. Set by copySubgridInformation() the first time it splits the grid; empty in a run that
    // never splits, where gridSize/boxCoordinates are the frame (gridFrame() reads either way). The exact-average deposits
    // form their geometry in this frame (averaged_interpolation_1.cc GridFrame), so a tetrahedron's shares do not depend on the split.
    std::vector<size_t> fullGridSize;
    std::vector<long>   fullGridOffset;
    std::vector<double> fullGridBox;   // xMin, xMax, yMin, yMax, ...
    inline void gridFrame(double origin[], double dxGlobal[], long offset[]) const
    {
        bool const split = fullGridSize.size() == size_t(NO_DIM);
        for (int d = 0; d < NO_DIM; ++d)
        {
            double const lo = split ? fullGridBox[2*d] : double( boxCoordinates.coords[2*d] );
            double const hi = split ? fullGridBox[2*d+1] : double( boxCoordinates.coords[2*d+1] );
            origin[d]   = lo;
            dxGlobal[d] = ( hi - lo ) / double( split ? fullGridSize[d] : gridSize[d] );
            offset[d]   = split ? fullGridOffset[d] : 0;
        }
    }
    // The run-wide fixed-point units (fixed_units.h RunUnits): one per accumulator for the whole run, set by DTFE_setup
    // (runUnitsSetup) before any split and carried by every copy of the options. Standard DTFE only (PS-DTFE sets none).
    RunUnits runUnits;
    int    partNo;        // which partition the program should output (index in 'fileGrid')
    int    maxConcurrent; // cap on concurrently-built Delaunay triangulations (peak RAM ~ concurrency x per-triangulation); 0 = all threads. PS-DTFE: concurrent Lagrangian partitions; standard: spatial sub-triangulations
    bool   psParallelTriangulation;    // the default insert rule (--sequential-triangulation clears it, --parallel-triangulation sets parallelTriangulationForced; LAMINA_TRIANGULATION_THREADS): CGAL's TBB insert for tessellations of at least parallelInsertMinPoints; vertex and cell order then differ run to run (sums differ at rounding)
    static constexpr long parallelInsertMinPoints = 1000000L;   // the default rule's size threshold: a tessellation of at least this many points inserts in parallel where more than one core is free (triangulation.cpp, auto_tune.cc)
    bool   parallelTriangulationForced; // --parallel-triangulation: the parallel insert for every tessellation, whatever its size (the default rule has the threshold)
    bool   sequentialTriangulation;    // --sequential-triangulation: the sequential insert (bit-reproducible run to run) for every tessellation
    bool   listOutputs;     // --list-outputs: print the files this run would write ('OUTPUT-PLAN' lines, output_plan.h) and
                            // exit before reading anything (the drivers' disk check)
    bool   autoTuneReport;  // --auto-tune-report: print the auto-tuner's decision and predicted peak memory as ONE machine-readable line after loading the input, then exit (the GUI's memory check)
    bool   planFromHeader = false; // --auto-tune-plan: ... planned from the input's header alone, no particle read (tunePlanOnly, psPresetN)
    bool   maxConcurrentOn; // true if the user gave --max-concurrent explicitly (0 is both the default and a legal value, so presence must be tracked separately for the auto-tuner)
    // the run mode (run_mode.h; resolveRunMode, applyRunMode): how hard the run may lean on the machine, both binaries
    RunMode runMode;               // --run-mode gentle|balanced|performance, else LAMINA_RUN_MODE, else the binaries' default: performance inside a batch job (SLURM_JOB_ID or PBS_JOBID set), else balanced
    std::string runModeSource;     // why the mode is what it is, e.g. '--run-mode gentle from LAMINA_RUN_MODE=GENTLE' (the run log's 'run mode' line)
    int    coreBudget;             // the threads the mode allows (applyRunMode; runModeState().coreBudget): N0, the OpenMP default at start-up, or the mode's share of it; 0 before applyRunMode
    int    coreBudgetOwn;          // coreBudget before a '--max-concurrent' raise (applyRunMode): the threads '--gpu-share mixed' counts outside performance, so no '--max-concurrent' moves its share; 0 before applyRunMode
    std::string coreBudgetNote;    // why the budget is not the mode's own: 'kept: OMP_NUM_THREADS=<v> was given' or 'raised: --max-concurrent <k> was given'; empty otherwise
    std::string priorityNote;      // gentle on Linux: 'nice 10', 'nice <n> kept' or 'priority unchanged (setpriority: <why>)'; empty otherwise
    long   psGpuShareSpec;         // PS-DTFE --gpu-share: -1 = auto (the run mode's share; the default), -2 = mixed (auto's model in every run mode), else per mille 0..1000 (1000 = every partition on the GPU)
    std::string psGpuShareText;    // --gpu-share's value as typed ('0.6', 'auto', 'mixed'; 'auto' without the option), for the run log
    long   psGpuShareMille;        // the RESOLVED share, per mille (DTFE.cpp psResolveGpuShare, before the auto-tuner): the partitions of a partitioned '--gpu' exact run that deposit on the GPU, the others on the CPU
    std::string psGpuShareSource;  // why the share is what it is (psResolveGpuShare): '--gpu-share 0.6', '--gpu-share auto: ...', '--gpu-share mixed: ...', '--resume: the checkpoint's'
    bool   psGpuLive;              // --gpu-share live (resolved): the partition loop gives a partition the GPU while fewer than LAMINA_GPU_SLOTS (2) are on it, else the CPU -- timing decides, so a rerun's grids differ at float rounding; psGpuShareMille then holds the mixed model's share, which the plan books
    bool   psGpuListSet;           // --gpu-share list:I,J,... (resolved): exactly the partitions in psGpuList deposit on the GPU (a live run prints the list that replays it); psGpuShareMille as for live
    std::vector<int> psGpuList;    // ... those partition indices, sorted, without repeats
    
    
    bool   paddingOn;     // true if a padding value is set
    bool   paddingMpcOn;  // true if the padding is in Mpc, not relative to box length
    Real   paddingParticles;// number of particles to use for padding when partitioning
    Box    paddingLength; // padding length (Mpc or relative box length) per direction, both edges
    bool   testPaddedBoundaries; // insert dummy boundary points to check the padding fully covers the region of interest
    
    
    bool   regionOn;      // true if computing only in a user-defined region of the box
    bool   regionMpcOn;   // true if region coordinates are in Mpc, not a fraction of box length
    Box    region;        // coordinates of the user-defined region
    
    
    // averaging computation
    int    method;        // volume-averaging method (standard DTFE --average-method; 1 in PS-DTFE)
    int    noPoints;      // sample points per grid cell for the average
    bool   noPointsOn;    // true if the user specified the number of sampling points
    bool   useMetal;      // standard DTFE: run the method-1 '_a' interpolation on the GPU; needs a Metal build (else an asked GPU falls back to the CPU loop with a warning). Set by checkGpuOptions: --gpu, LAMINA_GPU, else the program's pick
    std::string deviceSource; // why the device is what it is (checkGpuOptions): '--gpu' or 'LAMINA_GPU=<value>' when asked, empty where the program picked (and for a library caller that skips readOptions)
    bool   gpuPicked;     // the PROGRAM picked the GPU (nothing asked, LAMINA_GPU not given): it meets no warning of an asked GPU; updateEntries turns it off where user-given sampling points take method 2
    std::string deviceLine;   // the run log's device line after its label (checkGpuOptions): the device and why, on the GPU and on the CPU alike
    // the request a warning of an asked GPU names where it named '--gpu': deviceSource ('--gpu' for a library caller that set the member itself)
    std::string gpuRequest() const { return this->deviceSource.empty() ? std::string( "--gpu" ) : this->deviceSource; }
    bool   exactAverage;  // standard DTFE, the RESOLVED '_a' average (resolveAverageMode: --exact, the default, or --sampled): true = exact cell-tetrahedron integration (CPU r3d; GPU metal/exact_clip.metal.inc). False in the constructor: a library caller that skips readOptions keeps the sampled average
    bool   exactFlag;     // scratch for the --exact switch (both binaries): resolveAverageMode folds it into exactAverage / psExactDeposit
    bool   sampledFlag;   // scratch for the --sampled switch (both binaries), folded likewise
    std::string averageModeSource; // why the run averages as it does (resolveAverageMode): '--exact, the default', '--sampled', ... (the run log's 'volume averaging' / 'grid deposit' line); empty where no such line is printed
    bool   faceGradient;  // --face-gradient: the velocity gradient and its derived fields
                          // from EXACT FACE integrals of the interpolant (Gauss), averaged_interpolation_1.cc
                          // avg1FacePass; both binaries' default where it applies (checkGpuOptions), PS-DTFE's
                          // face sums in ps_interpolation.cc
    bool   perTetGradient;// --per-tet-gradient (both binaries): keep the deposit's per-tetrahedron gradient
                          // (PS-DTFE: the stream average of each stream's own) where the face gradient is the default;
                          // LAMINA_FACE_GRADIENT=0 does the same, =1 asks for the face gradient
    std::string faceGradientSource; // why the velocity gradient takes its route (checkGpuOptions): '--face-gradient',
                          // '--per-tet-gradient', 'LAMINA_FACE_GRADIENT=0' or '=1', 'the default where it applies', or
                          // what keeps the default off (faceGradientBlocker) -- the reason the run log's 'velocity
                          // gradient' line gives
    bool   psNoMassFlux = false;      // --ps-no-mass-flux (PS-DTFE face gradient): no momentum face sums, no '.a_massFluxDiv'
    bool   psNoDiagnostics = false;   // --ps-no-diagnostics: no '.hidden_streams' / '.tetTouch' grids, no '.caustic' file
    bool   psPointValues = false;     // --point-values: the plain fields hold each cell centre's own values (dtfe/ps_grid_sweep.cc, point_raster.h)
    bool   psGridSweep = false;       // DTFE(): this run goes in one sweep of the box, not in partitions (dtfe/ps_grid_sweep.cc)
    bool   psMap = false;             // --ps-map: the exact density and streams from the tetrahedra's edges (map_sweep.h)
    bool   psTetTouch = false;        // --ps-tet-touch: '.tetTouch' in a whole-box run too (psTetTouchOut)
    // '.tetTouch', the exact deposit's count of the tetrahedra touching each cell (a geometric diagnostic): a --grid-window
    // run writes it unless --ps-no-diagnostics, a whole-box run only with --ps-tet-touch (4 B per cell less at a whole-box
    // run's peak, and 4.3 GB less on disk per 1024^3 output). The exact deposit's own switch is the caller's to check.
    bool   psTetTouchOut() const { return not psNoDiagnostics and ( psTetTouch or psWindowOn ); }
    bool   psNoStreamAverage = false; // --ps-no-stream-average (PS-DTFE face gradient): no per-tetrahedron gradient deposit,
                          // so no '.a_velDivStreams' and no '.a_vel*Streams' twins; an axis whose faces are not both covered
                          // keeps a zero gradient (in a periodic box every face is covered)
    unsigned psStreamTwinsAllowed = 15u; // --ps-stream-twins (PS-DTFE face gradient): the stream-average twins that may
                          // be written, bit 0 gradient, 1 shear, 2 vorticity (as below), 3 the divergence's
                          // '.a_velDivStreams'; default all, 'none' 0
    unsigned psStreamsTwins = 0u; // PS-DTFE face gradient: the regular part's twins the
                          // writer asks for, bit 0 'gradient_a', 1 'shear_a', 2 'vorticity_a'; set by DTFE_setup
                          // from the user's '_a' fields and psStreamTwinsAllowed (Quantities::psFaceGradientBegin)
    bool   gpuAlias;      // scratch for the backend-neutral --gpu switch (both binaries); read by checkGpuOptions, where it asks for the GPU before LAMINA_GPU and the program's pick
    bool   exactExtrasCpuOnly = false;   // '--exact-extras-cpu-only' (both binaries): a GPU deposit drops 'momentum_a' / 'densityGradient_a' (lamina run's MEAN_FIELD_EXTRA)
    // --sample-points point evaluation, BOTH binaries (see ps_point_eval.h): PS-DTFE reports
    // one stream per folded tetrahedron; the standard binary the Eulerian DTFE interpolant
    // (0/1 coverage). --ps-per-stream/--ps-per-stream-ids parse in both but are rejected in the
    // standard binary (there is no stream decomposition to write).
    std::string psSamplePointsFile;    // --sample-points: file with arbitrary Eulerian evaluation points (empty = mode off)
    bool   psServe;                    // --serve: keep the (single) tessellation in memory and answer point-evaluation batches over stdin/stdout (the dtfelib.Estimator protocol, ps_point_eval.cc) instead of writing grids
    bool   psPerStream;                // --ps-per-stream (PS-DTFE only): also write every stream's density+velocity per sample point (ragged layout)
    bool   psPerStreamIds;             // --ps-per-stream-ids (PS-DTFE only): also write each stream's identity = its 4 Lagrangian-vertex ParticleIDs, sorted (implies --ps-per-stream)
    bool   psPtsDenGrad;               // --pts-den-grad: also write the 'dtfe'-profile density gradient at each sample point (float64 x3; + ragged per-stream file with --ps-per-stream)
    bool   psPtsVelGrad;               // --pts-vel-grad: also write the mean velocity gradient at each sample point (float64 x9, [d*3+j] = dv_j/dx_d; PS-DTFE: the plain mean over the point's streams)
    bool   psPtsScalar;                // --pts-scalar: also interpolate the particles' scalar value (--scalar-dataset) per stream: '.pts_scalar' (the mean over the point's streams) + '.pts_stream_scalar' with --ps-per-stream
    bool   psPtsLagrangian;            // --ps-per-stream-lagrangian (PS-DTFE only): also write each stream's Lagrangian coordinate q(x) to '.pts_stream_lagpos' (float64 x3 per stream; implies --ps-per-stream)
    std::string scalarDataset;         // --scalar-dataset NAME: Gadget HDF5 input reads '/PartTypeN/NAME' (one raw value per particle) as the scalar field every estimator interpolates (empty = the reader's own scalar, if any)
    bool   psServeProgress;            // --serve-progress: plain stderr progress lines for the build and every request, whatever --verbose says (the launcher's progress bar)
    bool   psServeFlat;                // --flat-mesh: with '--serve --partition --tessellation-cache' (PS-DTFE), every partition answered from its flat mesh beside the cache ('<cache file>.flat', ps_flat_mesh.h), written first where missing
    int    serveResident;              // --serve-resident N: with '--serve --partition', how many partition tessellations stay in memory at once (the rest reload from '--tessellation-cache'); 0 = automatic
#ifdef PHASE_SPACE
    int    psAvgSubsamples; // PS-DTFE --subsamples: linear sub-sample count nSub for the sampled deposit's '_a' fields (nSub^NO_DIM per cell); 1 = one point per cell (the default). The exact deposit ignores it where it clips; an exact run without a count holds 3 here (user_options.cc kPsExactSliverSubsamples)
    bool   psUseMetal;      // PS-DTFE: run the grid deposit on the GPU; needs a Metal build (else an asked GPU falls back to the CPU deposit with a warning). Set by checkGpuOptions: --gpu, LAMINA_GPU, else the program's pick
    bool   psCausticCusps;      // --ps-caustic-cusps: also estimate the A3 (cusp) indicator, bit 7 of the caustic mask. Opt-in: it costs a neighbour gather per near-fold tetrahedron and has a measurable false-positive rate (ps_caustic_class.h)
    bool   psCaustics;                 // PS-DTFE --ps-caustics: record per cell whether tetrahedra of BOTH map orientations (sign of det(Ax), flips at each fold) overlap it; the 0/1 flag is written as '<output>.caustic' (CPU deposit in 2D and 3D, GPU deposit in 3D)
    Real   psAlphaShape;               // PS-DTFE --ps-alpha-shape <c>: a NON-periodic run keeps only tetrahedra whose Lagrangian circumradius is at most c mean particle spacings (alpha shape, not convex hull; default 3; 0 = the whole hull)
    Real   psLagPadding;               // PS-DTFE --ps-lagrangian-padding <k>: pad each Lagrangian partition by k mean particle spacings (and >= 4.2 alpha cuts) instead of the Eulerian --padding fraction; default 8, 0 = the Eulerian rule
    Real   psHaloRelease;              // PS-DTFE --ps-halo-release <D>: in the GRID deposit, a tetrahedron with stream density V_lag/V_eul above D is deposited monolithically at its Eulerian centroid cell, not rasterized over its bbox. 0 (default) = off; mass is conserved, point evaluation unaffected
    bool   psExactDeposit;             // PS-DTFE, the RESOLVED deposit (resolveAverageMode; --exact, the default for a run with an '_a' field, or --sampled). True = EXACT tetrahedron-cell intersection moments (r3d, Powell & Abel 2015; ps_clip2d.h in 2D; CPU, and GPU in 3D) in place of the nSub^3 sub-sampled deposit: the nSub->infinity limit
    bool   psVertexMass;               // PS-DTFE --ps-vertex-mass: per-tetrahedron mass = sum over its vertices of weight/degree (chart-independent) instead of rho_bar * V_lag; needed when --ps-lagrangian-input holds PERTURBED IC positions (e.g. TNG z=127)
    bool   psFlatTets;                 // PS-DTFE --ps-flat-tets: keep tetrahedra flatter than the degeneracy tolerance (ps_cell_filter.h psThickenFlat) instead of dropping them
    std::string psElements;            // PS-DTFE --ps-elements: "delaunay" (the tessellation, default), "quadratic", "cubic" or "lattice-linear" (dtfe/ps_lattice_run.cc), "smooth" (smooth_sheet.h)
    double psSmoothSites;              // --ps-smooth-sites: with "smooth", lattice sites a particle spacing along each axis (default 2)
    bool   psStartsAsGiven;            // --ps-starts-as-given: with "smooth", the initial conditions' first displacement is left in
    int    psSubdivide;                // --ps-subdivide m: straight sub-cubes per lattice spacing and axis of a lattice element (default 2; 0 = "smooth" chooses: ps_lattice_plan.h latticeCut)
    int    psFoldLevels;               // --ps-fold-levels L: halvings of a quadratic element's sub-cube that a fold crosses (default 0)
    bool   psLatticeIds;               // --ps-lattice-ids: with --ps-elements, Lagrangian positions = lattice sites from ParticleIDs (input_output.cc)
    std::string psLatticeTilesArg;     // --ps-lattice-tiles as given ('auto' or a number)
    int    psLatticeTiles;             // --ps-lattice-tiles T (0 = auto): with --ps-lattice-ids, IDs run tile by tile over T^3 tiles (N-GenIC/2LPTic with GlassTileFac T); 1 = plain order
    int    psCellStreams;              // --ps-cell-streams K: with lattice elements, each cell's streams (at most K) to .a_stream_n/.a_stream_rec (0 = off)
#endif
    bool   psAnnihilation = false;     // PS-DTFE --ps-annihilation: the annihilation signal in place of the fields (dtfe/ps_annihilation_run.cc)
    double psAnnihilationError = 0.03; // --ps-annihilation-error: a cell's relative accuracy
    double psAnnihilationCap = 1e5;    // --ps-annihilation-cap: the density a stream meets itself with at most, in mean densities (0: any)
    std::string psStackFile;           // PS-DTFE --ps-stack: the stack of the grid's planes to make in one sweep (dtfe/ps_stack_run.cc)
    int    psStackStatus = 0;          // ... and what became of it: the program's exit status
    std::vector<int> coarseCopies;     // --coarse-copies: cells a side of the coarse copies to make with the grids (grid_copies.h)
    std::string fastReadCopies;        // --fast-read-copies: 'main' (of the density and the velocity) or 'all' ("": none)
    double keepFreeGb = 0.;            // --keep-free-gb: no fast-read copies where they would leave less than this of the disk free
    bool   outputsAsMade = false;      // main: only the output files are wanted, so a run may write them as it makes them and return no grids
    bool   outputsWritten = false;     // ... and it did: the outputs are in their (staged) files, main only puts them in place
    bool   sweepOptions() const;       // standard DTFE: whether these options are ones for the sweep of the whole box (dtfe/std_sweep_run.cc)
    std::string gpuGivenUp;            // ... which goes before a GPU the program had picked: that GPU's device line, for when the sweep does not take the run
    bool   stdSweep = false;           // ... the run goes in one sweep, so nothing plans partitions
    Real   averageDensity;// density normalization (computed as the box average if not given)
    // The same mean density in double (total mass / box volume, from the particles or the globals record), -1 when only
    // averageDensity is known (given on the command line, or an older globals record): the PS-DTFE tetrahedron masses and
    // the rho/rho_bar conversion use rhoBar(), so a float-rounded rho_bar does not scale the whole grid by up to ~1e-7.
    double averageDensityExact = -1.;
    double rhoBar() const { return averageDensityExact > 0. ? averageDensityExact : double(averageDensity); }
    size_t randomSeed;    // random seed for the Monte Carlo interpolation
    
    
    
    // light cone computations
    std::vector<Real> originPosition;   // light cone origin
    bool              redshiftConeOn;   // true if interpolating to a light cone grid
    Box               redshiftCone;     // light cone grid bounds (r_min, r_max, theta_min, theta_max, psi_min, psi_max)
    
    
    // additional options
    std::string configFilename;// config file from which program options were read
    std::string scratchDir;    // --scratch-dir: back >=1 GB allocations (the full-grid accumulators) with mmap'ed files in this LOCAL directory instead of RAM; empty = off. See scratch_alloc.h
    double scratchThresholdBytes() const;   // ... its threshold: an allocation of at least this is a file (LAMINA_SCRATCH_MIN_GB, 1 GB); 0 = off
    bool   NGP;           // true if to use NGP grid interpolation instead of DTFE
    bool   CIC;           // true if to use CIC grid interpolation instead of DTFE
    bool   TSC;           // true if to use TSC grid interpolation instead of DTFE
    bool   PCS;           // true if to use PCS grid interpolation instead of DTFE
    bool   SPH;           // true if to use SPH grid interpolation instead of DTFE
    bool   Voronoi;       // --voronoi: each grid cell the Voronoi density of the particle nearest to its centre (standard DTFE)
    bool   interlace;     // true if to use interlacing to reduce aliasing in density field
    int    SPH_neighbors; // keep track of the number of neighbors used for the SPH grid interpolation
    Real   MpcValue;      // the value of 1Mpc in input units
    bool   extensive;     // true if scalar fields are extensive (else intensive); matters for TSC/SPH
    bool   approxPSD;     // compute approximate phase-space density f = rho * g (velocity-space DTFE)
    Real   hubbleParam;  // the header's Hubble parameter h (-1 = not read; recorded with the PS globals for a resume)
    Real   scaleFactor;  // the header's scale factor a ('Time'; -1 = not read; recorded likewise)
    int    verboseLevel;  // verbose level (see 'message.h')
    Real   randomSample;  // size of the random subsample if using only a subset of the data
    size_t poisson;       // if !=0, generate this many random particles instead of reading positions
    std::vector<std::string> additionalOptions; // extra options the user can pass to the code
    bool   transformToRedshiftSpaceOn;          // true if transforming position to redshift space
    std::vector<Real> transformToRedshiftSpace; // velocity coords for redshift-space transform (H=100 h km/s/Mpc)
    
    
    
    // set during runtime, not from the command line
#ifdef PHASE_SPACE
    Box    lagrangianRegion; // unpadded Lagrangian partition region (PS-DTFE cell ownership check)
    double psLagAlphaRadius; // the --ps-alpha-shape cut in Lagrangian length (c x mean spacing, set for non-periodic runs; 0 = no cut)
    bool   psTessellationPrebuilt;   // set by psInterpolatePrebuilt (triangulation.cpp): the partition look-ahead built the tessellation already, so DTFE_interpolation skips buildTessellation
    std::shared_ptr<struct PSFlatPartition> psFlat;   // PS-DTFE partition path: the partition without CGAL's structures (ps_flat_partition.h; psTessellationPrebuilt's part), null: none (internal)
    bool   psMayClearDT;     // set by the DTFE_interpolation overload that OWNS its triangulation: the last interpolateGrid_phaseSpace call may clear the DT right after its deposit. Never set when the caller keeps the triangulation (TRIANGULATION library API)
    bool   psSuppressGridStats; // PS-DTFE partition path: silence per-partition coverage/stream stats (each covers ~1/Npart of the grid); aggregate reported once after the loop
    bool   psCacheOnly = false;  // PS-DTFE partition path: the partition's particles were NOT selected because its cached tessellation's header matched: a load that then fails is an error, never an empty build (internal)
    bool   psUseSubgrid;        // PS-DTFE partition path: allocate only each partition's Eulerian bounding box, mapped back via addFromSubgrid -> lower peak memory
    double psPartitionBytes;    // PS-DTFE partition path: what ONE partition in flight adds (the tuner's lane perPartition + laneOnce + the GPU deposit's host snapshot once); the memory gate waits for this much free memory (0 = no gate)
    double psOnceBytes;         // PS-DTFE partition path: the part of psPartitionBytes one partition at a time holds (AutoTuneReport::onceBytes); the dynamic concurrency books it once, not per partition (0: a CPU run)
    int psInFlightCap;          // PS-DTFE partition path: the most partitions in flight the auto-tuner's lane share holds for; the dynamic concurrency stops there (0: no limit)
    bool   psOrderedMerge;      // PS-DTFE partition path: merge the partitions' grids in index order (bit-reproducible sums), THE DEFAULT (the STAGED ordered merge, dtfe/ps_partitioned_run.cc); '--ps-merge completion-order' adds in completion order (last-bit differences run to run)
    bool   psOrderedMergeFlag;  // the user gave --ps-merge index-order, or --resume (psOrderedMerge is then set too); unlike the speed split, such a run keeps the memory gate (DTFE.cpp)
    bool   psCompletionOrderMergeFlag; // --ps-merge completion-order: the partitions' grids are added as they finish (no staging, not bit-reproducible); --resume overrides it
    bool   psSpeedSplit;        // set by the auto-tuner: its SPEED split of a small set -- tiny uniform partitions, ordered merge, no memory gate
    bool   psNoOverlap;         // --no-overlap: no look-ahead tessellation of partition k+1 while partition k deposits on the GPU (DTFE.cpp)
    bool   psLookAheadOffBudget; // set by the auto-tuner: one partition plus the look-ahead's tessellation does not fit the memory budget, so this run has no look-ahead
    bool   psDynamicConcurrency;    // PS-DTFE: the auto-tuner chose the concurrency, so the partition loop may run more than its mc while the live memory holds them (DTFE.cpp, auto_tune.h PartitionMemoryGate)
    double psReserveEnd;        // ... what the run allocates after the loop (derived grids, finalized point outputs), bytes
    double psReserveRecords;    // ... the point stream records it writes as the partitions merge (budgeted), bytes
    double psReserveFirstMerge; // ... the deposit grids the first merge sizes (moment weights, face sums), bytes
    double psBudgetBytes;       // ... the auto-tuner's memory budget (0: none known)
    double psPlannedPeak = 0.;  // the auto-tuner's predicted peak, bytes (0: no plan)
    double psPlannedStreams = 0.;    // the streams a sample point was budgeted from all the particles, before they went to disk (0: not)
    double psFullGrids = 0., psLoopGrids = 0., psScratchLanes = 0.;   // AutoTuneReport's, for what the particle store leaves the run's other files
    double psParkRoom;          // what the memory budget leaves beside the predicted peak with every partition lane whole: the staged ordered merge parks finished partitions in RAM only within it and spills the rest (HUGE_VAL = no budget known)
    double psLookAheadRoom;     // what the memory budget leaves beside the grids, particles and ONE partition (budget - fixed - perPartition): the look-ahead runs only when it holds no more (HUGE_VAL = no budget known)
    bool   psDeferNormalization; // PS-DTFE partition path: keep fields as weighted moments (no per-partition normalize) so they sum linearly and normalize once afterwards
#endif
#ifndef PHASE_SPACE
    // the standard partition loop's LOOK-AHEAD (DTFE.cpp: PS-DTFE's look-ahead, for the standard loop)
    bool   stdTessellationPrebuilt; // set by dtfeInterpolatePrebuilt (triangulation.cpp): the look-ahead built this sub-domain's tessellation already, so DTFE_interpolation skips buildTessellation
    bool   stdNoOverlap;        // --no-overlap: no look-ahead tessellation of partition k+1 while partition k deposits on the GPU
    bool   stdLookAheadOffBudget; // set by the auto-tuner: the busiest partition plus the next one's tessellations do not fit the memory budget, so this run has no look-ahead
    double stdLookAheadCounted; // the auto-tuner's booked look-ahead: the build of the partition that needs the most (0 = no plan); the loop's free-memory check takes it, or its own uniform count without a plan
    double stdLookAheadRoom;    // what the memory budget leaves beside the grids, particles, the GPU snapshot and ONE partition (budget - fixed - gpuSnapshot - perPartition); HUGE_VAL = no budget known
#endif
    // both binaries (standard DTFE resumes its partition loop through the same partition_checkpoint.h)
    bool   psResume;            // --resume: continue a killed partitioned run from its checkpoint (partition_checkpoint.h); in PS-DTFE it turns psOrderedMerge + psOrderedMergeFlag on
    bool   psNoCheckpoint;      // no partition checkpoints: set under '--interlace', whose two passes would share one checkpoint and key; a copy of the options keeps it when main.cpp clears 'interlace' for the second pass
    Box    paddedBox;      // dimensions of the padded box
    std::vector<Real> fullBoxOffset; // full box left side per axis (redundant with 'boxCoordinates')
    std::vector<Real> fullBoxLength; // full box length per axis (redundant with 'boxCoordinates')

    bool   DTFE;           // true if DTFE interpolation method
    bool   userDefinedSampling; // true if the user supplied sampling coordinates
    int    noProcessors;   // number of threads running in parallel
    int    threadId;       // thread id for parallel processes
    Real   totalTime;      // total CPU time used by the program
    std::string programOptions; // all program options supplied by the user
    std::string fieldNames;     // the names given to '--field' (the default one without it), for the short log
    std::vector<std::string> commandTokens; // argv[1..] one token each, the short letters in their long names: the settings key of a partition checkpoint (partition_checkpoint.h)
    
    
    
    
    // function bodies are in "user_options.cc"
    User_options();
    void readOptions(int argc, char *argv[], bool getFileNames=true, bool showOptions=true );   // parse the command line/config, validate, and store the options
    void addOptions(po::options_description &allOptions,
                    po::options_description &visibleOptions,
                    po::positional_options_description &p); // register every program option with Boost.Program_options
    void helpInformation( po::options_description &visibleOptions, char *progName ); // print the detailed help and exit
    void shortHelp( char *progName ); // print the summary help and exit
    void printOptions(); // print the resolved configuration the run will use
    void printShortOptions(); // ... in a few lines, for the short log ('--verbose 1')
#ifdef PHASE_SPACE
    void sayInitialPositions(bool const inSnapshot) const; // where they come from, when a file for them is given
#endif
    std::string runModeLine() const; // its run mode line, which a run that changes the device prints again
    void updateFullBox(Box &newBox); // set 'boxCoordinates' and recompute 'fullBoxOffset'/'fullBoxLength'
    void updateEntries(size_t const noTotalParticles,
                       bool userSampling);   // after reading input: update paddedBox/fullBoxOffset/fullBoxLength and error-check members
    void updatePadding(size_t const noParticles); // resolve the padding length (from particle count or box-relative input)
    bool needsVelocities()   // whether an output takes the particles' velocities
    { return uField.selectedVelocity() or aField.selectedVelocity() or transformToRedshiftSpaceOn or psServe or not psSamplePointsFile.empty(); }

private:
    // the phases of readOptions(), in the order it calls them
    void parseOptions(int argc, char *argv[], po::options_description &allOptions,
                      po::positional_options_description &p, po::variables_map &vm,
                      MESSAGE::Message &showMessage); // the command line and the '--config' file into 'vm'
    void checkFileNameOptions(char *argv[], bool getFileNames, po::options_description &visibleOptions,
                              po::variables_map &vm, MESSAGE::Message &showMessage); // input/output file names, '--help'
    // (then a static check of user_options.cc: checkConflictingOptions)
    void readMainOptions(po::variables_map &vm);         // '--grid', '--box', '--input-format', '--periodic'
    void readFieldOptions(po::variables_map &vm);        // '--field'
    void readRegionOptions(po::variables_map &vm);       // '--grid-window', '--region', '--region-mpc'
    void resolveAverageMode(po::variables_map &vm);      // '--exact' / '--sampled': the '_a' average (exactAverage, psExactDeposit)
    void resolveRunMode(po::variables_map &vm);          // '--run-mode' / LAMINA_RUN_MODE (runMode) and PS-DTFE's '--gpu-share' as given
    void checkGpuOptions(po::variables_map &vm);         // the device ('--gpu', LAMINA_GPU, the pick), the triangulation's insert, the gradient route, '--exact'
    std::string faceGradientBlocker(po::variables_map const &vm) const;   // why the face gradient is not this run's
                                                                          // default route ("" where it is)
    bool gpuPathRuns(po::variables_map const &vm) const; // whether this run's grid work has a GPU path (the
                                                         // program's pick of the device, checkGpuOptions)
    void checkDirectoryOptions();                        // '--scratch-dir', '--particle-store', '--tessellation-cache'
    void checkPointEvalOptions(po::variables_map &vm);   // '--sample-points', '--serve' and their companions
    void checkPsDepositOptions(po::variables_map &vm);   // PS-DTFE only: caustics, alpha shape, deposit variants
    void readPartitionOptions(po::variables_map &vm);    // '--partition', '--partition-index', the merge order
    void readPaddingOptions(po::variables_map &vm);      // '--padding', '--padding-mpc', '--no-padding-test'
    void readAveragingOptions(po::variables_map &vm);    // '--average-method', '--subsamples', '--mean-density', '--seed'
    void checkExactExtras(po::variables_map &vm);        // 'momentum_a', 'densityGradient_a': where they can be made
    void applyZoomInput(po::variables_map &vm);          // a zoom's snapshot ('lamina zoom'): every particle type, volume masses
    void readRedshiftConeOptions(po::variables_map &vm); // '--redshift-cone', '--cone-origin'
    void readAdditionalOptions(po::variables_map &vm);   // the grid methods, '--interlace', units, '--redshiftSpace'
    void applyMethodFieldRules();                        // the field choice the build and the grid method allow
    void applyRunMode();                                 // the mode's levers: the thread budget, the GPU pace and item cap, gentle's nice (run_mode.h)
};





#endif


