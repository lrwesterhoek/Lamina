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

/* User_options implementation: defaults, command-line/config parsing, validation, and the run-configuration printout. */


#include <algorithm>
#include <fstream>
#include <sstream>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <cerrno>
#include "posix_compat.h"
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
#include "user_options.h"
#include "grid_copies.h"
#include "env_knobs.h"
#include "run_mode.h"
#ifdef HDF5
#include <hdf5.h>
#endif

using namespace std;

// The builds whose grid work has a GPU path: the guards the deposits compile their GPU code under
// (averaged_interpolation_1.cc DTFE_GPU_ACTIVE: standard DTFE's GPU macro, 3D, not MY_SCALAR; ps_interpolation.cc:
// PS-DTFE's GPU macro, 3D). The program's pick of the device (gpuPathRuns) and the header's device and GPU share
// lines read it, so a change of either guard belongs here too.
#if ( defined(PHASE_SPACE) && defined(PS_GPU) && NO_DIM==3 ) \
    || ( !defined(PHASE_SPACE) && defined(DTFE_GPU) && NO_DIM==3 && !defined(MY_SCALAR) )
#define GPU_PATH_BUILT
#endif


#ifndef INPUT_FILE_DEFAULT
#define INPUT_FILE_DEFAULT 101
#endif
#ifndef OUTPUT_FILE_DEFAULT
#define OUTPUT_FILE_DEFAULT 101
#endif
#ifndef MPC_UNIT
#define MPC_UNIT 1.
#endif

// Initializes every option to its default before the command line/config overrides it.
User_options::User_options()
{
    periodic = false;
    periodicInput = false;
    boxCoordinates.assign(0.);
    userGivenBoxCoordinates = false;
    inputFileType = INPUT_FILE_DEFAULT;     // default input file type (see Makefile)
    outputFileType = OUTPUT_FILE_DEFAULT;   // default output file type (see Makefile)
    readParticleData.assign( 10, 0 );
    readParticleSpecies.assign( 10, 0 );
    readParticleData[0] = 1; readParticleData[1] = 1; readParticleData[2] = 1;
    readParticleSpecies[1] = 1;

    regionOn = false;
    regionMpcOn = false;
    psWindowOn = false;
    for (int d = 0; d < NO_DIM; ++d) { psWindowLo[d] = 0; psWindowDims[d] = 0; partLo[d] = 0; partDims[d] = 0; }
    psWindowCropOn = false;
    for (int d = 0; d < NO_DIM; ++d) { psWindowCropLo[d] = 0; psWindowCropDims[d] = 0; }

    partitionOn = false;
    partitionGiven = false;
    partNo = -1;
    maxConcurrent = 0;    // 0 = build as many concurrent triangulations as threads (no memory cap)
    psParallelTriangulation = true;       // the parallel insert for tessellations of at least parallelInsertMinPoints (1e6) points where more than one core is free; --sequential-triangulation turns it off, --parallel-triangulation forces it
    parallelTriangulationForced = false;  // --parallel-triangulation
    sequentialTriangulation = false;
    autoTuneReport = false;
    listOutputs = false;
    maxConcurrentOn = false;  // when neither --partition nor --max-concurrent is given, the auto-tuner picks them (auto_tune.h)
    runMode = RunMode::Balanced;      // resolveRunMode: --run-mode, else LAMINA_RUN_MODE, else the binaries' default (balanced; performance inside a batch job)
    runModeSource = "";
    coreBudget = 0;           // set by applyRunMode (the mode's threads)
    coreBudgetOwn = 0;        // ... and before a '--max-concurrent' raise (autoTuneGpuShare's threads under 'mixed')
    coreBudgetNote = "";
    priorityNote = "";
    psGpuShareSpec = -1;      // --gpu-share (PS-DTFE): -1 = auto (the default), -2 = mixed, else per mille as given
    psGpuShareText = "auto";
    psGpuShareMille = 1000;   // resolved by DTFE.cpp psResolveGpuShare before the auto-tuner
    psGpuShareSource = "";
    psGpuLive = false;        // --gpu-share live / list:... (resolved by psResolveGpuShare)
    psGpuListSet = false;

    paddingOn = false;
    paddingMpcOn = false;
#ifdef PHASE_SPACE
    paddingParticles = Real(5.);      // PS-DTFE: 5 mean spacings (its periodic Lagrangian copies, the k-spacings rule of its partitions)
#else
    paddingParticles = Real(15.);     // standard DTFE: 15 mean spacings, complete in the emptiest voids at z = 0 (5 is not: the '--padding' help)
#endif
    testPaddedBoundaries = true;

    // density options
    method = 1;
    noPoints = 100;
    noPointsOn = false;
    useMetal = false;     // the CPU; checkGpuOptions resolves the device ('--gpu', LAMINA_GPU, the program's pick), so a library caller that skips readOptions keeps the CPU
    gpuAlias = false;
    deviceSource = "";
    gpuPicked = false;
    deviceLine = "";
    exactAverage = false; // standard DTFE: readOptions resolves the '_a' average (resolveAverageMode: exact by default); a library caller that skips readOptions keeps the sampled one
    exactFlag = false;    // --exact
    sampledFlag = false;  // --sampled
    averageModeSource = "";
    faceGradient = false; // the velocity gradient: the face gradient is both binaries' default where it applies
                          // (checkGpuOptions), unless --per-tet-gradient
    perTetGradient = false;
    faceGradientSource = "";
    psSamplePointsFile = "";          // point-evaluation mode off unless --sample-points is given (both binaries)
    psServe = false;                  // interactive point-evaluation server off unless --serve is given
    psPerStream = false;
    psPerStreamIds = false;
    psPtsDenGrad = false;
    psPtsVelGrad = false;
    psPtsScalar = false;
    psPtsLagrangian = false;
    scalarDataset = "";               // the reader's own scalar (gas temperature etc.), if any
    serveResident = 0;                // composite --serve: resident partitions chosen automatically
    psServeProgress = false;          // --serve-progress
    psServeFlat = false;              // --flat-mesh
#ifdef PHASE_SPACE
    psAvgSubsamples = 1;  // nSub for PS-DTFE's sampled '_a' deposit: one point per cell (an exact run without a count keeps kPsExactSliverSubsamples: resolveAverageMode)
    psUseMetal = false;   // the CPU; checkGpuOptions resolves the device, so a library caller that skips readOptions keeps the CPU
    psCaustics = false;               // no '.caustic' fold-flag grid unless --ps-caustics
    psCausticCusps = false;   // --ps-caustic-cusps: A3 indicator, opt-in (finite-difference estimator)
    psHaloRelease = Real(0.);         // 0 = deposit every tetrahedron by bbox rasterization (no release)
    psAlphaShape = Real(3.);          // non-periodic: alpha shape of 3 mean spacings (interior tets stay below ~0.9)
    psLagPadding = Real(8.);          // --ps-lagrangian-padding: partitions padded by 8 mean spacings; 0 = the Eulerian --padding fraction
    psExactDeposit = false;           // resolved by readOptions (resolveAverageMode: the exact deposit by default for a run with an '_a' field); the nSub^3 sub-sampled deposit without it
    psVertexMass = false;             // rho_bar * V_lag tet masses unless --ps-vertex-mass
    psFlatTets = false;               // tets flatter than the degeneracy tolerance are dropped unless --ps-flat-tets
    psElements = "delaunay";          // the Delaunay tessellation unless --ps-elements names a lattice element
    psSmoothSites = 2.;               // --ps-smooth-sites
    psStartsAsGiven = false;          // --ps-starts-as-given
    psSubdivide = 2;                  // --ps-subdivide
    psFoldLevels = 0;                 // --ps-fold-levels
    psCellStreams = 0;                // --ps-cell-streams
    psLatticeIds = false;             // --ps-lattice-ids
    psLatticeTiles = 1;               // --ps-lattice-tiles
#endif
    averageDensity = Real(-1.);

    redshiftConeOn = false;

    // additional options
    DTFE = true;
    NGP = false;
    CIC = false;
    TSC = false;
    PCS = false;
    SPH = false;
    Voronoi = false;
    interlace = false;
    MpcValue = Real(MPC_UNIT);
    extensive = false;
    approxPSD = false;
    hubbleParam = Real(-1.);
    scaleFactor = Real(-1.);
    verboseLevel = 3;
    randomSample = Real(-1.);
    poisson = 0;


    // internal variables
    paddedBox.assign(0.);
#ifdef PHASE_SPACE
    // these three are only set true for per-partition sub-calls in the PS-DTFE partition path
    psSuppressGridStats = false;
    psDeferNormalization = false;
    psLagAlphaRadius = 0.;   // set from --ps-alpha-shape once the Lagrangian cloud is known (DTFE.cpp)
    psOrderedMerge = true;   // the staged ordered merge, the default (--ps-merge completion-order: off)
    psOrderedMergeFlag = false;   // a given --ps-merge index-order, or --resume (folded into psOrderedMerge after parsing)
    psCompletionOrderMergeFlag = false;   // --ps-merge completion-order
    psSpeedSplit = false;    // set by the auto-tuner's speed split (auto_tune.h)
    psNoOverlap = false;     // --no-overlap
    psLookAheadOffBudget = false;   // set by the auto-tuner when the look-ahead does not fit the budget
    psDynamicConcurrency = false;   // set from the auto-tuner's report (DTFE.cpp)
    psReserveEnd = 0.;
    psReserveRecords = 0.;
    psReserveFirstMerge = 0.;
    psBudgetBytes = 0.;
    psParkRoom = HUGE_VAL;          // set from the auto-tuner's report (DTFE.cpp): no budget known = the free-memory rule alone
    psLookAheadRoom = HUGE_VAL;     // set from the auto-tuner's report (DTFE.cpp): no budget known = no budget limit
    psPartitionBytes = 0.;   // set from the auto-tuner's report (DTFE.cpp): the partition memory gate
    psOnceBytes = 0.;        // ... the part of it that one partition at a time holds
    psInFlightCap = 0;       // ... the lane share's limit on the partitions in flight (0: none)
    psUseSubgrid = false;
    psTessellationPrebuilt = false;   // set only by psInterpolatePrebuilt (the partition look-ahead)
    psMayClearDT = false;   // set only by the DTFE_interpolation overload that owns its DT
#endif
#ifndef PHASE_SPACE
    stdTessellationPrebuilt = false;   // set only by dtfeInterpolatePrebuilt (the standard look-ahead)
    stdNoOverlap = false;              // --no-overlap
    stdLookAheadOffBudget = false;     // set by the auto-tuner when the look-ahead does not fit the budget
    stdLookAheadRoom = HUGE_VAL;       // set from the auto-tuner's report (DTFE.cpp): no budget known = no budget limit
    stdLookAheadCounted = 0.;          // set by the auto-tuner (its counted look-ahead)
#endif
    psResume = false;        // --resume (both binaries)
    psNoCheckpoint = false;  // set under --interlace (below)
    userDefinedSampling = false;
    noProcessors = 1;
    totalTime = Real(0.);
    programOptions = "";
}



// The arguments with '--verbose' / '-v' alone written as '--verbose 3': the option takes a number.
static std::vector<char *> verboseWithLevel(int argc, char *argv[])
{
    static char everything[] = "3";
    std::vector<char *> out;
    for (int i = 0; i < argc; ++i)
    {
        out.push_back( argv[i] );
        std::string const t = argv[i];
        if ( i > 0 and ( t == "--verbose" or t == "-v" )
             and ( i+1 >= argc or argv[i+1][0] == '\0' or std::string( argv[i+1] ).find_first_not_of( "0123456789" ) != std::string::npos ) )
            out.push_back( everything );
    }
    return out;
}


// The checkpoint key's command line (argv[1..]), the binaries' short letters in their long names, so one build gives
// one key for both spellings: '-i 105' = '--input-format 105', '-g64' = '--grid 64'. Any other token unchanged.
static std::vector<std::string> canonicalCommandTokens(int argc, char *argv[])
{
    auto const digits = [](std::string const &v) { return not v.empty() and v.find_first_not_of( "0123456789" ) == std::string::npos; };
    static char const *const longName[][2] = { { "i", "input-format" }, { "g", "grid" }, { "o", "output-format" },
                                               { "f", "field" }, { "c", "config" }, { "v", "verbose" },
                                               { "p", "periodic" } };
    std::vector<std::string> out;
    for (int i = 1; i < argc; ++i)
    {
        std::string const t = argv[i];
        // a letter alone, or with a number attached ('-g64', '-i105', '-o101', '-v2')
        if ( t.size() >= 2 and t[0] == '-' and t[1] != '\0' and std::strchr( "igofcvp", t[1] ) != nullptr
             and ( t.size() == 2 or ( std::strchr( "igov", t[1] ) != nullptr and digits( t.substr( 2 ) ) ) ) )
        {
            for ( auto const &l : longName )
                if ( t[1] == l[0][0] ) out.push_back( std::string( "--" ) + l[1] );
            if ( t.size() > 2 ) out.push_back( t.substr( 2 ) );
        }
        else out.push_back( t );
    }
    return out;
}


// Register every program option. Each is declared ONCE, in one group below; every group goes into 'allOptions' (what the
// command line and a '--config' file are parsed against: a missing one is an unknown option) and into 'visibleOptions'
// ('--full-help', through helpInformation). Groups in printed order: Input; Grid and fields; Cell average; Device and
// run mode; Split, memory and resume; Region; Points and server; Phase space (PS-DTFE only); Other estimators; Other;
// Developer options; Help. 'hidden' holds the two positional file names (never shown).
void User_options::addOptions(po::options_description &allOptions,
                              po::options_description &visibleOptions,
                              po::positional_options_description &p)
{
    po::options_description inputOptions("Input");
    inputOptions.add_options()
            ("input-format,i", po::value< std::vector<int> >()->multitoken(), "the snapshot's format: 105 Gadget HDF5 (the default), 101 Gadget binary, 106 the HI gas of a "
                    "Gadget HDF5 snapshot, 111 text 'x y z weight', 112 text 'x y z', 121 and 122 custom binary. An "
                    "optional 2nd value is what to read, as a sum (1 positions, 2 masses, 4 velocities: 7), a 3rd the "
                    "particle types, as a sum (1 type 0, 2 type 1, 4 type 2, ...: 2 is dark matter).")
            ("mpc-unit", po::value<Real>(&(this->MpcValue)), "1 Mpc in the units of the input's positions. Default 1000 (kpc), unless built with another "
                    "'MPC_UNIT'.")
            ("periodic,p", "the box is periodic.")
            ("box", po::value< std::vector<Real> >()->multitoken(), "the box that holds all particles: x_min x_max y_min y_max z_min z_max (4 numbers in 2D). "
                    "Default: the input's.")
#ifdef PHASE_SPACE
            ("ps-lagrangian-input", po::value<std::string>(&(this->lagrangianInputFilename)), "a Gadget snapshot (HDF5 or binary) with the initial positions, for an input without "
                    "'InitialCoordinates' ('--ps-elements smooth' takes this file even so). '%i' in the name stands for the number of a split snapshot's file. The "
                    "particles are matched by ParticleIDs, so both need the same ones.")
            ("ps-flat-tets", po::bool_switch(&(this->psFlatTets)), "keep the tetrahedra that a fold squashed flat (|det| < 1e-6 edge^3), thickened to twice that, so "
                    "their mass stays where it lies. Otherwise they are dropped: their mass goes to the neighbours "
                    "with '--ps-vertex-mass' and is lost without it.")
            ("ps-elements", po::value<std::string>(&(this->psElements))->default_value("delaunay"), "the cells of the phase-space sheet (3D, '--exact'):\n"
                    "  delaunay = \tthe tessellation of the initial positions (the default).\n"
                    "  quadratic = \tcurved cells of 2 x 2 x 2 lattice spacings through 27 particles (Hahn & Angulo "
                    "2016).\n"
                    "  cubic = \tcurved cells of 3 x 3 x 3 spacings through 64 particles: closer on smooth fields, "
                    "worse in collapsed regions.\n"
                    "  lattice-linear = \tthe lattice cut into straight tetrahedra.\n"
                    "  smooth = \tcurved cells of the smoothest sheet through the particles, for few particles, a glass start "
                    "(TNG) too. Needs an HDF5 snapshot of equal-mass particles.\n"
                    "The three before it need a periodic box of n^3 particles that started near a cubic lattice. None of the four "
                    "takes '--partition', '--sample-points' or '--serve'.")
            ("ps-smooth-sites", po::value<double>(&(this->psSmoothSites))->default_value(2.), "with '--ps-elements smooth': lattice sites per particle spacing along each axis, 1 to 4 "
                    "(default 2). The memory grows with the cube of it.")
            ("ps-starts-as-given", po::bool_switch(&(this->psStartsAsGiven)), "with '--ps-elements smooth': leave the displacement that the initial positions hold already, such as "
                    "TNG's at z = 127. Otherwise it is undone with their velocities.")
            ("ps-subdivide", po::value<int>(&(this->psSubdivide))->default_value(2), "with the lattice cells of '--ps-elements': straight sub-cubes per lattice spacing along each "
                    "axis (default 2; 'smooth' takes more by itself on a grid far finer than the particles). The time grows with the "
                    "cube of it.")
            ("ps-fold-levels", po::value<int>(&(this->psFoldLevels))->default_value(0), "with '--ps-elements quadratic', 'cubic' or 'smooth': how many times a sub-cube that a fold crosses is "
                    "halved again (default 0).")
            ("ps-lattice-ids", po::bool_switch(&(this->psLatticeIds)), "with '--ps-elements': each particle's lattice site from its ParticleID, ID - min(ID) = (i n + j) "
                    "n + k with i along x (N-GenIC's order), so no initial positions are needed. Gadget HDF5 only; "
                    "not for a glass start such as TNG's.")
            ("ps-lattice-tiles", po::value<std::string>(&(this->psLatticeTilesArg))->default_value("1"), "with '--ps-lattice-ids': the IDs run tile by tile, T tiles per axis (N-GenIC's GlassTileFac): ID "
                    "- min(ID) = ((ti T + tj) T + tk) m^3 + (a m + b) m + c with m = n/T and i = ti m + a. Default 1; "
                    "'auto' finds T from the initial positions.")
            ("ps-cell-streams", po::value<int>(&(this->psCellStreams))->default_value(0), "write the streams of each cell, at most this many, the heaviest first and the last holding the "
                    "rest (3D, '--exact', with 'velocity_a'; default 0: none). '.a_stream_n' has their number (uint32 "
                    "per cell), '.a_stream_rec' each one's rho/rho_bar, the volume fraction it covers and its mean vx "
                    "vy vz (float32). Made on the CPU and held in memory: use '--grid-window' or a modest grid.")
            ("ps-vertex-mass", po::bool_switch(&(this->psVertexMass)), "the tetrahedra take their mass from their particles, mass / (tetrahedra at the particle) from "
                    "each of the four, instead of the mean density times their initial volume. For initial positions "
                    "that are perturbed already, such as TNG's at z = 127. The total mass is exact. Without "
                    "'--periodic' the mean density is that mass over the initial volume of the tetrahedra.")
#endif
            ("padding", po::value< std::vector<Real> >()->multitoken(),
                    "the margin tessellated around the region: one number, in mean particle spacings, or six, as fractions of "
                    "the box's sides (x left, x right, y left, ...). "
#ifdef PHASE_SPACE
                    "Default 5 spacings, and at least 10% of the box; a partition's margin is '--ps-lagrangian-padding'."
#else
                    "Default 15 spacings: less can give wrong values near a face in the emptiest voids."
#endif
                    )
            ("padding-mpc", po::value< std::vector<Real> >()->multitoken(), "as the six numbers of '--padding', in Mpc.")
            ("output-format,o", po::value< int >(&(this->outputFileType)), "the format of the output files: 101 binary (the default), 100 binary with a header that "
                    "describes it, 111 text; 112, 113 and 114 text with the grid index, the sampling position or the "
                    "redshift-cone position before each value."
#ifdef PHASE_SPACE
                    " With '--grid-window' the index counts from the window's first cell."
#endif
                    )
            ("coarse-copies", po::value< std::vector<int> >(&(this->coarseCopies))->multitoken(), "with the grids, make the coarse copies that 'lamina coarse' makes for Explore, of this many cells "
                    "a side each ('--coarse-copies 512 256'): from the memory, so that no file is read again. Those that do not "
                    "divide the grid are left out. 3D binary files only.")
            ("fast-read-copies", po::value<std::string>(&(this->fastReadCopies)), "with the grids, make the fast-read copies that 'lamina bricks' makes:\n"
                    "  main = \tof the density and the velocity.\n"
                    "  all = \tof every grid.\n"
                    "They take as much disk as the grids they copy.")
            ("keep-free-gb", po::value<double>(&(this->keepFreeGb)), "no fast-read copies where they would leave less than this many GB of their disk free.")
            ("reader-options", po::value< std::vector<std::string> >( &(this->additionalOptions) )->multitoken(), "strings for the input readers: the columns of the custom binary reader, or the HI fraction files "
                    "of input format 106.")
            ("particle-fraction", po::value<Real>(&(this->randomSample)), "use a random part of the particles: 0.1 keeps 10%.")
            ("poisson", po::value<size_t>(&(this->poisson)), "no snapshot but n^3 random particles (n^2 in 2D) of equal mass in a box of size 1: give the "
                    "output name alone. Not in PS-DTFE, as they have no initial positions.")
            ("scalar-dataset", po::value<std::string>(&(this->scalarDataset)), "read '/PartTypeN/<NAME>', one value per particle such as 'Potential', as the scalar field "
                    "instead of the gas temperature (Gadget HDF5).")
            ;


    po::options_description gridFieldOptions("Grid and fields");
    gridFieldOptions.add_options()
            ("grid,g", po::value< std::vector<size_t> >(&(this->gridSize))->multitoken(), "grid cells per axis: one number, or one per axis ('--grid 256 128 512').")
            ("field,f", po::value<std::vector<std::string> >()->multitoken(),
                    "the fields, e.g. '--field density_a velocity_a'. With '_a' the average over each cell, without it "
#ifdef PHASE_SPACE
                    "one sample a cell of the same deposit, near the average ('--point-values' gives the values at the "
                    "cell centres):\n"
#else
                    "the value at the cell centre:\n"
#endif
                    "  density = \tthe density (the default is 'density_a').\n"
#ifdef VELOCITY
                    "  velocity = \tthe velocity.\n"
                    "  gradient = \tits gradient; divergence, shear and vorticity = its parts.\n"
                    "  velocityStd_a = \tthe standard deviation of the velocity in a cell ('--average-method 2').\n"
                    "  momentum_a = \tthe mean of (rho/rho_bar) v, to '.a_momentum' (3D, exact, on the CPU).\n"
                    "  densityGradient_a = \tthe mean of grad(rho/rho_bar) per Mpc, to '.a_denGrad' (3D, exact, on the "
                    "CPU).\n"
#ifdef PHASE_SPACE
                    "  dispersion = \tthe mass-weighted velocity dispersion between the streams: its trace to '.velDisp', "
                    "the tensor to '.velDispTensor'.\n"
                    "  velocityRho_a, divergenceRho_a, shearRho_a, vorticityRho_a = \tthe density-weighted velocity "
                    "sum_s rho_s v_s / sum_s rho_s and its derivatives, to '.a_velRho', '.a_velDivRho', '.a_velShearRho' "
                    "and '.a_velVortRho' (3D, exact, on the CPU).\n"
                    "  (The velocity, gradient and scalar fields are volume-weighted over the streams in a cell.)\n"
#endif
#endif
#ifdef SCALAR
                    "  scalar = \tthe particles' scalar value ('--scalar-dataset').\n"
                    "  scalarGradient = \tits gradient.\n"
#endif
            )
            ("mean-density", po::value<Real>(&averageDensity), "divide the density by this value instead of the mean density of the box"
#ifdef PHASE_SPACE
                    " (the grid methods, or '--ps-vertex-mass' in a periodic box)"
#endif
                    ".")
            ("scalars-extensive", "the scalar fields are extensive quantities (only '--tsc' and '--sph' look at it).")
#ifndef PHASE_SPACE
            ("approx-phase-space-density", "the approximate phase-space density rho * g in the scalar field, with g the DTFE density in "
                    "velocity space.")
#endif
            ;


    po::options_description cellAverageOptions("Cell averages");
    cellAverageOptions.add_options()
#ifdef PHASE_SPACE
            ("exact", po::bool_switch(&(this->exactFlag)), "exact cell averages, the default for the fields with '_a': each tetrahedron is cut at the cells' "
                    "faces and its mass shared by volume (Powell & Abel 2015). LAMINA_EXACT_AVERAGE=0 is '--sampled'.")
            ("sampled", po::bool_switch(&(this->sampledFlag)), "cell averages from sample points instead ('--subsamples', 1 per cell when not given), noisy cell "
                    "by cell. The velocity derivatives are then averages over the streams.")
#else
            ("exact", po::bool_switch(&(this->exactFlag)), "exact cell averages, the default for the fields with '_a': the linear interpolant integrated "
                    "over every overlap of a cell and a tetrahedron (Powell & Abel 2015). 'velocityStd_a' and "
                    "'--redshift-cone' are always sampled. LAMINA_EXACT_AVERAGE=0 is '--sampled'.")
            ("sampled", po::bool_switch(&(this->sampledFlag)), "cell averages from sample points instead ('--average-method', '--subsamples').")
#endif
            ("seed", po::value<size_t>(&(this->randomSeed)), "the seed of the random numbers of '--average-method 2', '--particle-fraction' and '--poisson'. "
                    "Default: from the clock.")
#ifndef PHASE_SPACE
            ("average-method", po::value<int>(&(this->method))->default_value(this->method), "how '--sampled' samples; giving it selects '--sampled':\n"
                    "  1 = \tquasi-random points in each tetrahedron, the same every run (the default).\n"
                    "  2 = \trandom points in each cell.")
#endif
            ;


    po::options_description deviceOptions("Device and run mode");
    deviceOptions.add_options()
#ifdef PHASE_SPACE
            ("gpu", po::bool_switch(&(this->gpuAlias)), "deposit on the GPU (Apple silicon, built with METAL=1; elsewhere a warning and the CPU). Without "
                    "it the exact deposit runs on the CPU, and the sampled one on the GPU where it can. LAMINA_GPU=1 "
                    "or 0 chooses too.")
#else
            ("gpu", po::bool_switch(&(this->gpuAlias)), "average on the GPU (Apple silicon, built with METAL=1; elsewhere a warning and the CPU). Without "
                    "it the program chooses. LAMINA_GPU=1 or 0 chooses too.")
#endif
            ("exact-extras-cpu-only", po::bool_switch(&(this->exactExtrasCpuOnly)),
#ifdef PHASE_SPACE
                    "choose the device as if 'momentum_a', 'densityGradient_a' and the density-weighted fields, which are made "
                    "on the CPU only, were not asked for, and leave them out of a run on the GPU. "
#else
                    "choose the device as if 'momentum_a' and 'densityGradient_a', which are made on the CPU only, were not "
                    "asked for, and leave them out of a run on the GPU. "
#endif
                    "'lamina meanfield' makes the first two from the grids.")
            ("run-mode", po::value<std::string>(), "how much of the computer the run takes: performance (every core), balanced (the default: the "
                    "performance cores less a quarter) or gentle (half of them, at a lower priority on Linux). In a "
                    "batch job the default is performance. LAMINA_RUN_MODE sets it too.")
            ;


    po::options_description splitOptions("Split, memory and resume");
    splitOptions.add_options()
            ("partition", po::value< std::vector<size_t> >(&(this->partition))->multitoken(),
                    "tessellate the box in this many parts along each axis ('--partition 3 3 3': 27), one after the other or a "
                    "few at a time, to need less memory; '--partition 1' is one tessellation. Default: chosen from the "
                    "particles, the grid and the memory.")
            ("max-concurrent", po::value<int>(&(this->maxConcurrent))->default_value(0),
#ifdef PHASE_SPACE
                    "the most partitions at a time: fewer need less memory. "
#else
                    "the most tessellations at a time inside a partition: fewer need less memory. "
#endif
                    "Default: chosen with the split; 0 is one per thread.")
            ("scratch-dir", po::value<std::string>(&(this->scratchDir)), "keep every array of 1 GB or more, in practice the full grids, in files in this folder instead of "
                    "in memory. It must be on a local disk; the files go when the run ends, however it ends. "
                    "LAMINA_SCRATCH_MIN_GB changes the 1 GB.")
#if defined(PHASE_SPACE) || NO_DIM==3
            ("particle-store", po::value<std::string>(&(this->psParticleStoreMode))->default_value("auto"),
#ifdef PHASE_SPACE
                    "keep the particles on disk and load each partition's when its turn comes (periodic, partitioned runs of Gadget HDF5 snapshots):\n"
#else
                    "keep the particles on disk and load those of a few layers of the box at a time (Exact runs over a whole periodic box, from Gadget HDF5 snapshots):\n"
#endif
                    "  auto = \twhen the memory budget asks for it (the default).\n"
                    "  off = \tnever.\n"
                    "  DIR = \talways, in this folder on a local disk.\n"
                    "The files go when the run ends, however it ends.")
#endif
            ("list-outputs", po::bool_switch(&(this->listOutputs)), "print the files the run would write and stop: 'OUTPUT-PLAN <bytes> <suffix> <values per cell> "
                    "<cells> sure|maybe' lines, then 'OUTPUT-PLAN-TOTAL <bytes> <files>'.")
            ("auto-tune-report", po::bool_switch(&(this->autoTuneReport)), "read the input, print the planned split and memory as one 'AUTO-TUNE-REPORT' line, and stop.")
            ("auto-tune-plan", po::bool_switch(&(this->planFromHeader)), "the same from the header of an HDF5 snapshot alone: at once, but blind to how clustered the particles are.")
#ifdef PHASE_SPACE
            ("resume", po::bool_switch(&(this->psResume)), "continue a stopped partitioned run from its checkpoint ('<output>.runlog.checkpoint', or in "
                    "'--scratch-dir'). Refused when the input, the build, the split or an option that changes the "
                    "grids is another; not for '--interlace'. LAMINA_CHECKPOINT=0 writes no checkpoints.")
            ("ps-merge", po::value<std::string>(), "the order in which the partitions are added to the grids:\n"
                    "  index-order = \tthe same every run, so the grids repeat to the bit (the default).\n"
                    "  completion-order = \tas they finish: less memory, but the last bits differ between runs.")
#else
            ("resume", po::bool_switch(&(this->psResume)), "continue a stopped partitioned run from its checkpoint ('<output>.runlog.checkpoint', or in "
                    "'--scratch-dir'). Refused when the input, the build, the split or an option that changes the "
                    "grids is another; not for '--interlace'. LAMINA_CHECKPOINT=0 writes no checkpoints.")
#endif
            ("partition-index", po::value<int>(&(this->partNo)), "compute only this partition, counted from 0, to spread the partitions over several computers.")
            ("tessellation-cache", po::value<std::string>(&(this->tessellationCacheDir)), "keep the tessellation in this folder, on a local disk, and load it in a later run with the same "
                    "particles, box, padding and split, whatever its grid, fields and points. '--verbose' names what "
                    "differed when a kept one was not used.")
            ;


    po::options_description regionOptions("Region");
    regionOptions.add_options()
            ("region", po::value< std::vector<Real> >()->multitoken(),
#ifdef PHASE_SPACE
                    "not in PS-DTFE: use '--grid-window'."
#else
                    "only this part of the box, in fractions of its sides: '--region 0.4 0.6 0.3 0.7 0.45 0.55' is 0.4 to 0.6 "
                    "along x, 0.3 to 0.7 along y and 0.45 to 0.55 along z. The '--grid' cells cover it."
#endif
                    )
            ("region-mpc", po::value< std::vector<Real> >()->multitoken(), "as '--region', in Mpc.")
            ("redshift-cone", po::value< std::vector<Real> >()->multitoken(), "a grid in spherical coordinates: r_min r_max theta_min theta_max psi_min psi_max (r_min r_max "
                    "psi_min psi_max in 2D), r in Mpc and the angles in degrees.")
            ("cone-origin", po::value< std::vector<Real> >( &(this->originPosition) )->multitoken(), "where the observer of '--redshift-cone' is: x y z.")
#ifdef PHASE_SPACE
            ("grid-window", po::value< std::vector<Real> >()->multitoken(), "only the cells of the '--grid' grid inside this box: x0 x1 y0 y1 z0 z1 in Mpc, widened to whole "
                    "cells. They hold the full grid's values. With '--tessellation-cache' the partitions that never "
                    "reach it are skipped.")
#endif
            ;


    po::options_description pointOptions("Points and server");
    pointOptions.add_options()
            ("sample-points", po::value<std::string>(&(this->psSamplePointsFile)),
                    "also evaluate the fields at the points in this file: 'x y z' in Mpc, one a line, or raw float64 numbers. "
                    "Writes '.pts_den' (rho/rho_bar), '.pts_vel', '.pts_velDisp' (6 numbers) and '.pts_streams' (int32"
#ifndef PHASE_SPACE
                    "; 1 where a tetrahedron covers the point, else 0"
#endif
                    ") in double precision. Give a small '--grid' when only the points are wanted.")
            ("pts-den-grad", po::bool_switch(&(this->psPtsDenGrad)), "with '--sample-points': also the gradient of rho/rho_bar per Mpc, to '.pts_denGrad' (3 numbers a "
                    "point; PS-DTFE: the sum over the streams).")
            ("pts-vel-grad", po::bool_switch(&(this->psPtsVelGrad)), "with '--sample-points': also the velocity gradient per Mpc, to '.pts_velGrad' (9 numbers a "
                    "point, [d*3+j] = dv_j/dx_d; PS-DTFE: the mean over the streams of each one's own).")
            ("pts-scalar", po::bool_switch(&(this->psPtsScalar)), "with '--sample-points' or '--serve': also the scalar value ('--scalar-dataset'), to "
                    "'.pts_scalar' (PS-DTFE: the mean over the streams).")
            ("serve", po::bool_switch(&(this->psServe)), "keep the tessellation in memory and answer requests for points on stdin and stdout until stdin "
                    "closes (Python: dtfelib.Estimator). The log goes to stderr; no file is written. With "
                    "'--partition' it keeps one tessellation per partition, see '--serve-resident'.")
#ifdef PHASE_SPACE
            ("ps-per-stream", po::bool_switch(&(this->psPerStream)), "with '--sample-points': also each stream's own density and velocity, to '.pts_stream_records' (4 "
                    "float64 per stream, the densest first) and '.pts_stream_offsets' (uint64: point i has the "
                    "records from offset i up to offset i+1).")
            ("ps-per-stream-ids", po::bool_switch(&(this->psPerStreamIds)), "with '--sample-points': also the ParticleIDs of each stream's four particles, ascending, to "
                    "'.pts_stream_ids' (uint64). Implies '--ps-per-stream'.")
            ("ps-per-stream-lagrangian", po::bool_switch(&(this->psPtsLagrangian)), "with '--sample-points' or '--serve': also each stream's initial position, to "
                    "'.pts_stream_lagpos' (3 float64). Implies '--ps-per-stream'.")
#endif
            ;


#ifdef PHASE_SPACE
    po::options_description phaseSpaceOptions("Phase space");
    phaseSpaceOptions.add_options()
            ("ps-caustics", po::bool_switch(&(this->psCaustics)), "mark the cells that a fold crosses, in '.caustic' (float32, 1 or 0), and write '.causticClass': "
                    "bits 2 to 5 the collapse multiplicity, bit 6 the umbilics, bits 7 and 8 those of "
                    "'--ps-caustic-cusps'.")
            ("ps-caustic-cusps", po::bool_switch(&(this->psCausticCusps)), "with '--ps-caustics', on the CPU: also mark candidates for cusps (A3, bit 7) and swallowtails "
                    "(A4, bit 8; not in 2D) in '.causticClass'.")
            ("ps-annihilation", po::bool_switch(&(this->psAnnihilation)), "write the dark matter annihilation signal instead of the fields: each cell's mean of "
                    "(rho/rho_bar)^2 over its streams and their pairs, in '.a_annihilation', and the part of each stream "
                    "with itself, in '.a_annihilationSame' (3D, '--periodic', on the CPU).")
            ("ps-annihilation-error", po::value<double>(&(this->psAnnihilationError))->default_value(0.03), "with '--ps-annihilation': the relative accuracy of a cell's value, one standard deviation. Half "
                    "of it takes up to four times as long in halos.")
            ("ps-annihilation-cap", po::value<double>(&(this->psAnnihilationCap))->default_value(1e5), "with '--ps-annihilation': the highest density, in mean densities, with which a stream meets "
                    "itself: at a fold a sheet without thickness has no finite signal. The default is about a caustic's "
                    "peak for a particle of 100 GeV (Vogelsberger et al. 2009). 0: no limit.")
            ("ps-halo-release", po::value<Real>(&(this->psHaloRelease)), "deposit each tetrahedron that is compressed beyond this density, in rho/rho_bar (100 to 1000), "
                    "whole in the cell of its centroid. It saves time inside halos; the mass stays exact (Stuecker "
                    "et al. 2021). '--sample-points' is not affected.")
            ("ps-alpha-shape", po::value<Real>(&(this->psAlphaShape)), "without '--periodic': drop the tetrahedra with a circumradius above this many mean particle "
                    "spacings, flat slivers at the edge of the particles (default 3; 0 keeps them).")
            ;
#endif


    po::options_description estimatorOptions("Other estimators");
    estimatorOptions.add_options()
            ("ngp", "nearest grid point instead of DTFE (density and velocity).")
            ("cic", "cloud in cell instead of DTFE (density and velocity).")
            ("tsc", "triangular-shaped cloud instead of DTFE (density and velocity).")
            ("pcs", "piecewise cubic spline instead of DTFE (density and velocity).")
            ("sph", po::value<int>(&(this->SPH_neighbors)), "SPH with this many neighbours instead of DTFE (density, velocity and scalar).")
            ("voronoi", "Voronoi densities instead of DTFE: each grid cell takes the density of the particle nearest to its centre, its mass over the "
                    "volume of its Voronoi cell (density only; not in PS-DTFE).")
            ("interlace", "average the density with that on a grid moved by half a cell, in Fourier space, against "
                    "aliasing. Needs '--periodic', or in standard DTFE a '--region' at least half a cell inside the "
                    "data; the density of such a cut-out is off near its faces. The other fields are not interlaced.")
            ;


    po::options_description otherOptions("Other");
    otherOptions.add_options()
            ("config,c", po::value<std::string>(&(this->configFilename)), "read options from this file: one 'name = value' a line, '#' starts a comment. The command line "
                    "wins.")
            ("verbose,v", po::value<int>(&(this->verboseLevel))->default_value( Env::verboseLevel() ), "the run log: 0 errors only, 1 the short log (the default), 2 every step, 3 everything; "
                    "'--verbose' alone is 3. LAMINA_VERBOSE=2 and 3 do the same.")
#ifdef REDSHIFT_SPACE
            ("redshiftSpace", po::value< std::vector<Real> >()->multitoken(), "not available: the run stops with an error.")
#endif
            ;


    po::options_description developerOptions("Expert options");
    developerOptions.add_options()
#ifdef PHASE_SPACE
            ("subsamples", po::value<int>(&(this->psAvgSubsamples))->default_value(1), "sample points per axis and cell for '--sampled'; giving it selects '--sampled'. Default 1, the "
                    "cell centre. An exact run uses it (3 when not given) only for tetrahedra too thin to cut.")
#else
            ("subsamples", po::value<int>(), "sample points per axis and cell for '--sampled'; giving it selects '--sampled'. Default: 100 "
                    "points a cell, or 20 with '--average-method 2'.")
#endif
            ("face-gradient", po::bool_switch(&(this->faceGradient)), "the cell average of the velocity gradient, exactly, from the velocity on the cell's faces: the "
                    "default where it applies (3D). In PS-DTFE it needs '--exact' and is the gradient of the mean "
                    "velocity; the average of the streams' own is written beside it ('.a_velDivStreams', "
                    "'.a_vel*Streams').")
#ifdef PHASE_SPACE
            ("per-tet-gradient", po::bool_switch(&(this->perTetGradient)), "the velocity gradient as the average of the streams' own, instead of '--face-gradient'. "
                    "LAMINA_FACE_GRADIENT=0 is the same.")
#else
            ("per-tet-gradient", po::bool_switch(&(this->perTetGradient)), "the velocity gradient from each tetrahedron's own, added up by the deposit, instead of "
                    "'--face-gradient'. LAMINA_FACE_GRADIENT=0 is the same.")
#endif
#ifdef PHASE_SPACE
            ("ps-no-mass-flux", po::bool_switch(&(this->psNoMassFlux)), "leave out '.a_massFluxDiv', to save memory.")
            ("ps-no-diagnostics", po::bool_switch(&(this->psNoDiagnostics)), "leave out '.hidden_streams', '.a_hidden_streams', '.tetTouch' and '.caustic' ('.causticClass' "
                    "stays), to save memory.")
            ("ps-map", po::bool_switch(&(this->psMap)), "the exact density made faster where very many streams overlap: for a fine map of a small region "
                    "such as a cluster ('--grid-window'), quickest with few cells along z. 3D, on the CPU, "
                    "'density_a' alone. Implies '--exact' and '--ps-no-diagnostics'.")
            ("point-values", po::bool_switch(&(this->psPointValues)), "the plain fields at the cell centres in one sweep of the box, far faster than '--sample-points': for maps, "
                    "not averages, so the mass is not kept. 3D, '--periodic', on the CPU.")
            ("ps-stack", po::value<std::string>(&(this->psStackFile)), "write planes of the '--grid' grid into the files that this file names, in one sweep of the box, "
                    "for 'lamina stack --method exact'. 3D, periodic, '--exact', 'density_a' alone, with or without "
                    "'--ps-caustics'. Exit status 4: not possible with these options or this memory; nothing was "
                    "written.")
            ("ps-tet-touch", po::bool_switch(&(this->psTetTouch)), "with '--exact': also write '.tetTouch', how many tetrahedra touch each cell ('--grid-window' "
                    "runs always do).")
            ("ps-no-stream-average", po::bool_switch(&(this->psNoStreamAverage)), "with '--face-gradient': leave out the average of the streams' own gradients ('.a_velDivStreams', "
                    "'.a_vel*Streams'), to save memory and time. In a non-periodic box the gradient at the edge is "
                    "then 0.")
            ("ps-stream-twins", po::value<std::vector<std::string> >()->multitoken(), "with '--face-gradient': which averages of the streams' own gradients to write beside the fields "
                    "asked for: divergence, gradient, shear, vorticity, all (the default) or none.")
            ("no-overlap", po::bool_switch(&(this->psNoOverlap)), "in a partitioned GPU run, do not build the next partition's tessellation while the GPU works on "
                    "this one: less memory, more time.")
#else
            ("no-overlap", po::bool_switch(&(this->stdNoOverlap)), "in a partitioned GPU run, do not build the next partition's tessellations while the GPU works on "
                    "this one: less memory, more time. LAMINA_OVERLAP=0 does the same.")
#endif
            ("parallel-triangulation", po::bool_switch(&(this->parallelTriangulationForced)), "build every tessellation on several cores (needs TBB), not only those of a million particles and "
                    "more. The order of the particles, and with it the last bits of some fields, then differs between "
                    "runs.\n"
                    "LAMINA_TRIANGULATION_THREADS sets how many cores.")
            ("sequential-triangulation", po::bool_switch(&(this->sequentialTriangulation)), "build every tessellation on one core, the same to the bit each run.")
            ("serve-progress", po::bool_switch(&(this->psServeProgress)), "with '--serve': a line on stderr for every partition built, loaded or visited and for the end of "
                    "every request.")
            ("flat-mesh", po::bool_switch(&(this->psServeFlat)), "with '--tessellation-cache': keep the partitions as compact copies ('.flat'), which need no loading. A grid "
                    "run in partitions writes them as it goes; '--serve --partition' answers from them.")
            ("serve-resident", po::value<int>(&(this->serveResident))->default_value(0), "with '--serve --partition --tessellation-cache': the most partitions held in memory; the others "
                    "are loaded when a request needs them. Default 0: as many as the memory budget holds.")
#ifdef TEST_PADDING
            ("no-padding-test", "do not test with dummy particles at the edge whether the padding is wide enough.")
#endif
#ifdef PHASE_SPACE
            ("gpu-share", po::value<std::string>(), "which partitions of an exact run deposit on the GPU, the others on the free cores at the same "
                    "time:\n"
                    "  auto = \tby the run mode (the default with '--gpu').\n"
                    "  mixed = \ta split in every run mode.\n"
                    "  0 to 1 = \tthis part of them.\n"
                    "  live = \tdecided as the run goes; the log names the split for a repeat.\n"
                    "  list:I,J,... = \tthese partitions.\n"
                    "Anything but 0 asks for the GPU. The grids of a split run differ in the last digits.")
            ("ps-lagrangian-padding", po::value<Real>(&(this->psLagPadding)), "the margin of a partition in mean particle spacings, at least 4.2 times '--ps-alpha-shape' "
                    "(default 8; 0: as '--padding').")
#endif
            ;


    po::options_description helpOptions("Help");
    helpOptions.add_options()
            ("help,h", "the common options.")
            ("full-help", "this list: every option.")
            ;


    po::options_description hidden("Hidden options");
    hidden.add_options()
            ("input-file", po::value<std::string>(&(this->inputFilename)), "name of the input position file")
            ("output-file", po::value<std::string>(&(this->outputFilename)), "root name of the output file/files")
            ;


    // every group into 'visibleOptions' ('--full-help') and into 'allOptions' (the parser).
    visibleOptions.add(inputOptions);
    visibleOptions.add(gridFieldOptions);
    visibleOptions.add(cellAverageOptions);
    visibleOptions.add(deviceOptions);
    visibleOptions.add(splitOptions);
    visibleOptions.add(regionOptions);
    visibleOptions.add(pointOptions);
#ifdef PHASE_SPACE
    visibleOptions.add(phaseSpaceOptions);
#endif
    visibleOptions.add(estimatorOptions);
    visibleOptions.add(otherOptions);
    visibleOptions.add(developerOptions);
    visibleOptions.add(helpOptions);


    allOptions.add(inputOptions);
    allOptions.add(gridFieldOptions);
    allOptions.add(cellAverageOptions);
    allOptions.add(deviceOptions);
    allOptions.add(splitOptions);
    allOptions.add(regionOptions);
    allOptions.add(pointOptions);
#ifdef PHASE_SPACE
    allOptions.add(phaseSpaceOptions);
#endif
    allOptions.add(estimatorOptions);
    allOptions.add(otherOptions);
    allOptions.add(developerOptions);
    allOptions.add(helpOptions);
    allOptions.add(hidden);

    // hidden options as positional arguments
    p.add( "input-file", 1 );
    p.add( "output-file", 1 );
}


// Prints the detailed help (full option descriptions) and exits.
void User_options::helpInformation( po::options_description &visibleOptions, char *progName )
{
    MESSAGE::Message message( 3 );
#ifdef PHASE_SPACE
    message << "PS-DTFE: density and velocity fields of a snapshot on a grid, from the phase-space sheet of its initial positions.\n";
#else
    message << "Standard DTFE: density and velocity fields of a snapshot on a grid, from the Delaunay tessellation of its particles.\n";
#endif
    message << "Usage: " << progName << " <snapshot> <output> [options]\n";
    message << visibleOptions << "\n" << MESSAGE::Flush;
    exit( EXIT_SUCCESS );
}
// Prints the short help ('-h') and exits: the usage line, the two modes and a short entry per option of the same-named
// '--full-help' groups. A display-only second list, one line an option but for '--field': each
// declaration must keep the short letter and 'arg' of its real declaration in addOptions, and a '--full-help' name
// (tests/docs_drift_check.py rule G). The lines keep boost's format ('  -g [ --grid ] arg   text') at 80 columns:
// tests/run_scripts_check.sh, tests/docs_drift_check.py (help_names) and tests/reference/gui/presets.py (parse_help) read it.
void User_options::shortHelp( char *progName )
{
    // (po::value<std::string>() without a bind target: the line shows 'arg', nothing is stored)
    po::options_description inputOptions("Input");
    inputOptions.add_options()
            ("input-format,i", po::value<std::string>(), "105 Gadget HDF5 (the default), 101 Gadget binary")
            ("mpc-unit", po::value<std::string>(), "1 Mpc in the input's units (default 1000: kpc)")
            ("periodic,p", "the box is periodic")
            ("box", po::value<std::string>(), "x0 x1 y0 y1 z0 z1 (else from the file)")
#ifdef PHASE_SPACE
            ("ps-lagrangian-input", po::value<std::string>(), "initial positions, if the snapshot has none")
            ("ps-vertex-mass", "cell masses from the particles' masses (TNG)")
#else
            ("padding", po::value<std::string>(), "margin in mean particle spacings (default 15)")
#endif
            ;
    po::options_description gridFieldOptions("Grid and fields");
    gridFieldOptions.add_options()
            ("grid,g", po::value<std::string>(), "cells per axis: one number, or one per axis")
#ifdef PHASE_SPACE
            ("field,f", po::value<std::string>(), "density_a (the default), velocity_a, dispersion_a, gradient_a, divergence_a, shear_a, vorticity_a; without _a: from one sample a cell")
#else
            ("field,f", po::value<std::string>(), "density_a (the default), velocity_a, gradient_a, divergence_a, shear_a, vorticity_a; without _a: at the cell centres")
#endif
            ;
    po::options_description cellAverageOptions("Cell averages");
    cellAverageOptions.add_options()
            ("exact", "exact averages over each cell (the default)")
            ("sampled", "averages from sample points, noisy")
            ;
    po::options_description deviceOptions("Device and run mode");
    deviceOptions.add_options()
            ("gpu", "use the GPU (else the program chooses)")
            ("run-mode", po::value<std::string>(), "balanced (the default), performance or gentle")
            ;
    po::options_description splitOptions("Split, memory and resume");
    splitOptions.add_options()
            ("partition", po::value<std::string>(), "partitions per axis (else chosen for the memory)")
            ("max-concurrent", po::value<std::string>(), "most partitions at a time (else chosen)")
            ("scratch-dir", po::value<std::string>(), "keep the full grids in files in this folder")
#if defined(PHASE_SPACE) || NO_DIM==3
            ("particle-store", po::value<std::string>(), "auto, off, or a folder to keep the particles in")
#endif
            ("auto-tune-report", "print the planned split and memory, then stop")
            ("auto-tune-plan", "the same from the snapshot's header alone")
            ("list-outputs", "print the files the run would write, then stop")
            ("resume", "continue a stopped run from its checkpoint")
#ifdef PHASE_SPACE
            ("ps-merge", po::value<std::string>(), "index-order (the default) or completion-order")
#endif
            ;
    po::options_description estimatorOptions("Other estimators");
    estimatorOptions.add_options()
            ("ngp", "nearest grid point")
            ("cic", "cloud in cell")
            ("tsc", "triangular-shaped cloud")
            ("pcs", "piecewise cubic spline")
            ("sph", po::value<std::string>(), "SPH with this many neighbours")
            ("voronoi", "the Voronoi density of the nearest particle")
            ("interlace", "two grids half a cell apart, against aliasing")
            ;
    po::options_description helpOptions("Log and help");
    helpOptions.add_options()
            ("verbose,v", po::value<std::string>(), "0 errors, 1 short log (default), 3 everything")
            ("help,h", "this list")
            ("full-help", "every option, with its details")
            ;

    po::options_description shortList;   // no caption, boost's default 80 columns: one description column
    shortList.add(inputOptions);
    shortList.add(gridFieldOptions);
    shortList.add(cellAverageOptions);
    shortList.add(deviceOptions);
    shortList.add(splitOptions);
    shortList.add(estimatorOptions);
    shortList.add(helpOptions);

    MESSAGE::Message message( 3 );
    message << "Usage: " << progName << " <snapshot> <output> [options]\n"
            << "e.g.   " << progName << " snapshot.hdf5 out/grid --grid 256 --periodic --field density_a velocity_a\n";
    message << shortList << "\n" << MESSAGE::Flush;
    exit( EXIT_SUCCESS );
}




// The run log's run mode line (resolveRunMode, applyRunMode): what it set and why, on every run -- the threads (an
// OMP_NUM_THREADS kept, a '--max-concurrent' that raised them), the GPU buffers of a GPU run, gentle's nice.
std::string User_options::runModeLine() const
{
    RunModeState const &rm = runModeState();
    std::ostringstream line;
    line << "\t run mode               : " << runModeName( this->runMode ) << " (" << this->runModeSource << "; ";
    if ( this->coreBudgetNote.rfind( "kept:", 0 ) == 0 )
        line << rm.ompDefault << " threads (" << this->coreBudgetNote << ")";
    else
        line << this->coreBudget << " of " << rm.ompDefault << " threads"
             << ( this->coreBudgetNote.empty() ? std::string() : " (" + this->coreBudgetNote + ")" );
#if defined(PS_GPU)
    bool const gpuBuffers = this->psUseMetal;
#elif defined(DTFE_GPU)
    bool const gpuBuffers = this->useMetal;
#else
    bool const gpuBuffers = false;   // (this build has no GPU path)
#endif
    if ( gpuBuffers )
        line << "; GPU buffers up to " << std::lround( rm.gpuTargetSec * 1000. ) << " ms";
    if ( not this->priorityNote.empty() )
        line << "; " << this->priorityNote;
    line << ")\n";
    return line.str();
}


static char const *const noGridText = "No grid size: the run stops unless the input file names one. Give '--grid'.";

// Print the options the program will use.
void User_options::printOptions()
{
    std::string uField;
    if ( this->uField.density ) uField = " density,";
    if ( this->uField.velocity ) uField += " velocity,";
    if ( this->uField.velocity_gradient ) uField += " velocity gradient,";
    if ( this->uField.velocity_divergence ) uField += " velocity divergence,";
    if ( this->uField.velocity_shear ) uField += " velocity shear,";
    if ( this->uField.velocity_vorticity ) uField += " velocity vorticity,";
    if ( this->uField.scalar ) uField += " scalar,";
    if ( this->uField.scalar_gradient ) uField += " scalar gradient,";
    if ( this->uField.triangulation ) uField += " triangulation,";
    if ( not this->uField.selected() and this->NGP ) uField = "none since NGP interpolation";
    else if ( not this->uField.selected() and this->CIC ) uField = "none since CIC interpolation";
    else if ( not this->uField.selected() and this->TSC ) uField = "none since TSC interpolation";
    else if ( not this->uField.selected() and this->SPH ) uField = "none since SPH interpolation";
    else if ( not this->uField.selected() ) uField = "none";

    std::string aField;
    if ( this->aField.density ) aField = " density,";
    if ( this->aField.velocity ) aField += " velocity,";
    if ( this->aField.velocity_gradient ) aField += " velocity gradient,";
    if ( this->aField.velocity_divergence ) aField += " velocity divergence,";
    if ( this->aField.velocity_shear ) aField += " velocity shear,";
    if ( this->aField.velocity_vorticity ) aField += " velocity vorticity,";
    if ( this->aField.velocity_std ) aField += " velocity standard deviation,";
    if ( this->aField.scalar ) aField += " scalar,";
    if ( this->aField.scalar_gradient ) aField += " scalar gradient,";
    if ( not this->aField.selected() ) aField = "none";

#ifdef PHASE_SPACE
    std::string interpolationMethod = "PS-DTFE";
#else
    std::string interpolationMethod = "DTFE";
#endif
    if ( this->CIC ) interpolationMethod = "CIC";
    else if ( this->NGP ) interpolationMethod = "NGP";
    else if ( this->TSC ) interpolationMethod = "TSC";
    else if ( this->PCS ) interpolationMethod = "PCS";
    else if ( this->Voronoi ) interpolationMethod = "Voronoi, nearest particle";
    else if ( this->SPH )
    {
        char temp[100];
        snprintf( temp, sizeof(temp), "%d neighbors", this->SPH_neighbors );
        interpolationMethod = "SPH ";
        interpolationMethod += temp;
    }

    std::string inFileType = "unknown";
    if ( this->inputFileType==101 ) inFileType = "Gadget multiple files";
    else if ( this->inputFileType==105 ) inFileType = "Gadget HDF5 file/files";
    else if ( this->inputFileType==111 ) inFileType = "text file with positions (first 3 columns and weights in 4th column)";

    std::string outFileType = "unknown";
    if ( this->outputFileType==101 ) outFileType = "binary file";
    else if ( this->outputFileType==100 ) outFileType = "density binary file";
    else if ( this->outputFileType==110 ) outFileType = "text file";


    if ( MESSAGE::shortOnly( verboseLevel ) ) this->printShortOptions();
    if ( verboseLevel==1 ) return;
    MESSAGE::Message message( verboseLevel );
    message << MESSAGE::banner("RUN CONFIGURATION");
    message << MESSAGE::cBold() << "RUNNING: " << this->programOptions << MESSAGE::cReset() << "\n\n";
    message << MESSAGE::cCyan() << "The settings of this run:" << MESSAGE::cReset() << "\n"
            << "\t unaveraged field(s)    : " << uField << "\n"
            << "\t averaged field(s)      : " << aField << "\n"
            << "\t interpolation method   : " << interpolationMethod << "\n"
            << "\t input data file        : " << ( poisson>0 ? "none, random particles" : this->inputFilename ) << "\n"
            << "\t input data file type   : " << this->inputFileType << " - " << inFileType << "\n"
            << "\t input data blocks      : " << MESSAGE::printElements( this->readParticleData, "  " ) << "\n"
            << "\t input particle species : " << MESSAGE::printElements( this->readParticleSpecies, "  " ) << "\n"
            << "\t output file            : " << this->outputFilename << "\n"
            << "\t output file type       : " << this->outputFileType << " - " << outFileType << "\n";
    if ( not this->gridSize.empty() )
        message << "\t grid size              : " << MESSAGE::printElements( this->gridSize, "  " ) << (this->regionOn ? "   for the box region selected by the user\n" : "   for the full particle box\n" );
    else
        message << "\t grid size              : none specified at the moment";
    if ( not boxCoordinates.isNullBox() )
        message << "\t box coordinates        : [" << MESSAGE::printElements( boxCoordinates, ", " ) << "]\n";
    if ( this->periodic )
        message << "\t computing the grid interpolation in a PERIODIC box\n";


    if ( this->regionOn )
    {
        char const axisName[] = "xyz";
        message << "\t computing the grid interpolation only for the user specified region of coordinates:\n";
        for (int d=0; d<NO_DIM; ++d)
            message << "\t\t " << axisName[d] << " extension : " << region[2*d] << "   " << region[2*d+1] << (regionMpcOn?"  Mpc":"  box length") << "\n";
    }


    if ( this->partitionOn )
    {
        message << "\t splitting the data in  : " << MESSAGE::printElements( partition, "  ") << "   separate data sets on which to apply the Delaunay triangulation.\n";
        if ( this->partNo>=0 )
            message << "\t computing grid interpolation ONLY for data set " << partNo << " of the partitioned data\n";
    }
    if ( this->maxConcurrent>0 )
        message << "\t max concurrent triangs : " << this->maxConcurrent << "   (capping concurrent Delaunay triangulations to bound peak memory)\n";
#ifdef PHASE_SPACE
    // the merge order (index order, staged, is the default): said when the run is split, or asked for
    if ( this->partitionOn or this->psOrderedMergeFlag or this->psCompletionOrderMergeFlag )
    {
        if ( this->psOrderedMerge )
            message << "\t partition merge order  : partition index (bit-reproducible sums; staged, the default"
                    << ( this->psResume and this->psCompletionOrderMergeFlag ? "; --resume overrides --ps-merge completion-order" : "" )
                    << ")\n";
        else
            message << "\t partition merge order  : completion order (--ps-merge completion-order; not bit-reproducible)\n";
    }
    if ( this->psNoOverlap )
        message << "\t look-ahead tessellation: off (--no-overlap)\n";
    else if ( this->psLookAheadOffBudget )
        message << "\t look-ahead tessellation: off (one partition plus the look-ahead does not fit the memory budget)\n";
#endif
#ifndef PHASE_SPACE
    if ( this->stdNoOverlap )
        message << "\t look-ahead tessellation: off (--no-overlap)\n";
    else if ( this->stdLookAheadOffBudget )
        message << "\t look-ahead tessellation: off (the busiest partition plus the look-ahead does not fit the memory budget)\n";
#endif
    if ( this->partitionGiven and not this->partitionOn )
        message << "\t splitting the data in  : 1   (--partition 1: a single triangulation, no auto-selected split)\n";
    if ( not this->partitionOn and not this->partitionGiven and not this->maxConcurrentOn and this->partNo<0 and not this->redshiftConeOn )
        message << "\t partition/concurrency  : auto (chosen from the data size, grid, fields and available RAM once the input is read; pass --partition / --max-concurrent to override)\n";


    if ( not this->paddingLength.isNullBox() )
    {
        char const padAxisName[] = "xyz";
        message << "\t padding length:\n";
        for (int d=0; d<NO_DIM; ++d)
            message << "\t\t " << padAxisName[d] << " axis : " << paddingLength[2*d] << "   " << paddingLength[2*d+1] << (paddingMpcOn?"  Mpc":"  box length") << "\n";
    }
    else
        message << "\t number padding particles: " << this->paddingParticles << "\n";
#ifndef PHASE_SPACE
    // suppressed in PS-DTFE: no dummy-boundary-test particles, and it uses nSub^NO_DIM
    // sub-grid averaging instead of the Monte-Carlo grid-cell averaging reported below
    if ( this->DTFE and this->testPaddedBoundaries )
        message << "\t the DTFE computation will add DUMMY TEST particles to test the efficiency of the padding\n";


    if ( this->aField.selected() and this->DTFE )
    {
        std::string averagingMethod;
        if ( this->method==1 ) averagingMethod = "Monte Carlo sampling using quasi-random points inside the Delaunay cells";
        else if ( this->method==2 ) averagingMethod = "Monte Carlo sampling using random points inside the sampling cells";
        else averagingMethod = "unknown";
        message << "\t volume averaging method: " << this->method << " - " << averagingMethod << "\n"
                << "\t number sampling points : " << this->noPoints << "\n";
        if ( this->method==2 )
            message << "\t random generator seed  : " << this->randomSeed << "\n";
        if ( averageDensity>Real(0.) )
            message << "\t density scaling value  : " << averageDensity << "\n";
        // the device of the '_a' work and why (checkGpuOptions), on the GPU and on the CPU alike (empty only for a
        // caller that prints without readOptions)
        if ( not this->deviceLine.empty() )
            message << "\t '_a' interpolation     : " << this->deviceLine << "\n";
    }
#endif


    if ( redshiftConeOn )
        message << "\t Computing the grid interpolation to a redshift cone grid of coordinates " << (NO_DIM==2? "[r_min, r_max, psi_min, psi_max]" : "[r_min, r_max, theta_min, theta_max, psi_min, psi_max]") << " = [" << MESSAGE::printElements( redshiftCone, ", " ) << "]\n"
            << "\t The origin of the light cone is (x,y,z) : (" << MESSAGE::printElements( originPosition, ", " ) << ")\n";

#ifdef PHASE_SPACE
    message << "\t PS-DTFE mode           : enabled (triangulation in Lagrangian space)\n";
    if ( this->aField.selected() )
    {
        int nSubPts = 1;
        for (int d=0; d<NO_DIM; ++d) nSubPts *= (this->psAvgSubsamples<1 ? 1 : this->psAvgSubsamples);
        if ( not this->psExactDeposit )   // the exact deposit clips: its 'grid deposit' line names where it still reads nSub
            message << "\t avg sub-samples (nSub) : " << this->psAvgSubsamples << "   ("
                    << ( nSubPts == 1 ? std::string( "one point per '_a' cell, at its centre: noisy per-cell values, smooth before use" )
                                      : "each '_a' cell volume-averaged over nSub^" + std::to_string( NO_DIM ) + " = "
                                        + std::to_string( nSubPts ) + " points: more points, a smoother cell average and more time" )
                    << ")\n";
    }
    // the device of the deposit and why (checkGpuOptions), on the GPU and on the CPU alike, for every run whose
    // deposit makes a field, averaged or not (empty only for a caller that prints without readOptions)
    if ( ( this->aField.selected() or this->uField.selected() ) and not this->deviceLine.empty() )
        message << "\t PS deposit             : " << this->deviceLine << "\n";
    // with the option only the rule is known here: the read decides, and readInputData says when the file is not read
    if ( this->psElements == "smooth" and not this->lagrangianInputFilename.empty() )
        message << "\t Lagrangian positions   : '" << this->lagrangianInputFilename
                << "' (--ps-lagrangian-input, matched by ParticleIDs)\n";
    else if ( not this->lagrangianInputFilename.empty() )
        message << "\t Lagrangian positions   : the snapshot's 'InitialCoordinates' when it has them, else '"
                << this->lagrangianInputFilename << "' (--ps-lagrangian-input, matched by ParticleIDs)\n";
    else
        message << "\t Lagrangian positions   : read from 'InitialCoordinates' dataset in main input file\n";
    if ( this->psServe )
        message << "\t point evaluation       : interactive server on stdin/stdout (--serve; per-stream density: linear"
                << ( this->psVertexMass ? ", vertex-share masses" : "" )
                << ", volume-weighted stream means"
                << (this->partitionGiven ? ", composite of partition tessellations" : "")
                << (this->psPtsScalar ? ", scalar values" : "")
                << (this->psPtsLagrangian ? ", Lagrangian positions" : "") << ")\n";
    if ( not this->psSamplePointsFile.empty() )
        message << "\t point evaluation       : at the sample points in '" << this->psSamplePointsFile
                << "' (per-stream density: linear"
                << ( this->psVertexMass ? ", vertex-share masses" : "" )
                << ", volume-weighted stream means"
                << (this->psPerStream ? ", writing per-stream records" : "")
                << (this->psPerStreamIds ? " + stream ids" : "")
                << (this->psPtsDenGrad ? ", writing density gradients" : "")
                << (this->psPtsVelGrad ? ", writing velocity gradients" : "")
                << (this->psPtsScalar ? ", writing scalar values" : "")
                << (this->psPtsLagrangian ? ", writing Lagrangian positions" : "") << ")\n";
    if ( this->psCaustics )
        message << "\t caustic flagging       : writing the fold-caustic cell flag to '.caustic' (--ps-caustics)\n";
    if ( not this->periodic )
        message << "\t Lagrangian domain      : "
                << ( this->psAlphaShape > Real(0.) ? "alpha shape, tetrahedra with circumradius <= " : "the whole convex hull (--ps-alpha-shape 0)" );
    if ( not this->periodic and this->psAlphaShape > Real(0.) )
        message << this->psAlphaShape << " mean particle spacings (--ps-alpha-shape)";
    if ( not this->periodic )
        message << "\n";
    if ( this->psHaloRelease > Real(0.) )
        message << "\t halo-interior release  : tetrahedra with rho_geo/rho_bar > " << this->psHaloRelease
                << " deposit monolithically at their centroid cell (--ps-halo-release; mass-conserving)\n";
    // which deposit runs, and why (resolveAverageMode): the exact one drives every grid pass, so it is named whenever
    // it runs; the sampled one where an '_a' field of the PS-DTFE method asks for it
    if ( this->psPointValues )
        message << "\t grid values            : at the cell centres, no averages over the cells (--point-values)\n";
    else if ( this->psExactDeposit )
        message << "\t grid deposit           : EXACT tetrahedron-cell intersection moments (" << this->averageModeSource << "; "
                << ( this->psMap ? "from the tetrahedra's edges, map_sweep.h"
                     : this->psUseMetal ? "z-sweep on the GPU"
                     : ( NO_DIM == 3 && Env::integer( "LAMINA_TEST_EXACT_R3D", 0 ) == 0 )
                       ? "cell volumes and moments from the faces in projection, exact_proj.h"
                       : "r3d clipping" ) << "; count "
                << ( this->psAvgSubsamples < 1 ? 1 : this->psAvgSubsamples )
                << ( this->aField.selected()
                     ? " only for a tetrahedron too thin to clip and the sub-grid ring in the '_a' pass)\n"
                     : " not used: the unaveraged pass samples a tetrahedron too thin to clip at one point)\n" );
    else if ( this->aField.selected() and this->DTFE and not this->Voronoi and not this->averageModeSource.empty() )
        message << "\t grid deposit           : SAMPLED on nSub^" << NO_DIM << " sub-points (" << this->averageModeSource << ")\n";
    // the velocity moments' weighting, in every PS-DTFE run: the readers of a run log (python/dtfelib/io.py
    // run_velocity_weighting, tests/reference/gui/results.py) take this line as the record that its grids' velocity moments
    // are volume-weighted
    message << "\t velocity moments       : volume-weighted (the dispersion mass-weighted)\n";
    // the velocity gradient's route (checkGpuOptions), where a field built on the gradient is computed: the mean flow's
    // from the face sums, or the stream average of each stream's own gradient and why ('.a_velDivStreams' comes with an
    // '_a' field of that family only)
    bool const aGradient = this->aField.velocity_gradient or this->aField.selectedVelocityDerivatives();
    if ( aGradient or this->uField.velocity_gradient or this->uField.selectedVelocityDerivatives() )
    {
        if ( this->faceGradient )
            message << "\t velocity gradient      : from EXACT FACE sums, the gradient of the volume-weighted MEAN "
                       "velocity (" << this->faceGradientSource
                    << ( aGradient and not this->psNoStreamAverage and ( this->psStreamTwinsAllowed & 8u ) ? "; '.a_velDivStreams' holds the stream average's divergence" : "" )
                    << "; '--per-tet-gradient' keeps the stream average)\n";
        else
            message << "\t velocity gradient      : the stream average of each stream's own gradient ("
                    << this->faceGradientSource << ")\n";
    }
#else
    if ( this->psServe )
        message << "\t point evaluation       : interactive server on stdin/stdout (--serve; standard DTFE interpolant"
                << (this->partitionGiven ? ", composite of partition tessellations" : "")
                << (this->psPtsScalar ? ", scalar values" : "") << ")\n";
    if ( not this->psSamplePointsFile.empty() )
        message << "\t point evaluation       : at the sample points in '" << this->psSamplePointsFile
                << "' (standard DTFE interpolant, 0/1 coverage"
                << (this->psPtsDenGrad ? ", writing density gradients" : "")
                << (this->psPtsVelGrad ? ", writing velocity gradients" : "")
                << (this->psPtsScalar ? ", writing scalar values" : "") << ")\n";
    // which '_a' average runs, and why (resolveAverageMode): for the DTFE method's '_a' fields
    if ( this->aField.selected() and this->DTFE and not this->Voronoi and not this->averageModeSource.empty() )
    {
        if ( this->exactAverage )
            message << "\t volume averaging       : EXACT cell-tetrahedron integration of the linear interpolant (" << this->averageModeSource << ( this->gpuPicked ? "; r3d, or a z-sweep on the GPU; --subsamples ignored)\n" : "; r3d, or a z-sweep on the GPU with --gpu; --subsamples ignored)\n" );
        else
            message << "\t volume averaging       : SAMPLED (" << this->averageModeSource << ")\n";
    }
    if ( this->faceGradient )   // the source is empty only for a library caller that sets faceGradient itself
        message << "\t velocity gradient      : from EXACT FACE integrals of the interpolant (Gauss; "
                << ( this->faceGradientSource.empty() ? std::string() : this->faceGradientSource + "; " )
                << "'--per-tet-gradient' for the deposit's own)\n";
    else if ( this->perTetGradient or this->uField.velocity_gradient or this->uField.selectedVelocityDerivatives()
              or this->aField.velocity_gradient or this->aField.selectedVelocityDerivatives() )
        message << "\t velocity gradient      : each tetrahedron's own, added up by the deposit ("
                << this->faceGradientSource << ")\n";
#endif
    // the triangulation's insert (both binaries)
    if ( this->psParallelTriangulation )
#if NO_DIM==3
    {
        if ( this->parallelTriangulationForced )
            message << "\t triangulation          : parallel insertion for every tessellation (--parallel-triangulation; the sums in walk order are then not bit-reproducible run to run)\n";
        else
            message << "\t triangulation          : parallel insertion for tessellations of at least " << parallelInsertMinPoints << " points where more than one core is free (the default; --sequential-triangulation keeps the bit-reproducible insert)\n";
    }
#else
        message << "\t triangulation          : sequential (the parallel insertion is 3D only)\n";
#endif
    else
#if defined(PARALLEL_TRIANGULATION) && NO_DIM==3
        message << "\t triangulation          : sequential insertion (bit-reproducible; --parallel-triangulation builds on several cores where they are free)\n";
#else
        message << "\t triangulation          : sequential insertion (this build has no parallel insert: TBB=auto/1 or TBB_STD=1 with the tbb library)\n";
#endif
    message << this->runModeLine();
#ifdef PHASE_SPACE
    // the GPU share of a GPU run: 'auto', the default, where it is resolved (DTFE.cpp psResolveGpuShare: the exact
    // deposit of a build with the 3D GPU deposit); 'mixed' or a number given on any GPU run
#ifdef GPU_PATH_BUILT
    bool const autoShareResolved = this->psExactDeposit;
#else
    bool const autoShareResolved = false;
#endif
    if ( this->psUseMetal and ( this->psGpuShareSpec != -1 or autoShareResolved ) )
        message << "\t GPU share              : " << this->psGpuShareText << " ("
                << ( this->psGpuShareSpec == -2 ? "the GPU and the free cores in every mode, resolved with the plan"
                     : this->psGpuShareSpec == -3 ? "the free device takes each partition, in the partition loop"
                     : this->psGpuShareSpec == -4 ? "these partitions on the GPU, the others on the free cores"
                     : this->psGpuShareSpec < 0 ? "the run mode's share, resolved with the plan" : "--gpu-share" )
                << ")\n";
#endif
    message << "\t 1Mpc = " << MpcValue << " in units of input data.\n";
    if ( poisson>0 )
        message << "\t Particle positions will be generated randomly. Particle number = " << (NO_DIM==2? poisson*poisson : poisson*poisson*poisson) << ".\n";

#ifdef REDSHIFT_SPACE
    if ( transformToRedshiftSpaceOn )
        message << "\t Transforming from position-space to redshift space using the velocity along the direction :  ( " << MESSAGE::printElements( transformToRedshiftSpace, ", " ) << " )\n";
#endif


    message << "\n" << MESSAGE::Flush;
    if ( this->gridSize.empty() )
    {
        MESSAGE::Warning warning( verboseLevel );
        warning << noGridText << MESSAGE::EndWarning;
    }
}


static void shortLine(MESSAGE::Message &message, std::string const &label, std::string const &text)
{
    message << MESSAGE::cYellowD() << "   " << label << std::string( label.size()<18 ? 18-label.size() : 1, ' ' ) << ": " << MESSAGE::cReset() << text << "\n";
}

#ifdef PHASE_SPACE
void User_options::sayInitialPositions(bool const inSnapshot) const
{
    static bool said = false;                   // (a run that gives up its particle store reads them again)
    std::string const &file = this->lagrangianInputFilename;
    if ( file.empty() or said ) return;
    said = true;
    MESSAGE::Message shorter( MESSAGE::shortOnly( verboseLevel ) ), message( verboseLevel );
    shortLine( shorter, "initial positions", inSnapshot ? "the snapshot's own ('" + file + "' is not read)" : file );
    if ( inSnapshot )                           // (the full header names the file)
        message << "\t Lagrangian positions: the snapshot's 'InitialCoordinates'; '" << file << "' (--ps-lagrangian-input) was not read\n";
    shorter << MESSAGE::Flush;
    message << MESSAGE::Flush;
}
#endif


// The short log's header: what the run reads, makes and how. The lines that a program reads back from a saved log
// (src/analysis/runlog.cc, python/dtfelib/io.py: command, average, gradient, moments, device, run mode) begin as the full
// header's do.
void User_options::printShortOptions()
{
    MESSAGE::Message message( MESSAGE::shortOnly( verboseLevel ) );
    auto line = [&](std::string const &label, std::string const &text) { shortLine( message, label, text ); };
    message << "\n" << MESSAGE::cBold() << "RUNNING: " << this->programOptions << MESSAGE::cReset() << "\n\n";
    line( "input", poisson>0 ? "no snapshot, " + std::to_string( NO_DIM==2? poisson*poisson : poisson*poisson*poisson ) + " random particles"
                             : this->inputFilename );
    if ( this->psServe )
        line( "output", "point values on request (--serve)" );
    else
    {
        line( "output", this->outputFilename );
        std::string grid = this->gridSize.empty() ? "from the input file" : MESSAGE::printElements( this->gridSize, " x " );
        grid += this->periodic ? ", periodic box" : ", open box";
        if ( this->regionOn )
            grid += ", region " + MESSAGE::printElements( this->region.coords, " " ) + ( this->regionMpcOn ? " Mpc" : " box lengths" );
        line( "grid", grid );
        if ( this->redshiftConeOn ) line( "redshift cone", MESSAGE::printElements( this->redshiftCone.coords, " " ) );
        line( "fields", this->fieldNames );
    }
    if ( not this->psSamplePointsFile.empty() ) line( "points", this->psSamplePointsFile );
    std::string method;
    if ( this->CIC ) method = "CIC";
    else if ( this->NGP ) method = "NGP";
    else if ( this->TSC ) method = "TSC";
    else if ( this->PCS ) method = "PCS";
    else if ( this->Voronoi ) method = "Voronoi, nearest particle";
    else if ( this->SPH ) method = "SPH, " + std::to_string( this->SPH_neighbors ) + " neighbours";
    if ( not method.empty() ) line( "method", method );
    bool const aGradient = this->aField.velocity_gradient or this->aField.selectedVelocityDerivatives();
    bool const gradient = aGradient or this->uField.velocity_gradient or this->uField.selectedVelocityDerivatives();
    bool const average = this->aField.selected() and this->DTFE and not this->Voronoi and not this->averageModeSource.empty();
#ifdef PHASE_SPACE
    if ( this->psElements != "delaunay" ) line( "cells", this->psElements );
    if ( this->psPointValues )
        line( "grid values", "at the cell centres, no averages" );
    else if ( this->psExactDeposit )
        line( "grid deposit", "EXACT tetrahedron-cell intersection moments" );
    else
    {
        if ( average ) line( "grid deposit", "SAMPLED" );
        if ( this->aField.selected() ) line( "avg sub-samples (nSub)", std::to_string( this->psAvgSubsamples ) );
    }
    line( "velocity moments", "volume-weighted" );
    if ( gradient )
        line( "velocity gradient", this->faceGradient ? "from EXACT FACE sums (of the mean velocity)" : "the average of each stream's own" );
    if ( ( this->aField.selected() or this->uField.selected() ) and not this->deviceLine.empty() )
        line( "PS deposit", this->deviceLine );
#else
    if ( average )
        line( "volume averaging", this->exactAverage ? "EXACT cell-tetrahedron integration" : "SAMPLED" );
    if ( this->faceGradient )
        line( "velocity gradient", "from EXACT FACE integrals" );
    else if ( this->perTetGradient or gradient )
        line( "velocity gradient", "each tetrahedron's own" );
    if ( this->aField.selected() and this->DTFE and not this->deviceLine.empty() )
        line( "'_a' interpolation", this->deviceLine );
#endif
    line( "run mode", std::string( runModeName( this->runMode ) ) + ", " + std::to_string(
              this->coreBudgetNote.rfind( "kept:", 0 ) == 0 ? runModeState().ompDefault : this->coreBudget ) + " threads" +
              ( this->coreBudgetNote.rfind( "limited:", 0 ) == 0 ? " (" + this->coreBudgetNote + ")" : std::string() ) );
    message << "\n" << MESSAGE::Flush;
    if ( this->gridSize.empty() and verboseLevel==1 )      // (else the whole header says it)
    {
        MESSAGE::Warning warning( verboseLevel );
        warning << noGridText << MESSAGE::EndWarning;
    }
}




// Parses the command line and, with '--config', the configuration file into 'vm' (the command line wins: boost keeps
// the value stored first), and only then notifies: every bound member is written from its key.
void User_options::parseOptions(int argc, char *argv[], po::options_description &allOptions,
                                po::positional_options_description &p, po::variables_map &vm,
                                MESSAGE::Message &showMessage)
{
    try
    {
        po::store( po::command_line_parser(argc, argv).options(allOptions).positional(p).run(), vm );
    }
    catch (exception& e)
    {
        throwError( "When reading the command line program options:\n\t\"", e.what(), "\"\n" );
    }
    catch (...)
    {
        throwError( "Unknown error when reading the command line program options!" );
    }



    if ( vm.count("config") )
    {
        std::string const file = vm["config"].as<std::string>();   // (configFilename is written by the notify below)
        ifstream ifs( file.c_str() );
        if (!ifs)
            showMessage << "~~~ERROR~~~ Can not open the configuration file '" << file << "'.\n";
        else
        {
            try
            {
                store( parse_config_file( ifs, allOptions ), vm );
            }
            catch (exception& e)
            {
                throwError( "When reading the configuration file program options:\n\t\"", e.what(), "\"\n" );
            }
            catch (...)
            {
                throwError( "Unknown error when reading the configuration file program options!" );
            }
        }
    }

    try
    {
        po::notify(vm);
        this->autoTuneReport = this->autoTuneReport or this->planFromHeader;
    }
    catch (exception& e)
    {
        throwError( "When reading the program options:\n\t\"", e.what(), "\"\n" );
    }
}


// Stops when the input or output file is missing, else prints the help '--help' / '--full-help' ask for.
void User_options::checkFileNameOptions(char *argv[], bool getFileNames, po::options_description &visibleOptions,
                                        po::variables_map &vm, MESSAGE::Message &showMessage)
{
    bool const fullHelp = vm.count("full-help");
    bool const random = vm.count("poisson");        // no snapshot is read: a name alone is the output's
    if ( random and not vm.count("output-file") )
        this->outputFilename = this->inputFilename;
    if ( random )
        this->inputFilename.clear();
    bool const inputName = vm.count("input-file") or random;
    bool const outputName = vm.count("output-file") or ( random and vm.count("input-file") );
    if ( not (vm.count("help") or fullHelp) and not inputName and getFileNames )
        showMessage << "~~~ ERROR ~~~ No input file: give the snapshot first, then the output name. '--help' shows how.\n";
    else if ( not (vm.count("help") or fullHelp) and not outputName and getFileNames )
        showMessage << "~~~ ERROR ~~~ No output name: give one" << ( random ? "" : " after the snapshot" ) << ". '--help' shows how.\n";
    if ( not (vm.count("help") or fullHelp) and (not inputName or not outputName) and getFileNames )
        exit( EXIT_FAILURE );

    if ( vm.count("help") )
        this->shortHelp( argv[0] );
    else if ( fullHelp )
        this->helpInformation( visibleOptions, argv[0] );
}


// Refuses mutually exclusive options and options given without the option they depend on.
static void checkConflictingOptions(po::variables_map &vm)
{
    conflicting_options(vm, "sph", "tsc");
    conflicting_options(vm, "sph", "cic");
    conflicting_options(vm, "sph", "pcs");
    conflicting_options(vm, "cic", "tsc");
    conflicting_options(vm, "cic", "pcs");
    conflicting_options(vm, "tsc", "pcs");
    conflicting_options(vm, "ngp", "cic");
    conflicting_options(vm, "ngp", "tsc");
    conflicting_options(vm, "ngp", "pcs");
    conflicting_options(vm, "ngp", "sph");
    conflicting_options(vm, "voronoi", "ngp");
    conflicting_options(vm, "voronoi", "cic");
    conflicting_options(vm, "voronoi", "tsc");
    conflicting_options(vm, "voronoi", "pcs");
    conflicting_options(vm, "voronoi", "sph");
    conflicting_options(vm, "voronoi", "redshift-cone");
    conflicting_options(vm, "region", "region-mpc");
    conflicting_options(vm, "padding", "padding-mpc");

    option_dependency(vm, "partition-index", "partition");
    option_dependency(vm, "redshift-cone", "cone-origin");
}


// Reads the main options: '--grid', '--box', '--input-format' and '--periodic'.
void User_options::readMainOptions(po::variables_map &vm)
{
    if ( vm.count("grid") )
    {
        int const temp = this->gridSize.size();
        if ( temp==1 ) {
            this->gridSize = std::vector<size_t>(NO_DIM, this->gridSize.at(0));
        } else if ( temp!=NO_DIM ) {
            throwError( "You can only insert 1 or ", NO_DIM, " values for the '-g [ --grid ]' option (e.g. '-g 256' or '-g 128 256 256')." );
        }
        for (size_t i=0; i<this->gridSize.size(); ++i) {
            lowerBoundCheck( this->gridSize[i], size_t(1), "the values of option '-g [ --grid ]'" );
        }
    }
    else if ( this->psServe )
        this->gridSize = std::vector<size_t>( NO_DIM, size_t(2) );   // --serve writes no grid: skip the default-size grid allocations
    if ( vm.count("box") )      // read the box coordinates
    {
        int const temp = vm["box"].as< std::vector<Real> >().size();
        if ( temp!=2*NO_DIM ) throwError( "You need to specify ", 2*NO_DIM, " arguments with the option '--box'." );

        boxCoordinates.coords = vm["box"].as< std::vector<Real> >();
        for (int i=0; i<NO_DIM; ++i)
            if( boxCoordinates[2*i+1]<boxCoordinates[2*i]) throwError( "The right coordinate of the box encompassing the data along axis " , i+1, " (1=x, 2=y, 3=z) must be larger than the left coordinate of the box. This is not the case in the arguments supplied to '--box' option." );
        userGivenBoxCoordinates = true;
    }
    if ( vm.count("input-format") )    // file type, data blocks to read, and particle species to read
    {
        std::vector<int> temp = vm["input-format"].as< std::vector<int> >();
        inputFileType = temp[0];
        if ( temp.size()>=2 )   // data blocks
            for (size_t i=0; i<readParticleData.size(); ++i)
            {
                readParticleData[i] = temp[1] % 2;
                temp[1] /= 2;
            }
        if ( temp.size()>=3 )   // particle species
            for (size_t i=0; i<readParticleSpecies.size(); ++i)
            {
                readParticleSpecies[i] = temp[2] % 2;
                temp[2] /= 2;
            }
    }
    if ( vm.count("periodic") )
        this->periodic = this->periodicInput = true;
}


// Reads the '--field' choices (density_a when none is given).
void User_options::readFieldOptions(po::variables_map &vm)
{
    this->fieldNames = vm.count("field") ? MESSAGE::printElements( vm["field"].as< std::vector<std::string> >() ) : "density_a";
    if ( vm.count("field") )
    {
        for (size_t i=0; i<vm["field"].as< std::vector<std::string> >().size(); ++i)
        {
            std::string field = vm["field"].as< std::vector<std::string> >().at(i);
            bool uFieldOption = this->uField.updateChoices( field, "triangulation", "density", "velocity", "gradient", "divergence", "shear", "vorticity", "", "scalar", "scalarGradient", "dispersion" );
            bool aFieldOption = this->aField.updateChoices( field, "", "density_a", "velocity_a", "gradient_a", "divergence_a", "shear_a", "vorticity_a",  "velocityStd_a", "scalar_a", "scalarGradient_a", "dispersion_a" )
                                or this->aField.updateExactExtras( field );
            if ( field == "momentum" or field == "densityGradient" or field == "velocityRho" or field == "divergenceRho"
                 or field == "shearRho" or field == "vorticityRho" )
                throwError( "'" + field + "' has no unaveraged form: '" + field + "_a' is its exact cell average." );
            if ( not(uFieldOption or aFieldOption) ) throwError( "Unknown value '" + field + "' for the option '--field'." );
        }
    }
    else
        this->aField.density = true;
#ifdef PHASE_SPACE
    if ( vm.count("ps-stream-twins") )
    {
        unsigned mask = 0u;
        std::vector<std::string> const names = vm["ps-stream-twins"].as< std::vector<std::string> >();
        for (std::string const &t : names)
        {
            if ( t == "gradient" ) mask |= 1u;
            else if ( t == "shear" ) mask |= 2u;
            else if ( t == "vorticity" ) mask |= 4u;
            else if ( t == "divergence" ) mask |= 8u;
            else if ( t == "all" ) mask |= 15u;
            else if ( t != "none" )
                throwError( "Unknown value '" + t + "' for the option '--ps-stream-twins' (divergence, gradient, shear, vorticity, all or none)." );
            if ( ( t == "all" or t == "none" ) and names.size() > 1 )
                throwError( "'--ps-stream-twins " + t + "' stands alone." );
        }
        this->psStreamTwinsAllowed = mask;
    }
#endif
#ifndef PHASE_SPACE
    // the dispersion between streams exists only in PS-DTFE: this binary would leave its grids empty, which the
    // sub-domain merge then reads (an internal error in 3D, a segfault in 2D)
    if ( this->uField.velocity_dispersion or this->aField.velocity_dispersion )
        throwError( "'dispersion' and 'dispersion_a' (the mass-weighted velocity dispersion between streams) are PS-DTFE fields: the standard DTFE interpolant has one velocity at each point, so it has no dispersion to compute. Run PS-DTFE for them." );
#endif
}


// Reads and checks '--grid-window', '--region' and '--region-mpc'.
void User_options::readRegionOptions(po::variables_map &vm)
{
    if ( vm.count("grid-window") )
    {
        this->psWindow = vm["grid-window"].as< std::vector<Real> >();
        if ( this->psWindow.size() != size_t(2*NO_DIM) )
            throwError( "'--grid-window' needs 2*NO_DIM values: x0 x1 y0 y1 z0 z1 (the output coordinates)." );
        for (int d = 0; d < NO_DIM; ++d)
            if ( not (this->psWindow[2*d] < this->psWindow[2*d+1]) )
                throwError( "'--grid-window': each axis needs lower < upper." );
        this->psWindowOn = true;
#ifndef PHASE_SPACE
        throwError( "'--grid-window' is a PS-DTFE option (the standard binary crops a region with '--region-mpc')." );
#endif
        if ( vm.count("region") or vm.count("region-mpc") or vm.count("partition-index") )
            throwError( "'--grid-window' cannot be combined with '--region', '--region-mpc' or '--partition-index'." );
    }
    if ( vm.count("region-mpc") )
        this->regionMpcOn = true;
    if ( vm.count("region-mpc") or vm.count("region") )
    {
        this->regionOn = true;
        size_t temp = 0;
        if (this->regionMpcOn)
        {
            temp = vm["region-mpc"].as< std::vector<Real> >().size();
            this->region.coords = vm["region-mpc"].as< std::vector<Real> >();
        }
        else
        {
            temp = vm["region"].as< std::vector<Real> >().size();
            this->region.coords = vm["region"].as< std::vector<Real> >();
        }
        if ( temp!=2*NO_DIM ) throwError( "You have to insert ", 2*NO_DIM, " values for the '--region' or '--region-mpc' option (e.g. '--region 0.4 0.6 0.3 0.7 0.45 0.55')." );
        for (int i=0; i<NO_DIM; ++i)
            if( region[2*i+1]<region[2*i]) throwError( "The right coordinate of the region of interest along axis ", i+1, " (1=x, 2=y, 3=z) must be larger than the left coordinate. This is not the case in the arguments supplied to '--region' option." );
    }
}


#ifdef PHASE_SPACE
// The count an EXACT PS-DTFE run without '--subsamples' keeps (resolveAverageMode). The exact deposit ignores it where it
// clips, but still reads it for the slivers r3d leaves with no piece (they fall through to the sampled path,
// ps_interpolation.cc) and for a partition sub-grid box's one-cell ring when above 1 (psSubgridBox). The sampled default is 1;
// 3 keeps an exact run's outputs byte for byte; a run with no '_a' field keeps it too (one point per grid pass).
static constexpr int kPsExactSliverSubsamples = 3;
#endif

// The '_a' average, EXACT (standard: cell integrals of the interpolant; PS-DTFE: the exact deposit) or SAMPLED, into
// exactAverage / psExactDeposit, with the reason averageModeSource gives the run log. First matching rule wins: both
// '--exact' and '--sampled': refused; '--sampled'; '--exact'; LAMINA_EXACT_AVERAGE=1 as '--exact', an off value as
// '--sampled' (a flag beats the pin); a sampling count or method given: sampled; else exact where it applies, else sampled
// silently. The exact default never turns a command line into an error (an explicit '--exact' refused elsewhere samples here).
void User_options::resolveAverageMode(po::variables_map &vm)
{
    if ( this->exactFlag and this->sampledFlag )
        throwError( "'--exact' and '--sampled' exclude each other: the '_a' cell averages are integrated exactly or sampled." );
#ifdef PHASE_SPACE
    if ( this->psMap and this->sampledFlag )
        throwError( "'--ps-map' is an exact deposit: drop '--sampled'." );
    if ( this->psAnnihilation and this->sampledFlag )
        throwError( "'--ps-annihilation' cuts the cells exactly: drop '--sampled'." );
#endif
    int const pin = Env::tristate( "LAMINA_EXACT_AVERAGE" );   // 1 = as '--exact', 0 = as '--sampled', -1 = unset or auto
    bool const otherMethod = vm.count("ngp") or vm.count("cic") or vm.count("tsc") or vm.count("pcs") or vm.count("sph") or vm.count("voronoi");
    Field a = this->aField;   // the '_a' fields the run computes
#ifndef VELOCITY
    a.deselectVelocity();
#endif
#ifndef SCALAR
    a.deselectScalar();
#endif
    bool exact = false;
    std::string source;       // empty: no header line (another method; PS-DTFE: no '_a' field)
#ifdef PHASE_SPACE
    // '--subsamples' has a default_value (1), so only .defaulted() tells a given one
    bool const countGiven = vm.count("subsamples") and not vm["subsamples"].defaulted();
    if ( this->sampledFlag ) source = "--sampled";
    else if ( this->exactFlag or this->psMap or this->psAnnihilation )
    {
        exact = true;
        source = this->exactFlag ? "--exact" : this->psMap ? "--ps-map" : "--ps-annihilation";
    }
    else if ( pin == 1 ) { exact = true; source = "--exact from LAMINA_EXACT_AVERAGE=1"; }
    else if ( pin == 0 ) source = "--sampled from LAMINA_EXACT_AVERAGE=0";
    else if ( countGiven ) source = "a --subsamples count was given; --exact deposits every tetrahedron exactly";
    else if ( not otherMethod and a.selected() ) { exact = true; source = "--exact, the default"; }
    // else another method, or no '_a' field: the sampled deposit (an unaveraged grid keeps its point values)
    this->psExactDeposit = exact;
    // the count's default (1) is the sampled '_a' deposit's alone: every other run without a count (an exact one, one
    // with no '_a' field, another method's) keeps kPsExactSliverSubsamples where it still reads the count
    bool const sampledAverage = not exact and not otherMethod and a.selected();
    if ( not countGiven and not sampledAverage ) this->psAvgSubsamples = kPsExactSliverSubsamples;
#else
    // .defaulted(): '--average-method' carries a default_value
    bool const methodGiven = vm.count("average-method") and not vm["average-method"].defaulted();
    bool const countGiven = vm.count("subsamples") or methodGiven;
    bool const cone = vm.count("redshift-cone") > 0;
    // where the default cannot be exact, the reason (the explicit '--exact' is refused there, or samples on a cone)
    char const *noExact = a.velocity_std ? "velocityStd_a has no exact form"
                        : cone ? "a redshift cone grid has no exact form" : nullptr;
#ifdef MY_SCALAR
    if ( noExact == nullptr ) noExact = "the MY_SCALAR build has no exact form";
#endif
    if ( this->sampledFlag ) source = "--sampled";
    else if ( this->exactFlag or pin == 1 )
    {
        exact = true;
        source = this->exactFlag ? "--exact" : "--exact from LAMINA_EXACT_AVERAGE=1";
        // a redshift cone grid samples its '_a' fields (method 2, updateEntries): a warning and the sampled average,
        // not a refusal -- unless the request is refused anyway (MY_SCALAR, another method, '--average-method 2',
        // velocityStd_a: checkGpuOptions and readAveragingOptions then say why)
        bool refused = otherMethod or a.velocity_std or ( methodGiven and this->method != 1 );
#ifdef MY_SCALAR
        refused = true;
#endif
        if ( cone and not refused )
        {
            MESSAGE::Warning warning( this->verboseLevel );
            warning << "'--exact' does not apply to a redshift cone grid: the '_a' fields are sampled there (volume averaging method 2)." << MESSAGE::EndWarning;
            exact = false;
            source = "a redshift cone grid has no exact form";
        }
    }
    else if ( pin == 0 ) source = "--sampled from LAMINA_EXACT_AVERAGE=0";
    else if ( countGiven ) source = "a sampling count or method was given; --exact integrates the cells exactly";
    else if ( not otherMethod and noExact == nullptr ) { exact = true; source = "--exact, the default"; }
    else if ( not otherMethod ) source = noExact;
    // else another method: sampled, no header line
    this->exactAverage = exact;
#endif
    this->averageModeSource = source;
}


// The run mode (run_mode.h) into runMode, with the reason the run log's 'run mode' line gives (runModeSource). First given
// wins: '--run-mode MODE' (exact lower case), LAMINA_RUN_MODE (any case; unset, empty or 'auto' is not given), else the
// default: performance inside a batch job (SLURM_JOB_ID or PBS_JOBID set and not empty), else balanced; any other word errors.
// PS-DTFE's '--gpu-share': 'auto' (default: the run mode's share, resolved with the plan), 'mixed' (auto's model in every run
// mode) or a fraction 0..1 kept in per mille; DTFE.cpp psResolveGpuShare decides where it applies. applyRunMode sets the levers.
void User_options::resolveRunMode(po::variables_map &vm)
{
    auto const modeOf = [](std::string const &w, RunMode &m)
    {
        if ( w == "gentle" ) m = RunMode::Gentle;
        else if ( w == "balanced" ) m = RunMode::Balanced;
        else if ( w == "performance" ) m = RunMode::Performance;
        else return false;
        return true;
    };
    for (int const level : this->coarseCopies)
        if ( level < 1 ) throwError( "'--coarse-copies' takes the copies' cells a side: '--coarse-copies 512 256'." );
    if ( gridCopies::fastReadOf( this->fastReadCopies ) < 0 )
        throwError( "Unknown value '", this->fastReadCopies, "' for '--fast-read-copies'; use 'main' (the density and the velocity) or 'all'." );
    if ( vm.count("run-mode") )
    {
        std::string const v = vm["run-mode"].as<std::string>();
        if ( not modeOf( v, this->runMode ) )
            throwError( "Unknown value '", v, "' for '--run-mode'; use 'gentle', 'balanced' (the default) or 'performance'." );
        this->runModeSource = "--run-mode " + v;
    }
    else
    {
        std::string const raw = Env::text( "LAMINA_RUN_MODE" );
        std::string const lo = Env::lower( raw.c_str() );
        if ( not lo.empty() and lo != "auto" )
        {
            if ( not modeOf( lo, this->runMode ) )
                throwError( "Unknown value '", raw, "' for LAMINA_RUN_MODE; use gentle, balanced or performance (in any case), or leave it unset (or 'auto') for the default." );
            this->runModeSource = "--run-mode " + lo + " from LAMINA_RUN_MODE=" + raw;
        }
        else if ( Env::isSet( "SLURM_JOB_ID" ) )
        {
            this->runMode = RunMode::Performance;
            this->runModeSource = "--run-mode performance, the default inside a batch job (SLURM_JOB_ID)";
        }
        else if ( Env::isSet( "PBS_JOBID" ) )
        {
            this->runMode = RunMode::Performance;
            this->runModeSource = "--run-mode performance, the default inside a batch job (PBS_JOBID)";
        }
        else
        {
            this->runMode = RunMode::Balanced;
            this->runModeSource = "--run-mode balanced, the default";
        }
    }
#ifdef PHASE_SPACE
    if ( vm.count("gpu-share") )
    {
        std::string const v = vm["gpu-share"].as<std::string>();
        this->psGpuShareText = v;
        if ( v == "auto" )
            this->psGpuShareSpec = -1;
        else if ( v == "mixed" )
            this->psGpuShareSpec = -2;
        else if ( v == "live" )
            this->psGpuShareSpec = -3;
        else if ( v.rfind( "list:", 0 ) == 0 )
        {
            if ( not psParseGpuList( v.substr( 5 ), this->psGpuList ) )
                throwError( "Unknown value '", v, "' for '--gpu-share'; a 'list:' value is the partition indices that deposit on the GPU, comma-separated (list:0,2,5; 'list:' alone puts none on it)." );
            this->psGpuShareSpec = -4;
        }
        else
        {
            // a fraction, the whole text a number from 0 to 1
            double f = -1.;
            size_t used = 0;
            try { f = std::stod( v, &used ); }
            catch (exception const &) { used = 0; }
            if ( used == 0 or used != v.size() or not std::isfinite( f ) or f < 0. or f > 1. )
                throwError( "Unknown value '", v, "' for '--gpu-share'; use a fraction from 0 to 1 (0.6: 60% of the partitions deposit on the GPU), 'auto' (the run mode's share), 'mixed' (the GPU and the free cores in every run mode), 'live' (whichever is free takes the next partition) or 'list:I,J,...' (these partitions on the GPU)." );
            this->psGpuShareSpec = std::lround( f * 1000. );
        }
    }
#endif
}


#ifdef PHASE_SPACE
// PS-DTFE's default velocity-gradient route: true = the face gradient wherever the run
// qualifies (faceGradientBlocker), as in standard DTFE; false = the stream average of each stream's own gradient unless
// '--face-gradient' or LAMINA_FACE_GRADIENT=1 asks for the face route. The drivers follow it (an empty FACE_GRADIENT
// passes neither flag); the launcher spells the route out on every job (tests/reference/gui/runspec.py face_gradient_env).
static constexpr bool kPsFaceGradientDefault = true;
#endif


// Why the face gradient (the velocity gradient from exact face integrals) is not this run's default route, or "" where it is:
// it is 3D, on the DTFE interpolant, not in the MY_SCALAR build; PS-DTFE's face sums are integrated beside the exact
// deposit, give the gradient of the VOLUME-weighted mean velocity and need every tetrahedron's faces (no halo release), and
// are its default only while kPsFaceGradientDefault says so. checkGpuOptions asks only when neither flag nor
// LAMINA_FACE_GRADIENT decides; the run then keeps the deposit's own gradient and the header's line gives this reason.
std::string User_options::faceGradientBlocker(po::variables_map const &vm) const
{
    std::string why;
    bool const otherMethod = vm.count("ngp") or vm.count("cic") or vm.count("tsc") or vm.count("pcs") or vm.count("sph")
                             or vm.count("voronoi");
    if ( NO_DIM != 3 )
        why = "the face gradient is 3D only";
    else if ( otherMethod )
        why = "the face gradient needs the DTFE interpolation method";
#ifdef MY_SCALAR
    if ( why.empty() )
        why = "the MY_SCALAR build has no face gradient";
#endif
#ifdef PHASE_SPACE
    if ( why.empty() )
    {
        if ( this->psElements != "delaunay" )
            why = "lattice elements ('--ps-elements') take each sub-tetrahedron's own gradient";
        else if ( not kPsFaceGradientDefault )
            why = "the face gradient is not PS-DTFE's default: '--face-gradient' asks for it";
        else if ( not this->psExactDeposit )
            why = "the face gradient needs the exact deposit; this run deposits sampled ("
                  + ( this->averageModeSource.empty() ? std::string( "no '_a' field" ) : this->averageModeSource )
                  + ")";
        else if ( this->psHaloRelease > Real(0.) )
            why = "the face gradient cannot run with '--ps-halo-release' (a released tetrahedron has no faces)";
    }
#endif
    return why;
}


// Whether this run's grid work has a GPU path, as far as the options tell: a GPU build; a (PS-)DTFE field on a regular
// '--grid' (no '--redshift-cone', no '--serve'); at most one scalar component; averaging method 1; in PS-DTFE no
// '--ps-caustic-cusps'. A pass can still take the CPU (the 2^32-cell limit: avg1GpuUsable, psGpuEligible), with a warning
// and a counted fall-back. Keep in step with those guards.
// The sweep makes the exact averages of the density, the velocity and its face gradient, or of a scalar, over the whole periodic box
// on the CPU: nothing asked for may need the partitions or CGAL's tessellation. LAMINA_STD_SWEEP=0: never.
bool User_options::sweepOptions() const
{
#if NO_DIM==3 && !defined(PHASE_SPACE)
    if ( not std::is_same<Real, float>::value or Env::integer( "LAMINA_STD_SWEEP", 1 ) == 0 ) return false;
    Field a = this->aField, u = this->uField;
    if ( not this->DTFE or this->method != 1 or not this->exactAverage or this->useMetal or not this->periodic or this->regionOn
         or this->redshiftConeOn or this->userDefinedSampling or u.selected() or this->partitionGiven or this->partNo >= 0
         or this->psServe or this->psResume or not this->psSamplePointsFile.empty() or not this->tessellationCacheDir.empty()
         or this->Voronoi or this->approxPSD or this->poisson != 0 or this->randomSample >= Real(0.) )
        return false;
    bool const gradient = a.velocity_gradient or a.selectedVelocityDerivatives();
    if ( not ( a.density or a.velocity or gradient or a.scalar ) or a.triangulation or a.velocity_std or a.velocity_dispersion
         or a.scalar_gradient or a.selectedExactExtras() )
        return false;
    if ( gradient and not this->faceGradient ) return false;
    return not ( a.scalar and ( a.velocity or gradient ) );   // (one linear field beside the density)
#else
    return false;
#endif
}

bool User_options::gpuPathRuns(po::variables_map const &vm) const
{
#ifdef GPU_PATH_BUILT
    Field a = this->aField;   // the '_a' fields this build computes (as resolveAverageMode)
#ifdef PHASE_SPACE
    Field u = this->uField;   // PS-DTFE's unaveraged fields: the same deposit makes them, on the same device
#else
    Field u;                  // (standard DTFE's GPU path averages: its unaveraged fields are the CPU's)
#endif
#ifndef VELOCITY
    a.deselectVelocity();
    u.deselectVelocity();
#endif
#ifndef SCALAR
    a.deselectScalar();
    u.deselectScalar();
#endif
    bool const otherMethod = vm.count("ngp") or vm.count("cic") or vm.count("tsc") or vm.count("pcs") or vm.count("sph")
                             or vm.count("voronoi");
    if ( not ( a.selected() or u.selected() ) or otherMethod or this->gridSize.empty() or vm.count("redshift-cone")
         or this->psServe )
        return false;
    if ( a.selectedExactExtras() and not this->exactExtrasCpuOnly )   // 'momentum_a', 'densityGradient_a': the CPU
        return false;                                                // deposit's (checkExactExtras; the flag drops them)
#ifdef SCALAR
    if ( ( a.scalar or a.scalar_gradient ) and noScalarComp != 1 )
        return false;
#ifdef PHASE_SPACE
    // (PS-DTFE's unaveraged pass deposits on the same device, and psGpuEligible tests its fields too)
    if ( ( this->uField.scalar or this->uField.scalar_gradient ) and noScalarComp != 1 )
        return false;
#endif
#endif
#ifdef PHASE_SPACE
    return not this->psCausticCusps;
#else
    return this->method == 1;
#endif
#else
    (void)vm;
    return false;
#endif
}


// Resolves the device into the Metal member, the triangulation's insert and the gradient route, and checks the
// '--exact' combinations (exactAverage is resolved already: only an explicit '--exact' or LAMINA_EXACT_AVERAGE=1 reaches the
// refusals).
void User_options::checkGpuOptions(po::variables_map &vm)
{
    // the triangulation's insert: the default rule (psParallelTriangulation: the parallel insert above the size threshold),
    // '--parallel-triangulation' forces it, '--sequential-triangulation' turns it off; both at once is an error
    if ( this->sequentialTriangulation and this->parallelTriangulationForced )
        throwError( "'--parallel-triangulation' and '--sequential-triangulation' exclude each other." );
    if ( this->sequentialTriangulation )
        this->psParallelTriangulation = false;
    // THE DEVICE of the grid work (useMetal / psUseMetal), once, after the average and the run mode. First given wins:
    // '--gpu' asks for the GPU; LAMINA_GPU (Env::tristate); in PS-DTFE an exact deposit's '--gpu-share' other than 0; else
    // the program picks the GPU where the grid work has a GPU path (gpuPathRuns) and, in standard DTFE, the average is
    // exact, in PS-DTFE the deposit is the sampled one. An asked GPU gets the warnings and the fall-back, a picked one none. The launcher reads a deviceLine starting with 'CPU' as the CPU, else one holding ' GPU' as the GPU.
    {
        int const pin = Env::tristate( "LAMINA_GPU" );   // 1 = as '--gpu', 0 = the CPU, -1 = unset or auto
        std::string const pinSource = "LAMINA_GPU=" + Env::text( "LAMINA_GPU" );
        bool const canRun = this->gpuPathRuns( vm );
        bool gpu = false;
        this->deviceSource = "";
        this->gpuPicked = false;
        if ( this->gpuAlias )
        {
            gpu = true;
            this->deviceSource = "--gpu";
        }
        else if ( pin == 1 )
        {
            gpu = true;
            this->deviceSource = pinSource;
        }
        else if ( pin == 0 )
            this->deviceSource = pinSource;
        else
        {
#ifdef PHASE_SPACE
            // PS-DTFE's pick: the EXACT deposit on the CPU (its geometry in double, so a cell gets its share of a thin
            // caustic tetrahedron to the output's rounding; the GPU's float32 clipping put up to 2-3% of such a share in
            // the wrong cell of TNG100's 1024^3 grid, 17 Dec), the sampled one on the GPU where it runs. A '--gpu-share'
            // other than 0 names how the GPU takes part, so it asks for the GPU.
            bool const shareAsked = vm.count( "gpu-share" ) and this->psGpuShareSpec != 0;
            if ( canRun and this->psExactDeposit and shareAsked )
            {
                gpu = true;
                this->deviceSource = "--gpu-share " + this->psGpuShareText;
            }
            else
            {
                gpu = canRun and not this->psExactDeposit;
                this->gpuPicked = gpu;
            }
#else
            gpu = canRun and this->exactAverage;
            this->gpuPicked = gpu;
#endif
        }
        // 'momentum_a' and 'densityGradient_a' are made by the exact CPU deposit only: an asked GPU takes the CPU, but
        // with '--exact-extras-cpu-only' (lamina run's MEAN_FIELD_EXTRA) the GPU keeps the run and they are left out
        if ( gpu and this->exactExtrasCpuOnly and this->aField.selectedExactExtras() )
        {
            bool const two = this->aField.momentum or this->aField.density_gradient;
            std::string const words = this->aField.exactExtrasWords();
            this->aField.momentum = this->aField.density_gradient = false;
            this->aField.deselectDensityWeighted();
            MESSAGE::Message note( MESSAGE::brief( this->verboseLevel ) );
            note << "Note: the deposit runs on the GPU, so this run leaves out " << words
                 << " (made on the CPU only; '--exact-extras-cpu-only')"
                 << ( two ? ": 'lamina meanfield' makes 'momentum_a' and 'densityGradient_a' from the grids" : "" ) << ".\n"
                 << MESSAGE::Flush;
        }
        bool const extrasOnCpu = gpu and this->aField.selectedExactExtras();
        std::string const extrasWords = this->aField.exactExtrasWords();
        bool const extrasPlural = extrasWords.find( "' and '" ) != std::string::npos;
        if ( extrasOnCpu )
        {
            gpu = false;
            MESSAGE::Warning warning( this->verboseLevel );
            warning << this->deviceSource << " asks for the GPU, but " << extrasWords << ( extrasPlural ? " are" : " is" )
                    << " deposited on the CPU only: this run deposits on the CPU.\n" << MESSAGE::EndWarning;
        }
#ifdef PHASE_SPACE
        // '--ps-cell-streams' on the Delaunay path: its records come from the CPU deposit's pieces
        if ( gpu and this->psCellStreams > 0 and this->psElements == "delaunay" )
        {
            gpu = false;
            MESSAGE::Warning warning( this->verboseLevel );
            warning << this->deviceSource << " asks for the GPU, but '--ps-cell-streams' takes the CPU deposit's pieces: "
                    << "this run deposits on the CPU.\n" << MESSAGE::EndWarning;
        }
        if ( gpu and ( this->psMap or this->psPointValues ) )   // (its sums are the CPU deposit's)
        {
            gpu = false;
            MESSAGE::Warning warning( this->verboseLevel );
            warning << this->deviceSource << " asks for the GPU, but '" << ( this->psMap ? "--ps-map" : "--point-values" ) << "' runs on the CPU: this run deposits on the CPU.\n"
                    << MESSAGE::EndWarning;
        }
        if ( gpu and this->psAnnihilation )
        {
            gpu = false;
            if ( not this->gpuPicked )
            {
                MESSAGE::Warning warning( this->verboseLevel );
                warning << this->deviceSource << " asks for the GPU, but '--ps-annihilation' runs on the CPU.\n" << MESSAGE::EndWarning;
            }
        }
        this->psUseMetal = gpu;
#else
        this->useMetal = gpu;
#endif
#ifdef GPU_PATH_BUILT
        if ( extrasOnCpu )
            this->deviceLine = "CPU (" + this->deviceSource + " given, but " + extrasWords + ( extrasPlural ? " are" : " is" )
                               + " deposited on the CPU only)";
        else if ( gpu and not this->gpuPicked )
            this->deviceLine = std::string( GPU_BACKEND_NAME " GPU (" ) + this->deviceSource + ")";
        else if ( gpu )
#ifdef PHASE_SPACE
            this->deviceLine = GPU_BACKEND_NAME " GPU (the default for the sampled deposit; LAMINA_GPU=0 keeps the run on the CPU)";
#else
            this->deviceLine = GPU_BACKEND_NAME " GPU (the default for the exact average; LAMINA_GPU=0 keeps the run on the CPU)";
#endif
        else if ( not this->deviceSource.empty() )
            this->deviceLine = "CPU (" + this->deviceSource + ")";
        else if ( this->aField.selectedExactExtras() and not this->exactExtrasCpuOnly )
            this->deviceLine = "CPU (the default: " + extrasWords + ( extrasPlural ? " are" : " is" ) + " deposited on the CPU only)";
#ifdef PHASE_SPACE
        else if ( canRun )
            this->deviceLine = "CPU (the default for the exact deposit; --gpu, LAMINA_GPU=1 or a --gpu-share runs it on the GPU)";
#else
        else if ( canRun )
            this->deviceLine = "CPU (the default for the sampled average; --gpu runs it on the GPU)";
#endif
        else
#ifdef PHASE_SPACE
            this->deviceLine = "CPU (the default: this deposit has no GPU path)";
#else
            this->deviceLine = "CPU (the default: this average has no GPU path)";
#endif
#else
        // a build without a GPU path: an asked GPU falls back with the deposits' warning, as '--gpu' does
        if ( gpu )
            this->deviceLine = "CPU (" + this->deviceSource + " given but this binary was built without GPU support; falling back)";
        else if ( not this->deviceSource.empty() )
            this->deviceLine = "CPU (" + this->deviceSource + ")";
        else
            this->deviceLine = "CPU (this binary was built without GPU support)";
#endif
    }

    // The velocity gradient's route (both binaries): the face gradient is the DEFAULT where faceGradientBlocker finds nothing
    // against it, unless '--per-tet-gradient' or LAMINA_FACE_GRADIENT=0 keeps the deposit's per-tetrahedron gradient (PS-DTFE:
    // the stream average of each stream's own); '--face-gradient' or LAMINA_FACE_GRADIENT=1 ask for the face route explicitly
    // and are checked (PS-DTFE: checkPsDepositOptions). Where the default does not apply the run keeps the deposit's
    // gradient; faceGradientSource says why.
    if ( this->faceGradient and this->perTetGradient )
        throwError( "'--face-gradient' and '--per-tet-gradient' exclude each other: the velocity gradient comes from the exact face integrals or from the tetrahedra's own gradients." );
    {
        int const faceEnv = Env::tristate( "LAMINA_FACE_GRADIENT" );   // 1 forces the face route, 0 the deposit's, else unset
        bool const faceGiven = vm.count("face-gradient") and not vm["face-gradient"].defaulted();
        std::string const blocker = this->faceGradientBlocker( vm );   // "" where the face route is the default
        if ( this->perTetGradient )                 // the flag: the deposit's route
        {
            this->faceGradient = false;
            this->faceGradientSource = "--per-tet-gradient";
        }
        else if ( faceGiven )                       // the flag: the face route
        {
            this->faceGradient = true;
            this->faceGradientSource = "--face-gradient";
        }
        else if ( faceEnv == 0 )                    // the environment: the deposit's route
        {
            this->perTetGradient = true;
            this->faceGradientSource = "LAMINA_FACE_GRADIENT=0";
        }
        else if ( faceEnv == 1 )                    // the environment: the face route, asked for (checked as the flag)
        {
            this->faceGradient = true;
            this->faceGradientSource = "LAMINA_FACE_GRADIENT=1";
        }
        else if ( blocker.empty() )                 // the default where the face route applies
        {
            this->faceGradient = true;
            this->faceGradientSource = "the default where it applies";
        }
        else                                        // the default elsewhere: the deposit's route, and why
            this->faceGradientSource = blocker;
    }
#ifndef PHASE_SPACE
    // --face-gradient: the face sweep is 3D (a 2D build would integrate along grid lines), on the DTFE interpolant
    if ( this->faceGradient )
    {
        if ( NO_DIM != 3 )
            throwError( "'--face-gradient' is 3D only for now; drop it in the 2D build." );
        if ( vm.count("ngp") or vm.count("cic") or vm.count("tsc") or vm.count("pcs") or vm.count("sph") or vm.count("voronoi") )
            throwError( "'--face-gradient' needs the DTFE interpolation method; it is not available with NGP/CIC/TSC/PCS/SPH/Voronoi." );
#ifdef MY_SCALAR
        throwError( "'--face-gradient' is not built with MY_SCALAR (the user's scalar keeps one thread and its own path)." );
#endif
    }
    // exact '_a' averaging (--exact) options, standard binary only: the resolved default is never refused here
    // (resolveAverageMode makes it exact only where none of these applies)
    if ( this->exactAverage )
    {
#ifdef MY_SCALAR
        throwError( "'--exact' cannot integrate the user-defined MY_SCALAR function (it is not linear inside a tetrahedron); rebuild without MY_SCALAR or use the sampled averaging." );
#endif
        // .defaulted(): '--average-method' carries a default_value, so vm.count() alone is always 1
        if ( vm.count("average-method") and not vm["average-method"].defaulted() and this->method != 1 )
            throwError( "'--exact' replaces the sampled averaging and runs on the method-1 scatter topology; drop '--average-method' or pass '--average-method 1'." );
        if ( vm.count("ngp") or vm.count("cic") or vm.count("tsc") or vm.count("pcs") or vm.count("sph") or vm.count("voronoi") )
            throwError( "'--exact' needs the DTFE interpolation method; it is not available with NGP/CIC/TSC/PCS/SPH/Voronoi." );
    }
#endif
}


// iCloud Drive uploads whatever is written there: a folder of large temporary files on it is refused.
static void refuseICloud(char const *option, std::string const &dir)
{
    if ( dir.find("Mobile Documents") != std::string::npos or dir.find("com~apple~CloudDocs") != std::string::npos )
        throwError( "'", option, " ", dir, "' is on iCloud Drive. Choose a folder on a local disk." );
}

// Checks the '--scratch-dir', '--particle-store' and '--tessellation-cache' directories.
void User_options::checkDirectoryOptions()
{
    // --scratch-dir (both binaries): out-of-core backing for the full-grid accumulators.
    // Validate the path HERE, before any big allocation could route through it.
    if ( not this->scratchDir.empty() )
    {
        refuseICloud( "--scratch-dir", this->scratchDir );
        struct stat st;
        if ( ::stat(this->scratchDir.c_str(), &st) != 0 or not S_ISDIR(st.st_mode) )
            throwError( "'--scratch-dir ", this->scratchDir, "' is not an existing directory. Create it first (it must be on a local, non-synced volume with enough free space for the full-resolution grids)." );
    }

    // --particle-store DIR (both binaries): the particles by partition or by layers (ps_particle_store.h, std_particle_store.h), the same volume rules
    if ( this->psParticleStoreMode != "auto" and this->psParticleStoreMode != "off" )
    {
        std::string const &dir = this->psParticleStoreMode;
        refuseICloud( "--particle-store", dir );
        struct stat st;
        if ( ::stat(dir.c_str(), &st) != 0 or not S_ISDIR(st.st_mode) )
            throwError( "'--particle-store ", dir, "' is neither 'auto' nor 'off' nor an existing directory. Create the directory first." );
    }

    // --tessellation-cache (both binaries): reusable on-disk tessellation, the same volume rules
    if ( not this->tessellationCacheDir.empty() )
    {
        refuseICloud( "--tessellation-cache", this->tessellationCacheDir );
        struct stat st;
        if ( not this->autoTuneReport and not this->listOutputs and ( ::stat(this->tessellationCacheDir.c_str(), &st) != 0 or not S_ISDIR(st.st_mode) ) )   // (neither writes there)
            throwError( "'--tessellation-cache ", this->tessellationCacheDir, "' is not an existing directory. Create it first (it must be on a local, non-synced volume with room for the tessellation)." );
        if ( this->poisson != 0 )
            throwError( "'--tessellation-cache' cannot be used with '--poisson': the particle positions are generated randomly each run, so a cached tessellation would not correspond to them." );
    }
}


// Checks the point-evaluation options (--sample-points, --serve, companions) and PS-DTFE's --partition-index/--region refusal.
void User_options::checkPointEvalOptions(po::variables_map &vm)
{
    // point evaluation (--sample-points) options, both binaries
#ifdef PHASE_SPACE
    // '--partition-index' and '--region' crop the PARTICLES to an Eulerian box (findParticlesInBox reads p.pos), sound for
    // standard DTFE (Eulerian tessellation). PS-DTFE triangulates in LAGRANGIAN space, where the tessellation of an
    // Eulerian-selected subset is NOT the subset of the tessellation, so the result would be silently wrong. The right PS
    // path is DTFE.cpp's Lagrangian partition loop (gated on 'partNo<0'): its partitions are SUMMED into the shared full grid.
    if ( vm.count("partition-index") )
        throwError( "'--partition-index' is not supported by PS-DTFE. It selects this partition's particles by their EULERIAN position, but PS-DTFE builds the tessellation in LAGRANGIAN space, so the result is silently wrong (measured: 626% error, 3.5% of cells uncovered) rather than merely partitioned. Use '--partition' WITHOUT '--partition-index': PS-DTFE partitions in Lagrangian space internally and sums the partitions itself." );
    if ( this->regionOn or this->regionMpcOn )
        throwError( "'--region'/'--region-mpc' are not supported by PS-DTFE: they crop the particles to an EULERIAN box, but the tessellation is built in LAGRANGIAN space, so the interpolated field is silently wrong (measured: 99.7% of cells). Run the full box; to bound memory use '--partition' (Lagrangian, correct) instead." );
#else
    // vm.count, not partitionOn: the partition options are folded into members further down. '--partition' is fine
    // (each partition answers the points of the tetrahedra it owns, DTFE.cpp); '--partition-index' computes
    // one partition only, whose points would silently be a fraction of the file's
    if ( not this->psSamplePointsFile.empty() and vm.count("partition-index") )
        throwError( "In the standard DTFE binary '--sample-points' cannot be combined with '--partition-index': one partition answers only the points in its own sub-box. Use '--partition' without '--partition-index' (every partition then answers its share of the points)." );
#endif
    if ( this->psPerStreamIds or this->psPtsLagrangian )
        this->psPerStream = true;   // the ids / Lagrangian-position files index into the per-stream ragged layout
    if ( this->psServe )
    {
        if ( not this->psSamplePointsFile.empty() )
            throwError( "'--serve' answers point requests interactively; it cannot be combined with '--sample-points' (send those points to the server instead)." );
        if ( vm.count("partition-index") )
            throwError( "'--serve' answers for the whole box; it cannot be combined with '--partition-index' (use '--partition' for a composite server of partition tessellations)." );
    }
    if ( this->serveResident < 0 )
        throwError( "'--serve-resident' must be 0 (automatic) or a positive number of partitions." );
    if ( this->psServeProgress and not this->psServe )
        throwError( "'--serve-progress' only applies to '--serve'." );
    if ( this->psServeFlat )
    {
#ifndef PHASE_SPACE
        throwError( "'--flat-mesh' is for PS-DTFE: standard DTFE keeps no compact copies. Drop it." );
#endif
        if ( this->tessellationCacheDir.empty() )
            throwError( "'--flat-mesh' keeps its files in the tessellation cache: give '--tessellation-cache DIR'." );
        if ( not this->psServe and this->psWindowOn )
            throwError( "'--grid-window' keeps no partitions: drop '--flat-mesh'. What a whole run kept is read by itself." );
#ifdef PHASE_SPACE
        if ( not this->psServe and this->psFlatTets )
            throwError( "'--flat-mesh' keeps the partitions without the flat tetrahedra of '--ps-flat-tets': drop one of the two." );
        if ( not this->psServe and this->psElements != "delaunay" )
            throwError( "'--ps-elements ", this->psElements, "' makes no tessellation to keep: drop '--flat-mesh'." );
#endif
    }
    if ( not vm["serve-resident"].defaulted() and not this->psServe )
        throwError( "'--serve-resident' only applies to '--serve'." );
    if ( not this->scalarDataset.empty() )
    {
        if ( this->scalarDataset.find('/') != std::string::npos )
            throwError( "'--scalar-dataset ", this->scalarDataset, "' must be a dataset NAME inside each '/PartTypeN' group (e.g. 'Potential'), not a path." );
        if ( this->readParticleData.size() > 3 )
            this->readParticleData[3] = 1;   // allocate the scalar block (the HDF5 reader fills it from the dataset)
    }
    if ( this->psPtsScalar and this->scalarDataset.empty()
         and not ( this->readParticleData.size() > 3 and this->readParticleData[3] ) )
        throwError( "'--pts-scalar' interpolates the particles' scalar value, but none is read: name the per-particle dataset with '--scalar-dataset NAME' (Gadget HDF5 input)." );
    if ( not this->psSamplePointsFile.empty() or this->psServe )
    {
        char const *mode = this->psServe ? "'--serve'" : "'--sample-points'";
        if ( vm.count("interlace") )
            throwError( mode, " cannot be combined with '--interlace' (interlacing runs the interpolation twice, which would double-count the point streams)." );
        if ( vm.count("ngp") or vm.count("cic") or vm.count("tsc") or vm.count("pcs") or vm.count("sph") or vm.count("voronoi") )
            throwError( mode, " needs the (PS-)DTFE interpolation method; it is not available with NGP/CIC/TSC/PCS/SPH/Voronoi." );
    }
    else if ( this->psPtsLagrangian )
        throwError( "'--ps-per-stream-lagrangian' requires '--sample-points' or '--serve'." );
    else if ( this->psPerStreamIds )
        throwError( "'--ps-per-stream-ids' requires '--sample-points' or '--serve'." );
    else if ( this->psPerStream )
        throwError( "'--ps-per-stream' requires '--sample-points' or '--serve'." );
    else if ( this->psPtsDenGrad )
        throwError( "'--pts-den-grad' requires '--sample-points' or '--serve'." );
    else if ( this->psPtsVelGrad )
        throwError( "'--pts-vel-grad' requires '--sample-points' or '--serve'." );
    else if ( this->psPtsScalar )
        throwError( "'--pts-scalar' requires '--sample-points' or '--serve'." );
}


#ifdef PHASE_SPACE
// Checks PS-DTFE's caustic, alpha-shape, Lagrangian-padding, halo-release, exact-deposit and face-gradient options.
void User_options::checkPsDepositOptions(po::variables_map &vm)
{
    // caustic flagging (--ps-caustics) options
    if ( this->psCaustics )
    {
        // 2D (PS-DTFE-2d): the parity bits, the collapse multiplicity k = 0..2 and, with
        // --ps-caustic-cusps, the cusp bit (no swallowtail bit: see ps_caustic_class.h)
        if ( vm.count("interlace") )
            throwError( "'--ps-caustics' cannot be combined with '--interlace' (interlacing runs the interpolation twice, which would corrupt the per-cell orientation bits)." );
        if ( vm.count("ngp") or vm.count("cic") or vm.count("tsc") or vm.count("pcs") or vm.count("sph") or vm.count("voronoi") )
            throwError( "'--ps-caustics' needs the PS-DTFE interpolation method; it is not available with NGP/CIC/TSC/PCS/SPH/Voronoi." );
    }
    else if ( this->psCausticCusps )
        throwError( "'--ps-caustic-cusps' refines the caustic mask, so it requires '--ps-caustics'." );

    if ( this->psAlphaShape < Real(0.) )
        throwError( "'--ps-alpha-shape' takes a number of mean particle spacings >= 0 (0 keeps the whole convex hull)." );
    // a negative padding would shrink each partition below its own ownership box (owned tetrahedra lost)
    if ( this->psLagPadding < Real(0.) )
        throwError( "'--ps-lagrangian-padding' takes a number of mean particle spacings >= 0 (0 = the Eulerian '--padding' rule)." );

    // halo-interior release (--ps-halo-release) options
    if ( vm.count("ps-halo-release") and this->psHaloRelease <= Real(0.) )
        throwError( "'--ps-halo-release' needs a positive threshold D (geometric stream density in rho/rho_bar units, e.g. '--ps-halo-release 300')." );

    // lattice elements (--ps-elements, dtfe/ps_lattice_run.cc)
    if ( this->psElements != "delaunay" )
    {
        bool const smooth = this->psElements == "smooth";
        if ( this->psElements != "quadratic" and this->psElements != "cubic" and this->psElements != "lattice-linear" and not smooth )
            throwError( "'--ps-elements' takes 'delaunay', 'quadratic', 'cubic', 'lattice-linear' or 'smooth', not '", this->psElements, "'." );
        if ( smooth and ( this->psLatticeIds or not vm["ps-lattice-tiles"].defaulted() ) )
            throwError( "'--ps-elements smooth' takes the particles' own starting positions: drop '--ps-lattice-ids' and '--ps-lattice-tiles'." );
        if ( smooth and not ( this->psSmoothSites >= 1. and this->psSmoothSites <= 4. ) )
            throwError( "'--ps-smooth-sites' takes 1 to 4 sites a particle spacing." );
        if ( not smooth and ( not vm["ps-smooth-sites"].defaulted() or this->psStartsAsGiven ) )
            throwError( "'--ps-smooth-sites' and '--ps-starts-as-given' go with '--ps-elements smooth'." );
        if ( NO_DIM != 3 )
            throwError( "'--ps-elements ", this->psElements, "' is 3D only." );
        if ( not this->periodic )
            throwError( "'--ps-elements ", this->psElements, "' needs a periodic box ('--periodic'): the lattice wraps around it." );
        if ( not this->psExactDeposit and not this->psPointValues )
            throwError( "'--ps-elements ", this->psElements, "' deposits exactly: it needs '--exact' and '_a' fields (or '--point-values')." );
        if ( ( this->uField.selected() and not this->psPointValues ) or this->aField.triangulation or this->aField.velocity_std or this->aField.scalar
             or this->aField.scalar_gradient or this->aField.momentum or this->aField.density_gradient
             or this->aField.velocity_rho or this->aField.divergence_rho or this->aField.shear_rho
             or this->aField.vorticity_rho )
            throwError( "'--ps-elements ", this->psElements, "' writes 'density_a', 'velocity_a', 'gradient_a' (and the "
                        "divergence, shear and vorticity) and 'dispersion_a' only." );
        if ( this->faceGradient )
            throwError( "'--ps-elements ", this->psElements, "' takes each sub-tetrahedron's own velocity gradient: drop '",
                        this->faceGradientSource, "'." );
        if ( vm.count("partition") or vm.count("partition-index") or this->psServe
             or not this->psSamplePointsFile.empty() or this->psCausticCusps or vm.count("ps-halo-release")
             or not this->psStackFile.empty() )
            throwError( "'--ps-elements ", this->psElements, "' cannot be combined with '--partition' (it works in x slabs "
                        "of its own), '--partition-index', '--serve', '--sample-points', '--ps-caustic-cusps', "
                        "'--ps-halo-release' or '--ps-stack'." );
        if ( this->psSubdivide < 1 or this->psSubdivide > 16 )
            throwError( "'--ps-subdivide' takes 1 to 16 sub-cubes per spacing." );
        if ( smooth and vm["ps-subdivide"].defaulted() ) this->psSubdivide = 0;   // (as fine as the grid asks: ps_lattice_plan.h latticeCut)
        if ( this->psFoldLevels < 0 or this->psFoldLevels > 6 )
            throwError( "'--ps-fold-levels' takes 0 to 6." );
        if ( this->psCellStreams < 0 or this->psCellStreams > 1000000 )
            throwError( "'--ps-cell-streams' takes a cap of 1 or more streams a cell (0 = off)." );
        if ( this->psLatticeTilesArg == "auto" ) this->psLatticeTiles = 0;
        else
        {
            try { size_t used = 0; this->psLatticeTiles = std::stoi( this->psLatticeTilesArg, &used );
                  if ( used != this->psLatticeTilesArg.size() ) this->psLatticeTiles = -1; }
            catch ( std::exception const & ) { this->psLatticeTiles = -1; }
            if ( this->psLatticeTiles < 1 )
                throwError( "'--ps-lattice-tiles' takes 1 or more tiles per axis, or 'auto'." );
        }
        if ( not vm["ps-lattice-tiles"].defaulted() and not this->psLatticeIds )
            throwError( "'--ps-lattice-tiles' goes with '--ps-lattice-ids'." );
    }
    else
    {
        if ( not vm["ps-subdivide"].defaulted() or not vm["ps-fold-levels"].defaulted() or this->psLatticeIds
             or not vm["ps-lattice-tiles"].defaulted() )
            throwError( "'--ps-subdivide', '--ps-fold-levels', '--ps-lattice-ids' and '--ps-lattice-tiles' go with '--ps-elements quadratic', 'cubic' or 'lattice-linear' (the first two with 'smooth' too)." );
        if ( not vm["ps-smooth-sites"].defaulted() or this->psStartsAsGiven )
            throwError( "'--ps-smooth-sites' and '--ps-starts-as-given' go with '--ps-elements smooth'." );
        // '--ps-cell-streams' on the Delaunay tessellation (ps_cell_streams.h): the exact deposit's pieces, 3D
        if ( this->psCellStreams != 0 )
        {
            if ( this->psCellStreams < 0 or this->psCellStreams > 1000000 )
                throwError( "'--ps-cell-streams' takes a cap of 1 or more streams a cell (0 = off)." );
            if ( NO_DIM != 3 or not this->psExactDeposit or not this->aField.density or not this->aField.velocity )
                throwError( "'--ps-cell-streams' needs the 3D exact deposit ('--exact') with 'density_a' and 'velocity_a'." );
            if ( this->psServe or not this->psSamplePointsFile.empty() )
                throwError( "'--ps-cell-streams' writes grid files: it does not go with '--serve' or '--sample-points'." );
        }
    }

    // the annihilation signal (--ps-annihilation, dtfe/ps_annihilation_run.cc): a run of its own, with files of its own
    if ( not this->psAnnihilation )
    {
        if ( not vm["ps-annihilation-error"].defaulted() or not vm["ps-annihilation-cap"].defaulted() )
            throwError( "'--ps-annihilation-error' and '--ps-annihilation-cap' go with '--ps-annihilation'." );
    }
    else
    {
        if ( NO_DIM != 3 )
            throwError( "'--ps-annihilation' is 3D only." );
        if ( sizeof(Real) != sizeof(float) )
            throwError( "'--ps-annihilation' needs the single-precision build (make without DOUBLE)." );
        if ( not this->periodic )
            throwError( "'--ps-annihilation' needs a periodic box ('--periodic')." );
        if ( this->outputFileType != 101 )
            throwError( "'--ps-annihilation' writes its grids as it goes, as binary files: '--output-format 101'." );
        if ( not ( this->psAnnihilationError >= 1e-4 and this->psAnnihilationError <= 1. ) )
            throwError( "'--ps-annihilation-error' takes a relative error from 0.0001 to 1." );
        if ( not ( this->psAnnihilationCap == 0. or this->psAnnihilationCap >= 1. ) )
            throwError( "'--ps-annihilation-cap' takes a density of 1 or more mean densities, or 0 for no limit." );
        Field others = this->aField;
        others.density = false;
        if ( others.selected() or others.triangulation or this->uField.selected() or this->uField.triangulation )
            throwError( "'--ps-annihilation' makes its own two grids in place of the fields: drop '--field', and make the fields in "
                        "another run." );
        if ( this->psMap or this->psCellStreams != 0 or this->psCaustics or vm.count("ps-halo-release") or this->psServe
             or not this->psSamplePointsFile.empty() or not this->psStackFile.empty() or vm.count("interlace") or this->psResume )
            throwError( "'--ps-annihilation' cannot be combined with '--ps-map', '--ps-cell-streams', '--ps-caustics', "
                        "'--ps-halo-release', '--serve', '--sample-points', '--ps-stack', '--interlace' or '--resume'." );
        this->psNoDiagnostics = true;
        if ( this->psElements == "delaunay" ) this->tessellationCacheDir.clear();   // (it keeps no tessellation)
    }

    // the exact deposit from the edges (--ps-map, map_sweep.h): density and streams of the Delaunay tetrahedra, 3D
    if ( this->psMap )
    {
        if ( NO_DIM != 3 )
            throwError( "'--ps-map' is 3D only." );
        if ( sizeof(Real) != sizeof(float) )
            throwError( "'--ps-map' needs the single-precision build (make without DOUBLE)." );
        Field others = this->aField;
        others.density = false;
        if ( not this->aField.density or others.selected() or others.triangulation or this->uField.selected()
             or this->uField.triangulation )
            throwError( "'--ps-map' makes the density alone: '--field density_a'." );
        if ( this->psElements != "delaunay" or this->psCellStreams > 0 or this->psCaustics or this->psCausticCusps
             or vm.count("ps-halo-release") or this->psServe or not this->psSamplePointsFile.empty() )
            throwError( "'--ps-map' cannot be combined with '--ps-elements', '--ps-cell-streams', '--ps-caustics', "
                        "'--ps-caustic-cusps', '--ps-halo-release', '--serve' or '--sample-points'." );
        this->psNoDiagnostics = true;   // (no cell is visited one by one, so none can be flagged)
    }

    // the values at the cell centres (--point-values, dtfe/ps_grid_sweep.cc)
    if ( this->psPointValues )
    {
        if ( NO_DIM != 3 )
            throwError( "'--point-values' is 3D only." );
        if ( sizeof(Real) != sizeof(float) )
            throwError( "'--point-values' needs the single-precision build (make without DOUBLE)." );
        Field others = this->uField;
        others.density = others.velocity = others.velocity_gradient = others.velocity_divergence = others.velocity_shear = others.velocity_vorticity = false;
        if ( not this->uField.selected() or others.selected() or others.triangulation or this->aField.selected() or this->aField.triangulation )
            throwError( "'--point-values' makes 'density', 'velocity', 'gradient', 'divergence', 'shear' and 'vorticity' only: leave other "
                        "fields and the averages ('density_a', ...) to another run." );
        if ( not this->periodic )
            throwError( "'--point-values' needs a periodic box ('--periodic'); '--sample-points' takes any." );
        if ( vm.count("ngp") or vm.count("cic") or vm.count("tsc") or vm.count("pcs") or vm.count("sph") or vm.count("voronoi") )
            throwError( "'--point-values' needs PS-DTFE's own method: drop '--ngp', '--cic', '--tsc', '--pcs', '--sph' or '--voronoi'." );
        if ( this->exactFlag or this->sampledFlag or this->psMap )
            throwError( "'--point-values' makes no cell averages: drop '--exact', '--sampled' or '--ps-map'." );
        if ( vm.count("partition") or vm.count("partition-index") or vm.count("interlace") or vm.count("region") or vm.count("region-mpc")
             or vm.count("redshift-cone") or this->psServe or not this->psSamplePointsFile.empty() or not this->psStackFile.empty() )
            throwError( "'--point-values' makes one sweep of the whole box: it cannot be combined with '--partition', '--partition-index', "
                        "'--interlace', '--region', '--region-mpc', '--redshift-cone', '--serve', '--sample-points' or '--ps-stack'. "
                        "'--grid-window' makes a part of the grid." );
        if ( vm.count("ps-halo-release") or this->psCausticCusps or this->psCellStreams > 0 or this->psFlatTets
             or not vm["ps-fold-levels"].defaulted() )
            throwError( "'--point-values' cannot be combined with '--ps-halo-release', '--ps-caustic-cusps', '--ps-cell-streams', '--ps-flat-tets' "
                        "or '--ps-fold-levels'." );
        this->psExactDeposit = false;
        this->tessellationCacheDir.clear();   // (nothing is kept)
    }

    // exact conservative deposit (--exact) options: resolved already, the default only with the PS-DTFE method, so
    // only an explicit '--exact' or LAMINA_EXACT_AVERAGE=1 reaches the refusal
    if ( this->psExactDeposit )
    {
        // 2D (PS-DTFE-2d) clips triangles against the cells itself (ps_clip2d.h); 3D uses r3d
        if ( vm.count("ngp") or vm.count("cic") or vm.count("tsc") or vm.count("pcs") or vm.count("sph") or vm.count("voronoi") )
            throwError( "'--exact' (the exact deposit) needs the PS-DTFE interpolation method; it is not available with NGP/CIC/TSC/PCS/SPH/Voronoi." );
    }
    // '--ps-tet-touch' asks for a file that only the exact deposit counts and that '--ps-no-diagnostics' leaves out:
    // said, not silently ignored (psTetTouchOut; the run goes on without the file)
    if ( this->psTetTouch and ( this->psNoDiagnostics or not this->psExactDeposit ) )
    {
        MESSAGE::Warning warning( this->verboseLevel );
        warning << ( this->psNoDiagnostics
                     ? "'--ps-tet-touch' is ignored: '--ps-no-diagnostics' leaves out '.tetTouch'."
                     : "'--ps-tet-touch' is ignored: only the exact deposit counts the tetrahedra ('--exact' and an '_a' field)." )
                << MESSAGE::EndWarning;
    }

    // the mean-flow gradient from face integrals (--face-gradient): the exact deposit (on the
    // CPU, or on the GPU with the face sums from a CPU walk beside it), the volume-weighted mean (every PS-DTFE
    // run's; the quotient form (dS - <v> dN) / sum V_s is that mean's), 3D
    if ( this->faceGradient )
    {
        if ( NO_DIM != 3 )
            throwError( "'--face-gradient' is 3D only for now; drop it in the 2D build." );
        if ( not this->psExactDeposit )
            throwError( "'--face-gradient' integrates the faces in PS-DTFE's exact deposit: add '--exact' (or drop '--sampled')." );
        if ( this->psHaloRelease > Real(0.) )
            throwError( "'--face-gradient' cannot be combined with '--ps-halo-release': a released tetrahedron deposits as a point and has no faces." );
    }
}
#endif


// Reads the partition options, with PS-DTFE's merge mode first.
void User_options::readPartitionOptions(po::variables_map &vm)
{
#ifdef PHASE_SPACE
    // '--ps-merge MODE' (one value: boost refuses a second) sets its member: a GIVEN index order also keeps the memory
    // gate on under the speed split (DTFE.cpp). Any other value is refused
    if ( vm.count("ps-merge") )
    {
        std::string const mode = vm["ps-merge"].as<std::string>();
        if ( mode == "index-order" ) this->psOrderedMergeFlag = true;
        else if ( mode == "completion-order" ) this->psCompletionOrderMergeFlag = true;
        else throwError( "Unknown value '", mode, "' for '--ps-merge'; use 'index-order' (the default) or "
                         "'completion-order'." );
    }
    // '--resume' implies the ordered merge: resumed partitions add in index order, so a run killed under it resumes to
    // byte-identical grids. The FLAG too: it keeps the memory gate on (DTFE.cpp). It wins over a '--ps-merge
    // completion-order' silently: run_ps_dtfe.sh adds --resume on its own when a checkpoint exists, and a refusal there
    // would stop an unattended run.
    if ( this->psResume )
        this->psOrderedMergeFlag = true;
    // the (staged) index-order merge is the default; '--ps-merge completion-order' asks for completion order
    this->psOrderedMerge = this->psOrderedMergeFlag or not this->psCompletionOrderMergeFlag;   // the speed split sets it too
#endif
    if ( vm.count("max-concurrent") and not vm["max-concurrent"].defaulted() )
        this->maxConcurrentOn = true;   // user gave it (possibly 0 = uncapped); auto-tuner must not touch it
    if ( vm.count("partition") )
    {
        this->partitionOn = true;
        this->partitionGiven = true;   // survives the '1 1 1 = no actual partition' reset below
        int const temp = this->partition.size();
        // build a new vector rather than self-assign: assign(n, partition.at(0)) reads the fill
        // value through a reference into the vector being reallocated (UB -> garbage partition
        // counts -> the partition loop silently runs zero times and writes all-zero grids)
        if ( temp==1 ) this->partition = std::vector<size_t>( NO_DIM, this->partition.at(0) );
        else if ( temp!=NO_DIM ) throwError( "You can only insert 1 or ", NO_DIM, " values for the '--partition' option (e.g. '--partition 3' or '--partition 2 3 3')." );

        for (size_t i=0; i<this->partition.size(); ++i)
            lowerBoundCheck( this->partition[i], size_t(1), "the values for the option '--partition'" );

        size_t temp2 = 1;
        for (size_t i=0; i<this->partition.size(); ++i)
            temp2 *= this->partition[i];
        if ( vm.count("partition-index") ) intervalCheck( this->partNo, 0, int(temp2-1), "'--partition-index' program option" );

        if ( temp2==1 ) // no actual partition
            this->partitionOn = false;
    }
}


// Reads the padding options and turns the padding test off where it does not apply.
void User_options::readPaddingOptions(po::variables_map &vm)
{
    if ( vm.count("padding-mpc") )
        this->paddingMpcOn = true;
    if ( vm.count("padding-mpc") or vm.count("padding") )
    {
        this->paddingOn = true;
        size_t temp = 0;
        if (this->paddingMpcOn)
        {
            temp = vm["padding-mpc"].as< std::vector<Real> >().size();
            this->paddingLength.coords = vm["padding-mpc"].as< std::vector<Real> >();
        }
        else
        {
            temp = vm["padding"].as< std::vector<Real> >().size();
            if ( temp==1 )
            {
                paddingParticles = vm["padding"].as< std::vector<Real> >().at(0);
                lowerBoundCheck( paddingParticles, Real(0.), "'--padding' program option" );
                temp = 2*NO_DIM;
            }
            else
                paddingLength.coords = vm["padding"].as< std::vector<Real> >();
        }
        if ( temp!=2*NO_DIM )
            throwError( "You have to insert 1 or ", 2*NO_DIM, " values for the '--padding' or '--padding-mpc' option (e.g. '--padding 0.1 0.2 0.1 0.1 0.3 0.5')." );
    }
    if ( vm.count("no-padding-test") ) this->testPaddedBoundaries = false;
#ifndef PHASE_SPACE
    // Point evaluation (--sample-points / --serve) needs the PARTICLES' own tessellation. The padding test's dummy points are
    // inserted INTO it; on a non-periodic box they sit against the convex hull and change the vertex densities there
    // (differently for every composite partition). Periodic runs are unaffected while the padding is complete (the dummies
    // lie beyond the image copies).
    if ( this->psServe or not this->psSamplePointsFile.empty() )
        this->testPaddedBoundaries = false;
#endif
}


// 'momentum_a' and 'densityGradient_a': the exact cell averages of (rho/rho_bar) v and of grad(rho/rho_bar), made by the
// exact CPU deposit of a 3D DTFE run (checkGpuOptions keeps such a run on the CPU). Standard DTFE: the density gradient is
// each tetrahedron's own (the interpolant is continuous), the momentum the integral of the product of two linear fields
// (the pieces' second moments). PS-DTFE: the momentum from the mass-weighted sums (the density times the mass-weighted
// mean velocity), the density gradient from the face integrals of the streams' density (Gauss: it holds the jumps at
// the tetrahedra's faces, so it needs the face sums, '--face-gradient'). Elsewhere 'lamina meanfield --extra momentum
// density_gradient' makes them from the written grids.
void User_options::checkExactExtras(po::variables_map &vm)
{
    if ( not this->aField.selectedExactExtras() ) return;
    Field &f = this->aField;
    // where else they come from: the two from the grids a run wrote; the density-weighted fields from no other route
    auto elsewhere = [&]() -> std::string
    {
        bool const two = f.momentum or f.density_gradient, rho = f.selectedDensityWeighted();
        return std::string( two ? " ('lamina meanfield --extra momentum density_gradient' makes them from the grids a run wrote)"
                                : "" )
               + ( rho ? " (the density-weighted fields need the exact CPU deposit of a 3D PS-DTFE run; no other route "
                         "makes them)" : "" ) + ".";
    };
    // which of the selected ones a refusal takes: the two, the density-weighted velocity, its derivatives
    enum : unsigned { kMomentum = 1u, kDenGrad = 2u, kRhoVel = 4u, kRhoDeriv = 8u, kAll = 15u };
    auto pick = [&](unsigned const which) -> Field
    {
        Field g;
        g.momentum = f.momentum and ( which & kMomentum );
        g.density_gradient = f.density_gradient and ( which & kDenGrad );
        g.velocity_rho = f.velocity_rho and ( which & kRhoVel );
        g.divergence_rho = f.divergence_rho and ( which & kRhoDeriv );
        g.shear_rho = f.shear_rho and ( which & kRhoDeriv );
        g.vorticity_rho = f.vorticity_rho and ( which & kRhoDeriv );
        return g;
    };
    // a refusal: an error, or with '--exact-extras-cpu-only' (lamina run's MEAN_FIELD_EXTRA, PS_DENSITY_WEIGHTED) a note
    // that leaves the field(s) out
    auto refuse = [&]( unsigned const which, std::string const &why )
    {
        Field const g = pick( which );
        if ( not g.selectedExactExtras() ) return;
        std::string const words = g.exactExtrasWords();
        bool const plural = words.find( "' and '" ) != std::string::npos;
        if ( not this->exactExtrasCpuOnly )
            throwError( words + ": " + why + elsewhere() );
        if ( g.momentum ) f.momentum = false;
        if ( g.density_gradient ) f.density_gradient = false;
        if ( g.velocity_rho ) f.velocity_rho = false;
        if ( g.divergence_rho ) f.divergence_rho = false;
        if ( g.shear_rho ) f.shear_rho = false;
        if ( g.vorticity_rho ) f.vorticity_rho = false;
        MESSAGE::Message note( MESSAGE::brief( this->verboseLevel ) );
        note << "Note: this run leaves out " << words << ": " << why << " ('--exact-extras-cpu-only'"
             << ( g.momentum or g.density_gradient ? std::string( ": 'lamina meanfield' makes " ) + ( plural ? "them" : "it" )
                                                     + " from the grids" : std::string() ) << ").\n" << MESSAGE::Flush;
    };
    auto they = [&](unsigned const which) -> std::string
    { return pick( which ).exactExtrasWords().find( "' and '" ) != std::string::npos ? "they" : "it"; };
    auto need = [&](unsigned const which) -> std::string { return they( which ) == "they" ? "need" : "needs"; };
#ifndef PHASE_SPACE
    // the density-weighted fields weigh the streams at a point: standard DTFE has one stream everywhere
    if ( f.selectedDensityWeighted() )
        throwError( pick( kRhoVel | kRhoDeriv ).exactExtrasWords() + ": PS-DTFE fields (they weigh the streams at a point by "
                    "their density; standard DTFE has one velocity at each point, its 'velocity_a'). Run PS-DTFE for them." );
#endif
    if ( NO_DIM != 3 )
        return refuse( kAll, std::string( "the 3D binaries alone make " ) + ( they( kAll ) == "it" ? "it" : "them" ) );
    bool const otherMethod = vm.count("ngp") or vm.count("cic") or vm.count("tsc") or vm.count("pcs") or vm.count("sph")
                             or vm.count("voronoi");
    if ( otherMethod or vm.count("redshift-cone") or this->psServe )
        return refuse( kAll, they( kAll ) + " " + need( kAll ) + " the DTFE interpolation on a regular grid ('--grid'), not "
                       "another method, a redshift cone or '--serve'" );
#ifdef MY_SCALAR
    return refuse( kAll, std::string( "the MY_SCALAR build does not make " ) + ( they( kAll ) == "it" ? "it" : "them" ) );
#endif
#ifdef PHASE_SPACE
    if ( not this->psExactDeposit )
        return refuse( kAll, they( kAll ) + " " + need( kAll ) + " the exact deposit ('--exact', the default); this run "
                       "deposits sampled (" + this->averageModeSource + ")" );
    if ( not this->faceGradient )
    {
        if ( f.density_gradient )
            refuse( kDenGrad, "it integrates the streams' density over the cells' faces, so it needs the face sums "
                    "('--face-gradient', the default), which this run does not make (" + this->faceGradientSource + ")" );
        if ( f.selectedDensityWeightedDerivatives() )
            refuse( kRhoDeriv, they( kRhoDeriv ) + " " + need( kRhoDeriv ) + " the face sums of the momentum and the density "
                    "('--face-gradient', the default), which this run does not make (" + this->faceGradientSource + ")" );
    }
#else
    if ( not this->exactAverage )
        return refuse( kAll, they( kAll ) + " " + need( kAll ) + " the exact average ('--exact', the default); this run "
                       "averages sampled (" + this->averageModeSource + ")" );
#endif
}


// Reads the averaging options: '--average-method', '--subsamples', '--mean-density' and '--seed'.
void User_options::readAveragingOptions(po::variables_map &vm)
{
    intervalCheck( this->method, 1, 2, "'--average-method' can have only 2 values (1 or 2) since there are implemented only 2 methods for field averaging inside the sampling cell (see '--help' for additional details)" );
#ifndef PHASE_SPACE
    // velocityStd_a: only the DTFE method's averaging method 2 computes it; every other path leaves its grid empty,
    // which the sub-domain merge then reads (a segfault). PS-DTFE's deposit computes it under every method.
    if ( this->aField.velocity_std )
    {
        if ( vm.count("ngp") or vm.count("cic") or vm.count("tsc") or vm.count("pcs") or vm.count("sph") or vm.count("voronoi") )
            throwError( "'velocityStd_a' (the velocity standard deviation inside the grid cell) needs the DTFE interpolation method with the averaging method 2 '--average-method 2'; it is not available with NGP/CIC/TSC/PCS/SPH/Voronoi." );
        if ( this->exactAverage )   // resolved: only an explicit '--exact' or LAMINA_EXACT_AVERAGE=1 (the default samples here)
            throwError( "'--exact' cannot compute 'velocityStd_a' (it integrates the mean velocity, not its spread inside the grid cell); drop '--exact' and use the averaging method 2 '--average-method 2' (Monte Carlo sampling inside the grid cell) to compute the velocity standard deviation." );
        if ( this->method != 2 )
            throwError( "You cannot use the averaging method ", this->method,
                        " (Monte Carlo sampling inside the Delaunay cell) to compute the velocity standard deviation inside the grid cell. Please use the averaging method 2 '--average-method 2' (Monte Carlo sampling inside the grid cell) to compute the velocity standard deviation." );
    }
#endif
    if ( this->useMetal and this->method!=1 )   // (an asked GPU only: the program picks it for method 1 alone)
    {
        MESSAGE::Warning warning( this->verboseLevel );
        warning << this->gpuRequest() << " accelerates only the method-1 ('--average-method 1') volume-averaged interpolation; method " << this->method << " will run on the CPU.\n" << MESSAGE::EndWarning;
    }
#ifndef PHASE_SPACE
    if ( vm.count("subsamples") )
    {
        // k per axis, k^NO_DIM points per cell (method 2: k^NO_DIM random points)
        int const k = vm["subsamples"].as<int>();
        lowerBoundCheck( k, 1, "value of the '--subsamples' option (sampling points per axis)" );
        this->noPoints = 1;
        for (int d = 0; d < NO_DIM; ++d) this->noPoints *= k;
        this->noPointsOn = true;
    }
    else
#endif
    if ( this->method==2 )
        this->noPoints = 20;  // default for method 2
    if ( vm.count("mean-density") )
        lowerBoundCheck( averageDensity, Real(0.), "the value of '--mean-density'" );
    if ( vm.count("seed") )
        lowerBoundCheck( this->randomSeed, size_t(0), "value supplied with program option '--seed'" );
    else
    {
        std::srand( (unsigned)time(0) );
        this->randomSeed = std::rand();
    }
}


// Reads and checks '--redshift-cone' and '--cone-origin'.
void User_options::readRedshiftConeOptions(po::variables_map &vm)
{
    if ( vm.count("redshift-cone") )
    {
        redshiftConeOn = true;
        size_t temp = vm["redshift-cone"].as< std::vector<Real> >().size();
        if ( temp!=2*NO_DIM ) throwError( "The '--redshift-cone' option must be followed by ", 2*NO_DIM, " values which give the extension ", (NO_DIM==2 ? "(r_min, r_max, psi_min, psi_max)" : "(r_min, r_max, theta_min, theta_max, psi_min, psi_max)" ), " for the spherical coordinates region used to interpolate to grid."  );
        redshiftCone.coords = vm["redshift-cone"].as< std::vector<Real> >();

        for (int i=0; i<NO_DIM; ++i)
            if ( redshiftCone[2*i]>=redshiftCone[2*i+1] ) throwError( "When inserting the lower and upper values for option '--redshift-cone'. A lower value is higher than an upper value. If error was due to an angular interval value, increase the upper bound by 360 degrees." );
        if (NO_DIM==3)
        {
            intervalCheck( redshiftCone[2], Real(0.), Real(180.), "3rd value of option '--redshift-cone'" );
            intervalCheck( redshiftCone[3], Real(0.), Real(180.), "4th value of option '--redshift-cone'" );
        }
        Real tempRes = redshiftCone[2*(NO_DIM-1)+1] - redshiftCone[2*(NO_DIM-1)]; // psi_max - psi_min
        if ( tempRes>=Real(360.) ) throwError( "The 'psi' angle interval can stretch at most 360 degrees." );
    }
    if ( vm.count("cone-origin") )
        if ( originPosition.size()!=NO_DIM ) throwError( "The option '--cone-origin' must be followed by ", NO_DIM, " values." );
}


// Reads the additional options: NGP/CIC/TSC/PCS/SPH/Voronoi, '--interlace', units, verbosity and '--redshiftSpace'.
void User_options::readAdditionalOptions(po::variables_map &vm)
{
    if ( vm.count("ngp") )
    {
        this->NGP = true;
        this->DTFE = false;
    }
    if ( vm.count("cic") )
    {
        this->CIC = true;
        this->DTFE = false;
    }
    if ( vm.count("tsc") )
    {
        this->TSC = true;
        this->DTFE = false;
    }
    if ( vm.count("pcs") )
    {
        this->PCS = true;
        this->DTFE = false;
    }
    if ( vm.count("sph") )
    {
        this->SPH = true;
        this->DTFE = false;
    }
    if ( vm.count("voronoi") )
    {
        this->Voronoi = true;
#ifdef PHASE_SPACE
        throwError( "'--voronoi' cannot be used in PS-DTFE, whose tessellation is that of the initial positions. The DTFE program takes it." );
#endif
        // Voronoi uses the DTFE pipeline (needs triangulation) so keep DTFE=true, density-only
        // output. It fills whichever density field was selected; if the user
        // selected none, default to the unaveraged one. Every OTHER field must be rejected: the
        // Voronoi path returns before the DTFE interpolation, so a selected-but-unfilled field
        // would be written as a 0-byte file (single domain) or fail the '--partition' size check.
        if ( not this->uField.density and not this->aField.density )
            this->uField.density = true;
        if ( this->uField.selectedVelocity() or this->uField.selectedScalar()
             or this->aField.selectedVelocity() or this->aField.selectedScalar() )
            throwError( "'--voronoi' outputs the density only; drop the other fields from '--field'." );
    }
    if ( vm.count("interlace") )
        this->interlace = true;
    // '--interlace' runs the partition loop twice, the second time on a half-cell-shifted grid (main.cpp). Both
    // passes would checkpoint into ONE folder under ONE settings key (the shift is not on the command line), so a
    // resume would load one pass's grids as the other's: an interlaced run is not checkpointed, and
    // '--resume' refuses it. Both binaries (main.cpp runs standard DTFE twice the same way).
    if ( this->interlace )
    {
        if ( this->psResume )
            throwError( "'--resume' cannot be combined with '--interlace': an interlaced run (two passes, the second on "
                        "a half-cell-shifted grid) writes no checkpoint. Run it without '--resume'." );
        if ( this->psWindowOn )
            throwError( "'--grid-window' cannot be combined with '--interlace': its Fourier average needs the whole "
                        "periodic grid. Interlace the whole grid and cut the window out of it." );
        if ( vm.count("partition-index") )
            throwError( "'--partition-index' cannot be combined with '--interlace': its Fourier average needs the whole "
                        "periodic grid. Interlace with '--partition' alone, which makes the whole grid." );
#ifdef PHASE_SPACE
        if ( this->psCellStreams != 0 )
            throwError( "'--ps-cell-streams' cannot be combined with '--interlace': the second pass, on a half-cell-shifted "
                        "grid, would write its streams over the first's. Make the streams in a run of their own." );
#endif
        this->psNoCheckpoint = true;
    }
    if ( vm.count("mpc-unit") )
        lowerBoundCheck( MpcValue, Real(0.), "value of option '--mpc-unit'" );
    if ( vm.count("scalars-extensive") )
        this->extensive = true;
#ifndef PHASE_SPACE
    if ( vm.count("approx-phase-space-density") )
    {
        this->approxPSD = true;
        // auto-enable scalar field output
        if ( not this->uField.scalar )
            this->uField.scalar = true;
    }
#endif
    if ( vm.count("verbose") )
        intervalCheck( verboseLevel, 0, 3, "value of option '--verbose'" );
    if ( vm["verbose"].defaulted() and Env::splitLog() )
        verboseLevel = MESSAGE::bothLogs;
    if ( vm.count("particle-fraction") )
        intervalCheck( randomSample, Real(0.), Real(1.), "value of option '--particle-fraction'" );
    if ( vm.count("poisson") )
    {
#ifdef PHASE_SPACE
        throwError( "'--poisson' cannot be used in PS-DTFE: random particles have no initial positions. The DTFE program takes it." );
#else
        lowerBoundCheck( poisson, size_t(1), "value of option '--poisson'" );
#endif
    }
#ifdef REDSHIFT_SPACE
    if ( vm.count("redshiftSpace") )
    {
        // the transform itself is not implemented -- nothing under src/ reads these two members except the
        // tessellation-cache / globals-record keys -- so accepting the option would make it a SILENT no-op.
        // Refuse loudly until the shift is implemented (x += (d.v) d / H with H = 100 h km/s/Mpc, Gadget velocities
        // times sqrt(a), periodic wrap, applied after the read and before the triangulation).
        throwError( "The '--redshiftSpace' transform is not implemented in this version: the positions would not be shifted. Remove the option, or shift the positions before running." );
    }
    else
#endif
    {
        transformToRedshiftSpaceOn = false;
        transformToRedshiftSpace.assign( NO_DIM, Real(0.) );
    }
}


// Drops what this build compiled out and fits the field choice to the NGP/CIC/TSC/PCS/SPH methods.
void User_options::applyMethodFieldRules()
{
    // disable options that were turned off at compile time
#ifndef TEST_PADDING
    this->testPaddedBoundaries = false;
#endif
#ifndef VELOCITY
    this->uField.deselectVelocity();
    this->aField.deselectVelocity();
#endif
#ifndef SCALAR
    this->uField.deselectScalar();
    this->aField.deselectScalar();
#endif

    // special settings for the NGP/CIC/TSC/PCS/SPH methods
    if ( this->NGP or this->CIC or this->TSC or this->PCS or this->SPH )
    {
        // these methods produce only cell-averaged fields, so promote each unaveraged request to its '_a' form
        if ( this->uField.density ) this->aField.density = true;
        if ( this->uField.velocity ) this->aField.velocity = true;
        if ( this->uField.velocity_gradient ) this->aField.velocity_gradient = true;
        if ( this->uField.velocity_divergence ) this->aField.velocity_divergence = true;
        if ( this->uField.velocity_shear ) this->aField.velocity_shear = true;
        if ( this->uField.velocity_vorticity ) this->aField.velocity_vorticity = true;
        if ( this->uField.scalar ) this->aField.scalar = true;
        if ( this->uField.scalar_gradient ) this->aField.scalar_gradient = true;
        this->uField = Field();

        // these methods cannot compute the velocity gradient
        if ( this->aField.velocity_gradient or this->aField.selectedVelocityDerivatives() )
        {
            MESSAGE::Warning warning( verboseLevel );
            warning << "The NGP, CIC, TSC, PCS or SPH grid interpolation methods do not have implemented a method for computing the velocity gradient. The velocity gradient will not be computed!" << MESSAGE::EndWarning;
            this->aField.velocity_gradient = false;
            this->aField.deselectVelocityDerivatives(); // also turns off divergence, shear, vorticity
        }
        if ( this->aField.scalar_gradient )
        {
            MESSAGE::Warning warning( verboseLevel );
            warning << "The NGP, CIC, TSC, PCS or SPH grid interpolation methods do not have implemented a method for computing the velocity gradient. The velocity gradient will not be computed!" << MESSAGE::EndWarning;
            this->aField.scalar_gradient = false;
        }
        if ( (this->NGP or this->CIC or this->TSC or this->PCS) and this->aField.scalar )
        {
            MESSAGE::Warning warning( verboseLevel );
            warning << "The CIC and TSC grid interpolation method does not have implemented a method for computing the scalar fields on the grid. The scalar field cannot be computed!" << MESSAGE::EndWarning;
            this->aField.scalar = false;
        }
    }
}



// The run mode's levers (run_mode.h), once the options are read and before any thread exists. Thread budget: from N0, the
// OpenMP default at start-up, by the mode's formula (runModeCoreBudget), unless an explicit lever beats it: a non-empty
// OMP_NUM_THREADS keeps its count, a '--max-concurrent' above the mode's threads raises them. It goes into the process-wide
// state the thread counts read and, when lowered, into this thread's OpenMP default (dtfeAdoptCoreBudget for later threads).

// GPU buffer target / PS exact item cap: performance 0.25 s / 4M items, gentle and balanced 0.05 s / 500k. Gentle on Linux
// also lowers the priority to nice 10.
void User_options::applyRunMode()
{
#ifdef OPEN_MP
    int const runtimeN = std::max( 1, omp_get_max_threads() );
#else
    int const runtimeN = std::max( 1, int( std::thread::hardware_concurrency() ) );
#endif
    // a batch job's or container's CPUs (Slurm, the affinity mask, a cgroup quota) bound N0 unless OMP_NUM_THREADS
    // names the count: more threads than CPUs would only take turns on them
    int const limitN = machine_limits::usable_cpus( runtimeN );
    int const N0 = Env::text( "OMP_NUM_THREADS" ).empty() ? std::min( runtimeN, limitN ) : runtimeN;
    int perf = 0;   // the performance cores (triangulation.cpp parallelInsertCores reads them the same way)
#ifdef __APPLE__
    size_t sz = sizeof(perf);
    if ( sysctlbyname( "hw.perflevel0.logicalcpu", &perf, &sz, nullptr, 0 ) != 0 or perf < 0 )
        perf = 0;
#endif
    int budget = N0;
    this->coreBudgetNote = N0 < runtimeN ? "limited: this job's " + std::to_string( N0 ) + " of " +
                                               std::to_string( runtimeN ) + " CPUs" : std::string();
    this->coreBudgetOwn = N0;
    std::string const ompThreads = Env::text( "OMP_NUM_THREADS" );
    if ( not ompThreads.empty() )
        this->coreBudgetNote = "kept: OMP_NUM_THREADS=" + ompThreads + " was given";
    else
    {
        budget = runModeCoreBudget( this->runMode, N0, perf );
        this->coreBudgetOwn = budget;   // (the share of '--gpu-share mixed' follows it, never the raise below)
        if ( this->maxConcurrentOn and this->maxConcurrent > budget )
        {
            budget = this->maxConcurrent;
            this->coreBudgetNote = "raised: --max-concurrent " + std::to_string( this->maxConcurrent ) + " was given";
        }
    }
    bool const performance = this->runMode == RunMode::Performance;
    RunModeState &state = runModeState();
    state.mode = this->runMode;
    state.ompDefault = N0;
    state.runtimeDefault = runtimeN;
    state.coreBudget = budget;
    state.budgetLowered = budget < runtimeN;
    state.gpuTargetSec = performance ? 0.25 : 0.05;
    state.psItemCap = performance ? size_t(4000000) : size_t(500000);
    this->coreBudget = budget;
#ifdef OPEN_MP
    if ( state.budgetLowered )
        omp_set_num_threads( budget );
#endif
    this->priorityNote = "";
#ifdef __linux__
    // gentle: nice 10, never a lower nice than the process has (getpriority itself failing, which it does not for the
    // process itself, leaves the priority as it is, unsaid)
    if ( this->runMode == RunMode::Gentle )
    {
        errno = 0;
        int const cur = getpriority( PRIO_PROCESS, 0 );
        int const err = errno;
        if ( err == 0 and cur >= 10 )
            this->priorityNote = "nice " + std::to_string( cur ) + " kept";
        else if ( err == 0 )
        {
            if ( setpriority( PRIO_PROCESS, 0, 10 ) == 0 )
                this->priorityNote = "nice 10";
            else
            {
                int const why = errno;
                this->priorityNote = std::string( "priority unchanged (setpriority: " ) + std::strerror( why ) + ")";
            }
        }
    }
#endif
}


#ifdef HDF5
// The particle types a zoom file of 'lamina zoom' holds (bit t: PartTypeT), 0 when the file is no such file, and the
// spacing of its largest particles in mean spacings. The group 'Zoom' marks both the initial conditions and the tree
// solver's snapshots.
static int zoomFileTypes(std::string const &name, double &coarsest)
{
    if ( name.empty() ) return 0;
    int types = 0;
    H5E_auto2_t report;
    void *reportData;
    H5Eget_auto2( H5E_DEFAULT, &report, &reportData );
    H5Eset_auto2( H5E_DEFAULT, NULL, NULL );    // no HDF5 file (a text or binary input): silence is the answer
    hid_t const file = H5Fopen( name.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT );
    if ( file>=0 )
    {
        if ( H5Lexists( file, "Zoom", H5P_DEFAULT )>0 )
            for (int t=0; t<6; ++t)
                if ( H5Lexists( file, ("PartType"+std::to_string(t)).c_str(), H5P_DEFAULT )>0 )
                    types |= 1<<t;
        if ( types!=0 and H5Aexists_by_name( file, "Zoom", "CoarsestSpacing", H5P_DEFAULT )>0 )
        {
            hid_t const value = H5Aopen_by_name( file, "Zoom", "CoarsestSpacing", H5P_DEFAULT, H5P_DEFAULT );
            hid_t const space = H5Aget_space( value );
            if ( H5Sget_simple_extent_npoints( space )==1 ) H5Aread( value, H5T_NATIVE_DOUBLE, &coarsest );
            H5Sclose( space );
            H5Aclose( value );
        }
        H5Fclose( file );
    }
    H5Eset_auto2( H5E_DEFAULT, report, reportData );
    return types;
}
#endif


/* A zoom simulation fills its box with particles of several masses, one type per size. Each type alone leaves holes, so
unless '--input-format' names the types the run reads all that the file holds. PS-DTFE keeps its volume masses: sharing a
particle's mass over the tetrahedra around it ('--ps-vertex-mass') spreads the large masses into the small cells. */
void User_options::applyZoomInput(po::variables_map &vm)
{
#ifdef HDF5
    double coarsest = 0.;
    int types = zoomFileTypes( this->inputFilename, coarsest );
#ifdef PHASE_SPACE
    if ( types==0 ) types = zoomFileTypes( this->lagrangianInputFilename, coarsest );
#endif
    if ( types==0 ) return;
    MESSAGE::Message message( MESSAGE::brief( this->verboseLevel ) );
    bool const named = vm.count("input-format") and vm["input-format"].as< std::vector<int> >().size()>=3;
    int left = 0;
    for (int t=0; t<6; ++t)
        if ( types>>t & 1 )
        {
            if ( not named ) this->readParticleSpecies[t] = 1;
            else if ( not this->readParticleSpecies[t] ) left |= 1<<t;
        }
    if ( not named )
        message << "\nThe input is a zoom simulation: reading all its particle types (choose with the third value of '--input-format').\n" << MESSAGE::Flush;
    else if ( left )
    {
        MESSAGE::Warning warning( this->verboseLevel );
        warning << "the input is a zoom simulation and '--input-format' leaves some of its particle types out: the volume they fill comes out empty or wrong. '"
                << "105 7 " << types << "' reads them all." << MESSAGE::EndWarning;
    }
#ifdef PHASE_SPACE
    if ( this->psVertexMass )
    {
        this->psVertexMass = false;
        message << "'--ps-vertex-mass' is left out: in a zoom simulation the particles' masses differ, and the lattice volumes give each cell's mass.\n" << MESSAGE::Flush;
    }
    // a partition padded by less than two of the largest spacings misses tetrahedra, and their mass
    if ( not vm.count("ps-lagrangian-padding") and this->psLagPadding<Real(2.5*coarsest) )
        this->psLagPadding = Real( 2.5*coarsest );
#else
    // the default padding (15 mean spacings, which the app and the query client pass by name) is a few of the largest ones
    // when most particles are small: at least 5 of those, or cells at the box's faces come out incomplete
    if ( not vm.count("padding-mpc") and this->paddingLength.isNullBox() and this->paddingParticles>=Real(15.) )
        this->paddingParticles = std::max( this->paddingParticles, Real(5.*coarsest) );
#endif
#else
    (void)vm;
#endif
}


// Read the user-supplied options and check they satisfy the restrictions.
void User_options::readOptions(int argc, char *argv[], bool getFileNames, bool showOptions)
{
    std::vector<char *> arguments = verboseWithLevel( argc, argv );
    argc = int( arguments.size() );
    argv = arguments.data();

    po::options_description visibleOptions("Allowed options"), allOptions("All options");
    po::positional_options_description p;

    this->addOptions( allOptions, visibleOptions, p );

    po::variables_map vm;
    MESSAGE::Message showMessage(3);
    this->parseOptions( argc, argv, allOptions, p, vm, showMessage );
    this->checkFileNameOptions( argv, getFileNames, visibleOptions, vm, showMessage );
    checkConflictingOptions( vm );
    this->readMainOptions( vm );
    this->readFieldOptions( vm );
    this->readRegionOptions( vm );
    this->resolveAverageMode( vm );     // before every reader of exactAverage / psExactDeposit
    this->resolveRunMode( vm );
    this->checkGpuOptions( vm );
    this->checkDirectoryOptions();
    this->checkPointEvalOptions( vm );
#ifdef PHASE_SPACE
    this->checkPsDepositOptions( vm );
#endif
    this->readPartitionOptions( vm );
    this->readPaddingOptions( vm );
    this->readAveragingOptions( vm );
    this->checkExactExtras( vm );
    this->readRedshiftConeOptions( vm );
    this->readAdditionalOptions( vm );

    // set values to userOptions->programOptions
    for (int i=0; i<argc; ++i)
        this->programOptions += string( argv[i] ) + " ";
    // the checkpoint's settings key, short letters in their long names: a run with '-g 64' resumes under '--grid 64'
    this->commandTokens = canonicalCommandTokens( argc, argv );

    this->applyZoomInput( vm );
    this->applyMethodFieldRules();

    // check to see that there is at least one task selected
    if ( not (this->uField.selected() or this->uField.triangulation or this->aField.selected() or this->aField.triangulation) )
        throwError( "No valid field interpolation quantities were selected for the computation. The program cannot continue since it does not compute anything." );
    // (a block that is left out reads as zeros)
    if ( ( this->inputFileType == 101 or this->inputFileType == 105 or this->inputFileType == 106 ) and this->poisson == 0
         and not this->readParticleData[2] and this->needsVelocities() )
    {
        int blocks = 4;
        for (size_t i=0; i<this->readParticleData.size(); ++i)
            if ( i != 3 or this->scalarDataset.empty() ) blocks += this->readParticleData[i] << i;   // (3: that option's own)
        throwError( "This run needs the snapshot's velocities, which the second value of '--input-format' leaves out: give '",
                    this->inputFileType, " ", blocks, "'." );
    }
#ifdef PHASE_SPACE
    // each tetrahedron's mass is the mean density times its volume, so the given value cancels; '--ps-vertex-mass' takes the
    // particles' own (a box that is not periodic is normalized to its own mean, dtfe/ps_partition_setup.cc)
    if ( vm.count("mean-density") and this->DTFE
         and ( not this->psVertexMass or not this->periodicInput or this->psElements != "delaunay" ) )
        throwError( "'--mean-density' has no effect on the phase-space sheet, whose density is in units of the box's own mean: "
                    "it goes with '--ps-vertex-mass' in a periodic box (without '--ps-elements'), or with "
                    "'--ngp', '--cic', '--tsc', '--pcs' or '--sph'." );
#endif

#ifndef PHASE_SPACE
    // the sweep on the CPU is faster than partition by partition on the GPU: it goes before a GPU that nobody asked for
    if ( this->useMetal and this->gpuPicked )
    {
        this->useMetal = false;
        if ( this->sweepOptions() )
        {
            this->gpuPicked = false;
            this->gpuGivenUp = this->deviceLine;
            this->deviceLine = "CPU (the default: the whole box in one sweep; --gpu deposits its partitions on the GPU)";
        }
        else this->useMetal = true;
    }
#endif

    this->applyRunMode();   // the run mode's levers, before any thread exists (after readPartitionOptions: maxConcurrentOn)

    if ( showOptions and not this->listOutputs )   // ('--list-outputs' prints its plan alone)
        this->printOptions();
}


// Sets 'boxCoordinates' to newBox and recomputes the per-axis 'fullBoxOffset' and 'fullBoxLength'.
void User_options::updateFullBox(Box &newBox)
{
    boxCoordinates = newBox;
    fullBoxOffset.clear();
    fullBoxOffset.reserve(NO_DIM);
    fullBoxLength.clear();
    fullBoxLength.reserve(NO_DIM);
    for (size_t i=0; i<NO_DIM; ++i)
    {
        fullBoxOffset.push_back( boxCoordinates[2*i] );
        fullBoxLength.push_back( boxCoordinates[2*i+1] - boxCoordinates[2*i] );
    }
}




// After input is read: resolves box/grid/region/padding, applies method overrides, and error-checks the options.
void User_options::updateEntries(size_t const noTotalParticles,
                                 bool userSampling)
{
    // check full box size and grid values
    if ( this->boxCoordinates.size()!=2*NO_DIM )
        throwError( "Failed a consistency check. The box encompassing the data should have ", 2*NO_DIM, " coordinates, but it has ", this->boxCoordinates.size(), " coordinates. Check again the values supplied as the coordinates of the full data box." );
    if ( this->boxCoordinates.volume()==0. )
        throwError( "Failed a consistency check. The box encompassing the data has 0. volume. Probably you forget to initialize the coordinates of the full particle data box." );

    if ( (this->gridSize.empty() and not userSampling) or this->gridSize.size()!=NO_DIM )
        throwError( "Failed a consistency check. The array storing the interpolation grid should have ", NO_DIM, " values, but it has ", this->gridSize.empty()?0:this->gridSize.size(), " values. Check again the values supplied as the size of the interpolation grid." );
    if ( not gridSize.empty() )
        for (size_t i=0; i<this->gridSize.size(); ++i)
            lowerBoundCheck( this->gridSize[i], size_t(1), "the values of option '--grid'" );


    // update paddedBox, fullBoxOffset, fullBoxLength
    paddedBox = boxCoordinates;
    this->updateFullBox( boxCoordinates );  // computes 'fullBoxOffset' and 'fullBoxLength'

    updatePadding( noTotalParticles );


    // set the 'region' variable. Entry i of the box is axis i/2 (xmin,xmax,ymin,...)
    if ( regionOn and not regionMpcOn )
    {
        for (size_t i=0; i<region.size(); ++i )
            region[i] = fullBoxOffset[i/2] + region[i] * fullBoxLength[i/2];
        regionMpcOn = true;
    }
    else if ( not regionOn )
        region = boxCoordinates;


    // update the user sampling points
    userDefinedSampling = userSampling;
    if ( userSampling )
    {
        redshiftConeOn = false;
        if ( method!=2 and aField.selected() )
        {
            bool const wasExact = exactAverage;
            method = 2;
            exactAverage = false;   // method 2 samples: the exact average (resolveAverageMode) has no form here
            if ( not noPointsOn ) noPoints = 20;
            MESSAGE::Warning warning( verboseLevel );
            warning << "When computing the volume average of the fields on a user defined grid only volume averaging method 2 is available. The program will use volume averaging method '2 - Monte Carlo sampling using random points inside the grid cells' using '"<< noPoints <<"' random samples in each user given grid cell." << MESSAGE::EndWarning;
            if ( wasExact )   // the header's EXACT line was printed before the sampling points were known
            {
                averageModeSource = "user-given sampling points have no exact form";
                MESSAGE::Message corrected( MESSAGE::brief( verboseLevel ) );
                corrected << "\t volume averaging       : SAMPLED (" << averageModeSource
                          << "; this replaces the header's EXACT line)\n" << MESSAGE::Flush;
            }
        }
    }
    else if ( redshiftConeOn )
    {
        if ( method!=2 and aField.selected() )
        {
            method = 2;
            exactAverage = false;   // (resolveAverageMode samples a cone already; a library caller may have set it)
            if ( not noPointsOn ) noPoints = 20;
            MESSAGE::Warning warning( verboseLevel );
            warning << "When computing the volume average of the fields on a redshift cone grid only volume averaging method 2 is available. The program will use volume averaging method '2 - Monte Carlo sampling using random points inside the grid cells' using '"<< noPoints <<"' random samples in each grid cell." << MESSAGE::EndWarning;
        }
    }
#ifndef PHASE_SPACE
    // a GPU the program picked (checkGpuOptions) runs method 1 alone: where user-given sampling points or a redshift
    // cone grid took method 2 above (a cone given on the command line never meets the pick: gpuPathRuns), the pick
    // takes the CPU without a warning, and the header's device line is replaced as its EXACT line is (an asked GPU
    // stays as '--gpu': method 2 never reads it)
    if ( this->gpuPicked and this->method != 1 )
    {
        this->useMetal = false;
        this->gpuPicked = false;
        this->deviceLine = "CPU (the default: this average has no GPU path)";
        MESSAGE::Message corrected( MESSAGE::brief( verboseLevel ) );
        corrected << "\t '_a' interpolation     : CPU (the default: this average has no GPU path; this replaces "
                  << "the header's GPU line)\n" << MESSAGE::Flush;
    }
#endif


    // check that the option "--partition" is disabled when dealing with redshift cone or used defined sampling coordinates
    if ( partitionOn and (userSampling or redshiftConeOn) )
    {
        MESSAGE::Warning warning( verboseLevel );
        warning << "The option '--partition' is not available when interpolating the fields to a redshift cone grid or to user defined sampling points. This '--partition' option will be disabled in the rest of the program. If the computation is too large for the available RAM we advise that you manually split the computation in manageable data portions." << MESSAGE::EndWarning;
        partitionOn = false;
        for (int i=0; i<NO_DIM; ++i)
            partition[i] = 1;
        partNo = -1;
    }


    // additional error checking
    if ( redshiftConeOn )
    {
        if (NO_DIM==3)
        {
            intervalCheck( redshiftCone[2], Real(0.), Real(180.), "3rd value of option '--redshift-cone'" );
            intervalCheck( redshiftCone[3], Real(0.), Real(180.), "4th value of option '--redshift-cone'" );
        }
        Real tempRes = redshiftCone[2*(NO_DIM-1)+1] - redshiftCone[2*(NO_DIM-1)]; // psi_max - psi_min
        if ( tempRes>=Real(360.) ) throwError( "The 'psi' angle interval can stretch at most 360 degrees." );
        if ( originPosition.empty() or originPosition.size()!=NO_DIM ) throwError( "The vector 'User_options::originPosition' must have ", NO_DIM, " entries." );
    }
    if ( randomSample>=Real(0.) )
        intervalCheck( randomSample, Real(0.), Real(1.), "value of '--particle-fraction'" );


    // check the values of the program constants defined in "define.h"
    if ( noVelComp!=NO_DIM )
        throwError( "The program constant 'noVelComp' must have the same value as the number of spatial dimensions. Please check the value of the constant in file 'define.h'." );
    if ( noGradComp != NO_DIM*NO_DIM )
        throwError( "The number of components of the velocity gradient must have the value (number of spatial dimensions)^2. Please check the value of the constant in file 'define.h'." );
    if ( noShearComp != (NO_DIM*(NO_DIM+1))/2-1 )
        throwError( "The number of components of the velocity shear must be 2 in 2D and 5 in 3D. Please check the value of the constant in file 'define.h'." );
    if ( noVortComp != ((NO_DIM-1)*NO_DIM)/2 )
        throwError( "The number of components of the velocity vorticity must be 1 in 2D and 3 in 3D. Please check the value of the constant in file 'define.h'." );
    if ( noScalarGradComp != noScalarComp*NO_DIM )
        throwError( "The number of components of the scalar values gradient must be the number of dimensions times the number of scalar components (which is ", noScalarComp*NO_DIM, " for the given parameters). Please check the value of the constant in file 'define.h'." );


    // these methods cannot compute gradients or scalar fields
    if ( NGP or CIC or TSC or PCS or SPH )
    {
        if ( aField.velocity_gradient or aField.selectedVelocityDerivatives() )
            throwError( "The NGP, CIC, TSC, PCS and SPH grid interpolation methods do not have implemented a method for computing the velocity gradient. The velocity gradient cannot be computed!");
        if ( aField.scalar_gradient )
            throwError( "The NGP, CIC, TSC, PCS and SPH grid interpolation methods do not have implemented a method for computing the scalar fields gradients. The scalar gradient cannot be computed!");
        if ( (CIC or TSC or PCS) and aField.scalar )
            throwError( "The NGP, CIC, TSC and PCS grid interpolation methods do not have implemented a method for computing the scalar fields on the grid. The scalar field cannot be computed!");
    }


    // check that the options are disabled in the absence of the VELOCITY and SCALAR compiler directives
#ifndef VELOCITY
    if ( uField.selectedVelocity() or aField.selectedVelocity() )
        throwError( "Compiler directive 'VELOCITY' not detected. You cannot interpolate the velocity and/or velocity related quantities if the compiler directive 'VELOCITY' is not activated." );
#endif
#ifndef SCALAR
    if ( uField.selectedScalar() or aField.selectedScalar() )
        throwError( "Compiler directive 'SCALAR' not detected. You cannot interpolate the scalar data and/or scalar gradient if the compiler directive 'SCALAR' is not activated." );
#endif
#ifndef TEST_PADDING
    if ( testPaddedBoundaries )
        throwError( "Compiler directive 'TEST_PADDING' not detected. You cannot test the padding efficiency if the compiler directive 'TEST_PADDING' is not activated." );
#endif
}



// Resolves the per-axis padding length in Mpc from the particle count or a box-relative input.
void User_options::updatePadding(size_t const noTotalParticles)
{
    if ( paddingLength.isNullBox() )
    {
        if ( paddingParticles<=Real(0.) )   // no padding requested
            paddingLength.assign( Real(0.) );
        else        // derive the padding from the requested particle-count per face
        {
            // (entry i of the box is axis i/2)
            // DTFE/SPH: 'paddingParticles' grid spacings, scaled by the mean inter-particle distance
            if ( this->DTFE or this->SPH )
                for (int i=0; i<2*NO_DIM; ++i)
                    paddingLength[i] = paddingParticles / Real( pow(noTotalParticles,1./NO_DIM) ) * fullBoxLength[i/2];
            else if ( this->TSC or this->NGP or this->CIC )  // one grid cell suffices for these stencils (CIC:
                for (int i=0; i<2*NO_DIM; ++i)                  // half a cell)
                    paddingLength[i] = fullBoxLength[i/2] / gridSize[i/2];
            else if ( this->PCS )   // the cubic kernel reaches 2 cells (PCS_kernel::PAD_CELLS): with NO padding
                                    // a periodic run would lose the images at the box faces and every auto-tune
                                    // partition seam
                for (int i=0; i<2*NO_DIM; ++i)
                    paddingLength[i] = Real(2.) * fullBoxLength[i/2] / gridSize[i/2];
        }
        paddingOn = true;
        paddingMpcOn = true;
    }
    else if ( paddingOn and not paddingMpcOn )  // convert box-relative padding to Mpc
    {
        for (int i=0; i<2*NO_DIM; ++i)
            paddingLength[i] *= fullBoxLength[i/2];     // axis i/2
        paddingMpcOn = true;
    }
}




// --grid-window: the window's cell range in the full grid, from the grid box (the region for a
// partition/--region run, else the particle box) and the grid size, each edge snapped OUTWARD to
// the enclosing cell edge (a 1e-6-cell tolerance makes cell-aligned coordinates round-trip
// exactly). Call once the box is final (after the input file's header has set it).
void User_options::computePsWindow()
{
    if ( not this->psWindowOn ) return;
    Box const &b = this->regionOn ? this->region : this->boxCoordinates;
    for (int d = 0; d < NO_DIM; ++d)
    {
        double const len = double(b.coords[2*d+1]) - double(b.coords[2*d]);
        double const n = double(this->gridSize[d]);
        if ( not (len > 0.) or not (n >= 1.) )
            throwError( "'--grid-window': the grid box or the grid size is not set." );
        double const dx = len / n;
        double const f0 = (double(this->psWindow[2*d]) - double(b.coords[2*d])) / dx;
        double const f1 = (double(this->psWindow[2*d+1]) - double(b.coords[2*d])) / dx;
        long lo = long(std::floor(f0 + 1.e-6)), hi = long(std::ceil(f1 - 1.e-6));
        long const n_ = long(this->gridSize[d]);
        if ( hi <= lo ) hi = lo + 1;
        if ( this->periodic and not this->regionOn )
        {
            // a periodic box: a window beyond the box edge WRAPS (lo+dims may exceed the grid, as for
            // a partition straddling the seam) -- the sub-grid mapping and the writers wrap it back
            this->psWindowDims[d] = size_t( std::min( hi - lo, n_ ) );
            this->psWindowLo[d] = size_t( ((lo % n_) + n_) % n_ );
        }
        else
        {
            if ( hi <= 0 or lo >= n_ )
                throwError( "'--grid-window' lies outside the grid box along axis " + std::to_string(d) + "." );
            if ( lo < 0 ) lo = 0;
            if ( hi > n_ ) hi = n_;
            this->psWindowLo[d] = size_t(lo);
            this->psWindowDims[d] = size_t(hi - lo);
        }
    }
}

void User_options::outputGridSize(size_t out[NO_DIM]) const
{
    for (int d = 0; d < NO_DIM; ++d)
        out[d] = (this->psWindowOn and this->psWindowDims[d] > 0) ? this->psWindowDims[d]
               : this->partDims[d] > 0 ? this->partDims[d] : this->gridSize[d];
}

void User_options::outputBox(Box &out) const
{
    Box const &b = this->regionOn or this->partDims[0] > 0 ? this->region : this->boxCoordinates;
    out = b;
    if ( not this->psWindowOn or this->psWindowDims[0] == 0 ) return;
    for (int d = 0; d < NO_DIM; ++d)
    {
        double const dx = (double(b.coords[2*d+1]) - double(b.coords[2*d])) / double(this->gridSize[d]);
        out.coords[2*d]   = Real( double(b.coords[2*d]) + double(this->psWindowLo[d]) * dx );
        out.coords[2*d+1] = Real( double(b.coords[2*d]) + double(this->psWindowLo[d] + this->psWindowDims[d]) * dx );
    }
}


/* --scratch-dir's threshold (scratch_alloc.cc): an allocation of at least this many bytes through operator new is an
   mmap'ed file, out of the footprint -- LAMINA_SCRATCH_MIN_GB in decimal GB, 1 by default; 0 without --scratch-dir. The
   route's arming (dtfe/setup.cc), both planners (auto_tune.cc) and the SUMMARY (main.cpp) read it here. */
double User_options::scratchThresholdBytes() const
{
    if ( scratchDir.empty() ) return 0.;
    double const gb = Env::real( "LAMINA_SCRATCH_MIN_GB", 0. );
    return ( gb > 0. ? gb : 1. ) * 1.e9;
}
