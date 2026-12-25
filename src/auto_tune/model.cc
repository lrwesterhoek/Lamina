// Part of src/auto_tune.cc, included once by that file (never compiled alone): the memory model's constants, the
// sample-point file's count and bounds, and the bytes per vertex, cell and grid both planners share.

namespace {

// ---- The model's constants: one name and one source each ----
using memory_budget::kPSVertexBytes;     // (memory_budget.h: lamina plans with them too)
using memory_budget::kStdVertexBytes;
using memory_budget::kFlatMinN;          // (they take a split below kAutoMinN too)
using memory_budget::kTetsPerVertex;
// PS-DTFE's '--parallel-triangulation' (TBB): the sorted point+payload copy and CGAL's own copy, per vertex in flight, beyond the
// finished tessellation. Fitted on the 27 partitions of a 256^3 Zel'dovich box at 512^3, 6 threads, with freed memory handed back
// (main.cpp dtfeAllocatorReexec); TNG partitions inserting in parallel are not measured. (Standard DTFE: std_plan.cc stdInsertBytes.)
constexpr double kParInsertBytes = 250.;
// PS-DTFE's flat partitions (ps_flat_partition.h), per point of the padded box, which reaches kFlatPadding mean spacings beyond the
// partition (dtfe/ps_flat_select.cc: 3, and 3.9 where that proves too little): while the points are tessellated (the points 64 B, 6.24
// cells of 64 B, the tetrahedra read off them), and what stays through the deposit. Fitted with '--max-concurrent 1' on a
// 128^3 box of cosmological displacements (measured 750 and 230)
constexpr double kFlatBuildBytes = 800., kFlatMeshBytes = 260., kFlatPadding = 3.9;
// ... beside the tessellation with a field weighted by the density: 8 B for each tetrahedron, what its sums are bounded with
constexpr double kFlatReachBytes = 50.;
// ... and with '--flat-mesh' (ps_flat_select.cc: 4 spacings, one layer more whole stars) also each point's ID, scalar, density and
// mass ratio and the sums these are made of
constexpr double kFlatKeepBytes = 60., kFlatKeepPadding = 4.5;
// the PS GPU deposit's flat arrays per tetrahedron: the 16-float record (64 B), the mass and the finite-cell ordinal
// (4 B each)
constexpr double kGpuTetBytes = 72.;
// ... + the tetrahedron's vertex velocities, extracted only when a velocity-derived grid is selected
constexpr double kGpuTetVelBytes = 48.;
// ... and the allocator's slack on those arrays
constexpr double kGpuTetSlack = 1.3;
// the standard GPU deposit's tetrahedra crossing a box's faces: a shell about one mean spacing deep on its 6 faces,
// booked this many times (std_plan.cc stdTetsOfBox)
constexpr double kStdFaceShell = 2.;
// a split for speed must predict less than this share of the best wall time so far: a clear gain only
constexpr double kSpeedSplitGain = 0.85;
// the '--sample-points' HitSink block one point-walk thread fills before handing it over (ps_point_eval.cc's size)
constexpr double kHitSinkBlockBytes = double(16 << 20);
// below this many particles a split is chosen for speed only (LAMINA_AUTO_MINN overrides; see the header comment)
constexpr double kAutoMinN = 2.e6;
// the GPU kernels number a partition's sub-grid cells with 32 bits: a larger sub-grid deposits on the CPU
constexpr double kGpuCellCap = double(UINT32_MAX);
// the Eulerian padding rule's floor, in partition widths (DTFE.cpp's PSPartitionPlan; autoTunePadWidths)
constexpr double kPartitionPadFloor = 0.3;
// PS-DTFE LANE SHARE (memorySplit's plans only, AutoTunePSPlanner::laneShareOn): beside the first partition in flight, booked
// whole, each other lane books this share of its own sub-grid state (a CPU deposit's sub-grids and words, a face pass's state
// after the GPU hold). FITTED on 9 TNG100-3-Dark z=0 runs at 512^3 (6^3, exact, sample points; mixed and all-GPU, 3 to 6 in
// flight). Never below the split's mean sub-grid over its largest (laneSpread).
constexpr double kPSLaneShare = 0.55;
// ... and the share of the GPU hold grids (gpuCellBytes) each other all-GPU lane books: one deposit holds the device at a time
// (ctxMutex), a lane after its hold keeps its own sub-grids (bCellDeposit). FITTED on the 7 all-GPU TNG runs with points.
constexpr double kPSLaneShareHold = 0.30;
// ... and, where the face walk runs beside the GPU deposit with every deposit on the GPU (the production command), the share of
// its whole grid state each other lane books (tessellation, tet arrays and HitSink blocks stay whole). FITTED with freed memory
// handed back (main.cpp dtfeAllocatorReexec) on TNG100-3-Dark z=0 at 512^3 in 6^3, the 4096^2 plane, 1, 2 and 4 lanes in flight.
// The two shares above stay for the runs without the walk and the mixed runs.
constexpr double kPSLaneShareFace = 0.25;
// the most partitions in flight the shares hold for (mixed runs 6, all-GPU runs 4: the most measured). Above it every lane is
// booked whole, and the dynamic concurrency stops there (DTFE.cpp psInFlightCap)
constexpr int kPSLaneShareMax = 6;
constexpr int kPSLaneShareMaxGpu = 4;
// under --scratch-dir the full grids below its threshold stay in RAM and 'fixed' books none of them: in units of the threshold
// (scratchMinBytes, 1 GB by default), fitted on the TNG100-3-Dark 512^3 production selection. The lane share books them (laneShareCover)
constexpr double kPSScratchRamGrids = 3.8;

// Number of query points a '--sample-points' file holds, WITHOUT reading it (auto-tune runs long before psPointEvalInit): raw
// binary is N x 3 float64 (24 B/point), a text file is estimated as readSamplePoints probes it. 0 when absent/unreadable (model off).
inline size_t autoTuneSamplePointCount(std::string const &file)
{
    if ( file.empty() ) return 0;
    struct stat st;
    if ( stat( file.c_str(), &st ) != 0 || st.st_size <= 0 ) return 0;
    double const bytes = double(st.st_size);

    std::ifstream f( file.c_str(), std::ios::binary );
    if ( not f ) return 0;
    char head[4096];
    f.read( head, sizeof(head) );
    std::streamsize const got = f.gcount();
    bool isText = true;
    for (std::streamsize i = 0; i < got; ++i)
    {
        char const c = head[i];
        bool const numeric = (c >= '0' && c <= '9') || c == '+' || c == '-' || c == '.'
                             || c == 'e' || c == 'E' || c == ' ' || c == '\t'
                             || c == '\n' || c == '\r';
        if ( not numeric ) { isText = false; break; }
    }
    if ( not isText )
        return size_t( bytes / (3. * sizeof(double)) );

    // text: count the newlines in the probe to get an average bytes-per-triplet
    long lines = 0;
    for (std::streamsize i = 0; i < got; ++i) if ( head[i] == '\n' ) ++lines;
    double const perLine = lines > 0 ? double(got) / double(lines) : 30.;
    return size_t( bytes / perLine );
}

// The Eulerian bounding box of the '--sample-points', for the stream estimate on the points' own slab
// (psEstimateMeanStreams' region): binary files are sampled at up to 65536 evenly strided points (a plane's bounds
// to a pixel), text files read whole. Periodic: wrapped into the box first, as the evaluation does. False when the
// file cannot be read.
inline bool autoTuneSamplePointBounds(std::string const &file, double const boxLo[NO_DIM], double const boxLen[NO_DIM],
                                      bool const periodic, double lo[NO_DIM], double hi[NO_DIM])
{
    size_t const n = autoTuneSamplePointCount( file );
    if ( n == 0 ) return false;
    std::ifstream f( file.c_str(), std::ios::binary );
    if ( not f ) return false;
    for (int d=0; d<NO_DIM; ++d) { lo[d] = std::numeric_limits<double>::max(); hi[d] = -std::numeric_limits<double>::max(); }
    auto add = [&](double const *v) {
        for (int d=0; d<NO_DIM; ++d)
        {
            double x = v[d];
            if ( periodic and boxLen[d] > 0. ) x -= boxLen[d] * std::floor( (x - boxLo[d]) / boxLen[d] );
            lo[d] = std::min( lo[d], x );
            hi[d] = std::max( hi[d], x );
        }
    };
    char head[4096];
    f.read( head, sizeof(head) );
    std::streamsize const got = f.gcount();
    bool isText = true;
    for (std::streamsize i = 0; i < got and isText; ++i)
    {
        char const c = head[i];
        isText = (c >= '0' && c <= '9') || c == '+' || c == '-' || c == '.' || c == 'e' || c == 'E' || c == ' '
                 || c == '\t' || c == '\n' || c == '\r';
    }
    f.clear();
    size_t seen = 0;
    double v[NO_DIM];
    if ( isText )
    {
        f.seekg( 0, std::ios::beg );
        while ( f >> v[0] )
        {
            bool full = true;
            for (int d=1; d<NO_DIM and full; ++d) full = bool( f >> v[d] );
            if ( not full ) break;
            add( v );
            ++seen;
        }
    }
    else
    {
        size_t const step = std::max( size_t(1), n / 65536 );
        for (size_t i = 0; i < n; i += step)
        {
            f.seekg( std::streamoff( i * NO_DIM * sizeof(double) ), std::ios::beg );
            if ( not f.read( reinterpret_cast<char*>(v), sizeof(v) ) ) break;
            add( v );
            ++seen;
        }
        f.clear();   // ... and the last point, so a strided sample cannot miss the far edge
        f.seekg( std::streamoff( (n - 1) * NO_DIM * sizeof(double) ), std::ios::beg );
        if ( f.read( reinterpret_cast<char*>(v), sizeof(v) ) ) add( v );
    }
    if ( seen == 0 ) return false;
    for (int d=0; d<NO_DIM; ++d) if ( not std::isfinite( lo[d] ) or not std::isfinite( hi[d] ) ) return false;
    return true;
}


struct AutoTunePS
{
    bool phaseSpace   = false;
    bool exactDeposit = false;     // the exact deposit (--exact; resolved by readOptions, the default with an '_a' field)
    bool caustics     = false;     // --ps-caustics
    bool haloRelease  = false;     // --ps-halo-release (sampled deposit: the released-tet multiplicity grid)
    bool faceGradient = false;     // --face-gradient: the face sums (both binaries)
    Field const *meanFlowField = nullptr;   // ... and the pass that then deposits the cell mean velocity unselected
                                            // (the '_a' field: autoTuneFaceVelocity; not set = either pass)
    bool faceCompact = false;      // PS-DTFE: the face sums held once per face (a periodic box, no '--grid-window')
    bool noMassFlux = false;       // '--ps-no-mass-flux': no momentum face sums, no mass flux grid
    bool noDiagnostics = false;    // '--ps-no-diagnostics': no hidden-stream flags, no tet-touch count
    bool tetTouch = true;          // the tet-touch count grid (User_options::psTetTouchOut: a window run's, or '--ps-tet-touch')
    bool noStreamAverage = false;  // '--ps-no-stream-average': no per-tetrahedron gradient deposit, no stream-average grids
    unsigned streamTwins = 15u;    // '--ps-stream-twins': the twins it lets through (bit 0 gradient, 1 shear, 2 vorticity)
};

// '--face-gradient' in PS-DTFE: the pass deposits the face sums (ps_interpolation.cc fx.faceS, faceN, faceP; 2 x NO_DIM x
// (3 + 1 + 1) components per sub-grid cell) as int64 words in EVERY build, shared by the deposit threads and made only after a
// GPU lane's hold of the device; they become Real grids (Quantities::face_velocity, face_coverage, face_momentum) after the
// moment grids. So the planner books them on their own (AutoTunePSInputs::faceR and fxFace), not with the moment words.
inline bool autoTuneFaceOn(Field &f, AutoTunePS const &ps)
{
    return f.selected() and ps.phaseSpace and ps.faceGradient and ps.exactDeposit
           and ( f.velocity_gradient or f.velocity_divergence or f.velocity_shear or f.velocity_vorticity );
}

// ... and whether such a pass deposits the cell mean velocity, selected or not: the '_a' pass does (DTFE.cpp
// implies 'velocity' for aField, after the tuner has run); a face pass of the other field runs without it
// (ps_interpolation.cc haveVel goes by the field's own flag, and the face gradient reads the face sums only).
inline bool autoTuneFaceVelocity(Field &f, AutoTunePS const &ps)
{
    return autoTuneFaceOn( f, ps ) and ( ps.meanFlowField == nullptr or ps.meanFlowField == &f );
}

// the faces a cell holds the sums of (both of each axis, or the lower ones alone: ps.faceCompact) and the sums per face
// (the velocity's 3, the coverage, and the momentum unless '--ps-no-mass-flux')
inline double autoTuneFaceSlots(AutoTunePS const &ps) { return ps.faceCompact ? double(NO_DIM) : 2.*NO_DIM; }
inline double autoTuneFaceComps(AutoTunePS const &ps) { return noVelComp + 1. + ( ps.noMassFlux ? 0. : 1. ); }

// 'densityGradient_a' (PS-DTFE, the exact deposit, '--face-gradient'): one more sum per face, the streams' density
// (fx.faceR, Quantities::face_density), with the velocity's face sums or without them (pass_setup.cc psFaceUnits)
inline bool autoTuneFaceDensity(Field &f, AutoTunePS const &ps)
{
    return ( f.density_gradient or f.selectedDensityWeightedDerivatives() ) and ps.phaseSpace and ps.faceGradient
           and ps.exactDeposit;
}
// the density-weighted derivatives ('divergenceRho_a' ...): three more sums per face, the whole momentum vector
// (fx.faceM, Quantities::face_momentum3)
inline bool autoTuneFaceMomentum3(Field &f, AutoTunePS const &ps)
{
    return f.selectedDensityWeightedDerivatives() and ps.phaseSpace and ps.faceGradient and ps.exactDeposit;
}

// 'momentum_a', 'densityGradient_a' of a PS pass: made in its normalization (Quantities::psExactExtras), beside the
// deposit phase's grids, and kept to the output, in Real bytes per cell (standard DTFE pre-sizes them as its other grids)
inline double autoTuneExactExtrasBytes(Field &f, AutoTunePS const &ps)
{
    if ( not f.selected() or not ps.phaseSpace ) return 0.;
    double const R = double(sizeof(Real));
    return ( f.momentum ? double(noVelComp) * R : 0. ) + ( f.density_gradient ? double(NO_DIM) * R : 0. )
           + ( f.velocity_rho ? double(noVelComp) * R : 0. ) + ( f.divergence_rho ? R : 0. )
           + ( f.shear_rho ? double(noShearComp) * R : 0. ) + ( f.vorticity_rho ? double(noVortComp) * R : 0. );
}

// ... and the face sums' Real grids, in bytes per cell (their words: 8 B per component, x 8 / sizeof(Real))
inline double autoTuneFaceBytes(Field &f, AutoTunePS const &ps)
{
    double const comps = ( autoTuneFaceOn( f, ps ) ? autoTuneFaceComps( ps ) : 0. ) + ( autoTuneFaceDensity( f, ps ) ? 1. : 0. )
                         + ( autoTuneFaceMomentum3( f, ps ) ? double(noVelComp) : 0. );
    return autoTuneFaceSlots( ps ) * comps * double(sizeof(Real));
}

// ... where the gradient's fields ask for the deposit's own gradient: not beside the face sums under
// '--ps-no-stream-average' (ps_interpolation.cc psFaceOnly)
inline bool autoTuneGradDeposited(Field &f, AutoTunePS const &ps)
{
    bool const gradient = f.velocity_gradient or f.velocity_divergence or f.velocity_shear
                          or f.velocity_vorticity;
    return gradient and not ( ps.noStreamAverage and autoTuneFaceOn( f, ps ) );
}

// ... and the regular part's twins: the stream average's own gradient, shear and
// vorticity a face pass keeps beside the mean flow's, each where the '_a' pass writes its mean-flow twin
// (Quantities::psStreamsTwinsCell; DTFE_setup sets User_options::psStreamsTwins from these flags and
// '--ps-stream-twins'), in Real bytes per cell. Made in the normalization, after the partition loop, beside the face
// sums; kept to the output. (The tuner runs before DTFE_setup folds the derived fields into the gradient, so the flags
// here are the user's.)
inline double autoTuneStreamsTwinBytes(Field &f, AutoTunePS const &ps)
{
    if ( not autoTuneFaceVelocity( f, ps ) or ps.noStreamAverage ) return 0.;   // (the '_a' pass, the writer's; either pass when not set)
    double const R = double(sizeof(Real));
    return ( ( f.velocity_gradient and ( ps.streamTwins & 1u ) ? double(noGradComp) : 0. )
             + ( f.velocity_shear and ( ps.streamTwins & 2u ) ? double(noShearComp) : 0. )
             + ( f.velocity_vorticity and ( ps.streamTwins & 4u ) ? double(noVortComp) : 0. ) ) * R;
}

// ... and the two grids every face pass's normalization makes and keeps (Quantities::psFaceGradientBegin, one Real per cell
// each): the stream average's divergence (.a_velDivStreams) and the mass flux divergence (.a_massFluxDiv); the '_u' pass makes
// them too. In the post phase both; at the normalization the divergence alone (postPhase false), as the deposit phase books
// the mass flux's grid already (its '+ R' below).
inline double autoTuneFaceOutputBytes(Field &f, AutoTunePS const &ps, bool const postPhase)
{
    if ( not autoTuneFaceOn( f, ps ) ) return 0.;
    double const R = double(sizeof(Real));
    double const div = ps.noStreamAverage ? 0. : R, flux = ps.noMassFlux ? 0. : R;   // (the two '--ps-no-*' options)
    return postPhase ? div + flux : div;
}

// One pass's MOMENT accumulators in the PS deposit, in Real bytes per sub-grid cell: the grids ps_interpolation.cc holds as
// fixed-point words while the pass deposits ('fxg': velocity, gradient, dispersion, scalar and its gradient, the moment weight,
// the dispersion's own mean and weight, the exact and released multiplicities), selected as in autoTuneBytesPerCell's deposit
// phase. The single build's words take 8 B per component and the deposit threads share ONE set. The dispersion weight is the
// density when one is selected.
inline double autoTuneFxMomentBytes(Field &f, AutoTunePS const &ps)
{
    if ( not f.selected() or not ps.phaseSpace ) return 0.;
    double const R = double(sizeof(Real));
    bool const gradient = f.velocity_gradient or f.velocity_divergence or f.velocity_shear
                          or f.velocity_vorticity;
    bool const densityGrid = f.density;
    bool const needWeight = f.velocity or f.velocity_gradient or f.velocity_dispersion
                            or f.velocity_divergence or f.velocity_shear or f.velocity_vorticity
                            or f.scalar or f.scalar_gradient;
    double b = 0.;
    if ( f.velocity or autoTuneFaceVelocity( f, ps ) ) b += 3.*R;
    if ( gradient and autoTuneGradDeposited( f, ps ) ) b += 9.*R;
    if ( f.velocity_dispersion ) b += 6.*R;
    if ( f.scalar ) b += noScalarComp*R;
    if ( f.scalar_gradient ) b += noScalarGradComp*R;
    if ( needWeight ) b += R;                                                                // mass_weight
    if ( f.velocity_dispersion or f.momentum or f.velocity_rho ) b += 3.*R + (densityGrid ? 0. : R);       // disp_velocity (+ disp_weight)
    if ( ps.exactDeposit ) b += R;                                                           // the exact multiplicity
    if ( ps.haloRelease and not ps.exactDeposit ) b += R;                                    // the released multiplicity
    // (not the face sums: words in every build, booked on their own -- autoTuneFaceBytes above)
    return b;
}

// The same grids ONE BY ONE, in the order the deposit converts them after its loop (ps_deposit_params.h PSFxGrid:
// fxToReal walks g = 0, 1, ...), as Real bytes per sub-grid cell each (their words take twice that, and the entries add
// up to autoTuneFxMomentBytes): the one-domain model (auto_tune/ps_planner.cc oneDomainPeak) follows that conversion
// grid by grid.
inline std::vector<double> autoTuneFxGrids(Field &f, AutoTunePS const &ps)
{
    std::vector<double> g;
    if ( not f.selected() or not ps.phaseSpace ) return g;
    double const R = double(sizeof(Real));
    bool const gradient = f.velocity_gradient or f.velocity_divergence or f.velocity_shear
                          or f.velocity_vorticity;
    bool const densityGrid = f.density;
    bool const needWeight = f.velocity or f.velocity_gradient or f.velocity_dispersion
                            or f.velocity_divergence or f.velocity_shear or f.velocity_vorticity
                            or f.scalar or f.scalar_gradient;
    if ( f.velocity or autoTuneFaceVelocity( f, ps ) )
        g.push_back( 3.*R );                                                                  // PS_FX_MOM
    if ( f.velocity_dispersion ) g.push_back( 6.*R );                                         // PS_FX_M2
    if ( gradient and autoTuneGradDeposited( f, ps ) ) g.push_back( 9.*R );                   // PS_FX_GRAD
    if ( needWeight ) g.push_back( R );                                                       // PS_FX_MOMW
    if ( ps.exactDeposit ) g.push_back( R );                                                  // PS_FX_SV
    if ( f.velocity_dispersion or f.momentum or f.velocity_rho )   // (the mass-weighted sums 'momentum_a' is made from too)
    {
        g.push_back( 3.*R );                                                                  // PS_FX_DV
        if ( not densityGrid ) g.push_back( R );                                              // PS_FX_DW
    }
    if ( f.scalar ) g.push_back( noScalarComp*R );                                            // PS_FX_SCAL
    if ( f.scalar_gradient ) g.push_back( noScalarGradComp*R );                               // PS_FX_SG
    if ( ps.haloRelease and not ps.exactDeposit ) g.push_back( R );                           // PS_FX_RM
    // (the face sums' words are converted after these, in every build: oneDomainPeak walks them itself)
    return g;
}

// One Quantities' PS COUNT, FLAG and MASK grids in bytes per sub-grid cell (part of autoTuneBytesPerCell): none of
// them is a private copy of the deposit's copy mode -- the deposit's own int stream count, its two byte flags and
// its caustic mask are shared by the threads (ps_interpolation.cc psAddCount), and the others are
// DTFE.cpp's output grids -- so the partition model's copy term leaves them out.
inline double autoTunePSCountBytes(Field &f, AutoTunePS const &ps, int const phase)
{
    if ( not f.selected() or not ps.phaseSpace ) return 0.;
    double const R = double(sizeof(Real));
    double b = 0.;
    b += R;                                                    // stream_count (both phases)
    if ( not ps.noDiagnostics ) b += R;                        // hidden_streams (both phases, DTFE.cpp)
    if ( phase == 0 )      b += 2.;                            // subSampleMassFlag + flippedFlag, the deposit's byte accumulators
    if ( ps.caustics )     b += R;                             // caustic_bits (psReserveGrids, DTFE.cpp)
    if ( ps.exactDeposit and ps.tetTouch ) b += R;             // tet_touch    (psReserveGrids, DTFE.cpp)
    /* orientBits, the deposit's per-cell accumulator (ps_interpolation.cc): a CausticMask, not a byte, since the A4 indicator
       needs bit 8. Deposit phase only. Counted once per selected Quantities, like caustic_bits; with only one of the u/a pair
       deposited that over-counts slightly, deliberately (the safe rounding direction is up). */
    if ( ps.caustics and phase == 0 ) b += double(sizeof(PSCausticClass::CausticMask));
    return b;
}

// The deposit-phase full grids the first merge sizes (Quantities SIZE_AT_MERGE: the moment weights, the face sums), in
// bytes per cell -- the partition loop's dynamic concurrency reserves them until then (autoTuneBytesPerCell counts
// them in the deposit phase; the predicates are its)
inline double autoTuneMergeGrownBytes(Field &f, AutoTunePS const &ps)
{
    if ( not f.selected() or not ps.phaseSpace ) return 0.;
    double const R = double(sizeof(Real));
    bool const needWeight = f.velocity or f.velocity_gradient or f.velocity_dispersion
                            or f.velocity_divergence or f.velocity_shear or f.velocity_vorticity
                            or f.scalar or f.scalar_gradient;
    double b = 0.;
    if ( needWeight ) b += R;                                                   // mass_weight
    if ( f.velocity_dispersion or f.momentum or f.velocity_rho ) b += R + 3.*R;                   // disp_weight + disp_velocity
    b += autoTuneFaceBytes( f, ps );                                            // face_velocity, _coverage, _momentum, _density
    return b;
}

// The grids only the POST phase allocates (autoTuneBytesPerCell's phase 1, below), in bytes per cell: the derived
// fields, made after the deposit loop by postProcessWebFields (web_fields.cc).
inline double autoTuneDerivedBytes(Field &f)
{
    if ( not f.selected() ) return 0.;
    double const R = double(sizeof(Real));
    double b = 0.;
    if ( f.velocity_divergence ) b += R;
    if ( f.velocity_shear ) b += 5.*R;
    if ( f.velocity_vorticity ) b += 3.*R;
    return b;
}

// ... the same grids one entry per allocation, for the standard plan under --scratch-dir (auto_tune.cc: an allocation of
// at least LAMINA_SCRATCH_MIN_GB is a file): the derived grids, through operator new. Their sum is autoTuneDerivedBytes.
inline std::vector<double> autoTuneStdDerivedPerCell(Field &f)
{
    std::vector<double> g;
    if ( not f.selected() ) return g;
    double const R = double(sizeof(Real));
    if ( f.velocity_divergence ) g.push_back( R );
    if ( f.velocity_shear ) g.push_back( 5.*R );
    if ( f.velocity_vorticity ) g.push_back( 3.*R );
    return g;
}

// Full-grid bytes per cell for one field selection, for ONE of the two phases: phase 0 = DEPOSIT (resident while the partition
// triangulations run, coexisting with partitionBytes(); includes the PS weight grids); phase 1 = POST (resident afterwards, when
// the derived fields are computed; normalizePhaseSpace has freed the weights before postProcessWebFields allocates div/shear/vort).
// The two peaks are disjoint: the caller takes max(deposit, post). 'ps' carries the PS flags, finalized before the call site.
// Byte counts checked against quantities.cc / ps_interpolation.cc with a compiled sizeof probe (Real=4, no padding).
inline double autoTuneBytesPerCell(Field &f, AutoTunePS const &ps, int const phase)
{
    if ( not f.selected() ) return 0.;
    double const R = double(sizeof(Real));
    double b = 0.;
    bool const gradient = f.velocity_gradient or f.velocity_divergence or f.velocity_shear
                          or f.velocity_vorticity;
    bool const densityGrid = f.density;
    if ( densityGrid ) b += R;
    // velocityStd_a: sized before the loop (reserveMemory) and filled by the deposit (averaged_interpolation_2.cc;
    // deselectVelocityDerivatives keeps it), so both phases hold it
    if ( f.velocity_std ) b += R;
    // dispersion allocates the velocity grid too -- EXCEPT in PS-DTFE (volume-weighted velocity moments), where it
    // carries its own disp_velocity mean instead (counted in the deposit-phase PS block below)
    if ( f.velocity or (f.velocity_dispersion and not ps.phaseSpace) )
        b += 3.*R;
    if ( gradient ) b += 9.*R;
    if ( f.velocity_dispersion ) b += 6.*R;
    if ( f.scalar ) b += noScalarComp*R;
    if ( f.scalar_gradient ) b += noScalarGradComp*R;
    // 'momentum_a', 'densityGradient_a': standard DTFE pre-sizes them (both phases); PS-DTFE makes them in the
    // normalization (the post phase, below)
    if ( not ps.phaseSpace )
        b += ( f.momentum ? double(noVelComp)*R : 0. ) + ( f.density_gradient ? double(NO_DIM)*R : 0. );
    // --face-gradient, the deposit phase: PS-DTFE's merged face sums (Quantities::face_velocity,
    // face_coverage and face_momentum, 2 x NO_DIM x (3 + 1 + 1) Real per cell, freed in the normalization:
    // autoTuneFaceBytes) and the cell mean velocity the mean-flow gradient needs, written or not. (Standard DTFE's face
    // pass holds 9 doubles per cell of the sub-domain it interpolates, not of the full grid: the standard planner books
    // it per sub-domain, AutoTuneStdInputs::faceCell.)
    if ( phase == 0 and autoTuneFaceOn( f, ps ) )
        b += autoTuneFaceBytes( f, ps ) + ( ( f.velocity or not autoTuneFaceVelocity( f, ps ) ) ? 0. : 3.*R )
             + ( ps.noMassFlux ? 0. : R );                                  // (+ the mass flux's output grid)
    else if ( phase == 0 and autoTuneFaceDensity( f, ps ) )   // the density's face sums alone ('densityGradient_a')
        b += autoTuneFaceBytes( f, ps );

    if ( phase == 1 )   // the derived fields, the regular part's twins and a face pass's two output grids: allocated
                        // only after the deposit loop
        b += autoTuneDerivedBytes( f ) + autoTuneStreamsTwinBytes( f, ps ) + autoTuneFaceOutputBytes( f, ps, true )
             + autoTuneExactExtrasBytes( f, ps );
    else if ( ps.phaseSpace )
    {
        // ---- deposit-phase PS weight grids (freed in psNormalizeMoments, before the derived fields) ----
        bool const needWeight = f.velocity or f.velocity_gradient or f.velocity_dispersion
                                or f.velocity_divergence or f.velocity_shear or f.velocity_vorticity
                                or f.scalar or f.scalar_gradient;
        // The weight carries Eulerian-volume shares (the volume-weighted velocity moments), which are not the
        // density's mass sums, so it has its own grid even when density is selected.
        if ( needWeight ) b += R;                                                   // mass_weight
        // dispersion stays MASS-weighted beside the volume-weighted velocity, so it carries its OWN
        // mean+normalizer (ps_interpolation.cc: dispNeedsOwnWeight; 'momentum_a' is made from the same sums)
        if ( f.velocity_dispersion or f.momentum or f.velocity_rho ) b += R + 3.*R;                   // disp_weight + disp_velocity
    }

    if ( ps.phaseSpace )
    {
        b += autoTunePSCountBytes(f, ps, phase);                   // the counts, flags and masks (above)
        // --ps-halo-release on the sampled deposit: released tets add their volume fraction to
        // a per-cell Real accumulator (releasedMult, ps_interpolation.cc). Deposit phase only.
        if ( ps.haloRelease and not ps.exactDeposit and phase == 0 ) b += R;
    }
    return b;
}

// Standard DTFE's pre-sized full grids of a field set, in bytes per cell each: what Quantities::reserveMemory sizes
// before the partition loop (the deposit-phase grids of autoTuneBytesPerCell; the derived fields come after it). Under
// --scratch-dir an allocation of at least LAMINA_SCRATCH_MIN_GB is backed by a file and the smaller ones stay on the
// heap (scratch_alloc.cc), so the standard plan books them apart (auto_tune.cc).
inline std::vector<double> autoTuneStdGridsPerCell(Field &f)
{
    std::vector<double> g;
    if ( not f.selected() ) return g;
    double const R = double(sizeof(Real));
    bool const gradient = f.velocity_gradient or f.velocity_divergence or f.velocity_shear
                          or f.velocity_vorticity;
    if ( f.density ) g.push_back( R );
    if ( f.velocity_std ) g.push_back( R );
    if ( f.velocity or f.velocity_dispersion ) g.push_back( 3.*R );
    if ( gradient ) g.push_back( 9.*R );
    if ( f.velocity_dispersion ) g.push_back( 6.*R );
    if ( f.scalar ) g.push_back( double(noScalarComp)*R );
    if ( f.scalar_gradient ) g.push_back( double(noScalarGradComp)*R );
    if ( f.momentum ) g.push_back( double(noVelComp)*R );
    if ( f.density_gradient ) g.push_back( double(NO_DIM)*R );
    return g;
}

// The largest single pre-sized full grid of a field set, in bytes per cell: the deposit-phase grids psReserveGrids
// sizes before the partition loop (the merge-grown weights and face sums of autoTuneMergeGrownBytes come at the first
// merge, the derived fields after the loop). Under --scratch-dir ScratchAlloc::zeroResize fills each of them with zeros
// in anonymous memory before its file is mapped over it (ZeroFillScope, macOS), so the largest one is a start-up peak
// of the run: particles + the grids on the heap + this grid (AutoTunePSPlanner::reserveZeroFillPeak).
inline double autoTuneLargestGridBytesPerCell(Field &f, AutoTunePS const &ps)
{
    if ( not f.selected() ) return 0.;
    double const R = double(sizeof(Real));
    bool const gradient = f.velocity_gradient or f.velocity_divergence or f.velocity_shear
                          or f.velocity_vorticity;
    double comps = 0.;
    if ( f.density or f.velocity_std ) comps = 1.;
    if ( f.velocity or (f.velocity_dispersion and not ps.phaseSpace) ) comps = std::max( comps, 3. );
    if ( gradient ) comps = std::max( comps, 9. );
    if ( f.velocity_dispersion ) comps = std::max( comps, 6. );
    if ( f.scalar ) comps = std::max( comps, double(noScalarComp) );
    if ( f.scalar_gradient ) comps = std::max( comps, double(noScalarGradComp) );
    if ( not ps.phaseSpace and ( f.momentum or f.density_gradient ) ) comps = std::max( comps, 3. );
    if ( ps.phaseSpace ) comps = std::max( comps, 1. );          // the counts, flags and masks (autoTunePSCountBytes)
    return comps * R;
}

/* A Lagrangian partition's padding on one axis, in partition widths, for an n^3 split of N particles: with
   '--ps-lagrangian-padding <k>' (default 8) k mean spacings (k n / N^(1/NO_DIM) widths), at most one period on a periodic run
   and at least 4.2 '--ps-alpha-shape' cuts on a non-periodic one; with k = 0 the Eulerian '--padding' fraction floored at
   'floorFrac' of a partition (DTFE.cpp's PSPartitionPlan). One definition for auto_tune.cc and auto_tune/ps_planner.cc. */
inline double autoTunePadWidths(User_options const &u, double const padFracAxis, int const n, double const N,
                                double const floorFrac)
{
#ifdef PHASE_SPACE
    if ( u.psLagPadding > Real(0.) and n > 1 and N > 0. )
    {
        double k = double(u.psLagPadding);
        if ( not u.periodic and u.psAlphaShape > Real(0.) ) k = std::max( k, 4.2 * double(u.psAlphaShape) );
        double const w = k * double(n) / std::pow( N, 1. / double(NO_DIM) );
        return u.periodic ? std::min( w, double(n) ) : w;     // DTFE.cpp caps a periodic padding at one period
    }
#endif
    return std::max( floorFrac, padFracAxis * double(n) );
}

/* Whether a descriptor of the tessellation cache is a partition of THIS snapshot for this run, and of which split: compares the
   format line and the lines that name the snapshot and the build, exactly the text tessellation_cache.h writes (FORMAT_VERSION and
   CHUNK_MARKER there, KEEP IN STEP; cache_key_lines.h), plus periodicity and length unit. */
struct CachedSplitKey
{
    std::string input, build, other, scalar, blocks, paddingTest;
#ifdef PHASE_SPACE
    std::string lagrange, lagPadding;
#endif
    explicit CachedSplitKey(User_options const &u)
    {
        input = cacheFileLine( "input", u.inputFilename ) + '\n';
#ifdef PHASE_SPACE
        lagrange = cacheFileLine( "lagrange", u.lagrangianInputFilename ) + '\n';
        // tessellation_cache.h's 'lagPadding=<k>' line, written by every partition of a k > 0 run
        if ( u.psLagPadding > Real(0.) )
        {
            std::ostringstream pad;
            pad << "\nlagPadding=" << u.psLagPadding << '\n';
            lagPadding = pad.str();
        }
#endif
        build = cacheBuildLines();
        std::ostringstream o;
        o << "MpcUnit=" << u.MpcValue << '\n' << "periodic=" << (u.periodicInput ? 1 : 0) << '\n';
        other = o.str();
        if ( not u.scalarDataset.empty() ) scalar = "\nscalarDataset=" + u.scalarDataset + '\n';
        blocks = cacheBlocksLine( u );
        paddingTest = cachePaddingTestLine( u );
    }
    // the split's numbers in 'split' (false: another snapshot's, another build's, one tessellation)
    bool matches(std::string const &desc, std::array<int,3> &split) const
    {
        // the descriptor's first line (tessellation_cache.h makeDescriptor)
        // (PS-DTFE: 4 since 17 Dec, its format-3 files read as twins: cache_key_lines.h cacheMatchKey)
        static char const FORMAT[] = "format=3\n";
        static char const FORMAT4[] = "format=4\n";
        if ( desc.compare( 0, sizeof(FORMAT) - 1, FORMAT ) != 0 and desc.compare( 0, sizeof(FORMAT4) - 1, FORMAT4 ) != 0 ) return false;
#ifdef PHASE_SPACE
        // a single-precision build's format 3 is built again, not read (cacheMatchKey keeps only a double build's as a twin)
        if ( cacheMatchKey( desc ).compare( 0, sizeof(FORMAT) - 1, FORMAT ) == 0 ) return false;
#endif
        if ( desc.find( build ) == std::string::npos or desc.find( input ) == std::string::npos or desc.find( other ) == std::string::npos )
            return false;
        // (the particle value of another run, or none: such a file would miss)
        if ( scalar.empty() ? desc.find( "\nscalarDataset=" ) != std::string::npos : desc.find( scalar ) == std::string::npos ) return false;
        if ( blocks.empty() ? desc.find( "\nblocks=" ) != std::string::npos : desc.find( '\n' + blocks ) == std::string::npos ) return false;
        if ( ( desc.find( "\npaddingTest=0\n" ) != std::string::npos ) != ( not paddingTest.empty() ) ) return false;
#ifdef PHASE_SPACE
        if ( desc.find( lagrange ) == std::string::npos ) return false;
        // the partition padding: a split cached under another padding (the Eulerian rule writes no line)
        // would miss in the run, so it must not steer the split either
        if ( lagPadding.empty() ? desc.find( "\nlagPadding=" ) != std::string::npos : desc.find( lagPadding ) == std::string::npos )
            return false;
#endif
        static char const SPLIT[] = "\npartition=1 ";
        size_t const p = desc.find( SPLIT );
        if ( p == std::string::npos ) return false;
        split = { { 0, 0, 0 } };
        return std::sscanf( desc.c_str() + p + sizeof(SPLIT) - 1, "%d,%d,%d", &split[0], &split[1], &split[2] ) == 3;
    }
};

// f(descriptor, split) for the cache folder's files of this snapshot's partitions whose names end in 'suffix' and whose first
// bytes are 'magic' ('.tess': the chunked body's marker after the descriptor). Reads each file's uncompressed header only.
template <class F>
inline void forCachedPartitions(User_options const &u, std::string const &suffix, F const &f)
{
    if ( u.tessellationCacheDir.empty() ) return;
    bool const flat = suffix != ".tess";
    CachedSplitKey const key( u );
    DIR *dir = ::opendir( u.tessellationCacheDir.c_str() );
    if ( dir == nullptr ) return;
    while ( struct dirent *e = ::readdir( dir ) )
    {
        std::string const name = e->d_name;
        if ( name.size() < 6 + suffix.size() or name.compare( 0, 5, "tess_" ) != 0
             or name.compare( name.size() - suffix.size(), suffix.size(), suffix ) != 0 ) continue;
        std::ifstream is( ( u.tessellationCacheDir + "/" + name ).c_str(), std::ios::binary );
        char magic[8], marker[8];
        uint32_t len = 0, fmt = 0;
        if ( not is.read( magic, 8 ) or std::string( magic, 8 ) != ( flat ? "DTFEFLAT" : "DTFETESS" ) ) continue;
        if ( flat and ( not is.read( reinterpret_cast<char*>(&fmt), 4 ) or ( fmt != 2 and fmt != 3 ) ) ) continue;   // (ps_flat_mesh.h FORMAT)
        if ( not is.read( reinterpret_cast<char*>(&len), 4 ) or len == 0 or len > (1u << 20) ) continue;
        std::string desc( len, '\0' );
        if ( not is.read( &desc[0], len ) ) continue;
        if ( not flat and ( not is.read( marker, 8 ) or std::string( marker, 8 ) != "DTFECHK1" ) ) continue;
        std::array<int,3> split;
        if ( key.matches( desc, split ) ) f( desc, split );
    }
    ::closedir( dir );
}

/* The partition splits of THIS snapshot already in the tessellation cache folder: n -> the number of cached n^3 partition
   files; twins of one partition (cacheMatchKey) count once. A file of another format misses in the run, so it does
   not steer the split either. Read-only. */
inline std::map<int,int> cachedServeSplits(User_options const &u)
{
    std::map<int,int> out;
    std::map<int, std::set<std::string>> seen;     // a partition cached twice (twins of another padding) counts once
    forCachedPartitions( u, ".tess", [&](std::string const &desc, std::array<int,3> const &s)
    {
        if ( s[0] == s[1] and ( NO_DIM == 2 or s[1] == s[2] ) and s[0] > 1 and seen[s[0]].insert( cacheMatchKey( desc ) ).second ) ++out[s[0]];
    } );
    return out;
}

/* The split whose flat meshes the cache holds ('--flat-mesh': a grid run leaves those of its own split, cubic or not), and how many of
   its partitions: the one with the largest share of them, the finer of two. No partition of any: 0. */
inline int cachedFlatSplit(User_options const &u, std::array<int,3> &split)
{
    std::map<std::array<int,3>, std::set<std::string>> seen;
    forCachedPartitions( u, ".tess.flat", [&](std::string const &desc, std::array<int,3> const &s) { seen[s].insert( cacheMatchKey( desc ) ); } );
    double best = 0.;
    int have = 0;
    for (auto const &kv : seen)
    {
        double const parts = double( kv.first[0] ) * double( kv.first[1] ) * double( NO_DIM == 3 ? kv.first[2] : 1 );
        double const share = std::min( 1., double( kv.second.size() ) / std::max( 1., parts ) );
        if ( parts < 2. or share < best or ( share == best and int( kv.second.size() ) <= have ) ) continue;
        best = share;
        have = int( kv.second.size() );
        split = kv.first;
    }
    return have;
}

// One partition's padding factor in an n^3 split: the padded particles over the owned ones, the product over the axes
// of 1 + 2 x its padding in partition widths (autoTunePadWidths). One loop for the models of auto_tune.cc and
// auto_tune/ps_planner.cc.
inline double autoTunePadFactor(User_options const &u, double const padFrac[NO_DIM], int const n, double const N,
                                double const floorFrac)
{
    double f = 1.;
    for (int d=0; d<NO_DIM; ++d)
        f *= 1. + 2.*autoTunePadWidths( u, padFrac[d], n, N, floorFrac );
    return f;
}

// the end of the AUTO-TUNE line: how to override the choice, or (both knobs given) what the line is for
inline char const *autoTuneOverrideNote(bool const autoPart, bool const autoConc)
{
    return ( autoPart or autoConc ) ? ". Pass --partition/--max-concurrent to override."
                                    : ". Both are given: this is the memory model's prediction for them (the run's "
                                      "memory limits come from it).";
}

// Whether a tessellation of 'padded' points is inserted in parallel (CGAL's TBB insert, whose sorted copies the planners book at
// kParInsertBytes a point) while 'builds' tessellations are built at once: triangulation.cpp's rule (delaunayTriangulation) at
// the planned count: the default rule (at least User_options::parallelInsertMinPoints), '--parallel-triangulation' or
// LAMINA_TRIANGULATION_THREADS (any size; a count of 1 keeps the insert sequential) when the threads divided by the builds leave
// 2 or more. The OpenMP cap is not followed: at 1 thread it books copies the run does not make (the safe side).
inline bool autoTuneParallelInsert(User_options const &u, double const padded, int const builds)
{
#if defined(PARALLEL_TRIANGULATION) && NO_DIM==3
    long const pinned = Env::integer( "LAMINA_TRIANGULATION_THREADS", 0 );
    bool const pinSet = Env::isSet( "LAMINA_TRIANGULATION_THREADS" );
    if ( not ( u.psParallelTriangulation or pinSet ) or pinned == 1 ) return false;
    int const hardware = ( pinned > 0 and runModeState().budgetLowered )
                         ? machine_limits::usable_cpus( int( std::thread::hardware_concurrency() ) ) : dtfeHardwareThreads();
    return hardware / std::max( 1, builds ) >= 2
           and ( u.parallelTriangulationForced or pinSet
                 or padded >= double( User_options::parallelInsertMinPoints ) );
#else
    (void)u; (void)padded; (void)builds;
    return false;
#endif
}

}  // namespace
