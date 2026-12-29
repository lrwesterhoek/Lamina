// Part of src/auto_tune.cc (inside its PHASE_SPACE block and anonymous namespace), included once by that file, never compiled
// alone: the PS planner (AutoTunePSPlanner), its memory model of a split, its report, and the phases that choose the split.

/* The PS-DTFE plan once its inputs are known (autoTunePartitioning): the memory model of a split (partitionBytes,
   oneDomainPeak), the report of a choice (finishReport) and the phases that choose the split (choose). It reads the
   inputs by name (its base) and writes only through the three references. */
struct AutoTunePSPlanner : AutoTunePSInputs
{
    User_options &u;                 // the options the plan sets: --partition, --max-concurrent
    AutoTuneReport &report;          // the report it completes (fixed, budget and the points' terms already set)
    MESSAGE::Message &message;       // the AUTO-TUNE lines

    // ONE DOMAIN ('--partition 1 1 1', or one domain picked here): the triangulation deposits straight into the run's own
    // grids, so the grids 'fixed' books are the deposit's own (partitionBytes(1) would book them twice). Modelled per pass (u, then a)
    // in ps_interpolation.cc's order: during the loop the fixed-point words, the int stream count, the flags and the Real accumulators;
    // after it each moment grid's Real grid beside its words (freed grid by grid), the face sums the same way, the density, the export
    // grids. Freed memory goes back to the system (main.cpp dtfeAllocatorReexec), so the peak is live memory. 'loopBytes': the loop's own.
    double oneDomainPeak(double const cells, double const loopBytes) const
    {
        double const R = double(sizeof(Real));
        bool const fxOn = ps.phaseSpace and sizeof(Real) == 4;
        double live = 0., peak = 0.;
        auto alloc = [&](double const b) { live += b*cells; peak = std::max( peak, live ); };
        auto release = [&](double const b) { live -= b*cells; };
        for (Field *f : { &u.uField, &u.aField })
        {
            if ( not f->selected() ) continue;
            bool const massFx = ps.phaseSpace and sizeof(Real) == 4 and f->density;   // fxCell
            std::vector<double> const G = fxOn ? autoTuneFxGrids(*f, ps) : std::vector<double>();
            double sumG = 0.;
            for (double const g : G) sumG += g;
            double const faceRf = autoTuneFaceBytes(*f, ps), faceW = faceRf * 8. / R;   // the face sums' grids, words
            double const mask = ps.caustics ? double(sizeof(PSCausticClass::CausticMask)) : 0.;
            double const E = R + R + ( ps.caustics ? R : 0. )                                    // the export grids
                           + ( ( ( f->velocity_dispersion or f->momentum or f->velocity_rho ) and massFx ) ? R : 0. );
            // the loop's temporaries: the pass's slots, less the grids made after it, plus the words and the int count
            double const pre = autoTuneBytesPerCell(*f, ps, 0) - E - sumG - ( massFx ? R : 0. ) - faceRf
                             + 2.*sumG + ( massFx ? 8. : 0. ) + faceW + double(sizeof(int));
            alloc( pre );
            peak = std::max( peak, live + loopBytes + mapCell*cells );   // the deposit's loop, then its copies and lists are freed
            for (double const g : G) { alloc( g ); release( 2.*g ); }
            if ( faceRf > 0. )   // fx.faceS, faceN, faceP, faceR, faceM: each one's Real grid beside its words, the words then freed
                for (double const c : { autoTuneFaceOn( *f, ps ) ? double(noVelComp) : 0., autoTuneFaceOn( *f, ps ) ? 1. : 0.,
                                        ( autoTuneFaceOn( *f, ps ) and not ps.noMassFlux ) ? 1. : 0.,
                                        autoTuneFaceDensity( *f, ps ) ? 1. : 0.,
                                        autoTuneFaceMomentum3( *f, ps ) ? double(noVelComp) : 0. })
                {
                    double const slots = autoTuneFaceSlots( ps );   // (both faces per axis, or the lower ones: faceCompact)
                    alloc( slots*c*R );
                    release( slots*c*8. );
                }
            if ( massFx ) { alloc( R ); release( 8. ); }
            // a face pass's stream-average divergence, made in its normalization and kept to the output (its mass
            // flux grid is in 'pre' already: autoTuneFaceOutputBytes)
            alloc( autoTuneFaceOutputBytes( *f, ps, false ) );
            alloc( autoTuneExactExtrasBytes( *f, ps ) );   // ('momentum_a', 'densityGradient_a', the density-weighted: made there too)
            alloc( E );
            release( double(sizeof(int)) + 2. + mask );   // the int count, the flags, the caustic mask (pass end)
        }
        // the regular part's twins (made in the normalization, beside the face sums this model still counts), the
        // the derived fields come on top of what the passes left
        alloc( autoTuneStreamsTwinBytes(u.uField, ps) + autoTuneStreamsTwinBytes(u.aField, ps)
               + autoTuneDerivedBytes(u.uField) + autoTuneDerivedBytes(u.aField) );
        return peak;
    }

    // A flat partition (kFlatBuildBytes): the larger of its tessellation and its deposit, whose grids follow one another as one
    // domain's do (oneDomainPeak: the words, then each grid beside its own). No thread holds copies, and none inserts in parallel
    bool flatLane(int n) const { return flat and partsOf( n ) > 1.; }
    double flatPartitionBytes(int n) const
    {
        double const perAxis = std::cbrt( N ), k = std::min( u.psServeFlat ? kFlatKeepPadding : kFlatPadding, std::max( double(u.psLagPadding), 1. ) );
        double nPad = N / partsOf( n );
        for (int d=0; d<NO_DIM; ++d) nPad *= 1. + 2. * k * double( isUserSplit( n ) ? userK[d] : n ) / perAxis;
        double const reach = u.aField.velocity_dispersion or u.aField.selectedExactExtras() ? kFlatReachBytes : 0., keep = u.psServeFlat ? kFlatKeepBytes : 0.;
        return std::max( nPad * ( kFlatBuildBytes + reach + keep ), nPad * kFlatMeshBytes + oneDomainPeak( subGridCells( n ), 0. ) );
    }

    // per-partition bytes for an n^3 Lagrangian split
    double partitionBytes(int n) const
    {
        if ( flatLane( n ) ) return flatPartitionBytes( n );
        double const nOwn = N / partsOf( n );
        double const fPad = padFactorOf( n );   // k spacings, or the Eulerian rule's floor of 0.3 partition widths
        double const nPad = nOwn * fPad;
        double m = nPad * (partBytes + kPSVertexBytes + kParInsert);   // particle copy coexists with the growing triangulation
        // '--sample-points': each worker fills a LOCAL hits buffer (pair<uint32,StreamRec>, 176 B padded) and merges it under the
        // mutex at the end, so this part scales down with a finer split
        if ( nPts > 0 )
            m += double(dtfeHardwareThreads()) * kHitSinkBlockBytes;   // one HitSink block per thread
        // Eulerian sub-grid this partition allocates (subGridCells below)
        double const subCells = subGridCells( n );
        // the deposit's sub-grids + its threads' private copies, as many as the copy budget allows, unless that leaves
        // fewer than half the threads: then SLAB mode (ps_interpolation.cc, same rule), no copies, a cell handle, a
        // first-slab byte and ~2 slab-list entries per tet. The fixed-point words (fxCell, fxMom) count during the
        // deposit and again at their conversion only where that exceeds the copies or slab lists. A private copy holds
        // neither the words nor the shared counts, flags and masks (autoTunePSCountBytes), so the default single build
        // has copyPriv = 0 (accBytes). Face sums: fxFace beyond their Real grids, faceR beside the words.
        double const copyOne = bCellDeposit*subCells;
        double const copyPriv = std::max( 0., copyCell )*subCells;   // (auto_tune/ps_inputs.cc copyCell: one pass's copy)
        int const copyThreads = copyPriv > 0.
            ? std::min( cores, 1 + int( std::min( double(cores), psDepositThreadBytes() / copyPriv ) ) ) : cores;
        double const slabBytes = kTetsPerVertex * nPad * ( 8. + 1. + 2.*4. + 20. );
        double const helpers = 2 * copyThreads < cores ? slabBytes : double(copyThreads - 1) * copyPriv;
        // One domain (oneDomainPeak above): its grids are 'fixed''s, so only what the deposit holds beyond them
        // counts here, the copies or slab lists and the threads' sample lists through each pass's loop. A user's
        // split such as '--partition 1 2 2' runs the partition path (userPartitionOn), and with --scratch-dir
        // 'fixed' has no grid term: both keep the partition formula.
        if ( n == 1 and not userPartitionOn and not scratchOn )
            m += std::max( 0., oneDomainPeak( subCells, helpers + threadScratch ) - bCell*subCells );
        else
            m += copyOne + (fxCell + mapCell + fxMom + fxFace)*subCells
               + std::max( helpers, (fxCell + fxMom + faceR)*subCells );
        return m;
    }

    // the TBB insert's copies of one partition, bytes, at inFlight partitions in flight: where the insert runs in
    // parallel (autoTuneParallelInsert: >= 2 threads per partition and a partition of at least the default rule's
    // parallelInsertMinPoints padded points, or forced by the flag or by LAMINA_TRIANGULATION_THREADS). 0 elsewhere
    double parInsertBytes(int n, int inFlight) const
    {
        if ( flatLane( n ) ) return 0.;
        double const padded = N / partsOf( n ) * padFactorOf( n );
        return autoTuneParallelInsert( u, padded, inFlight ) ? padded * kParInsertBytes : 0.;
    }
    // the start-up peak of psReserveGrids under --scratch-dir (finishReport): every scratch-backed full grid is zero-filled in anonymous
    // memory before its file is mapped over it (ZeroFillScope), the largest one on top of the particles and the full grids below the
    // threshold, which stay on the heap (kPSScratchRamGrids). Fitted, with freed memory handed back, on a 256^3 Zel'dovich box and
    // TNG100-3-Dark and TNG50-3-Dark planes. 0 when no grid is scratch-backed, and on Linux (scratch_alloc.cc).
    double reserveZeroFillPeak() const
    {
#ifdef __APPLE__
        if ( not scratchOn or scratchMinBytes <= 0. or largestGridBytes < scratchMinBytes ) return 0.;
        return particleBytes + std::min( gridTotal*bCellDeposit, kPSScratchRamGrids*scratchMinBytes ) + largestGridBytes;
#else
        return 0.;
#endif
    }

    // what a given split and concurrency cost; the concurrency the run WILL use (0 = all cores)
    AutoTuneReport finishReport(int n, int c) const
    {
        report.valid = true;
        report.partition = std::max( n, 1 );
        report.maxConcurrent = std::max( c, 1 );
        // partitions in flight: never more than there are (one domain x 10 threads is ONE domain, not ten)
        int const inFlight = int( std::min( double(report.maxConcurrent), partsOf( report.partition ) ) );
        if ( tuneDebug( u ) )   // what the plan books per partition sub-grid
            std::fprintf( stderr, "AUTO-TUNE-DEBUG PS booked sub-grid: %.0f cells (split %d, %.0f partitions)\n",
                          subGridCells( report.partition ), report.partition, partsOf( report.partition ) );
        // the partition, with the TBB insert's copies where the insert runs in parallel (parInsertBytes)
        report.perPartition = partitionBytes( report.partition ) + parInsertBytes( report.partition, inFlight );
        // the loop's dynamic concurrency (DTFE.cpp): what the run allocates after its partitions are in flight
        report.concChosen = autoConc;
        // (the regular part's twins and the stream average's divergence are made beside the deposit phase's grids, in
        // the normalization: bCellDeposit + normR there)
        report.reserveEnd = ( scratchOn ? 0. : gridTotal * std::max( 0., std::max( bCell, bCellDeposit + normR )
                                                                         - bCellDeposit ) )
                            + ptsOutputBytes;
        report.reserveFirstMerge = scratchOn ? 0. : gridTotal * ( autoTuneMergeGrownBytes( u.uField, ps )
                                                                 + autoTuneMergeGrownBytes( u.aField, ps ) );
        report.reserveRecords = ptsRecordBytes;
        double const loopPeak = fixed + double(inFlight) * report.perPartition;
        // the start-up peak of psReserveGrids under --scratch-dir (reserveZeroFillPeak): the loop term above still chooses the
        // split; this lifts the prediction, and so the over-budget check, where that transient is the run's peak
        report.reservePeak = reserveZeroFillPeak();
        report.fullGrids = gridTotal * std::max( bCell, bCellDeposit + normR );
        report.loopGrids = gridTotal * bCellDeposit;
        double const lane = ( bCellDeposit + fxCell + mapCell + fxMom + fxFace ) * subGridCells( report.partition );   // (with the deposit's words)
        report.scratchLanes = scratchOn and lane >= scratchMinBytes ? double(inFlight) * lane : 0.;
        // the normalization: the regular part's twins and a face pass's stream-average
        // divergence beside the deposit phase's full grids (normR), no partition in flight; the loop term still
        // chooses the split, this lifts the prediction where it is the peak ('fixed' books bCell's grids: only what
        // normR adds beyond that counts)
        double const normPeak = normR > 0.
            ? fixed + ( scratchOn ? 0. : gridTotal * std::max( 0., bCellDeposit + normR - bCell ) ) : 0.;
        if ( normR > 0. and tuneDebug( u ) )
            std::fprintf( stderr, "AUTO-TUNE-DEBUG PS normalization: the regular part's twins and the stream "
                          "average's divergence %.0f B/cell beside the deposit phase's %.0f (bCell %.0f), %.3f GB in "
                          "all\n", normR, bCellDeposit, bCell, normPeak/gb::kMemory );
        report.predicted = std::max( { loopPeak, report.reservePeak, normPeak } );
        if ( report.reservePeak > loopPeak )
            message << MESSAGE::cBold() << "AUTO-TUNE:" << MESSAGE::cReset() << " the predicted peak is the start-up "
                    << "one: the particles, the grids on the heap and the zero fill of the largest scratch-backed grid "
                    << "(~" << report.reservePeak/gb::kMemory << " GB in all) exceed the partition loop's ~"
                    << loopPeak/gb::kMemory << " GB; the plan is the loop's"
                    << ( report.reservePeak > budget ? " -- and no split lowers it: it is over the budget whatever the"
                                                        " plan (a smaller grid, fewer fields, a larger LAMINA_MEM_BUDGET_GB,"
                                                        " or Linux, where the zero fill goes to the file)" : "" )
                    << ".\n" << MESSAGE::Flush;
        return report;
    }

    // the cells of a partition's sub-grid in an n^3 split (psUseSubgrid): a Lagrangian sub-box maps to a DISPLACED,
    // distorted Eulerian region, so the crop is the touched span + slop, never above the axis -- valid on both
    // periodic and non-periodic runs since ps_interpolation.cc crops a periodic axis to its WRAPPED span instead of
    // keeping the whole axis
    double croppedCells(int n) const
    {
        // measured on the particles: a split's partitions crop; one domain never does (psUseSubgrid is the
        // partition path's), so n = 1 books the whole grid below whatever the particles span
        if ( isUserSplit( n ) and spanUser > 0. ) return spanUser;
        if ( not isUserSplit( n ) and n >= 2 and n <= kPSSpanSplits and spanCells[n] > 0. ) return spanCells[n];
        double c = 1.;
        for (int d=0; d<NO_DIM; ++d)
            c *= std::min( double(outGrid[d]), double(u.gridSize[d])/double( isUserSplit( n ) ? userK[d] : n ) + 40. );
        return c;
    }

    // the user's own split when it is not cubic: the planner names a split by n = u.partition[0], and these give that
    // split's partitions and padding per axis instead of n^NO_DIM (every other split is n per axis)
    bool isUserSplit(int n) const { return userNonCubic and not autoPart and n == userK[0]; }
    double partsOf(int n) const
    {
        double c = 1.;
        for (int d=0; d<NO_DIM; ++d) c *= double( isUserSplit( n ) ? userK[d] : n );
        return c;
    }
    double padFactorOf(int n) const
    {
        if ( not isUserSplit( n ) ) return padFactor( n );
        double f = 1.;
        for (int d=0; d<NO_DIM; ++d) f *= 1. + 2.*autoTunePadWidths( u, padFrac[d], userK[d], N, kPartitionPadFloor );
        return f;
    }

    // ... the cells it allocates: under --grid-window the WHOLE window, whatever the split (psSubgridBox,
    // ps_interpolation.cc: every partition's sub-grid is the window, merged window-local, DTFE.cpp) -- the crop
    // above is per axis, so a window spanning x and y of a 4096^2 slice would book 723^2 cells at 6^3, not 4096^2
    // -- unless the partitions crop it (windowCrop): then the largest crop measured on the particles (psPartitionSpans'
    // window mode, n = 2 .. nFinest and the user's split), else still the whole window
    double subGridCells(int n) const { return u.psWindowOn ? windowSubCells( n ) : croppedCells( n ); }
    double windowSubCells(int n) const
    {
        if ( not windowCrop or ( n < 2 and not isUserSplit( n ) ) ) return gridTotal;
        double const crop = isUserSplit( n ) ? spanUser : n <= kPSSpanSplits ? spanCells[n] : 0.;
        if ( crop > 0. ) return std::min( crop, gridTotal );
        // (from the headers alone, ps_particle_store.h: a partition's own share of the box, as for the full grid)
        return u.tunePlanOnly or u.psParticlesOnDisk ? std::min( croppedCells( n ), gridTotal ) : gridTotal;
    }

    // one partition's padding factor in an n^3 split (k spacings, or the Eulerian rule's floor)
    double padFactor(int n) const { return autoTunePadFactor( u, padFrac, n, N, kPartitionPadFloor ); }

    // The count the memory model gives the split n (memorySplit's search): as many partitions in flight as the budget
    // holds whole lanes for, at most targetC and the split's partitions; 0 where even one does not fit
    int countAt(int const n, int const targetC) const
    {
        double const m = partitionBytes(n);
        int cMem = int( std::floor( (budget - fixed) / m ) );
        int c = std::min( { targetC, n*n*n, cMem } );
        // each partition's TBB insert copies where they run (parInsertBytes, which finishReport books at the partitions
        // in flight, never more than the split has): they end where a partition has fewer than 2 threads, so each count
        // is checked with its own, and only a count that does not fit with them is taken away
        auto const fitsWithCopies = [&](int const cc) {
            int const f = std::min( cc, int( partsOf( n ) ) );
            return fixed + double(f)*( m + parInsertBytes( n, f ) ) <= budget; };
        while ( c > 1 and not fitsWithCopies( c ) )
            --c;
        // one partition in flight (cMem's, or what the copies left) books finishReport's figure there: its insert's
        // copies where the insert runs in parallel (a tessellation of parallelInsertMinPoints points or more with
        // 2 or more threads for it, or forced: parInsertBytes). A split whose one partition fits only without them is
        // not taken: the next finer split is tried
        if ( c == 1 and fixed + m + parInsertBytes( n, 1 ) > budget )
            c = 0;
        return c;
    }
    // The over-budget warnings' way out of the face gradient: where a pass makes the face
    // sums, what that route adds to the full-resolution grids per cell -- bCell less the same fields' without it --
    // and the switches that leave it out; "" where no pass makes them. Text only: no plan reads it.
    std::string faceGradientWayOut() const
    {
        if ( not ( faceR > 0. ) ) return "";
        AutoTunePS perTet = ps;
        perTet.faceGradient = false;
        double const perTetCell = std::max(
            autoTuneBytesPerCell( u.uField, perTet, 0 ) + autoTuneBytesPerCell( u.aField, perTet, 0 ),
            autoTuneBytesPerCell( u.uField, perTet, 1 ) + autoTuneBytesPerCell( u.aField, perTet, 1 ) );
        double const extra = std::max( 0., bCell - perTetCell );
        char b[96];
        snprintf( b, sizeof(b), "%.0f B/cell (%.3g GB)", extra, extra*gridTotal/gb::kMemory );
        return "the face gradient (" + u.faceGradientSource + ") adds " + b + " to the full-resolution grids and its "
               "face sums to every partition: '--per-tet-gradient' or LAMINA_FACE_GRADIENT=0 leaves them out (the "
               "velocity gradient is then the stream average of each stream's own gradient)";
    }

    AutoTuneReport choose() const;
    std::optional<AutoTuneReport> irreducibleCase(int const userC, int const userN, bool &overBudget) const;
    std::optional<AutoTuneReport> smallSetCase(int const userC, int const userN) const;
    std::optional<AutoTuneReport> overBudgetCase(int const userC, bool const overBudget) const;
    AutoTuneReport memorySplit(int const userC) const;
};

// Chooses the split and the concurrency: the first case that decides -- the irreducible term over budget, a small
// particle set, over budget at any split, else the memory-driven split.
inline AutoTuneReport AutoTunePSPlanner::choose() const
{
    int const userC = u.maxConcurrent > 0 ? u.maxConcurrent : cores;
    int const userN = u.partition.empty() ? 1 : int(u.partition[0]);

    bool overBudget = false;   // set below; the split is then chosen once partitionBytes() exists
    if ( auto const r = irreducibleCase( userC, userN, overBudget ) ) return *r;
    if ( auto const r = smallSetCase( userC, userN ) ) return *r;
    if ( auto const r = overBudgetCase( userC, overBudget ) ) return *r;
    return memorySplit( userC );
}

// The irreducible term (grids + particles + points) over budget: warns, and decides for a small set or a user's split.
inline std::optional<AutoTuneReport> AutoTunePSPlanner::irreducibleCase(int const userC, int const userN,
                                                                         bool &overBudget) const
{
    if ( fixed > budget )
    {
        double const gridBytes = scratchOn ? 0. : gridTotal*bCell;
        // largest cubic grid whose accumulators still leave room for the particles and points
        double const room = budget - particleBytes - ptsBytes;
        long   const maxGrid = room > 0. ? long( std::cbrt( room / bCell ) ) : 0L;
        MESSAGE::Warning warning( u.verboseLevel );
        warning << "AUTO-TUNE: this run does not fit in memory, and --partition cannot fix it.\n  ";
        if ( not scratchOn )
            warning << "The full-resolution output grids need " << gridBytes/gb::kMemory << " GB ("
                    << MESSAGE::printElements( u.gridSize, "x" ) << " cells x " << bCell << " B/cell for the "
                    << "selected fields), plus ";
        else
            warning << "With the grids on scratch disk, ";
        if ( u.psParticlesOnDisk ) warning << "nothing of the particles, which stay on disk";
        else warning << (partBytes*N)/gb::kMemory << " GB of particles";
        if ( nPts > 0 )
            warning << " and " << ptsBytes/gb::kMemory << " GB for the " << double(nPts) << " --sample-points ("
                    << ptsStreamsWhy << ")";
        warning << " = " << fixed/gb::kMemory << " GB, against a memory budget of " << budgetWhy << ".\n"
                << "  --partition splits the TRIANGULATION only: every Lagrangian partition deposits into "
                << "the same shared full-resolution grid and point set, so that part is irreducible.\n"
                << "  Options: ";
        if ( not scratchOn )
            warning << "(a) '--scratch-dir <local dir>' backs the grids with disk instead of RAM "
                    << "(needs ~" << gridBytes/1.e9 << " GB free on a local, non-synced volume, e.g. "
                    << "/private/tmp/lamina-scratch); ";
        if ( maxGrid > 0 )
            warning << "(b) a smaller --grid -- in RAM, the largest that fits at these fields is about "
                    << maxGrid << "^3; ";
        else
            warning << "(b) a smaller --grid cannot help: the particles" << (nPts > 0 ? " and sample points" : "")
                    << " alone exceed the budget; ";
        warning << "(c) fewer --field entries (the gradient family costs 36 B/cell, "
                << "dispersion 24 B/cell); ";
        if ( nPts > 0 )
            warning << "(d) fewer --sample-points (a smaller image plane) or no --pts-vel-grad; ";
        warning << "(e) more RAM";
        // ... and the face gradient's grids, where the grids are in RAM
        if ( std::string const face = scratchOn ? std::string() : faceGradientWayOut(); not face.empty() )
            warning << "; (f) the per-tetrahedron gradient: " << face;
        warning << ". NOTE: '--partition-index'/'--region' are NOT a way out -- they crop particles by "
                << "Eulerian position and are rejected by this binary because the PS tessellation is Lagrangian.\n"
                << "  Running anyway with --max-concurrent 1 and the split with the smallest per-partition "
                << "triangulation; expect swapping.\n" << MESSAGE::EndWarning;
        if ( autoConc ) u.maxConcurrent = 1;
        // A small particle set triangulates cheaply in one piece; otherwise fall through to the
        // split choice below -- one UNPARTITIONED triangulation would put the whole
        // tessellation on top of an already over-budget run.
        if ( N < minN or not autoPart )
        {
            if ( autoPart ) { u.partition.assign( NO_DIM, size_t(1) ); u.partitionOn = false; }
            return finishReport( autoPart ? 1 : userN, autoConc ? 1 : userC );
        }
        overBudget = true;
    }
    return std::nullopt;
}

// A small particle set that fits: the user's split, one domain, or a split for speed from the time model.
inline std::optional<AutoTuneReport> AutoTunePSPlanner::smallSetCase(int const userC, int const userN) const
{
    char buf[512];
    if ( flat and autoPart and N >= kFlatMinN and not Env::isSet( "LAMINA_AUTO_MINN" ) ) return std::nullopt;   // (the flat partitions' split)
    // A small particle set triangulates cheaply in one piece -- unless that piece's DEPOSIT does not fit:
    // on a very fine grid (1700^3 from 0.26M particles) one domain's sub-grid accumulators and the
    // deposit threads' private copies are tens of GB, and only a split shrinks them. Such a run takes
    // the memory-driven split below instead.
    // (with the TBB insert's copies of the one in flight: one domain of 1e6 particles or more inserts in parallel)
    bool const smallFits = not autoPart or fixed + partitionBytes( 1 ) + parInsertBytes( 1, 1 ) <= budget;
    if ( N < minN and smallFits )     // small particle set AND the grid fits: one domain, or a split for SPEED
    {
        if ( not autoPart )
        {   // the user's split at the concurrency the report states: left unset, a hand-set '--partition 4 4 4'
            // would start all 64 partitions on a 10-core machine while the report says mc=10
            if ( autoConc ) u.maxConcurrent = cores;
            return finishReport( userN, autoConc ? cores : userC );
        }
        // The one stage a split parallelises is the sequential triangulation (+ vertex densities): the deposit and the point
        // evaluation already use every core inside one domain. A triangulation-bound run (a slice of a small box) gains from 2^3
        // partitions, each triangulating a padded eighth on its own core; a deposit-bound one (a 256^3 grid at 0.26M particles)
        // does not, and loses the padding. Predicted wall time per split, from per-unit costs (single-thread seconds) fitted on a
        // 10-core Apple Silicon:
        constexpr double tVertex = 3.6e-6, tSample = 3.5e-7, tPoint = 7.5e-7;
        double fCopy = 1.;                              // the single domain's periodic copies (none without --periodic)
        if ( u.periodic )
            for (int d=0; d<NO_DIM; ++d) fCopy *= 1. + 2.*padFrac[d];
        double const nSubCube = ( u.aField.selected() or psExact )
                              ? std::pow( double(std::max( 1, psExact ? 3 : int(u.psAvgSubsamples) )), double(NO_DIM) ) : 1.;
        double const depositWork = gridTotal * nSubCube * tSample + double(nPts) * tPoint;
        auto predictedWall = [&](int n, int c) -> double
        {
            double const parts = partsOf( n );
            double const fPad = padFactorOf( n );
            double const rounds = std::ceil( parts / double(c) );
            double const triangulate = ( n == 1 ? fCopy * N : fPad * N / parts ) * tVertex;
            double const threads = ( n == 1 ) ? double(cores) : double(std::max( 1, cores / c ));
            double const deposit = depositWork / parts / threads;
            double const overhead = ( n == 1 ) ? 0. : parts * ( N * 5.e-9 + 0.02 );
            return rounds * ( triangulate + deposit ) + overhead;
        };
        int bestN = 1, bestC = autoConc ? cores : userC;
        double const single = predictedWall( 1, cores );
        double bestT = single;
        for (int n = 2; n <= 3; ++n)
        {
            int c = std::min( n*n*n, cores );
            int const cMem = int( std::floor( (budget - fixed) / partitionBytes(n) ) );
            if ( cMem < 1 ) continue;
            c = std::min( c, cMem );
            if ( not autoConc ) c = std::min( c, userC > 0 ? userC : cores );
            double const t = predictedWall( n, c );
            if ( t < kSpeedSplitGain * bestT ) { bestN = n; bestC = c; bestT = t; }   // a clear gain only
        }
        if ( bestN > 1 )
        {
            u.partition.assign( NO_DIM, size_t(bestN) );
            u.partitionOn = true;
            u.psOrderedMerge = true;   // uniform small partitions: merge in order, bit-reproducible at no cost
            u.psSpeedSplit = true;     // ... and no memory gate (DTFE.cpp; its own flag, the ordered merge
                                       // being every split's default)
            if ( autoConc ) u.maxConcurrent = bestC;
            snprintf( buf, sizeof(buf),
                      "%.3g particles: triangulation-bound, so --partition %d %d %d --max-concurrent %d "
                      "(predicted %.2g s against %.2g s for one triangulation; predicted peak ~%.3g GB)",
                      N, bestN, bestN, bestN, u.maxConcurrent, bestT, single,
                      (fixed + double(bestC)*partitionBytes(bestN))/gb::kMemory );
            message << "\n" << MESSAGE::cBold() << "AUTO-TUNE:" << MESSAGE::cReset() << " " << buf
                    << ". Pass --partition 1 1 1 for one triangulation.\n" << MESSAGE::Flush;
            return finishReport( bestN, autoConc ? bestC : userC );
        }
        return finishReport( 1, autoConc ? cores : userC );
    }
    return std::nullopt;
}

// Over budget at any split: the split whose partition needs the least, one partition at a time.
inline std::optional<AutoTuneReport> AutoTunePSPlanner::overBudgetCase(int const userC, bool const overBudget) const
{
    char buf[1024];
    if ( overBudget )
    {
        // over budget whatever we do (warned above): one partition at a time, split so that the
        // partition in flight is as small as the padding allows -- partitionBytes() stops falling
        // once the padding shells dominate, so take its minimum over the validated range
        int bestN = 2;
        for (int n = bestN + 1; n <= nFinest; ++n)
            if ( partitionBytes(n) < partitionBytes(bestN) ) bestN = n;
        u.partition.assign( NO_DIM, size_t(bestN) );
        u.partitionOn = true;
        snprintf( buf, sizeof(buf),
                  "%.3g particles, %s grid, %.3g GB RAM (budget %.3g GB) -> OVER BUDGET: --partition %d %d %d "
                  "--max-concurrent %d (smallest partition, ~%.3g GB; predicted peak ~%.3g GB)",
                  N, MESSAGE::printElements( u.gridSize, "x" ).c_str(), ramBytes/gb::kMemory, budget/gb::kMemory,
                  bestN, bestN, bestN, u.maxConcurrent, partitionBytes(bestN)/gb::kMemory,
                  (fixed + partitionBytes(bestN))/gb::kMemory );
        message << "\n" << MESSAGE::cBold() << "AUTO-TUNE:" << MESSAGE::cReset() << " " << buf
                << ". Pass --partition/--max-concurrent to override.\n           memory budget: "
                << budgetWhy << "\n" << MESSAGE::Flush;
        return finishReport( bestN, autoConc ? 1 : userC );
    }
    return std::nullopt;
}

// The memory-driven split: the coarsest split whose concurrency the budget allows, and the AUTO-TUNE line stating it.
inline AutoTuneReport AutoTunePSPlanner::memorySplit(int const userC) const
{
    char buf[1024];
    // Concurrency target = the core count; memory bounds it: cMem caps c, with the TBB insert's copies where c leaves 2 threads a
    // partition (parInsertBytes; at one in flight too, where a split that fits only without them gives way to a finer one).
    int const targetC = cores;

    int bestN = -1, bestC = 0;
    int const nLo = autoPart ? 2 : int(u.partition[0]);
    int const nHi = autoPart ? nFinest : int(u.partition[0]);   // within validated territory (psFinestSplit)
    for (int n=nLo; n<=nHi; ++n)
    {
        int const c = countAt( n, targetC );
        if ( c > bestC or bestN<0 )
        {
            bestN = n;
            bestC = c;
        }
        if ( c >= std::min(targetC, n*n*n) )
            break;      // memory is not the binding constraint; smallest such n wins (fewest seams)
    }
    // the particles on disk, and memory for no partition of these splits (or not for the user's count, as far as the split
    // has as many): the first finer split that has it
    int const nTried = autoPart ? std::max( nHi, nLast ) : nHi;
    if ( nTried > nHi )
    {
        int const wanted = autoConc ? 1 : userC > 0 ? userC : cores, most = std::max( targetC, wanted );
        if ( not autoConc ) bestC = countAt( bestN, most );
        for (int n=bestN+1; n<=nTried and double(bestC) < std::min( double(wanted), partsOf( bestN ) ); ++n)
            if ( int const c = countAt( n, most ); c > std::max( bestC, 0 ) ) { bestN = n; bestC = c; }
    }
    if ( bestC < 1 )
    {
        // 'fixed' fits (checked above), so this is the triangulation genuinely not fitting in
        // what is left -- here the split IS the right lever, and the finest one is the best try.
        bestC = 1;
        bestN = nTried;
        if ( u.psParticlesOnDisk and autoPart )   // (measured sub-grids: the finest need not be the smallest)
        {
            auto const one = [&](int const n) { return partitionBytes( n ) + parInsertBytes( n, 1 ); };
            for (int n=nTried-1; n>=nLo; --n)
                if ( one( n ) < one( bestN ) ) bestN = n;
        }
        MESSAGE::Warning warning( u.verboseLevel );
        warning << "AUTO-TUNE: even a single " << bestN << "^3-split partition's triangulation is predicted to "
                << "exceed the " << (budget - fixed)/gb::kMemory << " GB left after the full-grid accumulators ("
                << (gridTotal*bCell)/gb::kMemory << " GB)";
        if ( particleBytes > 0. ) warning << " and particles (" << particleBytes/gb::kMemory << " GB)";
        warning << "; running with "
                << "--max-concurrent 1 at " << ( bestN == nTried ? "the finest split" : "the split with the smallest partitions" )
                << ". Expect swapping; a finer --partition than "
                << nTried << "^3 may still help";
        // ... and so may the per-tetrahedron gradient, which leaves out the face sums
        if ( std::string const face = faceGradientWayOut(); not face.empty() )
            warning << ", and so may the per-tetrahedron gradient: " << face;
        warning << ".\n" << MESSAGE::EndWarning;
    }

    if ( autoPart )
    {
        u.partition.assign( NO_DIM, size_t(bestN) );
        u.partitionOn = (bestN > 1);
    }
    if ( autoConc )
        u.maxConcurrent = bestC;

    // the concurrency the run WILL use: the tuner's, or the user's own (0 = all cores)
    int const effC = autoConc ? bestC : userC;
    AutoTuneReport const decided = finishReport( bestN, effC );   // (the message states its prediction)
    char scratchNote[256] = "";
    if ( scratchOn )
        snprintf( scratchNote, sizeof(scratchNote), "; grid accumulators (%.3g GB) on scratch disk",
                  gridTotal*bCell/gb::kMemory );
    char ptsNote[320] = "";
    if ( nPts > 0 )
        snprintf( ptsNote, sizeof(ptsNote), "; %.3g sample points (%.3g GB: %s)",
                  double(nPts), ptsBytes/gb::kMemory, ptsStreamsWhy.c_str() );
    snprintf( buf, sizeof(buf),
              "%.3g particles, %s grid, %.3g GB RAM (budget %.3g GB) -> --partition %s --max-concurrent %d "
              "(predicted peak ~%.3g GB%s%s)",
              N, MESSAGE::printElements( u.gridSize, "x" ).c_str(), ramBytes/gb::kMemory, budget/gb::kMemory,
              MESSAGE::printElements( u.partition, " " ).c_str(), u.maxConcurrent,     // NO_DIM numbers
              decided.predicted/gb::kMemory, scratchNote, ptsNote );
    message << "\n" << MESSAGE::cBold() << "AUTO-TUNE:" << MESSAGE::cReset() << " " << buf
            << autoTuneOverrideNote( autoPart, autoConc ) << "\n           memory budget: "
            << budgetWhy << "\n" << MESSAGE::Flush;
    return decided;
}
