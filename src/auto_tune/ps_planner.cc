// Part of src/auto_tune.cc (inside its PHASE_SPACE block and anonymous namespace), included once by that file, never compiled
// alone: the PS planner (AutoTunePSPlanner), its memory model of a split, its report, and the phases that choose the split.

/* The PS-DTFE plan once its inputs are known (autoTunePartitioning): the memory model of a split (partitionBytes,
   oneDomainPeak, snapshotBytes, lookAheadBytes, loneLaneSubGrids), the report of a choice (finishReport) and the
   phases that choose the split (choose). It reads the inputs by name (its base) and writes only through the three
   references. */
struct AutoTunePSPlanner : AutoTunePSInputs
{
    User_options &u;                 // the options the plan sets: --partition, --max-concurrent, the look-ahead switch
    AutoTuneReport &report;          // the report it completes (fixed, budget and the points' terms already set)
    MESSAGE::Message &message;       // the AUTO-TUNE lines

    // ONE DOMAIN on the CPU ('--partition 1 1 1', or one domain picked here): the triangulation deposits straight into the run's own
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
        // a mixed run's split: the larger of a CPU lane's deposit and a GPU lane's arrays before the lock with the
        // grids it keeps after it (mixedLane, gpuAfterLockCellBytes)
        if ( mixed and n >= 2 )
        {
            double cpu = 0., gpuPre = 0.;
            mixedLane( n, cpu, gpuPre );
            return m + std::max( cpu, gpuPre + gpuAfterLockCellBytes( n )*subCells );
        }
        if ( metalActive )
        {
            // flat tet arrays (the 16-float record 64 + masses 4 + the finite-cell ordinal 4 B/tet, + vels 48 with velocity-derived
            // grids; the cost-sort permutes IN PLACE) + the PSGpuGrids host and device copies of the selected grids (gpuCellBytes; under
            // --grid-window held once, snapshotBytes) -- or what the lane holds once its deposit has let go of the device, where a face
            // pass makes that the larger (gpuAfterHoldCellBytes). With the face walk beside the deposit (earlyFace) every lane holds the
            // face sums' words from before its device call (under --grid-window those alone: snapshotBytes takes them out)
            double const perTet = (kGpuTetBytes + (psVel or psDisp or psGrad ? kGpuTetVelBytes : 0.))
                                * kGpuTetSlack;
            m += perTet*kTetsPerVertex*nOwn
               + ( u.psWindowOn ? earlyFace*subCells
                                : std::max( gpuCellBytes() + earlyFace, gpuAfterHoldCellBytes( n ) )*subCells );
            // the exact deposit (--exact) runs depositExactItems (ps_metal_host.cc): a per-tet weight total
            // (8 B) + the item list, 8 B per 16 cells of a tet's bbox window -- ~20x the tet's
            // volume in cells on the crossed-waves benchmark, at least one item -- capped at 32M items
            if ( psExact )
            {
                double const nTet = kTetsPerVertex*nOwn;
                // --grid-window: items cover only the window's cells (the hull of each tet's bbox with
                // the window), so the window's cell count sets the items, not the virtual full grid
                double gridCells = 1.;
                for (int d=0; d<NO_DIM; ++d) gridCells *= double(outGrid[d]);
                double const cellsPerTet = gridCells / (6.*double(N));
                // (the weight totals are two 4 B words per tet: an exact per-tet sum)
                m += 8.*nTet + 8.*std::min( 32.e6, nTet*(1. + 20.*cellsPerTet/16.) );
            }
        }
        else
        {
            // CPU deposit sub-grids + the deposit threads' private copies, as many as the copy budget allows, unless that leaves fewer
            // than half the threads: then SLAB mode (ps_interpolation.cc, same rule), no copies, a cell handle, a first-slab byte and ~2
            // slab-list entries per tet. The fixed-point words (fxCell, fxMom) count during the deposit and again at their conversion only
            // where that exceeds the copies or slab lists. A private copy holds neither the words nor the shared counts, flags and masks
            // (autoTunePSCountBytes), so the default single build has copyPriv = 0 (accBytes). Face sums: fxFace beyond their Real grids, faceR beside the words.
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
        }
        return m;
    }

    /* A MIXED run ('--gpu-share' below 1, DTFE.cpp psResolveGpuShare): the share's partitions deposit on the GPU, the others on the
       CPU, at the same time. The GPU deposit's device grids and host copies exist only while a deposit holds the GPU
       (ps_metal_host.cc, after ctxMutex), so snapshotBytes adds them once. A lane waiting for the GPU holds what is built before the
       lock (flat tet arrays, exact items), a CPU lane its sub-grids with the copies or slab lists, a GPU lane after its hold the host
       grids (and a face pass's sums: gpuAfterLockCellBytes). A lane books the larger. Splits only (n >= 2): one domain has no share. */
    void mixedLane(int n, double &cpu, double &gpuPre) const
    {
        double const nOwn = N / partsOf( n );
        double const nPad = nOwn * padFactorOf( n );
        double const subCells = subGridCells( n );
        // the GPU lane before the lock: the flat tet arrays, + the exact deposit's weight totals and item list
        double const perTet = (kGpuTetBytes + (psVel or psDisp or psGrad ? kGpuTetVelBytes : 0.))
                            * kGpuTetSlack;
        gpuPre = perTet*kTetsPerVertex*nOwn;
        if ( psExact )
        {
            double const nTet = kTetsPerVertex*nOwn;
            double gridCells = 1.;
            for (int d=0; d<NO_DIM; ++d) gridCells *= double(outGrid[d]);
            double const cellsPerTet = gridCells / (6.*double(N));
            gpuPre += 8.*nTet + 8.*std::min( 32.e6, nTet*(1. + 20.*cellsPerTet/16.) );
        }
        // the CPU lane: the CPU branch's partition formula
        double const copyOne = bCellDeposit*subCells;
        double const copyPriv = std::max( 0., copyCell )*subCells;
        int const copyThreads = copyPriv > 0.
            ? std::min( cores, 1 + int( std::min( double(cores), psDepositThreadBytes() / copyPriv ) ) ) : cores;
        double const slabBytes = kTetsPerVertex * nPad * ( 8. + 1. + 2.*4. + 20. );
        double const helpers = 2 * copyThreads < cores ? slabBytes : double(copyThreads - 1) * copyPriv;
        cpu = copyOne + (fxCell + fxMom + fxFace)*subCells
            + std::max( helpers, (fxCell + fxMom + faceR)*subCells );
    }

    /* THE LANE SHARE. c partitions in flight are never all at their own peak when the run peaks: the GPU
       lanes queue for one device (ctxMutex), a CPU lane holds its sub-grids only around its deposit, and the
       partitions' sub-grids differ in size. So a plan made by memorySplit books the first lane whole (partitionBytes)
       and each other one laneShareCut less, for 2 to laneShareCap partitions in flight, where the measured runs were. */
    bool laneMixed(int n) const { return mixed and n >= 2; }            // partitionBytes' mixed branch
    // the split's mean sub-grid over its largest (psPartitionSpans): the share's floor. 1 when not known
    double laneSpread(int n) const
    {
        double most = 0., mean = 0.;
        if ( isUserSplit( n ) ) { most = spanUser; mean = spanMeanUser; }
        else if ( n >= 2 and n <= kPSSpanSplits ) { most = spanCells[n]; mean = spanMean[n]; }
        return ( most > 0. and mean > 0. ) ? std::min( 1., mean / most ) : 1.;
    }
    // where the share holds: the runs it was fitted on (the GPU deposit of the 3-D single build with fixed-point
    // moments, sample points, a split, no window; a mixed run with half its partitions or more on the GPU, no face pass)
    bool laneShareOn(int n) const
    {
        return NO_DIM == 3 and metalActive and sizeof(Real) == 4
               and not Env::flag( "LAMINA_MASS_AUDIT" ) and nPts > 0 and partsOf( n ) > 1. and not u.psWindowOn
               and gpuSubCells( n ) <= kGpuCellCap   // (a larger sub-grid is deposited on the CPU: choose()'s warning)
               and not ( mixed and ( n < 2 or faceR > 0. or u.psGpuShareMille < 500 ) );
    }
    int laneShareCap(int n) const { return laneMixed( n ) ? kPSLaneShareMax : kPSLaneShareMaxGpu; }
    // what each lane beside the first does not hold at the run's peak, bytes: partitionBytes' own-state term less the
    // same term at the share (0 <= cut <= that term; the tessellation, copies, HitSink blocks and GPU arrays stay whole)
    double laneShareCut(int n) const
    {
        double const subCells = subGridCells( n );
        double const f = std::max( kPSLaneShare, laneSpread( n ) );
        double const after = gpuAfterHoldCellBytes( n );                 // 0 without a face pass
        if ( laneMixed( n ) )
        {
            double cpu = 0., gpuPre = 0.;
            mixedLane( n, cpu, gpuPre );
            double const cpuShare = 1. - double( u.psGpuShareMille ) / 1000.;
            // the whole lane as partitionBytes books it, less the shared one as it was fitted (the host grids after
            // the lock are the first lane's: each other lane stays at its fitted share)
            return std::max( cpu, gpuPre + gpuAfterLockCellBytes( n )*subCells )
                   - std::max( f*cpuShare*cpu, gpuPre + f*after*subCells );
        }
        // the face walk beside the deposit (earlyFace > 0; a mixed run's face pass takes no share: laneShareOn): the
        // first lane books the hold with the face sums' words, as partitionBytes, and each other one the measured
        // share of that whole grid state (kPSLaneShareFace). Without the walk: the hold's share, or the state after
        // the hold at the lanes' share where that is the larger
        double const hold = gpuCellBytes();
        double const state = std::max( hold + earlyFace, after );
        if ( earlyFace > 0. )
            return ( 1. - kPSLaneShareFace ) * state * subCells;
        return ( state - std::max( kPSLaneShareHold*hold, f*after ) ) * subCells;
    }
    // the full grids --scratch-dir leaves in RAM ('fixed' books none), less the point outputs 'fixed' books but the
    // loop never holds (allocated after it): what the share must still book, once
    double laneShareCover() const
    {
        if ( not scratchOn ) return 0.;
        return std::max( 0., std::min( gridTotal*bCellDeposit, kPSScratchRamGrids*scratchMinBytes ) - ptsOutputBytes );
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
    // the loop's prediction at c in flight under the share: finishReport's figure, the TBB copies included (as in the
    // split search's count: they can only lower the count the share adds)
    double laneSharePeak(int n, int c) const
    {
        return fixed + snapshotBytes( n ) + double(c)*( partitionBytes( n ) + parInsertBytes( n, c ) )
               - std::max( 0., double(c - 1)*laneShareCut( n ) - laneShareCover() );
    }

    // The GPU deposit's host snapshot (ps_metal_host.cc GpuSnapshot): a host copy of every buffer the kernel writes (the device grids
    // gridB, +4 B/cell for the 8 B fixed-point mass; the per-tet masses and exact items' weight totals, 4 B/tet), kept to resume a
    // failed command buffer. Not in partitionBytes(): deposits run one at a time (ctxMutex), so it is ONE copy, added once to every plan.
    // --grid-window (and a mixed run's mixedLane): the deposit running holds the device and host copies (gpuCellBytes) and the partition's
    // own sub-grids (bCellDeposit, fxCell + fxMom, fxFace) once; with the face walk beside it (earlyFace) the words are booked per partition.
    double snapshotBytes(int n) const
    {
        if ( not metalActive ) return 0.;
        double const subCells = subGridCells( n );   // the same sub-grid as partitionBytes()
        double const nTet = kTetsPerVertex * N / partsOf( n );
        double const walkOut = ( mixed and n >= 2 ) ? 0. : earlyFace;   // (partitionBytes' GPU branch books them)
        double const window = u.psWindowOn
            ? ( bCellDeposit + std::max( gpuCellBytes() + fxCell + fxMom + fxFace, gridB + 4. + fxFace + faceR )
                - walkOut )*subCells
            : 0.;
        double r = 0.;
        if ( mixed and n >= 2 and not u.psWindowOn )   // + the lock holder's device and host grids, once
            r = (gridB + 4.)*subCells + (psExact ? 12. : 4.)*nTet + window
                + gpuCellBytes()*subCells;
        else
            r = (gridB + 4.)*subCells + (psExact ? 12. : 4.)*nTet + window;
        return r;
    }

    // the GPU deposit's grids per sub-grid cell: gridB (auto_tune/ps_inputs.cc), every buffer in PSGpuGrids, mirrored host and device
    // (the x2), + 4 B/cell: the device's mass grid is a 64-bit fixed-point sum (ps_metal_host.cc), + 4 B/cell more on the host, which
    // receives those 8 B words (PSGpuGrids::massFx) -- unless a density is selected: the caller then allocates its density sub-grid
    // only after the call, from the words, so the peak is no higher than a float grid's
    double gpuCellBytes() const
    {
        double const hostFx = ( ps.phaseSpace and not psDensity ) ? 4. : 0.;
        return 2.*gridB + 4. + hostFx;
    }

    // A GPU lane AFTER its hold of the device, per sub-grid cell, when its pass makes the face sums ('--face-gradient'; 0 otherwise).
    // The device grids are gone; the host keeps what the deposit handed back (gridB + 4), and now come the face sums' words (psFaceWalk
    // on the CPU; fxFace + faceR). All are then converted grid by grid into the partition's sub-grids (psFixedToReal), every one booked
    // beside every word (bCellDeposit); fitted on a one-lane Zel'dovich run. Every lane can be in this state at once, so it is booked
    // per lane, in place of the hold where larger. Without face sums the lane books the hold alone (loneLaneSubGrids).
    double gpuAfterHoldCellBytes(int n) const
    {
        if ( faceR <= 0. ) return 0.;
        double const own = ( n == 1 and not userPartitionOn and not scratchOn ) ? 0. : bCellDeposit;
        return own + gridB + 4. + fxFace + faceR;
    }

    // A GPU lane of a MIXED run after its hold, per sub-grid cell (partitionBytes' mixed branch). The device grids are gone; the host
    // keeps the words the copy-back made (ps_metal_host.cc psHostCopyBack) until the pass has turned them into its sub-grids: gridB + 4,
    // as gpuAfterHoldCellBytes books the same words. An all-GPU lane books the whole hold; a mixed lane books the hold once
    // (snapshotBytes), so it books them here, beside its arrays -- or a face pass's state behind the hold, the larger.
    // --grid-window: snapshotBytes holds them once (gridB + 4 in its window term).
    double gpuAfterLockCellBytes(int n) const
    {
        double const host = u.psWindowOn ? 0. : gridB + 4.;
        return std::max( host, gpuAfterHoldCellBytes( n ) );
    }

    // The partition look-ahead (DTFE.cpp): at one partition in flight with the GPU deposit, the NEXT
    // partition's particle copy + tessellation are built during the deposit -- one more partition's
    // triangulation stage on top of the peak (the run skips a look-ahead the free memory cannot hold)
    double lookAheadBytes(int n, int c) const
    {
        if ( not metalActive or u.psNoOverlap or u.psLookAheadOffBudget or c != 1 or partsOf( n ) <= 1. ) return 0.;
        double const fPad = padFactorOf( n );
        return N / partsOf( n ) * fPad * (partBytes + kPSVertexBytes + kParInsert);
    }

    // ONE partition in flight on the GPU (partitionBytes' GPU branch, no face pass, no window): beside the device's
    // hold the partition also holds its own sub-grids (bCellDeposit), which the CPU branch (copyOne), the window path
    // (snapshotBytes) and a face pass (gpuAfterHoldCellBytes) book and this lane did not. With two or more in flight
    // the other lanes' bookings cover them.
    double loneLaneSubGrids(int n) const
    {
        if ( not metalActive or ( mixed and n >= 2 ) or u.psWindowOn or faceR > 0. or partsOf( n ) <= 1. ) return 0.;
        return bCellDeposit * subGridCells( n );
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
    AutoTuneReport finishReport(int n, int c, bool const share = false) const
    {
        report.valid = true;
        report.partition = std::max( n, 1 );
        report.maxConcurrent = std::max( c, 1 );
        // partitions in flight: never more than there are (one domain x 10 threads is ONE domain, not ten)
        int const inFlight = int( std::min( double(report.maxConcurrent), partsOf( report.partition ) ) );
        if ( tuneDebug( u ) )   // what the plan books per partition sub-grid
            std::fprintf( stderr, "AUTO-TUNE-DEBUG PS booked sub-grid: %.0f cells (split %d, %.0f partitions)\n",
                          subGridCells( report.partition ), report.partition, partsOf( report.partition ) );
        if ( mixed and report.partition >= 2 and tuneDebug( u ) )   // a mixed lane's terms
        {
            double cpu = 0., gpuPre = 0.;
            mixedLane( report.partition, cpu, gpuPre );
            double const once = u.psWindowOn ? 0. : gpuCellBytes()*subGridCells( report.partition );
            double const afterLock = gpuAfterLockCellBytes( report.partition )*subGridCells( report.partition );
            std::fprintf( stderr, "AUTO-TUNE-DEBUG PS mixed lane: cpu %.3f GB, gpu pre-lock %.3f GB, once %.3f GB, "
                          "after the lock %.3f GB\n", cpu/gb::kMemory, gpuPre/gb::kMemory, once/gb::kMemory, afterLock/gb::kMemory );
        }
        if ( metalActive and faceR > 0. and tuneDebug( u ) )   // a face pass's GPU lane
            std::fprintf( stderr, "AUTO-TUNE-DEBUG PS GPU lane grids: hold %.0f B/cell, after the hold %.0f B/cell\n",
                          gpuCellBytes(), gpuAfterHoldCellBytes( report.partition ) );
        if ( earlyFace > 0. and tuneDebug( u ) )   // the face walk beside the GPU deposit
            std::fprintf( stderr, "AUTO-TUNE-DEBUG PS face walk beside the GPU deposit: face sums %.0f B/cell held "
                          "through the device call\n", earlyFace );
        // ... and those words of one partition, on the report line where they are booked (beside every lane's hold)
        report.faceWalk = earlyFace * subGridCells( report.partition );
        report.perPartition = partitionBytes( report.partition );
        // the lane share (memorySplit's plans, 'share'): the first lane whole, each other one laneShareCut less, so the
        // cut is booked once (laneOnce); every lane whole at one partition in flight and above the cap
        report.laneOnce = 0.;
        report.inFlightCap = 0;
        double laneCover = 0.;
        if ( share and inFlight >= 2 and laneShareOn( report.partition ) and inFlight <= laneShareCap( report.partition ) )
        {
            report.laneOnce = laneShareCut( report.partition );
            report.perPartition -= report.laneOnce;
            report.inFlightCap = laneShareCap( report.partition );
            laneCover = std::min( laneShareCover(), double(inFlight - 1) * report.laneOnce );   // never above whole lanes
        }
        if ( share and laneShareOn( report.partition ) and tuneDebug( u ) )   // memorySplit's plans
            std::fprintf( stderr, "AUTO-TUNE-DEBUG PS lane share: first lane %.3f GB, each other %.3f GB, spread %.3f, "
                          "share %.3f, scratch grids %.3f GB, used for 2 to %d in flight (%d planned)\n",
                          partitionBytes( report.partition )/gb::kMemory,
                          ( partitionBytes( report.partition ) - laneShareCut( report.partition ) )/gb::kMemory,
                          laneSpread( report.partition ),
                          ( earlyFace > 0. and not laneMixed( report.partition ) )
                              ? kPSLaneShareFace : std::max( kPSLaneShare, laneSpread( report.partition ) ),
                          laneShareCover()/gb::kMemory, laneShareCap( report.partition ), inFlight );
        // the TBB insert's copies, where the insert runs in parallel (parInsertBytes)
        report.perPartition += parInsertBytes( report.partition, inFlight );
        report.gpuSnapshot = snapshotBytes( report.partition );   // once: the GPU deposits run one at a time
        report.mixedLanes = mixed and report.partition >= 2;      // (gpuSnapshot is then the lock holder's grids too)
        // what 'predicted' (below) books once beside its lanes, in every run with the GPU deposit: the snapshot and the
        // lane share's laneOnce. The dynamic concurrency's ledger books the same (DTFE.cpp psOnceBytes): the first lane
        // whole, each other one -- one it adds beyond the plan's included, up to inFlightCap -- at perPartition
        // (not with '--scratch-dir' grids below the threshold in an all-GPU run, laneCover: the ledger has no term for
        // them, so every partition in flight books its whole lane there)
        report.onceBytes = ( laneCover > 0. and not report.mixedLanes ) ? 0. : report.gpuSnapshot + report.laneOnce;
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
        // one partition in flight on the GPU: its own sub-grids beside the device's hold (loneLaneSubGrids)
        double const lone = inFlight == 1 ? loneLaneSubGrids( report.partition ) : 0.;
        if ( lone > 0. and tuneDebug( u ) )
            std::fprintf( stderr, "AUTO-TUNE-DEBUG PS one partition in flight: its own sub-grids beside the device's "
                          "hold, %.0f B/cell x %.0f cells = %.3f GB\n", bCellDeposit,
                          subGridCells( report.partition ),
                          lone/gb::kMemory );
        double const base = fixed + report.gpuSnapshot + report.laneOnce + double(inFlight) * report.perPartition
                            + laneCover + lone;
        report.lookAhead = lookAheadBytes( report.partition, inFlight );
        // the split above is chosen without the look-ahead; adding it here would make a plan that fits report over_budget=1 and run
        // past a budget set on purpose. Every return passes here, so this is where the plan, its prediction and the run agree: a
        // look-ahead that does not fit beside one partition is switched off for this run (DTFE.cpp reads psLookAheadOffBudget), and the
        // prediction is then the grids + particles + one partition. Over budget anyway, the look-ahead only adds to it.
        if ( report.lookAhead > 0. and base + report.lookAhead > budget )
        {
            message << MESSAGE::cBold() << "AUTO-TUNE:" << MESSAGE::cReset() << " look-ahead off for this run: one "
                    << "partition (~" << (report.perPartition + lone)/gb::kMemory << " GB) plus the next one's tessellation (~"
                    << report.lookAhead/gb::kMemory << " GB) does not fit the " << (budget - fixed)/gb::kMemory << " GB the "
                    << "memory budget leaves beside the grids and particles; partitions are prepared in turn.\n"
                    << MESSAGE::Flush;
            u.psLookAheadOffBudget = true;
            report.lookAhead = 0.;
        }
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
        double const loopPeak = base + report.lookAhead;
        report.predicted = std::max( { loopPeak, report.reservePeak, normPeak } );
        // ... and with every lane whole (the staged merge's park room, DTFE.cpp): 'predicted' itself without the share
        report.predictedWholeLanes = std::max( { loopPeak - laneCover + double(inFlight - 1) * report.laneOnce,
                                                 report.reservePeak, normPeak } );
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
    double gpuSubCells(int n) const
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
    double subGridCells(int n) const { return u.psWindowOn ? windowSubCells( n ) : gpuSubCells( n ); }
    double windowSubCells(int n) const
    {
        if ( not windowCrop or ( n < 2 and not isUserSplit( n ) ) ) return gridTotal;
        double const crop = isUserSplit( n ) ? spanUser : n <= kPSSpanSplits ? spanCells[n] : 0.;
        if ( crop > 0. ) return std::min( crop, gridTotal );
        // (from the headers alone, ps_particle_store.h: a partition's own share of the box, as for the full grid)
        return u.tunePlanOnly or u.psParticlesOnDisk ? std::min( gpuSubCells( n ), gridTotal ) : gridTotal;
    }

    // one partition's padding factor in an n^3 split (k spacings, or the Eulerian rule's floor)
    double padFactor(int n) const { return autoTunePadFactor( u, padFrac, n, N, kPartitionPadFloor ); }

    // the AUTO-TUNE line's device: ', GPU deposit', with the share a mixed run deposits on the GPU when the plan is
    // partitioned (one domain has no share: DTFE.cpp sets it to 1 after the plan); '' without the GPU deposit
    std::string deviceTag() const
    {
        if ( not metalActive ) return "";
        if ( not ( mixed and u.partitionOn ) ) return ", GPU deposit";
        char b[64];
        snprintf( b, sizeof(b), ", GPU deposit with the free cores (GPU share %.2f)", double(u.psGpuShareMille)/1000. );
        return b;
    }

    // The count the memory model gives the split n (memorySplit's search): as many partitions in flight as the budget
    // holds whole lanes for, at most targetC and the split's partitions; 0 where even one does not fit
    int countAt(int const n, int const targetC) const
    {
        double const m = partitionBytes(n);
        int cMem = int( std::floor( (budget - fixed - snapshotBytes(n)) / m ) );
        int c = std::min( { targetC, n*n*n, cMem } );
        // each partition's TBB insert copies where they run (parInsertBytes, which finishReport books at the partitions
        // in flight, never more than the split has): they end where a partition has fewer than 2 threads, so each count
        // is checked with its own, and only a count that does not fit with them is taken away
        auto const fitsWithCopies = [&](int const cc) {
            int const f = std::min( cc, int( partsOf( n ) ) );
            return fixed + snapshotBytes( n ) + double(f)*( m + parInsertBytes( n, f ) ) <= budget; };
        while ( c > 1 and not fitsWithCopies( c ) )
            --c;
        // one partition in flight (cMem's, or what the copies left) books finishReport's figure there: its insert's
        // copies where the insert runs in parallel (a tessellation of parallelInsertMinPoints points or more with
        // 2 or more threads for it, or forced: parInsertBytes) and, on the GPU, its own sub-grids beside the hold. A
        // split whose one partition fits only without them is not taken -- the next finer split is tried -- unless the
        // lane share plans two in flight there
        if ( c == 1 and fixed + snapshotBytes(n) + m + parInsertBytes( n, 1 ) + loneLaneSubGrids(n) > budget
             and not ( autoConc and targetC >= 2 and laneShareOn( n ) and partsOf( n ) >= 2.
                       and laneShareCap( n ) >= 2 and laneSharePeak( n, 2 ) <= budget ) )
            c = 0;
        return c;
    }
    // ... and the lane share's raise of a split's count c (finishReport): more partitions in flight where only the
    // first is booked whole, up to the cap: the most in flight whose own prediction fits (laneSharePeak, the TBB
    // copies included, as in the split search's own count: neither leaves a count above one in flight whose loop
    // exceeds the budget). The copies end where a partition has fewer than 2 threads, so a count that does not fit
    // can lie below one that does
    int shareRaise(int const n, int const c, int const targetC) const
    {
        int raised = c;
        int const cMost = std::min( { targetC, int( partsOf( n ) ), laneShareCap( n ) } );
        for (int k = c + 1; k <= cMost; ++k)
            if ( laneSharePeak( n, k ) <= budget ) raised = k;
        return raised;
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
    std::optional<AutoTuneReport> irreducibleCase(int const userC, int const userN, int const nGpuMin,
                                                  bool &overBudget) const;
    std::optional<AutoTuneReport> smallSetCase(int const userC, int const userN, int const nGpuMin) const;
    std::optional<AutoTuneReport> overBudgetCase(int const userC, int const nGpuMin, bool const overBudget) const;
    AutoTuneReport memorySplit(int const userC, int const nGpuMin) const;
};

// Chooses the split and the concurrency: the GPU's sub-grid cap, then the first case that decides -- the irreducible
// term over budget, a small particle set, over budget at any split, else the memory-driven split.
inline AutoTuneReport AutoTunePSPlanner::choose() const
{
    int const userC = u.maxConcurrent > 0 ? u.maxConcurrent : cores;
    int const userN = u.partition.empty() ? 1 : int(u.partition[0]);

    // The GPU kernels number a partition's sub-grid cells with 32 bits: a sub-grid above 2^32 cells
    // (1626^3 unsplit) falls back to the CPU deposit (ps_interpolation.cc, averaged_interpolation_1.cc).
    // With the GPU on, every split chosen below keeps the sub-grid under that cap -- the same crop +
    // slop estimate as partitionBytes() -- so a very fine grid keeps its GPU deposit; a user's own
    // split that does not is told which one would (the pass itself warns too: psGpuEligible).
    double const gpuCellCap = kGpuCellCap;            // UINT32_MAX
    int nGpuMin = 1;
    if ( metalActive )
        while ( nGpuMin < 64 and gpuSubCells(nGpuMin) > gpuCellCap ) ++nGpuMin;
    if ( metalActive and not autoPart and gpuSubCells(userN) > gpuCellCap )
    {
        MESSAGE::Warning warning( u.verboseLevel );
        warning << "AUTO-TUNE: with --partition " << userN << " each partition's sub-grid holds ~" << gpuSubCells(userN)
                << " cells, above the 2^32 the GPU kernels number: the deposit will run on the CPU. "
                << "--partition " << nGpuMin << " (or finer) keeps it on the GPU.\n" << MESSAGE::EndWarning;
    }

    bool overBudget = false;   // set below; the split is then chosen once partitionBytes() exists
    if ( auto const r = irreducibleCase( userC, userN, nGpuMin, overBudget ) ) return *r;
    if ( auto const r = smallSetCase( userC, userN, nGpuMin ) ) return *r;
    if ( auto const r = overBudgetCase( userC, nGpuMin, overBudget ) ) return *r;
    return memorySplit( userC, nGpuMin );
}

// The irreducible term (grids + particles + points) over budget: warns, and decides for a small set or a user's split.
inline std::optional<AutoTuneReport> AutoTunePSPlanner::irreducibleCase(int const userC, int const userN,
                                                                         int const nGpuMin, bool &overBudget) const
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
            int const nOne = autoPart ? nGpuMin : userN;      // one domain, or the GPU cap's split
            if ( autoPart ) { u.partition.assign( NO_DIM, size_t(nOne) ); u.partitionOn = ( nOne > 1 ); }
            return finishReport( nOne, autoConc ? 1 : userC );
        }
        overBudget = true;
    }
    return std::nullopt;
}

// A small particle set that fits: the user's split, one domain, or a split for speed from the time model.
inline std::optional<AutoTuneReport> AutoTunePSPlanner::smallSetCase(int const userC, int const userN,
                                                                      int const nGpuMin) const
{
    char buf[512];
    if ( flat and autoPart and N >= kFlatMinN and not Env::isSet( "LAMINA_AUTO_MINN" ) ) return std::nullopt;   // (the flat partitions' split)
    // A small particle set triangulates cheaply in one piece -- unless that piece's DEPOSIT does not fit:
    // on a very fine grid (1700^3 from 0.26M particles) one domain's sub-grid accumulators and the
    // deposit threads' private copies are tens of GB, and only a split shrinks them. Such a run takes
    // the memory-driven split below instead.
    // (with the TBB insert's copies of the one in flight: one domain of 1e6 particles or more inserts in parallel)
    bool const smallFits = not autoPart or fixed + snapshotBytes( std::max( 1, nGpuMin ) )
                                           + partitionBytes( std::max( 1, nGpuMin ) )
                                           + parInsertBytes( std::max( 1, nGpuMin ), 1 ) <= budget;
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
            // a GPU deposit serialises on the one command queue: the split leaves it unchanged
            // and adds each partition's buffer setup, extraction and leftover passes
            double const deposit = metalActive ? depositWork / double(cores) : depositWork / parts / threads;
            double const overhead = ( n == 1 ) ? 0. : parts * ( N * 5.e-9 + 0.02 + ( metalActive ? 0.1 : 0. ) );
            return rounds * ( triangulate + deposit ) + overhead;
        };
        int bestN = 1, bestC = autoConc ? cores : userC;
        double const single = predictedWall( 1, cores );
        double bestT = single;
        if ( nGpuMin > 1 )                  // the GPU's sub-grid cap rules out one domain
        {
            bestN = nGpuMin;
            bestC = std::max( 1, std::min( { nGpuMin*nGpuMin*nGpuMin, cores,
                                               int( std::floor( (budget - fixed - snapshotBytes(nGpuMin)) / partitionBytes(nGpuMin) ) ) } ) );
            if ( not autoConc ) bestC = std::min( bestC, userC > 0 ? userC : cores );
            bestT = predictedWall( nGpuMin, bestC );
        }
        for (int n = std::max( 2, nGpuMin ); n <= std::max( 3, nGpuMin ); ++n)
        {
            int c = std::min( n*n*n, cores );
            int const cMem = int( std::floor( (budget - fixed - snapshotBytes(n)) / partitionBytes(n) ) );
            if ( cMem < 1 ) continue;
            c = std::min( c, cMem );
            if ( not autoConc ) c = std::min( c, userC > 0 ? userC : cores );
            double const t = predictedWall( n, c );
            if ( t < kSpeedSplitGain * bestT or ( bestN < nGpuMin ) ) { bestN = n; bestC = c; bestT = t; }   // a clear gain only
        }
        if ( bestN > 1 )
        {
            u.partition.assign( NO_DIM, size_t(bestN) );
            u.partitionOn = true;
            u.psOrderedMerge = true;   // uniform small partitions: merge in order, bit-reproducible at no cost
            u.psSpeedSplit = true;     // ... and no memory gate (DTFE.cpp; its own flag, the ordered merge
                                       // being every split's default)
            if ( autoConc ) u.maxConcurrent = bestC;
            if ( bestN == nGpuMin and nGpuMin > 1 )
                snprintf( buf, sizeof(buf),
                          "%s grid on the GPU: --partition %d %d %d --max-concurrent %d keeps each partition's "
                          "sub-grid under the 2^32 cells the GPU kernels number (~%.3g cells; predicted peak ~%.3g GB)",
                          MESSAGE::printElements( u.gridSize, "x" ).c_str(), bestN, bestN, bestN, u.maxConcurrent,
                          gpuSubCells(bestN), (fixed + snapshotBytes(bestN) + double(bestC)*partitionBytes(bestN))/gb::kMemory );
            else
                snprintf( buf, sizeof(buf),
                          "%.3g particles: triangulation-bound, so --partition %d %d %d --max-concurrent %d "
                          "(predicted %.2g s against %.2g s for one triangulation; predicted peak ~%.3g GB)",
                          N, bestN, bestN, bestN, u.maxConcurrent, bestT, single,
                          (fixed + snapshotBytes(bestN) + double(bestC)*partitionBytes(bestN))/gb::kMemory );
            message << "\n" << MESSAGE::cBold() << "AUTO-TUNE:" << MESSAGE::cReset() << " " << buf
                    << ". Pass --partition 1 1 1 for one triangulation.\n" << MESSAGE::Flush;
            return finishReport( bestN, autoConc ? bestC : userC );
        }
        return finishReport( 1, autoConc ? cores : userC );
    }
    return std::nullopt;
}

// Over budget at any split: the split whose partition needs the least, one partition at a time.
inline std::optional<AutoTuneReport> AutoTunePSPlanner::overBudgetCase(int const userC, int const nGpuMin,
                                                                        bool const overBudget) const
{
    char buf[1024];
    if ( overBudget )
    {
        // over budget whatever we do (warned above): one partition at a time, split so that the
        // partition in flight is as small as the padding allows -- partitionBytes() stops falling
        // once the padding shells dominate, so take its minimum over the validated range
        int bestN = std::max( 2, nGpuMin );
        for (int n = bestN + 1; n <= std::max( nFinest, nGpuMin ); ++n)
            if ( partitionBytes(n) < partitionBytes(bestN) ) bestN = n;
        u.partition.assign( NO_DIM, size_t(bestN) );
        u.partitionOn = true;
        snprintf( buf, sizeof(buf),
                  "%.3g particles, %s grid, %.3g GB RAM (budget %.3g GB) -> OVER BUDGET: --partition %d %d %d "
                  "--max-concurrent %d (smallest partition, ~%.3g GB; predicted peak ~%.3g GB%s)",
                  N, MESSAGE::printElements( u.gridSize, "x" ).c_str(), ramBytes/gb::kMemory, budget/gb::kMemory,
                  bestN, bestN, bestN, u.maxConcurrent, partitionBytes(bestN)/gb::kMemory,
                  (fixed + snapshotBytes(bestN) + partitionBytes(bestN))/gb::kMemory, deviceTag().c_str() );
        message << "\n" << MESSAGE::cBold() << "AUTO-TUNE:" << MESSAGE::cReset() << " " << buf
                << ". Pass --partition/--max-concurrent to override.\n           memory budget: "
                << budgetWhy << "\n" << MESSAGE::Flush;
        return finishReport( bestN, autoConc ? 1 : userC );
    }
    return std::nullopt;
}

// The memory-driven split: the coarsest split whose concurrency the budget allows, and the AUTO-TUNE line stating it.
inline AutoTuneReport AutoTunePSPlanner::memorySplit(int const userC, int const nGpuMin) const
{
    char buf[1024];
    // Concurrency target = the core count, GPU or not: the GPU deposits serialize on one queue (ps_metal_host.cc ctxMutex), but the
    // dominant per-partition cost is the CPU work AROUND them, which runs in parallel. Memory still bounds it: partitionBytes() counts
    // the GPU buffers a waiting partition holds, and cMem caps c, with the TBB insert's copies where c leaves 2 threads a partition
    // (parInsertBytes; at one in flight too, where a split that fits only without them gives way to a finer one). Where only the first
    // lane is booked whole (laneShareCut), the concurrency rises past cMem up to laneShareCap.
    int const targetC = cores;

    int bestN = -1, bestC = 0;
    int const nLo = autoPart ? std::max( 2, nGpuMin ) : int(u.partition[0]);
    int const nHi = autoPart ? std::max( nFinest, nGpuMin ) : int(u.partition[0]);   // within validated territory (psFinestSplit), unless the GPU cap needs more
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
            auto const one = [&](int const n) { return snapshotBytes( n ) + partitionBytes( n ) + parInsertBytes( n, 1 ); };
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
    else if ( autoConc and laneShareOn( bestN ) )
        bestC = shareRaise( bestN, bestC, targetC );   // the lane share (finishReport): more in flight, up to its cap

    if ( autoPart )
    {
        u.partition.assign( NO_DIM, size_t(bestN) );
        u.partitionOn = (bestN > 1);
    }
    if ( autoConc )
        u.maxConcurrent = bestC;

    // the concurrency the run WILL use: the tuner's, or the user's own (0 = all cores)
    int const effC = autoConc ? bestC : userC;
    // the report first: it decides whether the look-ahead fits the budget, and the message states its prediction
    AutoTuneReport const decided = finishReport( bestN, effC, true );
    double const predicted = decided.predicted;
    char scratchNote[256] = "";
    if ( scratchOn )
        snprintf( scratchNote, sizeof(scratchNote), "; grid accumulators (%.3g GB) on scratch disk",
                  gridTotal*bCell/gb::kMemory );
    char ptsNote[320] = "";
    if ( nPts > 0 )
        snprintf( ptsNote, sizeof(ptsNote), "; %.3g sample points (%.3g GB: %s)",
                  double(nPts), ptsBytes/gb::kMemory, ptsStreamsWhy.c_str() );
    char walkNote[160] = "";   // (the face walk beside the GPU deposit: only where its words are booked)
    if ( decided.faceWalk > 0. )
        snprintf( walkNote, sizeof(walkNote), "; face sums held through each device call (their walk runs beside "
                  "it): %.3g GB per partition", decided.faceWalk/gb::kMemory );
    snprintf( buf, sizeof(buf),
              "%.3g particles, %s grid, %.3g GB RAM (budget %.3g GB) -> --partition %s --max-concurrent %d "
              "(predicted peak ~%.3g GB%s%s%s%s)",
              N, MESSAGE::printElements( u.gridSize, "x" ).c_str(), ramBytes/gb::kMemory, budget/gb::kMemory,
              MESSAGE::printElements( u.partition, " " ).c_str(), u.maxConcurrent,     // NO_DIM numbers
              predicted/gb::kMemory, deviceTag().c_str(), scratchNote, ptsNote, walkNote );
    message << "\n" << MESSAGE::cBold() << "AUTO-TUNE:" << MESSAGE::cReset() << " " << buf
            << autoTuneOverrideNote( autoPart, autoConc ) << "\n           memory budget: "
            << budgetWhy << "\n" << MESSAGE::Flush;
    return decided;
}
