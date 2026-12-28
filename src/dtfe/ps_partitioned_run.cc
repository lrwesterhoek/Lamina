// Part of src/DTFE.cpp (inside its PHASE_SPACE block), included once by that file, never compiled alone: the PS partitioned run
// (psCloseOutMoments, psNormalizeMoments, psAggregateReport, psPartitionedRun).

// THE CLOSE-OUT of the summed moments, once over all partitions. Returns the cell volume.
static Real psCloseOutMoments(DTFE_State &state, Quantities *uQuantities, Quantities *aQuantities)
{
    // fields were summed as weighted moments; normalize once now so cells drawing
    // streams from several partitions (multi-stream regions) come out correct. The scale turns the summed
    // rho/rho_bar back into the per-cell mass: the weight normalizePhaseSpace takes where no mass_weight was handed.
    Real cellVolume = Real(1.);
    for (int d = 0; d < NO_DIM; ++d)
        cellVolume *= (state.options.region[2*d+1] - state.options.region[2*d]) / Real(state.options.gridSize[d]);
    Real const weightScale = cellVolume * state.options.averageDensity;
    // --face-gradient: the spacing the merged face sums' gradient divides by
    for (int d = 0; d < NO_DIM; ++d)
        aQuantities->psFaceDx[d] = uQuantities->psFaceDx[d] =
            (state.options.region[2*d+1] - state.options.region[2*d]) / Real(state.options.gridSize[d]);
    // ... the grid the compact face sums' neighbours are counted on (the merged full grid), and '--ps-no-stream-average'
    for (int d = 0; d < NO_DIM; ++d)
        aQuantities->psFaceDims[d] = uQuantities->psFaceDims[d] = state.options.gridSize[d];
    aQuantities->psFaceNoStreams = uQuantities->psFaceNoStreams = state.options.psNoStreamAverage;
    // 'momentum_a': 1 / (rho_bar V_cell) in double, the density's own factor (ps_interpolation.cc)
    double cellVolumeD = 1.;
    for (int d = 0; d < NO_DIM; ++d)
        cellVolumeD *= ( double(state.options.region[2*d+1]) - double(state.options.region[2*d]) )
                       / double(state.options.gridSize[d]);
    double const rhoBarD = state.options.rhoBar();
    double const massToDensity = rhoBarD > 0. ? 1. / ( rhoBarD * cellVolumeD ) : 1. / cellVolumeD;
    // (the merged grid's cells -- the --grid-window cells, else the full grid (psReserveGrids) --: the exact extras' size,
    //  whichever sums arrived)
    size_t mainGrid[NO_DIM];
    state.options.outputGridSize( mainGrid );
    size_t gridCells = 1;
    for (int d = 0; d < NO_DIM; ++d) gridCells *= mainGrid[d];
    uQuantities->normalizePhaseSpace( state.options.uField, weightScale, 0u, massToDensity, gridCells );
    // (the regular part's twins: the '_a' grids only, as the writer writes them -- DTFE_setup's psStreamsTwins)
    aQuantities->normalizePhaseSpace( state.options.aField, weightScale, state.options.psStreamsTwins, massToDensity,
                                      gridCells );
    return cellVolume;
}

// Normalizes the summed moments once, over all partitions; LAMINA_MASS_AUDIT=1 reports the run's mass closure.
static void psNormalizeMoments(DTFE_State &state, Quantities *uQuantities, Quantities *aQuantities,
                               double &auditInputMass)
{
    Real const cellVolume = psCloseOutMoments( state, uQuantities, aQuantities );

    // LAMINA_MASS_AUDIT=1, (h): the merged grid against the passes' sums and the input mass, per pass kind
    if ( PSMassAudit::on() )
        for (int k = 0; k < 2; ++k)
        {
            PSMassAudit::Totals const &T = PSMassAudit::totals[k];
            std::vector<Real> const &den = ( k ? aQuantities : uQuantities )->density;
            if ( T.passes == 0 or den.empty() ) continue;
            double sum = 0.;
            for (Real const v : den) sum += double(v);
            double const merged = sum * double(cellVolume) * state.options.rhoBar();
            auto rel = [](double x, double ref) { return ref != 0. ? x / ref - 1. : 0.; };
            std::fprintf( stderr, "PS mass audit: run (%s pass, %zu partition passes): input %.12g, sum (a) owned %.12g, "
                          "sum (b) tets %.12g, sum (c) deg0 %.12g, sum (d) dropped %.12g, sum (g) grids %.12g (post %.12g), "
                          "merged %.12g, grid mean - 1 = %.6e | owned/input-1 %.3e, (tets+deg0)/input-1 %.3e, "
                          "grids/tets-1 %.3e, merged/grids(post)-1 %.3e, merged/input-1 %.3e\n",
                          k ? "averaged" : "unaveraged", T.passes, auditInputMass, T.owned, T.tets, T.deg0, T.dropped,
                          T.gridPre, T.gridPost, merged, sum / double(den.size()) - 1.,
                          rel(T.owned, auditInputMass), rel(T.tets + T.deg0, auditInputMass), rel(T.gridPre, T.tets),
                          rel(merged, T.gridPost), rel(merged, auditInputMass) );
        }
}

// The line on the coverage and the streams of a whole grid of 'ncell' cells (in the short log where cells are uncovered);
// 'over': what they are summed over
static void psStreamLine(int const verboseLevel, std::string const &over, Real const maxStreams, size_t const multi, size_t const covered, size_t const ncell)
{
    MESSAGE::Message message( covered < ncell ? MESSAGE::brief( verboseLevel ) : verboseLevel );
    message << "\n" << MESSAGE::cCyan() << "PS-DTFE: aggregate over " << over
            << " -- max streams " << maxStreams
            << ", multi-stream grid points " << multi
            << " (" << (100.*multi/ncell) << "\%), grid coverage "
            << covered << "/" << ncell
            << " (" << (100.*covered/ncell) << "\%)" << MESSAGE::cReset()
            << ( covered < ncell ?
                 "  -- uncovered cells may indicate insufficient padding, a grid finer than the tessellation, or legitimate empty/expanding regions" : "" )
            << "\n" << MESSAGE::Flush;
}

// Reports the coverage and multi-stream statistics of the summed grid over all partitions.
static void psAggregateReport(Quantities *uQuantities, Quantities *aQuantities, int &totalPartitions,
                              int const verboseLevel)
{
    // aggregate coverage / stream statistics over all partitions from the summed grid
    // (per-partition figures were suppressed as misleading); prefer the unaveraged
    // stream_count, falling back to the averaged one if only '_a' fields exist
    std::vector<Real> const *sc = nullptr;
    if      ( not uQuantities->stream_count.empty() ) sc = &uQuantities->stream_count;
    else if ( not aQuantities->stream_count.empty() ) sc = &aQuantities->stream_count;
    if ( sc != nullptr )
    {
        size_t const ncell = sc->size();
        size_t covered = 0, multi = 0;
        Real maxStreams = Real(0.);
        #pragma omp parallel for reduction(+:covered,multi) reduction(max:maxStreams) schedule(static)
        for (size_t i = 0; i < ncell; ++i)
        {
            Real const v = (*sc)[i];
            if (v > Real(0.)) ++covered;
            // multiplicity is a float sum under every deposit -- single-stream cells land
            // on 1.0 +/- eps, so a bare 'v > 1' counts float noise as multi-stream.
            // See PS_STREAM_TOL in quantities.h.
            if (v > Real(1.) + PS_STREAM_TOL) ++multi;
            if (v > maxStreams) maxStreams = v;
        }
        psStreamLine( verboseLevel, std::to_string( totalPartitions ) + " partitions", maxStreams, multi, covered, ncell );
    }
}

// PS-DTFE --partition: the Lagrangian partitions deposited, merged in order, normalized, reported.
static void psPartitionedRun(DTFE_State &state, vector<Sample_point> &samples, User_options &userOptions,
                             Quantities *uQuantities, Quantities *aQuantities, Box &lagBoxGlobal,
                             bool &hasLagrangianPeriodicCopies)
{
    int totalPartitions = 1;
    for (int d=0; d<NO_DIM; ++d)
        totalPartitions *= state.options.partition[d];
    MESSAGE::Message message( userOptions.verboseLevel );
    message << "\n" << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset()
            << " Lagrangian-space partitioning with " << MESSAGE::cMagenta() << totalPartitions
            << " partitions [" << MESSAGE::printElements( userOptions.partition, "," ) << "]"
            << MESSAGE::cReset() << ".\n" << MESSAGE::Flush;

    // the partition geometry (bounding box, lengths, padding), shared with the composite server
    PSPartitionPlan plan;
    plan.init( state, lagBoxGlobal, hasLagrangianPeriodicCopies, message );

    // LAMINA_MASS_AUDIT=1: the input mass (the global array holds the originals only here; it is freed
    // before the merge is normalized) and fresh run totals (ps_mass_audit.h)
    double auditInputMass = 0.;
    // the particles on disk (ps_particle_store.h): the partitions' predicted costs from its sample, then the split
    std::vector<double> storeCost;
    auto splitStore = [&]()
    {
        PSParticleStore *const store = state.options.psParticleStore.get();
        if ( store == nullptr ) return;
        auditInputMass = store->totalMass;
        storeCost = psPartitionCosts( store->sample, plan, state.options );
        std::vector<Real> lo[NO_DIM], hi[NO_DIM];   // each axis's slabs: a partition's padded box is their product
        int stride = totalPartitions;
        for (int d=0; d<NO_DIM; ++d)
        {
            stride /= int( plan.grid[d] );
            for (int i=0; i<int( plan.grid[d] ); ++i)
            {
                Box lagRegion, lagPadded;
                plan.regions( i*stride, lagRegion, lagPadded );
                lo[d].push_back( lagPadded[2*d] );
                hi[d].push_back( lagPadded[2*d+1] );
            }
        }
        store->split( lo, hi, plan.eulerLen );
        for (int i=0; i<2*NO_DIM; ++i) plan.lagExtent[i] = store->lagExtent[i];
        plan.lagExtentKnown = true;
    };
    splitStore();
    if ( PSMassAudit::on() )
    {
        for (Particle_data &p : state.particles) auditInputMass += double( p.weight() );
        std::lock_guard<std::mutex> lock( PSMassAudit::mutex );
        PSMassAudit::totals[0] = PSMassAudit::totals[1] = PSMassAudit::Totals();
    }

    // Eulerian region/padding for the full box (needed by DTFE_interpolation; also part of every
    // partition's tessellation-cache identity, so it is set before the composite server too)
    if ( not userOptions.regionOn and not (userOptions.partitionOn and userOptions.partNo>=0) )
    {
        state.options.region = state.options.boxCoordinates;
        state.options.paddedBox = state.options.region;
        state.options.paddedBox.addPadding( state.options.paddingLength );
    }

    // a partition's options: its ownership region and the partition-path switches. They are part of
    // its tessellation-cache identity, so the composite server, the --grid-window skip and the batch
    // loop must form them identically -- hence one definition
    auto partitionOptions = [&](Box const &lagRegion) -> User_options
    {
        User_options o = state.options;
        o.lagrangianRegion = lagRegion;    // for cell ownership check
        o.psSuppressGridStats = true;      // per-partition stats misleading; aggregate printed after the loop
        o.psDeferNormalization = true;     // keep fields as moments; normalize once after summing
        o.psUseSubgrid = true;             // store only this partition's Eulerian bounding box
        return o;
    };

    // '--serve --partition': a composite server of the partition tessellations instead of grids
    if ( state.options.psServe )
        psServeComposite( state, userOptions, plan, partitionOptions );   // never returns

    double const peakBeforeGrids = runProgressPeak();
    psReserveGrids( state, uQuantities, aQuantities );
    runProgressNoteStartPeak( peakBeforeGrids );   // the SUMMARY's attribution: the full grids' sizing (run_progress.h)

    // periodic=true here only drives grid-level index wrapping; data periodicity comes
    // from the Lagrangian copies and Eulerian unwrapping

    // each thread builds, interpolates, and accumulates its own triangulation into the
    // shared grids inside a critical section; peak memory ~ (concurrent partitions) x full grid

    // cap concurrent partition triangulations (the dominant memory cost); --max-concurrent trades cores for RAM, 0 = all threads
    int psConcurrency = totalPartitions;
    if ( userOptions.maxConcurrent > 0 and userOptions.maxConcurrent < psConcurrency )
        psConcurrency = userOptions.maxConcurrent;
#ifdef OPEN_MP
    // never more than the threads, like the serve paths and DTFE_parallel: '--max-concurrent 0' with a
    // hand-set '--partition 5 5 5' would start all 125 partitions at once, with no memory gate
    psConcurrency = std::min( psConcurrency, dtfeOmpMax() );
#endif
    if ( psConcurrency < 1 ) psConcurrency = 1;
    /* DYNAMIC CONCURRENCY. The plan's concurrency is a prediction, and a cautious one can leave budget unused. When the tuner chose it,
       the loop starts up to one thread per core, and the memory gate (auto_tune.h) admits a partition beyond the plan's mc only while
       the live free memory, less the headroom and what the run has still to allocate, holds what it adds and the footprint stays in the
       budget. The ordered merge sums in index order, so outputs do not depend on it in the single build (integer words); the double build
       keeps the plan's. Not for a user's --max-concurrent, the speed split (no gate), or a start with no spare memory; never past psInFlightCap. */
    int const psFloor = psConcurrency;   // the plan's mc
    bool dynamicConc = false;
    char const *dynamicWhyNot = nullptr;
    double dynStartFree = -1., dynStartOwn = -1.;
#ifdef OPEN_MP
    if ( userOptions.psDynamicConcurrency and state.options.psPartitionBytes > 0. and not state.options.psSpeedSplit )
    {
        bool const orderFree = std::is_same<Real, float>::value and not Env::flag( "LAMINA_MASS_AUDIT" );
        int const capShare = state.options.psInFlightCap;   // the lane share's limit (0: none)
        int const most = std::min( totalPartitions, capShare > 0 ? std::min( capShare, dtfeOmpMax() ) : dtfeOmpMax() );
        // one more than the plan's: each its own lane, and what one partition at a time holds once (psOnceBytes: the GPU
        // snapshot and the lane share's laneOnce; 0 on the CPU, where every partition books psPartitionBytes in full)
        double const once = std::min( state.options.psOnceBytes, state.options.psPartitionBytes );
        double const need = double( psFloor + 1 ) * ( state.options.psPartitionBytes - once ) + once;
        double const reserve = state.options.psReserveEnd + state.options.psReserveFirstMerge;
        // (the particle store's table of initial positions goes before the loop starts)
        double const passing = state.options.psParticleStore ? state.options.psParticleStore->tableBytes : 0.;
        dynStartFree = autoTuneSystemFree();
        dynStartOwn = autoTuneOwnFootprint();
        if ( dynStartFree >= 0. ) dynStartFree += passing;
        if ( dynStartOwn >= 0. ) dynStartOwn = std::max( 0., dynStartOwn - passing );
        bool const room = dynStartFree >= 0. and dynStartOwn >= 0.
                          and dynStartFree - kAutoTuneHeadroom - reserve >= need
                          and ( state.options.psBudgetBytes <= 0.
                                or dynStartOwn + need + reserve <= state.options.psBudgetBytes );
        if ( Env::flag( "LAMINA_AUTO_TUNE_DEBUG" ) )   // the start check's terms (tests/run_mode_check.sh reads them)
            std::fprintf( stderr, "AUTO-TUNE-DEBUG PS dynamic start: partition %.0f B, once %.0f B, reserve %.0f B, "
                          "free %.3f GB, own %.3f GB, budget %.3f GB\n", state.options.psPartitionBytes, once, reserve,
                          dynStartFree/gb::kMemory, dynStartOwn/gb::kMemory, state.options.psBudgetBytes/gb::kMemory );
        if ( not orderFree ) dynamicWhyNot = "the double build's sums or LAMINA_MASS_AUDIT's per-thread tallies would follow the count";
        else if ( most <= psFloor )
            dynamicWhyNot = ( capShare > 0 and capShare < std::min( totalPartitions, dtfeOmpMax() ) )
                            ? "the memory model's lane share holds for no more partitions in flight than the plan's"
                            : "the plan already runs one partition per core or partition";
        else if ( not room ) dynamicWhyNot = "the free memory or the budget at the start holds no partition beyond it";
        else
        {
            dynamicConc = true;
            psConcurrency = most;
        }
    }
#endif
    message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << " building up to "
            << MESSAGE::cMagenta() << psConcurrency << MESSAGE::cReset() << " partition triangulation(s) concurrently";
    if ( dynamicConc )
        message << " (dynamic: at least the plan's " << psFloor << ", more while the free memory and the budget hold "
                << "them; '--max-concurrent' sets a fixed number)";
    else if ( dynamicWhyNot != nullptr )
        message << " (the plan's; dynamic concurrency not started: " << dynamicWhyNot << ")";
    else if ( userOptions.maxConcurrent > 0 and not userOptions.psDynamicConcurrency )
        message << " (--max-concurrent)";
    message << ".\n" << MESSAGE::Flush;

    // --grid-window: a partition whose occupancy map (beside its cached tessellation: written by a
    // composite server or an earlier batch run) has no bucket in the window deposits nothing
    // there -- skip it whole: no particle selection, no tessellation load or build. A partition
    // without a usable map is processed (and leaves its map for the next run).
    std::vector<char> skipPartition( size_t(totalPartitions), 0 );
    int nSkipped = 0;
    psWindowSkips( state, plan, partitionOptions, totalPartitions, message, skipPartition, nSkipped );
    bool const storeBefore = state.options.psParticleStore != nullptr;
    psReadDeferredParticles( state, userOptions, plan, partitionOptions, totalPartitions, message, skipPartition );
    if ( not storeBefore ) splitStore();   // (opened only now)
    // LAMINA_CACHED_PARTITION_GB=X: a --grid-window run whose every partition comes from the tessellation cache (the
    // snapshot not read) books at most X GB per partition in flight in the memory gate and the staged merge, instead of
    // the tuner's lane, which is a BUILD's. On TNG100-3-Dark 2048^3 32-slice windows the gate booked 24.3 GB a partition
    // and so ran one at a time, while three in flight took 30 GB of footprint in all (lamina stack sets it for its
    // exact stacks). A run that builds or reads anything keeps the tuner's booking, and so does one it books lower.
    if ( state.options.psParticlesDeferred and not state.options.psParticleStore and state.options.psPartitionBytes > 0. )
        if ( double const cap = Env::real( "LAMINA_CACHED_PARTITION_GB", 0. ) * gb::kMemory; cap > 0. and cap < state.options.psPartitionBytes )
        {
            message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << " memory gate: " << cap / gb::kMemory
                    << " GB per cached partition in flight (LAMINA_CACHED_PARTITION_GB), not the tuner's "
                    << std::round( 100. * state.options.psPartitionBytes / gb::kMemory ) / 100. << " GB, which is a build's.\n" << MESSAGE::Flush;
            state.options.psPartitionBytes = cap;
        }

    // The checkpoint of the merged grids and '--resume' (partition_checkpoint.h beginLoop / afterMerge / reportWrites,
    // which the standard loop of dtfe/std_partitioned_run.cc runs too). On resume the checkpoint's grids are loaded
    // into the pre-sized accumulators and its merged partitions are skipped like a --grid-window skip (no particles, no
    // tessellation, still a turn in the ordered merge).
    PartitionCheckpoint::Checkpointer &checkpoint = PartitionCheckpoint::state();
    PartitionCheckpoint::beginLoop( state.options, totalPartitions, *uQuantities, *aQuantities, psPointEvalActive(),
                                    userOptions.verboseLevel );
    if ( checkpoint.resumed )
        for (int pi=0; pi<totalPartitions; ++pi)
            if ( checkpoint.merged[size_t(pi)] and not skipPartition[size_t(pi)] ) { skipPartition[size_t(pi)] = 1; ++nSkipped; }
    // '--flat-mesh': the meshes leave the room of the run's own files on their disk, its outputs and a checkpoint (the second pass
    // of '--interlace' has no cache folder and keeps none)
    bool const keepsMeshes = state.options.psServeFlat and not state.options.tessellationCacheDir.empty();
    if ( keepsMeshes )
    {
        double own = 0.;
        for (OutputPlanFile const &f : outputPlan( userOptions )) own += double( f.bytes );
        if ( checkpoint.on ) own += 2. * ( PSMergeStaging::subgridBytes( *uQuantities ) + PSMergeStaging::subgridBytes( *aQuantities ) );
        psFlatMeshReserve( outputStageDirOf( userOptions.outputFilename ), own );
    }
    // the particle store: the partitions to compute whose tessellation is not cached, written in the order of the loop
    if ( PSParticleStore *const store = state.options.psParticleStore.get() )
    {
        std::vector<int> load;
#if NO_DIM==3
        bool const ownDelaunay = psFlatWanted( state.options );     // (it asks no cached tessellation)
#else
        bool const ownDelaunay = false;
#endif
        for (int pi=0; pi<totalPartitions; ++pi)
        {
            if ( skipPartition[size_t(pi)] ) continue;
            Box lagRegion, lagPadded;
            plan.regions( pi, lagRegion, lagPadded );
            if ( state.options.tessellationCacheDir.empty() or ownDelaunay
                 or not psTessellationCached( partitionOptions( lagRegion ) ) ) load.push_back( pi );
        }
        // what else goes to disk: under '--scratch-dir' the full grids not there yet (some are made by the first merge) or not
        // written, and those of the partitions in flight; a checkpoint, with the sample points' records, and the outputs after
        // it (partition_checkpoint.h ROOM)
        std::vector<PSParticleStore::Claim> claims;
        if ( double const live = double( ScratchAlloc::scratchLiveBytes() ); not state.options.scratchDir.empty() and live > 0. )
        {
            double const unwritten = double( ScratchAlloc::scratchUnwrittenBytes() );
            claims.push_back( { state.options.scratchDir, std::max( unwritten, state.options.psFullGrids - live + unwritten ) + state.options.psScratchLanes, true } );
        }
        if ( checkpoint.on )
        {
            double const grids = std::max( state.options.psLoopGrids, PSMergeStaging::subgridBytes( *uQuantities ) + PSMergeStaging::subgridBytes( *aQuantities ) );
            claims.push_back( { outputStageDirOf( checkpoint.dir ), 2. * ( grids + state.options.psReserveRecords ) + 2.e9, false } );
        }
        if ( keepsMeshes )                          // (the flat meshes, about 300 bytes a particle)
            claims.push_back( { state.options.tessellationCacheDir, 300. * double( store->N ), false } );
        if ( not store->begin( load, claims, userOptions.verboseLevel ) )
        {
            MESSAGE::Warning warning( userOptions.verboseLevel );
            if ( store->capped ) warning << store->refusal;
            else warning << "No folder " << ( store->refusal.empty() ? "has room for" : "takes" ) << " the particle store beside the run's other files"
                         << ( store->refusal.empty() ? "" : " (" + store->refusal + ")" );
            warning << ". The particles are read into memory after all: expect swapping. "
                    << ( store->capped ? "A larger setting keeps them on disk." : "'--particle-store DIR' names another folder." ) << MESSAGE::EndWarning;
            psReadLate( userOptions, state.particles );
            if ( store->numbered )
                for (size_t i=0; i<state.particles.size(); ++i) state.particles[i].particleID() = uint64_t( i ) + 1;
            psUnwrapEulerian( state.particles, state.options, dtfeOmpMax() );
            state.options.psParticlesDeferred = userOptions.psParticlesDeferred = false;
            state.options.psParticleStore.reset();
            userOptions.psParticleStore.reset();
        }
    }
    // progress + ETA; updated only under mergeMutex (dtfe/ps_partition_loop.cc) so it is race-free. The ETA weights
    // each partition by a predicted cost instead of counting partitions: the deposit time per partition is heavy-tailed
    // and the costly cluster partitions sit together in index order, so elapsed x remaining/done can be far off.
    PSProgress progress;
    progress.toProcess = std::max( 1, totalPartitions - nSkipped );
    progress.loopStart = std::chrono::steady_clock::now();
    progress.partCost = storeCost.empty() ? psPartitionCosts( state.particles, plan, state.options ) : storeCost;
    for (int pi=0; pi<totalPartitions; ++pi)
        if ( not skipPartition[size_t(pi)] ) progress.costTotal += progress.partCost[size_t(pi)];
    runProgressPhase( "partitions", 0, progress.toProcess );
    // THE ORDERED MERGE (default of every split): the full grids receive partition 0, 1, 2 ..., exactly the adds of a '--max-concurrent 1'
    // run, byte-identical; '--ps-merge completion-order' adds as they finish (the last bits vary). STAGING: a partition finishing before
    // its turn parks its sub-grids, in RAM while the free memory less 4 GB holds it (LAMINA_MERGE_STAGE_GB=X caps it; 0 = never park), else
    // SPILLED to an unlinked file (ps_merge_spill.h; --scratch-dir, else $TMPDIR, while the volume keeps 2 GB free), else it waits holding
    // its thread; the turn's partition merges every staged one after it, in index order. LAMINA_MERGE_SPILL=0 switches the spill off, =1 spills all.
    PSMergeStaging merge( state.options, psConcurrency );
    if ( dynamicConc ) merge.parkFloor = psFloor;   // (parkWhere: the partitions beyond the plan's shrink its RAM room)
    // test hook: LAMINA_TEST_DELAY_PARTITION=i:s holds partition i for s seconds before its merge, so the partitions
    // after it finish first and the staging is certain to happen (tests/ps_runtime_check.sh R7)
    int delayPartition = -1;
    double delaySeconds = 0.;
    if ( char const *hook = Env::value( "LAMINA_TEST_DELAY_PARTITION" ) )
        if ( std::sscanf( hook, "%d:%lf", &delayPartition, &delaySeconds ) != 2 ) delayPartition = -1;
    PSLoopCtx loop{ state, userOptions, uQuantities, aQuantities, message, totalPartitions, plan, psConcurrency,
                    skipPartition, progress, merge };
    psReportMergeMode( loop );

    // (dynamic concurrency: the core pool and the teams count the partitions in flight, dtfePartitionsInFlight, which
    // the gate keeps; this plan stays the loop's threads, the parallel insert's share)
    ConcurrentTriangulationPlan triangulationPlan( psConcurrency, totalPartitions );
    psGpuFallbacksTaken( true );   // counted from here; reported once after the loop
    {   // ... and the face walks beside the GPU deposit (the default, ps_interpolation.cc PSEarlyFaceWalk)
        long long kept, discarded;
        double walkSec, waitSec;
        psFaceWalksEarlyTaken( kept, discarded, walkSec, waitSec, true );
    }
    // a partition starts only when the machine has the memory for it (or nothing else is in flight);
    // under the ordered merge it waits only behind lower-numbered partitions (auto_tune.h)
    // (in completion order orderedMerge is false -- no partition waits for its turn, so the gate
    // needs no ordered mode: it waits while any partition is in flight, which the dynamic schedule makes the same
    // set, every one in flight being lower-numbered)
    // (index order with the particle store too: a round of it waits for the partitions of the one before)
    PartitionMemoryGate memoryGate( psConcurrency > 1 ? state.options.psPartitionBytes : 0.,
                                    merge.orderedMerge or state.options.psParticleStore != nullptr );
    if ( dynamicConc )
    {
        memoryGate.dynamic = true;
        memoryGate.floor = psFloor;
        memoryGate.once = std::min( state.options.psOnceBytes, state.options.psPartitionBytes );
        memoryGate.total = std::max( 1, progress.toProcess );
        memoryGate.reserveEnd = state.options.psReserveEnd;
        memoryGate.reserveRecords = state.options.psReserveRecords;
        memoryGate.reserveFirstMerge = state.options.psReserveFirstMerge;
        memoryGate.budget = state.options.psBudgetBytes;
        memoryGate.startFree = dynStartFree;
        memoryGate.startOwn = dynStartOwn;
        memoryGate.footprint = &autoTuneOwnFootprint;
        memoryGate.live = &dtfePartitionsInFlight;
        dtfePartitionsInFlight.store( 1, std::memory_order_relaxed );
    }

    // One partition's work, in two stages: PREPARE (select its particles; with 'build', also its tessellation and vertex densities) and
    // DEPOSIT (the grid passes, then the merge); the look-ahead prepares k+1 while k deposits. THE GPU SHARE ('--gpu-share', psResolveGpuShare)
    // = the per mille of a GPU run's exact deposits on the GPU (1000 all), the others on the CPU at the same time: a rule of the index alone,
    // never of timing or skips, so a rerun or resume deposits every partition on the same device (a CPU partition takes the GPU fallback's path,
    // same fixed-point units). A resolved share below 1000 is in the checkpoint key (settingsKey): a resume with another is refused.
    // '--gpu-share list:...' (psGpuListSet) names the GPU's partitions instead; '--gpu-share live' (psGpuLive) has no rule: the deposit
    // takes the GPU while fewer than LAMINA_GPU_SLOTS partitions are on it (gpuLiveTake below), so the timing decides.
    long const psGpuShare = state.options.psGpuShareMille;
    bool const gpuLive = state.options.psGpuLive, gpuListed = state.options.psGpuListSet;
    std::vector<char> gpuListed_( size_t( totalPartitions ), 0 );
    for (int const i : state.options.psGpuList)
        if ( i >= 0 and i < totalPartitions ) gpuListed_[size_t(i)] = 1;
    auto depositsOnCpu = [&](int const pi) -> bool
    {
        if ( gpuListed ) return gpuListed_[size_t(pi)] == 0;
        return ( long(pi) + 1 ) * psGpuShare / 1000 == long(pi) * psGpuShare / 1000;
    };
    // the live split: the GPU's slots, the partitions on it now; and every split's record (the run log's 'partition deposit seconds')
    int const gpuSlots = int( std::max( 1L, Env::integer( "LAMINA_GPU_SLOTS", 2 ) ) );
    std::mutex gpuLiveMutex;
    int gpuLiveBusy = 0;
    std::vector<signed char> partDevice( size_t( totalPartitions ), -1 );   // 1 the GPU, 0 the CPU, -1 no deposit
    std::vector<double> partSec( size_t( totalPartitions ), 0. );
    std::vector<size_t> partTets( size_t( totalPartitions ), 0 );   // --grid-window: its tets in the window (psWindowTetsTaken)
    bool const windowRun = state.options.psWindowOn;
    // --grid-window: each partition's sub-grid is the part of the window its occupancy map reaches (psOccupancyWindowCrop: the
    // same bytes, less to allocate, deposit into, normalize and merge); LAMINA_TEST_NO_WINDOW_CROP=1 keeps the whole window,
    // the tests' reference
    bool const windowCrop = windowRun and Env::integer( "LAMINA_TEST_NO_WINDOW_CROP", 0 ) == 0;
    std::vector<double> partCropShare( size_t( totalPartitions ), -1. );   // its sub-grid's cells / the window's (-1 no deposit)
    std::vector<char> partCropLate( size_t( totalPartitions ), 0 );        // ... cropped by the map its tessellation made
                                                                           // (2: to one cell, reaching none of the window)
    bool splitReport = false;   // a GPU exact run whose partitions may deposit on both
#if defined(PS_GPU) && NO_DIM==3   // (a build without the GPU deposit has no partition on the GPU to report)
    if ( state.options.psUseMetal and state.options.psExactDeposit )
    {
        splitReport = psGpuShare < 1000 or gpuLive or gpuListed;
        if ( gpuLive )
            message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << " GPU split live ("
                    << state.options.psGpuShareSource << "): a partition deposits on the GPU while fewer than " << gpuSlots
                    << " are on it (LAMINA_GPU_SLOTS), else on the CPU with r3d clipping; the split follows the timing, so a "
                    << "rerun's grids differ at float rounding (the split is logged at the end as a 'list:' value that "
                    << "replays it).\n" << MESSAGE::Flush;
        else if ( psGpuShare < 1000 or gpuListed )
        {
            int onGpu = 0, toDeposit = 0;   // (outside the grid window or restored from a checkpoint = no deposit)
            for (int pi = 0; pi < totalPartitions; ++pi)
            {
                if ( skipPartition[size_t(pi)] ) continue;
                ++toDeposit;
                onGpu += depositsOnCpu( pi ) ? 0 : 1;
            }
            message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << " GPU "
                    << ( gpuListed ? std::string( "split listed" ) : "share " + psGpuShareFraction( psGpuShare ) )
                    << " (" << state.options.psGpuShareSource << "): " << onGpu
                    << " of the " << toDeposit << " partitions to deposit do so on the GPU, the other "
                    << toDeposit - onGpu << " on the CPU with r3d clipping (a mixed run's grids differ from an all-GPU "
                    << "run's at float rounding).\n" << MESSAGE::Flush;
        }
        else
            message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << " GPU share 1 ("
                    << state.options.psGpuShareSource << "): every partition deposits on the GPU.\n" << MESSAGE::Flush;
    }
#endif

#if NO_DIM==3
    // the partitions without CGAL's structures (ps_flat_partition.h), where the run's every sum allows it
    double const flatSpacing = psLagMeanSpacing( Real(1.), state.options.psParticleStore ? double( state.options.psParticleStore->N )
                                                           : double( state.particles.size() ), plan.eulerLen );
    bool const flatRun = plan.periodicCopies and flatSpacing > 0. and psFlatWanted( state.options );
    PSLagrangianBins flatBins;
    std::mutex flatMutex;                      // (what the partitions tell: below)
    double flatVolume = 0.;
    int nFlat = 0, nFlatTries = 0, nFlatRefused = 0;
    std::string flatRefusal;
    if ( flatRun and not state.options.psParticleStore )
    {
        auto const t0 = std::chrono::steady_clock::now();
#ifdef OPEN_MP
        flatBins.build( state.particles, plan, dtfeOmpMax() );
#else
        flatBins.build( state.particles, plan, 1 );
#endif
        if ( userOptions.verboseLevel >= 3 )
            message << "PS-DTFE: the particles binned by Lagrangian position in "
                    << std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count() << " s.\n" << MESSAGE::Flush;
    }
    // a prepared flat partition's tessellation; where that path does not take it, its particles as for CGAL's. With '--flat-mesh'
    // its flat mesh too, unless the cache has it: written here, before the deposit has any grids, so that the lane holds no
    // more than the build did
    auto flatBuild = [&](int const pi, PSPrepared &P)
    {
        bool const keep = psKeepsFlatMesh( P.opt ) and not psFlatMeshPresent( P.opt ), points = psPointEvalActive();
        double keepSec = 0.;
        PSParticleStore *const store = state.options.psParticleStore.get();
        std::string why;
        int tries = 0;
        if ( store != nullptr )
        {
            PSLagrangianBins bins;
            bins.build( P.mine, plan, 1, store->N );
            if ( bins.on ) P.opt.psFlat = psFlatPartition( P.mine, bins, plan, pi, flatSpacing, P.opt, why, tries, keep or points );
            else why = "no particles";
        }
        else P.opt.psFlat = psFlatPartition( state.particles, flatBins, plan, pi, flatSpacing, P.opt, why, tries, keep or points );
        if ( points and P.opt.psFlat )             // '--sample-points': from its tetrahedra, before the deposit has any grids
        {
            psPointEvalSetPartition( pi );         // (the checkpoint keeps the records by partition)
            if ( not psPointEvalFlat( *P.opt.psFlat, P.opt, why ) ) P.opt.psFlat.reset();
            else if ( not keep ) P.opt.psFlat->forgetKept();
            psPointEvalSetPartition( -1 );
        }
        if ( not P.opt.psFlat )
        {
            Box lagRegion, lagPadded;
            plan.regions( pi, lagRegion, lagPadded );
            findParticlesInBoxLagrangianPeriodic( store != nullptr ? P.mine : state.particles, &P.part, lagPadded, plan.eulerLen,
                                                  plan.periodicCopies, 0, plan.selectionExtent(), store != nullptr ? store->N : 0 );
            P.emptyPartition = P.part.empty();
        }
        vector<Particle_data>().swap( P.mine );
        if ( keep and P.opt.psFlat )
        {
            auto const t0 = std::chrono::steady_clock::now();
            std::string unwritten;
            psWriteFlatPartition( *P.opt.psFlat, P.opt, unwritten );   // (what was not written is told after the loop)
            P.opt.psFlat->forgetKept();
            keepSec = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
        }
        if ( Env::integer( "LAMINA_CPU_PROFILE", 0 ) != 0 and P.opt.psFlat )
        {
            PSFlatPartition const &F = *P.opt.psFlat;
            std::fprintf( stderr, "PS-DTFE flat partition %d: %zu points (%d tries), %zu cells, %zu tets kept, %zu asked of the filter, %zu + %zu left; "
                          "select %.2f s, tessellate %.2f s, cells %.2f s (%.2f + %.2f), flat mesh %.2f s\n", pi, F.n, tries, F.cells, F.mesh.tets(), F.nExact, F.nLeftFlat,
                          F.nLeftWrapped, F.selectSec, F.delaunaySec, F.cellSec, F.ownSec, F.filterSec, keepSec );
        }
        std::lock_guard<std::mutex> lock( flatMutex );
        nFlatTries += tries;
        if ( P.opt.psFlat ) { ++nFlat; flatVolume += P.opt.psFlat->lagVolume; }
        else { ++nFlatRefused; if ( flatRefusal.empty() ) flatRefusal = why; }
    };
#endif

    auto prepare = [&](int const pi, bool const build, PSPrepared &P)
    {
        auto const t0 = std::chrono::steady_clock::now();
        // unpadded Lagrangian region for this partition (ownership) and the padded selection box
        Box lagRegion, lagPadded;
        plan.regions( pi, lagRegion, lagPadded );

        // select particles by Lagrangian position; when periodic, this partition's images
        // are generated on the fly so the global array stays originals-only
        P.skipped = skipPartition[size_t(pi)] != 0;   // --grid-window: never reaches the window
        // a partition whose cached tessellation matches its descriptor is loaded, not built: its
        // particles are never needed, so their selection (a scan of every particle, plus a copy of the
        // padded share) is skipped -- the load must then succeed (psCacheOnly)
        P.opt = partitionOptions( lagRegion );
        if ( windowCrop and not P.skipped )
        {
            double share = 1.;
            if ( psOccupancyWindowCrop( P.opt, state.options ) )
                for (int d = 0; d < NO_DIM; ++d)
                    share *= double( P.opt.psWindowCropDims[d] ) / double( state.options.psWindowDims[d] );
            partCropShare[size_t(pi)] = share;
        }
        if ( P.opt.psUseMetal and not gpuLive and depositsOnCpu( pi ) ) P.opt.psUseMetal = false;   // (--gpu-share, above; live: the deposit)
        P.cacheOnly = not P.skipped and not state.options.tessellationCacheDir.empty()
                      and psTessellationCached( P.opt );
#if NO_DIM==3
        if ( flatRun ) P.cacheOnly = false;            // (its plan books no CGAL tessellation, a cached one's neither)
#endif
        PSParticleStore *const store = state.options.psParticleStore.get();
        if ( not P.skipped and not P.cacheOnly and state.options.psParticlesDeferred and store == nullptr )
            throwError( "internal: a partition needs its particles, but they were not read (the globals record path)." );
        if ( store != nullptr and not P.skipped )
        {   // its own particles from the disk, then the same selection on them (cached since the store was written: not needed)
            std::vector<Particle_data> mine;
            store->load( pi, P.cacheOnly ? nullptr : &mine );
#if NO_DIM==3
            if ( flatRun and not P.cacheOnly )
            {
                psUnwrapEulerian( mine, state.options );
                P.flat = true;
                P.mine.swap( mine );
            }
            else
#endif
            if ( not P.cacheOnly )
            {
                psUnwrapEulerian( mine, state.options );
                findParticlesInBoxLagrangianPeriodic( mine, &P.part, lagPadded, plan.eulerLen, plan.periodicCopies, 0,
                                                      plan.selectionExtent(), store->N );
            }
        }
#if NO_DIM==3
        else if ( flatRun and not P.skipped and not P.cacheOnly and flatBins.on ) P.flat = true;
#endif
        else if ( not P.skipped and not P.cacheOnly )
            findParticlesInBoxLagrangianPeriodic( state.particles, &P.part, lagPadded,
                                                  plan.eulerLen, plan.periodicCopies, 0, plan.selectionExtent() );
        // an empty (or skipped) partition builds nothing but still takes its turn in the ordered merge
        P.emptyPartition = P.skipped or ( not P.cacheOnly and not P.flat and P.part.empty() );
        P.opt.psCacheOnly = P.cacheOnly;
#if NO_DIM==3
        if ( build and P.flat )
        {
            P.opt.verboseLevel = 0;
            flatBuild( pi, P );
            P.flat = false;
        }
#endif
        if ( build and not P.emptyPartition and not P.opt.psFlat )
        {
            P.opt.verboseLevel = 0;   // the look-ahead thread is silent; the progress line reports it
            P.pre = psPrebuildTessellation( &P.part, P.opt );
        }
        P.seconds = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
    };
    auto deposit = [&](int const pi, PSPrepared &P, int const verbose)
    {
        Quantities temp_uQuantities, temp_aQuantities;
#if NO_DIM==3
        if ( P.flat )
        {
            P.opt.verboseLevel = verbose;
            flatBuild( pi, P );
        }
#endif
        if ( not P.emptyPartition )
        {
            // per-partition options use the full Eulerian grid; only the master thread logs
            P.opt.verboseLevel = verbose;
            PSMassAudit::partition = pi;   // names the audit lines (this thread runs the passes)
            psPointEvalSetPartition( pi ); // tags the '--sample-points' records (the checkpoint saves them per partition)
#if NO_DIM==3
            psCellStreams::partition() = pi;   // ... and the '--ps-cell-streams' ones
#endif
            // --gpu-share live: the GPU if a slot is free, else the CPU; the slot is given back when the passes are done
            // (before the merge), also when they throw
            struct SlotRelease
            {
                std::mutex *m = nullptr; int *busy = nullptr;
                ~SlotRelease() { if ( m ) { std::lock_guard<std::mutex> lock( *m ); --*busy; } }
            } slot;
            if ( gpuLive and P.opt.psUseMetal )
            {
                std::lock_guard<std::mutex> lock( gpuLiveMutex );
                if ( gpuLiveBusy < gpuSlots ) { ++gpuLiveBusy; slot.m = &gpuLiveMutex; slot.busy = &gpuLiveBusy; }
                else P.opt.psUseMetal = false;
            }
            auto const tDeposit0 = std::chrono::steady_clock::now();
            psWindowTetsTaken( true );   // (this thread's count: the partition's passes run on it)
            if ( P.pre )
                psInterpolatePrebuilt( P.pre, samples, P.opt, &temp_uQuantities, &temp_aQuantities );
            else   // PS-DTFE: DTFE_parallel calls serial interpolation directly (no nested OpenMP region)
                DTFE_parallel( &P.part, samples, P.opt, &temp_uQuantities, &temp_aQuantities );
            partSec[size_t(pi)] = std::chrono::duration<double>( std::chrono::steady_clock::now() - tDeposit0 ).count();
            if ( windowCrop and P.opt.psWindowCropOn and partCropShare[size_t(pi)] >= 1. )   // (cropped once built)
            {
                double share = 1.;
                for (int d = 0; d < NO_DIM; ++d)
                    share *= double( P.opt.psWindowCropDims[d] ) / double( state.options.psWindowDims[d] );
                partCropShare[size_t(pi)] = share;
                bool oneCell = true;   // (psOccupancyAfterBuild's crop of a partition that reaches no window cell)
                for (int d = 0; d < NO_DIM; ++d) oneCell = oneCell and P.opt.psWindowCropDims[d] == 1;
                partCropLate[size_t(pi)] = oneCell ? 2 : 1;
            }
            P.opt.psFlat.reset();
            partDevice[size_t(pi)] = P.opt.psUseMetal ? 1 : 0;
            partTets[size_t(pi)] = psWindowTetsTaken( true );
            // the partition's tessellation is gone (cleared after its last deposit, ps_interpolation.cc, or with
            // its owner here): the TBB allocator's kept blocks of it go back, so the next partition starts from the
            // live memory the auto-tuner books (triangulation.cpp)
            dtfeReleaseTessellationMemory();
            PSMassAudit::partition = -1;
            psPointEvalSetPartition( -1 );
#if NO_DIM==3
            psCellStreams::partitionDone( pi );
            psCellStreams::partition() = 0;
#endif
        }

        if ( pi == delayPartition and delaySeconds > 0. )   // the test hook above
            std::this_thread::sleep_for( std::chrono::duration<double>( delaySeconds ) );
        // accumulate into the shared grids: in partition order (the staged ordered merge above, the default),
        // or as they finish under '--ps-merge completion-order'
        psMergeInTurn( loop, pi, P, temp_uQuantities, temp_aQuantities );
    };

    psRunPartitionLoop( loop, memoryGate, prepare, deposit );
    // the split as it ran: the GPU's partitions as the '--gpu-share list:' value that replays it, and each partition's device
    // and deposit seconds (its passes, without the merge; a stack tool plans a split from them)
    if ( splitReport )
    {
        std::ostringstream list, secs;
        int nGpu = 0, nCpu = 0;
        double gpuSec = 0., cpuSec = 0.;
        for (int pi = 0; pi < totalPartitions; ++pi)
        {
            signed char const d = partDevice[size_t(pi)];
            if ( d < 0 ) continue;
            if ( d == 1 ) { list << ( nGpu ? "," : "" ) << pi; ++nGpu; gpuSec += partSec[size_t(pi)]; }
            else { ++nCpu; cpuSec += partSec[size_t(pi)]; }
            char b[64];
            std::snprintf( b, sizeof(b), "%s%d:%c%.2f", ( nGpu + nCpu > 1 ? " " : "" ), pi, d == 1 ? 'G' : 'C', partSec[size_t(pi)] );
            secs << b;
            if ( windowRun ) secs << ':' << partTets[size_t(pi)];
        }
        message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << " GPU split as run ("
                << ( gpuLive ? "live" : gpuListed ? "listed" : "share" ) << "): " << nGpu << " partition(s) on the GPU ("
                << std::round( gpuSec*10. )/10. << " s of deposits), " << nCpu << " on the CPU (" << std::round( cpuSec*10. )/10.
                << " s); '--gpu-share list:" << list.str() << "' replays it.\n"
                << "PS-DTFE: partition deposit seconds" << ( windowRun ? " (index:device seconds:window tets)" : " (index:device seconds)" )
                << ": " << secs.str() << "\n" << MESSAGE::Flush;
    }
    if ( windowRun )
    {
        int const nEmpty = psEmptyWindowPassesTaken( true );
        if ( nEmpty > 0 )
            message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << " --grid-window: " << nEmpty
                    << " deposit pass(es) reached by none of their partition's tetrahedra made no grids.\n" << MESSAGE::Flush;
    }
    if ( windowCrop )
    {
        int nPart = 0, nCrop = 0, nLate = 0, nNone = 0;
        double sum = 0.;
        for (size_t pi = 0; pi < partCropShare.size(); ++pi)
        {
            double const c = partCropShare[pi];
            if ( c >= 0. ) { ++nPart; sum += c; if ( c < 1. ) ++nCrop; }
            nLate += partCropLate[pi] ? 1 : 0;
            nNone += partCropLate[pi] == 2 ? 1 : 0;
        }
        if ( nPart > 0 )
            message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << " --grid-window: " << nCrop << " of " << nPart
                    << " partitions cropped their grids to the part of the window their occupancy maps reach"
                    << ( nLate > 0 ? " (" + std::to_string( nLate ) + " by the map their tessellation made in this run"
                                     + ( nNone > 0 ? ", " + std::to_string( nNone ) + " of them reaching no window cell" : "" )
                                     + ")" : "" )
                    << "; " << std::round( 1000. * sum / nPart ) / 10. << "% of the window's cells per partition on average.\n"
                    << MESSAGE::Flush;
    }
    if ( dynamicConc )
    {
        dtfePartitionsInFlight.store( 0, std::memory_order_relaxed );
        int most = 0;
        {
            std::lock_guard<std::mutex> lock( memoryGate.m );
            most = memoryGate.maxInFlight;
        }
        message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << " dynamic concurrency: at most "
                << MESSAGE::cMagenta() << most << MESSAGE::cReset() << " partitions in flight at once "
                << "(the plan's " << psFloor << ").\n" << MESSAGE::Flush;
        // the SUMMARY's predicted-vs-measured line: the plan's prediction with the partitions that ran beyond it
        if ( most > psFloor and runProgressPredicted() > 0. )
            runProgressSetPredicted( runProgressPredicted() + double( most - psFloor )
                                     * ( state.options.psPartitionBytes - memoryGate.once ) );   // (once: in the plan's)
    }
    psReportLoopEnd( loop );
    if ( keepsMeshes )
    {   // what '--flat-mesh' left in the tessellation cache
        int written = 0, refused = 0;
        std::string why;
        psFlatMeshesWritten( written, refused, why, true );
        message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << " partitions kept as compact copies: " << written << " written, "
                << totalPartitions - nSkipped - written - refused << " there already, in '" << state.options.tessellationCacheDir << "'.\n"
                << MESSAGE::Flush;
        if ( refused > 0 )
        {
            MESSAGE::Warning warning( userOptions.verboseLevel );
            warning << refused << " of the " << totalPartitions << " partitions were not kept: " << why
                    << ". The grids are complete; Explore builds these partitions when it needs them." << MESSAGE::EndWarning;
        }
    }
#if NO_DIM==3
    if ( nFlat + nFlatRefused > 0 )
    {
        message << MESSAGE::cDim() << "  flat tessellations: " << nFlat << " partition(s), "
                << nFlatTries - nFlat - nFlatRefused << " padded again";
        if ( nFlatRefused > 0 ) message << "; " << nFlatRefused << " by CGAL (" << flatRefusal << ")";
        message << "\n" << MESSAGE::cReset() << MESSAGE::Flush;
        // every point of the Lagrangian period is one tetrahedron's of one partition: their volumes add up to it
        double period = 1.;
        bool whole = nFlat == totalPartitions;
        for (int d=0; d<NO_DIM; ++d) { period *= double( plan.eulerLen[d] ); whole = whole and plan.seamExact[d]; }
        if ( whole and not ( std::fabs( flatVolume / period - 1. ) < 1.e-9 ) )
            throwError( "PS-DTFE: the partitions' tetrahedra fill ", flatVolume / period, " of the Lagrangian volume instead of 1: the "
                        "tessellation is incomplete. LAMINA_FLAT_PARTITION=0 runs with CGAL's; please report this." );
    }
#endif

    // every partition copied its own particles (tempPart); the global array is not needed by
    // the normalization, post-processing or write phases -- free its memory now
    std::vector<Particle_data>().swap( state.particles );
    if ( state.options.psParticleStore ) state.options.psParticleStore->close();

    psNormalizeMoments( state, uQuantities, aQuantities, auditInputMass );

    psAggregateReport( uQuantities, aQuantities, totalPartitions, userOptions.verboseLevel );
}
