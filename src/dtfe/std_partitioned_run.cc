// Part of src/DTFE.cpp: included once, in order, by that file and compiled only as part of its object, never alone.
// Standard DTFE's partitioned run: the composite serve of '--serve --partition' (its own guard) and
// dtfePartitionedRun.

#if NO_DIM==3 && !defined(PHASE_SPACE)
// '--serve --partition', standard DTFE: every Eulerian partition to the composite server, which serves; no return.
static void dtfeServeComposite(DTFE_State &state, User_options &userOptions, int &totalPartitions)
{
    // the load-balancing split works on particle counts per grid cell; a server has no
    // grid of its own (2^3), so the split gets a private 64^3 one
    User_options splitOpt = state.options;
    for (int d=0; d<NO_DIM; ++d)
        splitOpt.gridSize[d] = std::max<size_t>( 64, state.options.partition[d] );
    std::vector< std::vector<size_t> > subgridList;
    std::vector< Box > subgridCoords;
    optimalPartitionSplit( state.particles, splitOpt, state.options.partition, &subgridList, &subgridCoords );

    int concurrency = totalPartitions;
    if ( userOptions.maxConcurrent > 0 and userOptions.maxConcurrent < concurrency )
        concurrency = userOptions.maxConcurrent;
#ifdef OPEN_MP
    concurrency = std::max( 1, std::min( concurrency, dtfeOmpMax() ) );
#endif
    psServeCompositeBegin( state.options, totalPartitions );
#ifdef OPEN_MP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(concurrency)
#endif
    for (int i=0; i<totalPartitions; ++i)
    {
        User_options tempOpt = splitOpt;
        tempOpt.partNo = i;
        copySubgridInformation( &tempOpt, subgridList, subgridCoords );
        tempOpt.paddedBox = tempOpt.region;
        tempOpt.paddedBox.addPadding( tempOpt.paddingLength );
        User_options selectOpt = tempOpt;      // periodic as given: findParticlesInBox adds the images
        tempOpt.periodic = false;
        int tnum = 0;
#ifdef OPEN_MP
        tnum = omp_get_thread_num();
#endif
        tempOpt.verboseLevel = (tnum == 0) ? std::min( userOptions.verboseLevel, 1 ) : 0;

        double ownLo[NO_DIM], ownHi[NO_DIM];
        standardPartitionOwnBox( subgridList[size_t(i)], splitOpt.gridSize, tempOpt.region, ownLo, ownHi );
        psServeCompositeAddPartition( i, tempOpt,
            [&](std::vector<Particle_data> &out) { findParticlesInBox( state.particles, &out, selectOpt ); },
            ownLo, ownHi );
    }
    std::vector<Particle_data>().swap( state.particles );
    psServeCompositeRun( state.options );   // answers requests until stdin closes; never returns
}
#endif

// Standard DTFE --partition: the spatial partitions interpolated in turn into the full grids.
static void dtfePartitionedRun(DTFE_State &state, vector<Sample_point> &samples, User_options &userOptions,
                               Quantities *uQuantities, Quantities *aQuantities)
{
    sweepOnly::left( __func__, "the box is in partitions" );
    int totalPartitions = 1;
    for (int d=0; d<NO_DIM; ++d)
        totalPartitions *= state.options.partition[d];
    MESSAGE::Message message( userOptions.verboseLevel );
    message << "The program will interpolate the fields in the region of interest using " << totalPartitions << " partitions defined via the grid [" << MESSAGE::printElements( userOptions.partition, "," ) << "].\n" << MESSAGE::Flush;

#if NO_DIM==3 && !defined(PHASE_SPACE)
    // '--serve --partition': a composite server of Eulerian partition tessellations. Each
    // partition owns the tetrahedra whose centroid lies in its (unpadded) region -- the outer
    // faces of a non-periodic box open to infinity, so hull tetrahedra keep an owner.
    if ( state.options.psServe )
        dtfeServeComposite( state, userOptions, totalPartitions );   // never returns
#endif

    double const peakBeforeGrids = runProgressPeak();
    uQuantities->reserveMemory( &(state.options.gridSize[0]), state.options.uField );
    aQuantities->reserveMemory( &(state.options.gridSize[0]), state.options.aField );
    runProgressNoteStartPeak( peakBeforeGrids );   // the SUMMARY's attribution: the full grids' sizing (run_progress.h)

    std::vector< std::vector<size_t> > subgridList;
    std::vector< Box > subgridCoords;
    optimalPartitionSplit( state.particles, state.options, state.options.partition, &subgridList, &subgridCoords );

    /* Crash resume, as PS-DTFE's through the same code (partition_checkpoint.h): after a partition is copied into the full grids they are
       checkpointed (unless the last write took more than 5% of the time since it) with the list of the partitions in them, to
       '<output>.runlog.checkpoint' or under '--scratch-dir'; '--resume' loads them and computes only the partitions the list lacks. That
       is the whole state: each partition ASSIGNS its own disjoint sub-grid and the split is a function of the particles and options, so a
       resumed run's outputs are byte-identical to an uninterrupted one's at the same thread count. */
    PartitionCheckpoint::Checkpointer &checkpoint = PartitionCheckpoint::state();
    int const nRestored = PartitionCheckpoint::beginLoop( state.options, totalPartitions, *uQuantities, *aQuantities,
                                                          psPointEvalActive(), userOptions.verboseLevel );
    runProgressPhase( "partitions", nRestored, totalPartitions );
    int nComputed = 0;   // partitions computed by this process

    // '--sample-points': each partition answers the points inside
    // the tetrahedra it OWNS (Eulerian centroid in its sub-box, standardPartitionOwnBox), so every point is answered
    // once, by the tetrahedron the single tessellation would use. DTFE_parallel then builds ONE triangulation per
    // partition (no thread sub-boxes, whose padded overlaps would answer a point twice), as a single-domain run does
    if ( psPointEvalActive() )
        message << MESSAGE::cBold() << "DTFE:" << MESSAGE::cReset() << " point evaluation in " << totalPartitions
                << " partitions: each triangulates its padded sub-box once and answers the points in the "
                << "tetrahedra whose centroid lies in its sub-box.\n" << MESSAGE::Flush;

    auto const partLoopStart = std::chrono::steady_clock::now();
    // what the copies into the full grids and their checkpoints took (the 'merge time:' line after the loop)
    double copySec = 0., copyCheckpointSec = 0.;

    // the partitions in index order (a resumed run's restored ones are in the grids already)
    for (int i=0; i<totalPartitions; ++i)
    {
        if ( checkpoint.merged[size_t(i)] ) continue;
        User_options tempOpt = state.options;   // its sub-grid, region and padded box
        tempOpt.partNo = i;
        copySubgridInformation( &tempOpt, subgridList, subgridCoords );
        tempOpt.paddedBox = tempOpt.region;
        tempOpt.paddedBox.addPadding( tempOpt.paddingLength );
        vector<Particle_data> particles;        // those in it, the periodic images included
        findParticlesInBox( state.particles, &particles, tempOpt );
        tempOpt.periodic = false;
        message << MESSAGE::cBold() << "\n<<< Interpolating the fields for partition " << i+1 << "/" << totalPartitions << " ...\n" << MESSAGE::cReset();

        if ( psPointEvalActive() )   // this partition's ownership (above); the loop is serial
        {
            double ownLo[NO_DIM], ownHi[NO_DIM];
            standardPartitionOwnBox( subgridList[size_t(i)], state.options.gridSize, tempOpt.region, ownLo, ownHi );
            psPointEvalSetOwnership( ownLo, ownHi );
        }
        Quantities temp_uQuantities, temp_aQuantities;
        // '--sample-points': tag this partition's point records, as the PS loop does, so the checkpoint saves them per partition
        // ('points.<i>') and '--resume' reads them back. The tag is thread-local; under point evaluation DTFE_parallel triangulates the
        // partition ON THIS THREAD and the point walk copies the tag into its sinks before it starts its own threads (ps_point_eval.cc
        // forEachCellParallel). A no-op without '--sample-points'.
        psPointEvalSetPartition( i );
        DTFE_parallel( &particles, samples, tempOpt, &temp_uQuantities, &temp_aQuantities );
        psPointEvalSetPartition( -1 );
#ifndef PHASE_SPACE
        // this partition's tessellations are done with: released, and the TBB allocator's kept blocks handed back, so
        // the next partition starts from the live memory the auto-tuner books (triangulation.cpp)
        dtfeReleaseTessellationMemory();
#endif

        // map this partition's sub-grid results back into the full output grids
        auto const tCopy = std::chrono::steady_clock::now();
        copySubgridResultsToMain( temp_uQuantities, state.options.gridSize, tempOpt.uField, tempOpt, subgridList, uQuantities );
        copySubgridResultsToMain( temp_aQuantities, state.options.gridSize, tempOpt.aField, tempOpt, subgridList, aQuantities );
        auto const tCheckpoint = std::chrono::steady_clock::now();
        // the checkpoint (partition_checkpoint.h): the full grids now hold this partition too
        double const secondsLeft = std::chrono::duration<double>( tCheckpoint - partLoopStart ).count()
                                   * ( double( totalPartitions - nRestored - nComputed - 1 ) / double( nComputed + 1 ) );
        PartitionCheckpoint::afterMerge( i, false, secondsLeft, *uQuantities, *aQuantities, userOptions.verboseLevel );
        copySec += std::chrono::duration<double>( tCheckpoint - tCopy ).count();
        copyCheckpointSec += std::chrono::duration<double>( std::chrono::steady_clock::now() - tCheckpoint ).count();

        // progress + ETA over the serial partition loop
        double const elapsed = std::chrono::duration<double>( std::chrono::steady_clock::now() - partLoopStart ).count();
        ++nComputed;
        int    const done    = nRestored + nComputed;
        // (the split balances the particle counts, so counting partitions is the cost weighting here; the rate
        // is this process's own, the restored partitions cost it nothing)
        double const eta     = elapsed * ( double(totalPartitions - done) / double(nComputed) );
        runProgressPhase( "partitions", done, totalPartitions, eta );
        partitionProgress( userOptions.verboseLevel, done, totalPartitions, int(100.*done/double(totalPartitions) + 0.5),
                           elapsed, eta );
    }
    PartitionCheckpoint::reportWrites( std::chrono::duration<double>( std::chrono::steady_clock::now() - partLoopStart ).count(),
                                       userOptions.verboseLevel );
    {   // the serial merge: each partition assigns its own sub-grid, in index order (the PS loop's line has its waits)
        char t[160];
        std::snprintf( t, sizeof(t), " partition(s) copied into the full grids in %.2f s, their checkpoints %.2f s "
                       "(one at a time, in index order)", copySec, copyCheckpointSec );
        message << MESSAGE::cDim() << "  merge time: " << nComputed << t << "\n" << MESSAGE::cReset() << MESSAGE::Flush;
    }

    // each partition copied its own particles; the global array is dead weight from here on
    std::vector<Particle_data>().swap( state.particles );
    if ( psPointEvalActive() )
        psPointEvalSetOwnership( nullptr, nullptr );   // back to the single-triangulation default
}
