// Part of src/DTFE.cpp (inside its PHASE_SPACE block), included once by that file, never compiled alone: the server of points ('--serve') over the
// partitions of a PS-DTFE box.

// '--serve': every Lagrangian partition to the composite server, which serves; no return. Those of a periodic box are tessellated as a sweep
// does it (ps_flat_partition.h) unless the cache has them; the others by CGAL
[[noreturn]] static void psServeRun(DTFE_State &state, User_options &userOptions, Box &lagBoxGlobal, bool const periodicCopies)
{
    MESSAGE::Message message( userOptions.verboseLevel );
    PSPartitionPlan plan;
    plan.init( state, lagBoxGlobal, periodicCopies, message );
    state.options.region = state.options.boxCoordinates;       // (part of each partition's name in the cache)
    state.options.paddedBox = state.options.region;
    state.options.paddedBox.addPadding( state.options.paddingLength );
    int concurrency = plan.total;
    if ( userOptions.maxConcurrent > 0 and userOptions.maxConcurrent < concurrency )
        concurrency = userOptions.maxConcurrent;
#ifdef OPEN_MP
    concurrency = std::max( 1, std::min( concurrency, dtfeOmpMax() ) );
#endif
    psServeCompositeBegin( state.options, plan.total );
#if NO_DIM==3
    // (the bins and the gaps between the starts are made when the first partition asks that has no compact copy)
    double const spacing = psLagMeanSpacing( Real(1.), double( state.particles.size() ), plan.eulerLen );
    bool const flatWay = periodicCopies and spacing > 0. and psFlatServeWanted( state.options );
    PSLagrangianBins bins;
    PSStartGaps gaps;
    double padding[3];
    for (int d = 0; d < 3; ++d) padding[d] = double( plan.lagPadding[d] );
    std::once_flag made;
#endif
    ConcurrentTriangulationPlan triangulationPlan( concurrency, plan.total );
#ifdef OPEN_MP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(concurrency)
#endif
    for (int pi=0; pi<plan.total; ++pi)
    {
        ConcurrentTriangulationGuard concurrentTriangulation;
        Box lagRegion, lagPadded;
        plan.regions( pi, lagRegion, lagPadded );
        User_options partOptions = psPartitionOptions( state.options, lagRegion );
        int tnum = 0;
#ifdef OPEN_MP
        tnum = omp_get_thread_num();
#endif
        partOptions.verboseLevel = (tnum == 0) ? std::min( userOptions.verboseLevel, 1 ) : 0;
        std::function<std::shared_ptr<PSFlatPartition>(User_options&, std::string&)> flatOf;
#if NO_DIM==3
        if ( flatWay )
            flatOf = [&, pi, lagRegion](User_options &partOpts, std::string &why) -> std::shared_ptr<PSFlatPartition>
            {
                std::call_once( made, [&]()
                {
                    bins.build( state.particles, plan, concurrency );
                    double base[3], length[3];
                    for (int d = 0; d < 3; ++d) { base[d] = double( state.options.boxCoordinates[2*d] ); length[d] = double( plan.eulerLen[d] ); }
                    if ( bins.on ) gaps.build( state.particles, base, length, concurrency );
                } );
                if ( not bins.on ) { why = "no particles, or more than memory has numbers for"; return nullptr; }
                User_options o = partOpts;
                if ( o.gridSize.size() != size_t(NO_DIM) ) o.gridSize.assign( NO_DIM, size_t(64) );   // (a grid run's: any will do)
                int tries = 0;
                return psFlatPartition( state.particles, bins, plan, pi, spacing, o, why, tries, true, &padding, gaps.of( lagRegion, true, spacing ).margin );
            };
#endif
        psServeCompositeAddPartition( pi, partOptions,
            [&](std::vector<Particle_data> &out)
            {
                findParticlesInBoxLagrangianPeriodic( state.particles, &out, lagPadded,
                                                      plan.eulerLen, plan.periodicCopies, 0, plan.selectionExtent() );
            }, nullptr, nullptr, flatOf );
    }
    std::vector<Particle_data>().swap( state.particles );
    psServeCompositeRun( state.options );   // answers requests until stdin closes; never returns
}
