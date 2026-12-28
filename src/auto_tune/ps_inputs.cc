// Part of src/auto_tune.cc (inside its PHASE_SPACE block and anonymous namespace), included once by that file, never compiled
// alone: the PS planner's inputs (partition spans, the sample points' streams and bytes, the scratch check, a thread's copy per cell).

/* The finest split the tuner takes by itself, per axis: 6, the validated range; for a run whose particles stay on disk
   (ps_particle_store.h) as many more as keep its partitions no wider than those of the largest list in memory, 910^3 in
   6^3: 152 mean spacings an axis (1250^3: 8). kPSSpanSplits: the most, and the size of the span tables. */
constexpr int kPSSpanSplits = 12;
inline int psFinestSplit(User_options const &u, double const N)
{
    if ( not u.psParticlesOnDisk ) return 6;
    return std::max( 6, std::min( kPSSpanSplits, int( std::lround( std::pow( N, 1. / double(NO_DIM) ) / 152. ) ) ) );
}
/* ... and the finest it goes on to where not one partition of that fits, the particles on disk: partitions of at least 64
   mean spacings an axis, which with their padding of 8 a side hold less than twice the particles (910^3 and more: 12). */
inline int psLastSplit(User_options const &u, double const N)
{
    int const n = psFinestSplit( u, N );
    return u.psParticlesOnDisk ? std::max( n, std::min( kPSSpanSplits, int( std::pow( N, 1. / double(NO_DIM) ) / 64. + 1.e-6 ) ) ) : n;
}

/* The cells of the largest partition sub-grid of each n^NO_DIM split, n = 1 .. nMost (cells[n]), and of the user's own split k[]
   when not cubic (cellsUser), from the particles (0: not known), and the mean over the split's partitions: the lane share's
   floor (laneSpread). Partitions crop their grids to the Eulerian span of their kept tets (psSubgridBox); a single domain never
   crops. Partitions are equal slices of the Lagrangian box (periodic: [seam - L, seam), psPeriodicSeam replayed below), owned by
   the tets' centroids: particles binned on a B^NO_DIM grid, each bin's Eulerian extent per axis widened, then psSubgridBox's rule. */
/* With 'window' (--grid-window, a split that crops each partition's grid: psOccupancyWindowCrop from a cached map, or
   psOccupancyAfterBuild from the map its tessellation makes): the cells of each partition's crop of the window instead,
   its span widened as the crop is made from the 64-bucket map (a bucket below, two above, two cells each side), and 0
   for a partition that reaches no window cell (skipped, or cropped to one cell). */
/* 'p' may be a SAMPLE of the 'noAll' particles (ps_particle_store.h): its bins are widened by the sample's own spacing, which
   is what the extents it finds can miss. 'nMost': the finest split measured. */
inline void psPartitionSpans(std::vector<Particle_data> const &p, User_options &u, double const padFrac[NO_DIM],
                             int const *userK, double (&cells)[kPSSpanSplits + 1], double &cellsUser,
                             double (&mean)[kPSSpanSplits + 1], double &meanUser, bool const window, double const noAll,
                             int const nMost)
{
    for (double &c : cells) c = 0.;
    cellsUser = 0.;
    for (double &c : mean) c = 0.;
    meanUser = 0.;
#ifdef PHASE_SPACE
    if ( p.empty() ) return;
    double const N = double( p.size() );
    int const threads = dtfeOmpMax();
    std::mutex one;
    // the extent of the initial positions, as every thread finds its part of it
    double low[NO_DIM], high[NO_DIM];
    for (int d=0; d<NO_DIM; ++d) low[d] = high[d] = double( p[0].lagPos[d] );
    parallelRanges( p.size(), threads, [&](size_t const i0, size_t const i1)
    {
        double a[NO_DIM], z[NO_DIM];
        for (int d=0; d<NO_DIM; ++d) a[d] = z[d] = double( p[i0].lagPos[d] );
        for (size_t i = i0; i < i1; ++i)
            for (int d=0; d<NO_DIM; ++d) { double const v = double( p[i].lagPos[d] ); a[d] = std::min( a[d], v ); z[d] = std::max( z[d], v ); }
        std::lock_guard<std::mutex> const turn( one );
        for (int d=0; d<NO_DIM; ++d) { low[d] = std::min( low[d], a[d] ); high[d] = std::max( high[d], z[d] ); }
    } );
    // bins per axis: about a lattice cell's diagonal of particles each, at most 60
    int const B = std::max( 6, std::min( 60, int( std::pow( N, 1. / double(NO_DIM) ) / std::sqrt( double(NO_DIM) ) ) ) );
    double bbLo[NO_DIM], bbHi[NO_DIM], boxLo[NO_DIM], boxLen[NO_DIM], dx[NO_DIM];
    int G[NO_DIM];
    double vol = 1.;
    for (int d=0; d<NO_DIM; ++d)
    {
        double const lo = low[d], hi = high[d];
        double const eps = ( hi - lo ) * 1.e-6;   // computeLagrangianBoundingBox's margin
        bbLo[d] = lo - eps;
        bbHi[d] = hi + eps;
        boxLo[d] = double( u.boxCoordinates[2*d] );
        boxLen[d] = double( u.boxCoordinates[2*d+1] ) - boxLo[d];
        G[d] = int( u.gridSize[d] );
        dx[d] = boxLen[d] / double( G[d] );
        if ( not ( dx[d] > 0. ) or G[d] < 1 or not ( bbHi[d] > bbLo[d] ) ) return;
        vol *= u.periodic ? boxLen[d] : bbHi[d] - bbLo[d];
    }
    // the partition padding of a split with k partitions on axis d (DTFE.cpp): --ps-lagrangian-padding k spacings (capped at a
    // period), else the Eulerian --padding fraction floored at 0.3 of a partition; >= 4.2 alpha cuts
    double const lagSpacing = u.psLagPadding > Real(0.) ? std::pow( vol / noAll, 1. / double(NO_DIM) ) : 0.;
    auto padOf = [&](int d, int k) {
        double const len = bbHi[d] - bbLo[d];
        double pad = std::max( padFrac[d] * len, len / double(k) * 0.3 );
        if ( lagSpacing > 0. )
        {
            pad = double( u.psLagPadding ) * lagSpacing;
            if ( u.periodic and pad > boxLen[d] ) pad = boxLen[d];
        }
        if ( u.psLagAlphaRadius > 0. ) pad = std::max( pad, 4.2 * double( u.psLagAlphaRadius ) );
        return pad;
    };
    // the Lagrangian domain the partitions tile, per axis: the period below the seam, or the bounding box
    auto domainOf = [&](int d, int k, double &lo0, double &len0) {
        if ( not u.periodic ) { lo0 = bbLo[d]; len0 = bbHi[d] - bbLo[d]; return; }
        double const L = boxLen[d], pad = padOf( d, k );
        double const m = std::max( 4.e-6 * L, 8. * std::ldexp( 1., std::ilogb( std::max( std::fabs( bbLo[d] ), std::fabs( bbHi[d] ) ) + L ) - 23 ) );
        double const sd = bbLo[d] + L - pad - m;
        double const seam = ( sd > bbHi[d] - L ) ? sd : bbHi[d];   // psPeriodicSeam, or its fallback anchor
        lo0 = seam - L;
        len0 = L;
    };
    size_t nb = 1;
    for (int d=0; d<NO_DIM; ++d) nb *= size_t(B);
    // per bin: the position of its first particle in the list, and the Eulerian extent of all of them in grid cells, each taken as
    // the periodic image nearest to that one
    struct Bin { double ref[NO_DIM]; float lo[NO_DIM], hi[NO_DIM]; };
    std::vector<Bin> bin( nb );
    std::vector<char> held( nb );                  // does it hold a particle?
    double binnedLo[NO_DIM];
    bool binned = false;
    // ... over the Lagrangian domain starting at dLo (length dLen)
    auto binAll = [&](double const (&dLo)[NO_DIM], double const (&dLen)[NO_DIM]) {
        auto binOf = [&](Particle_data const &q)
        {
            size_t b = 0;
            for (int d=0; d<NO_DIM; ++d)
            {
                double t = ( double(q.lagPos[d]) - dLo[d] ) / dLen[d];
                if ( u.periodic and not ( t >= 0. and t < 1. ) ) t -= std::floor( t );   // above the seam: its -L copy
                int const i = std::min( B - 1, std::max( 0, int( t * B ) ) );
                b = b * size_t(B) + size_t(i);
            }
            return b;
        };
        std::vector<size_t> first( nb, p.size() );
        parallelRanges( p.size(), threads, [&](size_t const i0, size_t const i1)
        {
            std::vector<size_t> mine( nb, p.size() );
            for (size_t i = i0; i < i1; ++i)
            {
                size_t &m = mine[binOf( p[i] )];
                if ( i < m ) m = i;
            }
            std::lock_guard<std::mutex> const turn( one );
            for (size_t b = 0; b < nb; ++b) first[b] = std::min( first[b], mine[b] );
        } );
        for (size_t b = 0; b < nb; ++b)
        {
            held[b] = first[b] < p.size();
            for (int d=0; d<NO_DIM; ++d)
            {
                bin[b].ref[d] = held[b] ? double( p[first[b]].pos[d] ) : 0.;
                bin[b].lo[d] = bin[b].hi[d] = held[b] ? float( ( bin[b].ref[d] - boxLo[d] ) / dx[d] ) : 0.f;
            }
        }
        parallelRanges( p.size(), threads, [&](size_t const i0, size_t const i1)
        {
            std::vector<Bin> mine = bin;
            for (size_t i = i0; i < i1; ++i)
            {
                Bin &m = mine[binOf( p[i] )];
                for (int d=0; d<NO_DIM; ++d)
                {
                    double x = double( p[i].pos[d] );
                    if ( u.periodic )
                    {
                        double const off = x - m.ref[d];
                        x = m.ref[d] + off;
                        if ( not ( std::fabs( off ) < 0.499999 * boxLen[d] ) ) x -= boxLen[d] * std::round( off / boxLen[d] );
                    }
                    float const c = float( ( x - boxLo[d] ) / dx[d] );
                    m.lo[d] = std::min( m.lo[d], c );
                    m.hi[d] = std::max( m.hi[d], c );
                }
            }
            std::lock_guard<std::mutex> const turn( one );
            for (size_t b = 0; b < nb; ++b)
                for (int d=0; d<NO_DIM; ++d) { bin[b].lo[d] = std::min( bin[b].lo[d], mine[b].lo[d] ); bin[b].hi[d] = std::max( bin[b].hi[d], mine[b].hi[d] ); }
        } );
    };
    // a tetrahedron reaches about one particle spacing past the particles it joins: per axis, each bin's extent is widened by a
    // spacing at the bin's own stretch (its Eulerian extent over its Lagrangian width, at least 1) and a cell, inside the
    // partition and into the padding alike
    double const spacingBins = double(B) / std::pow( N, 1. / double(NO_DIM) );   // a particle spacing in bin widths
    std::vector<int> diff[NO_DIM];
    // the largest sub-grid of the split k[] (partitions per axis), and the mean over its partitions (avg)
    auto spanOf = [&](int const (&k)[NO_DIM], double &avg) -> double {
        double dLo[NO_DIM], dLen[NO_DIM];
        for (int d=0; d<NO_DIM; ++d) domainOf( d, k[d], dLo[d], dLen[d] );
        bool same = binned;
        for (int d=0; d<NO_DIM; ++d) same = same and dLo[d] == binnedLo[d];
        if ( not same )
        {
            binAll( dLo, dLen );
            for (int d=0; d<NO_DIM; ++d) binnedLo[d] = dLo[d];
            binned = true;
        }
        size_t nParts = 1;
        for (int d=0; d<NO_DIM; ++d) nParts *= size_t( k[d] );
        double most = 0., sum = 0.;
        for (size_t pi=0; pi<nParts; ++pi)
        {
            int idx[NO_DIM], b0[NO_DIM], b1[NO_DIM];
            size_t rem = pi;
            for (int d=NO_DIM-1; d>=0; --d) { idx[d] = int( rem % size_t(k[d]) ); rem /= size_t(k[d]); }
            for (int d=0; d<NO_DIM; ++d)
            {   // partition idx's first bin and the next partition's, per axis
                b0[d] = int( std::floor( double(idx[d]) * double(B) / double(k[d]) + 0.5 ) );
                b1[d] = std::max( b0[d] + 1, int( std::floor( double(idx[d] + 1) * double(B) / double(k[d]) + 0.5 ) ) );
            }
            bool any[NO_DIM], full[NO_DIM];
            for (int d=0; d<NO_DIM; ++d) { diff[d].assign( size_t( G[d] ) + 1, 0 ); any[d] = full[d] = false; }
            auto mark = [&](int d, double a, double z) {   // planes floor(a) - 1 .. floor(z) + 1 on axis d (the
                                                           // sampled deposit's +-1 cell, psSubgridBox)
                long lo0 = long( std::floor( a ) ) - 1, hi0 = long( std::floor( z ) ) + 1;
                if ( window )
                {   // the occupancy map's buckets (ps_serve.cc OCC_N = 64 over the box) and the crop's widening
                    double const bc = double( G[d] ) / 64.;
                    lo0 = long( std::floor( ( std::floor( double(lo0) / bc ) - 1. ) * bc ) ) - 3;
                    hi0 = long( std::ceil( ( std::floor( double(hi0) / bc ) + 2. ) * bc ) ) + 3;
                }
                any[d] = true;
                if ( full[d] ) return;
                if ( hi0 - lo0 + 1 >= G[d] ) { full[d] = true; return; }
                if ( u.periodic )
                {
                    long const a0 = ( lo0 % G[d] + G[d] ) % G[d], z0 = a0 + ( hi0 - lo0 );
                    if ( z0 < G[d] ) { ++diff[d][size_t(a0)]; --diff[d][size_t(z0) + 1]; }
                    else { ++diff[d][size_t(a0)]; --diff[d][size_t(G[d])]; ++diff[d][0]; --diff[d][size_t(z0 - G[d]) + 1]; }
                }
                else
                {
                    lo0 = std::max( 0L, lo0 ); hi0 = std::min( long(G[d]) - 1, hi0 );
                    if ( lo0 <= hi0 ) { ++diff[d][size_t(lo0)]; --diff[d][size_t(hi0) + 1]; }
                }
            };
            int j[NO_DIM];
            for (int e=0; e<NO_DIM; ++e) j[e] = b0[e];
            while ( true )
            {
                size_t b = 0;
                for (int e=0; e<NO_DIM; ++e) b = b * size_t(B) + size_t(std::min( j[e], B - 1 ));
                if ( held[b] )
                    for (int d=0; d<NO_DIM; ++d)
                    {
                        double const binCells = dLen[d] / double(B) / dx[d];
                        double const reach = std::max( double( bin[b].hi[d] - bin[b].lo[d] ), binCells ) * spacingBins + 1.;
                        mark( d, double( bin[b].lo[d] ) - reach, double( bin[b].hi[d] ) + reach );
                    }
                int e = NO_DIM - 1;
                while ( e >= 0 and ++j[e] >= b1[e] ) { j[e] = b0[e]; --e; }
                if ( e < 0 ) break;
            }
            double c = 1.;
            for (int d=0; d<NO_DIM and window; ++d)
            {   // the window's cells on axis d that the partition's crop keeps: from the first covered one to the last
                // (window-local), less the largest interior gap where the window is a whole periodic axis
                long const wLo = long( u.psWindowLo[d] ), wD = long( u.psWindowDims[d] );
                long len = 0;
                if ( any[d] and full[d] ) len = wD;
                else if ( any[d] )
                {
                    std::vector<char> cover( size_t( G[d] ), char(0) );
                    int run = 0;
                    for (int g=0; g<G[d]; ++g) { run += diff[d][size_t(g)]; cover[size_t(g)] = run > 0; }
                    long first = -1, last = -1, gap = 0, cur = 0;
                    for (long j=0; j<wD; ++j)
                    {
                        long g = wLo + j;
                        if ( u.periodic ) g %= long( G[d] );
                        bool const in = g >= 0 and g < long( G[d] ) and cover[size_t(g)];
                        if ( in ) { if ( first < 0 ) first = j; else gap = std::max( gap, cur ); last = j; cur = 0; }
                        else if ( first >= 0 ) ++cur;
                    }
                    if ( first >= 0 )
                        len = ( u.periodic and wD == long( G[d] ) and first == 0 and last == wD - 1 ) ? wD - gap : last - first + 1;
                }
                c *= double( len );
            }
            for (int d=0; d<NO_DIM and not window; ++d)
            {
                double span = G[d];
                if ( any[d] and not full[d] )
                {
                    int run = 0, lo0 = -1, hi0 = -1, gap = 0, cur = 0;
                    for (int g=0; g<G[d]; ++g)
                    {
                        run += diff[d][size_t(g)];
                        if ( run > 0 ) { if ( lo0 < 0 ) lo0 = g; hi0 = g; gap = std::max( gap, cur ); cur = 0; }
                        else ++cur;
                    }
                    if ( lo0 >= 0 )
                        span = ( u.periodic and lo0 == 0 and hi0 == G[d] - 1 ) ? double( G[d] - gap ) : double( hi0 - lo0 + 1 );
                }
                c *= span;
            }
            most = std::max( most, c );
            sum += c;
        }
        avg = sum / double(nParts);
        return most;
    };
    for (int n=1; n<=nMost; ++n)
    {
        int k[NO_DIM];
        for (int d=0; d<NO_DIM; ++d) k[d] = n;
        cells[n] = spanOf( k, mean[n] );
    }
    if ( userK != nullptr )
    {
        int k[NO_DIM];
        for (int d=0; d<NO_DIM; ++d) k[d] = std::max( 1, userK[d] );
        cellsUser = spanOf( k, meanUser );
    }
#else
    (void)p; (void)u; (void)padFrac; (void)userK; (void)mean; (void)meanUser; (void)window; (void)noAll; (void)nMost;
#endif
}

// The mean streams per sample point the plan budgets, and why: estimated from the particles.
inline void autoTunePSPointStreams(User_options &u, double const N, size_t const nPts,
                                   std::vector<Particle_data> const *particles, AutoTuneReport &report,
                                   double &ptsMeanStreams, char (&ptsStreamsWhy)[200])
{
    if ( nPts > 0 and particles != nullptr )
    {
        double boxLo[3], boxLen[3];
        for (int d=0; d<3; ++d)
        {
            boxLo[d]  = double( u.boxCoordinates[2*d] );
            boxLen[d] = double( u.boxCoordinates[2*d+1] ) - boxLo[d];
        }
        int patches = 0;
        // the estimate is made on the points' own slab -- their bounding box, widened by one mean particle
        // spacing per side -- not the whole box: the heavy tail sits in a few haloes a plane misses. A points set
        // that fills the box gets the box mean. LAMINA_AUTO_PTS_BOXMEAN=1 forces the box-wide estimate.
        double rLo[3], rHi[3];
        bool haveRegion = false;
        if ( not Env::flag( "LAMINA_AUTO_PTS_BOXMEAN" ) and NO_DIM == 3 )
        {
            double pLo[NO_DIM], pHi[NO_DIM], bLo[NO_DIM], bLen[NO_DIM];
            for (int d=0; d<NO_DIM; ++d) { bLo[d] = boxLo[d]; bLen[d] = boxLen[d]; }
            if ( autoTuneSamplePointBounds( u.psSamplePointsFile, bLo, bLen, u.periodic, pLo, pHi ) )
            {
                double const spacing = std::cbrt( boxLen[0]*boxLen[1]*boxLen[2] / std::max( 1., N ) );
                double vol = 1.;
                for (int d=0; d<NO_DIM; ++d)
                {
                    rLo[d] = pLo[d] - spacing;
                    rHi[d] = pHi[d] + spacing;
                    if ( u.periodic and rHi[d] - rLo[d] >= boxLen[d] ) { rLo[d] = boxLo[d]; rHi[d] = boxLo[d] + boxLen[d]; }
                    vol *= (rHi[d] - rLo[d]) / boxLen[d];
                }
                haveRegion = vol < 0.999;   // a points set that fills the box: the box mean is its slab's
            }
        }
        double const est = psEstimateMeanStreams( *particles, boxLo, boxLen, u.periodic, &patches,
                                                  haveRegion ? rLo : nullptr, haveRegion ? rHi : nullptr );
        if ( est > 0. )
        {
            // 1 + 1.4 (est - 1): at least 5% above the stream count of each calibration set (TNG100-3-Dark z=0 and z=1, TNG50-3-Dark z=0)
            ptsMeanStreams = std::max( 1., 1. + 1.4*(est - 1.) );
            report.streamsEstimate = est;
            snprintf( ptsStreamsWhy, sizeof(ptsStreamsWhy),
                      "%.2f streams/point estimated from %d Lagrangian patches%s, budgeted as %.2f", est, patches,
                      haveRegion ? " on the points' slab" : "", ptsMeanStreams );
        }
    }
}

// The bytes the '--sample-points' structures hold: per point its position and outputs, and its per-stream records.
inline double autoTunePSPointBytes(User_options &u, size_t const nPts, bool const ptsVelGrad,
                                   double const ptsMeanStreams, double *recordBytes = nullptr,
                                   double *outputBytes = nullptr)
{
    // The STORED per-stream record is packed (ps_point_eval.cc RecLayout): denGeo + denDtfe +
    // vel[3] doubles + the 2-B caustic mask = 42 B, plus grad[3] / vgrad[9] doubles / ids[4]
    // uint64 only with --pts-den-grad / --pts-vel-grad / --ps-per-stream-ids. KEEP IN SYNC.
    double bStreamRec = 5. * double(sizeof(double)) + 2.;
    if ( u.psPtsDenGrad )   bStreamRec += 3. * double(sizeof(double));
    if ( ptsVelGrad )       bStreamRec += 9. * double(sizeof(double));
    if ( u.psPerStreamIds ) bStreamRec += 4. * 8.;
    if ( u.psPtsScalar )    bStreamRec += double(noScalarComp) * double(sizeof(double));
    if ( u.psPtsLagrangian ) bStreamRec += 3. * double(sizeof(double));
    // ... stored as uint32 point index + the packed record in blocks, and grouped at finalize by
    // one uint64 locator per record (ps_point_eval.cc HitSink / psPointEvalFinalize)
    bStreamRec += 4. + 8.;
    // per-point: pos (3 doubles) + bucketPts (uint32) + finalize's offsets and cursor (2 uint64)
    double const bPerPoint = 3. * double(sizeof(double)) + 4. + 2. * 8.;
    // finalized outputs, allocated while the records are still being drained
    double bPtsOut = double(sizeof(double))            // outDen
                   + 3. * double(sizeof(double))       // outVel
                   + 6. * double(sizeof(double))       // outDisp
                   + 4.;                               // outStreams (int32)
    if ( u.psPtsDenGrad ) bPtsOut += 3. * double(sizeof(double));
    if ( ptsVelGrad ) bPtsOut += 9. * double(sizeof(double));
    if ( u.psPerStream )  bPtsOut += ptsMeanStreams * 4. * double(sizeof(double));   // ragged records
    if ( u.psPtsScalar )  bPtsOut += double(noScalarComp) * double(sizeof(double))
                                     * (1. + (u.psPerStream ? ptsMeanStreams : 0.));   // point + per-stream scalars
    if ( u.psPtsLagrangian ) bPtsOut += ptsMeanStreams * 3. * double(sizeof(double));  // per-stream q(x)
    // for the loop's dynamic concurrency: the records as the partitions merge them (without their finalize locator),
    // and what the finalize allocates after the loop (the outputs, the per-point offsets and the per-record locators)
    if ( recordBytes ) *recordBytes = double(nPts) * ptsMeanStreams * ( bStreamRec - 8. );
    if ( outputBytes ) *outputBytes = double(nPts) * ( bPtsOut + 2. * 8. + ptsMeanStreams * 8. );
    return double(nPts) * (bPerPoint + bPtsOut + ptsMeanStreams * bStreamRec);
}

// Warns when the '--scratch-dir' volume cannot hold the full-grid accumulators.
inline void autoTuneScratchSpaceCheck(User_options &u, bool const scratchOn, double const gridTotal, double const bCell)
{
    if ( scratchOn )
    {
        struct statvfs vfs;
        if ( statvfs(u.scratchDir.c_str(), &vfs) == 0 )
        {
            double const freeBytes = double(vfs.f_bavail) * double(vfs.f_frsize);
            double const need = gridTotal*bCell;
            if ( need * 1.05 + 2.e9 > freeBytes )
            {
                MESSAGE::Warning warning( u.verboseLevel );
                warning << "AUTO-TUNE: the scratch volume cannot hold this run's grids: '"
                        << u.scratchDir << "' has " << freeBytes/1.e9 << " GB free but the "
                        << "full-resolution accumulators need ~" << need/1.e9 << " GB ("
                        << MESSAGE::printElements( u.gridSize, "x" ) << " cells x " << bCell
                        << " B/cell). The allocator will fall back to the heap when the disk "
                        << "runs out -- expect swapping. Free up space, use a bigger volume, or "
                        << "reduce --grid / --field.\n" << MESSAGE::EndWarning;
            }
        }
    }
}

// The bytes per sub-grid cell of one CPU deposit thread's private copy: the larger pass's grids that are not
// fixed-point sums. Never the face sums (words the threads share, in every build: ps_interpolation.cc accBytes
// counts neither them nor the mass flux's grid, which the normalization makes).
inline double autoTunePSCopyCell(User_options &u, AutoTunePS &ps)
{
    double copyCell = 0.;
    for (Field *f : { &u.uField, &u.aField })
    {
        if ( not f->selected() ) continue;
        double const R = double(sizeof(Real));
        bool const massFx = ps.phaseSpace and sizeof(Real) == 4 and f->density;   // as fxCell
        double const fxPass = ( ps.phaseSpace and sizeof(Real) == 4 ) ? autoTuneFxMomentBytes(*f, ps) : 0.;
        double const facePass = autoTuneFaceOn(*f, ps) ? autoTuneFaceBytes(*f, ps) + ( ps.noMassFlux ? 0. : R )   // (+ the mass flux's grid)
                              : autoTuneFaceDensity(*f, ps) ? autoTuneFaceBytes(*f, ps) : 0.;
        // the exact multiplicity is a Real sum every thread copies where the moments are Real sums, the double build
        // (exactMult in accBytes; it becomes the stream count, the slot the count bytes take out, only at the export)
        double const exactCopy = ( ps.phaseSpace and ps.exactDeposit and not ( sizeof(Real) == 4 ) ) ? R : 0.;
        copyCell = std::max( copyCell, autoTuneBytesPerCell(*f, ps, 0) - autoTunePSCountBytes(*f, ps, 0)
                                       - ( massFx ? R : 0. ) - fxPass - facePass + exactCopy );
    }
    return copyCell;
}

/* What the PS-DTFE plan reads: its inputs, resolved once by autoTunePartitioning from the options, the data and the
   machine. Values, set by name there; the planner (auto_tune/ps_planner.cc) only reads them. */
struct AutoTunePSInputs
{
    bool metalActive = false;        // the GPU deposit will run (flag given AND compiled in)
    bool mixed = false;              // ... on the GPU share's partitions only, the rest on the CPU ('--gpu-share' < 1)
    bool autoPart = false;           // --partition left to the tuner
    bool userPartitionOn = false;    // a user's split that runs the partition path ('--partition 1 2 2' too)
    bool autoConc = false;           // --max-concurrent left to the tuner
    double minN = 0.;                // the particle count from which a split is chosen for memory (kAutoMinN)
    double N = 0.;                   // the particles
    double ramBytes = 0.;            // physical RAM
    std::string budgetWhy;           // how the memory budget was set (the AUTO-TUNE line)
    double budget = 0.;              // the memory budget
    int cores = 1;                   // the threads
    int nFinest = 6;                 // the finest split chosen for memory (psFinestSplit)
    int nLast = 6;                   // ... and where none of those fits (psLastSplit)
    size_t outGrid[NO_DIM] = {};     // the cells allocated and written (--grid-window: the window's)
    double gridTotal = 0.;           // ... their product
    double spanCells[kPSSpanSplits + 1] = {};   // the largest partition sub-grid of an n^3 split (psPartitionSpans; 0: unknown)
    double spanMean[kPSSpanSplits + 1] = {};    // ... and the mean of the split's partition sub-grids (psPartitionSpans; 0: unknown)
    int userK[NO_DIM] = {};          // the user's --partition per axis ...
    bool userNonCubic = false;       // ... when its counts differ (the planner's n is then u.partition[0]: partsOf)
    double spanUser = 0.;            // ... and its largest sub-grid (psPartitionSpans; 0: unknown)
    double spanMeanUser = 0.;        // ... and the mean of its sub-grids
    bool windowCrop = false;         // --grid-window and its partitions crop the window: the spans above are the crops
    AutoTunePS ps;                   // the PS flags
    double bCellDeposit = 0.;        // full-grid bytes per cell during the deposit (both passes)
    double bCell = 0.;               // ... the larger of the deposit and the post phase
    double padFrac[NO_DIM] = {};     // the Eulerian padding over the box length, per axis
    double partBytes = 0.;           // bytes per particle (sizeof(Particle_data))
    double kParInsert = 0.;          // the TBB insert's bytes per vertex (kParInsertBytes, 0 without it)
    bool scratchOn = false;          // --scratch-dir: the full grids are not in RAM
    size_t nPts = 0;                 // the '--sample-points'
    std::string ptsStreamsWhy;       // ... the streams per point budgeted, and why
    double ptsBytes = 0.;            // ... their structures
    double ptsRecordBytes = 0.;      // ... of which the stream records (written as the partitions merge)
    double ptsOutputBytes = 0.;      // ... and the finalized outputs (allocated at the end)
    double particleBytes = 0.;       // the particles held (0 with deferred particles)
    double largestGridBytes = 0.;    // the largest pre-sized full grid (autoTuneLargestGridBytesPerCell x the cells)
    double scratchMinBytes = 0.;     // --scratch-dir's threshold: grids of at least this are scratch-backed (0: no scratch)
    double fixed = 0.;               // the irreducible term: particles + grids + points
    bool psVel = false, psDisp = false, psGrad = false, psExact = false;   // the GPU deposit's grid selection
    double gridB = 0.;               // the GPU grids' bytes per cell and copy
    bool psDensity = false;          // a density grid is selected
    double fxCell = 0.;              // the fixed-point mass words' extra bytes per sub-grid cell
    double mapCell = 0.;             // '--ps-map': what its sums take beyond the words, per sub-grid cell
    double fxMom = 0.;               // ... the moment words' (the larger pass; without the face sums)
    double faceR = 0.;               // '--face-gradient': the face sums' Real grids per sub-grid cell (the larger pass)
    double fxFace = 0.;              // ... and what their words, int64 in EVERY build, take beyond those
    double earlyFace = 0.;           // ... those words (faceR + fxFace) where the face walk runs beside the GPU
                                     // deposit (ps_interpolation.cc PSEarlyFaceWalk): held through the device call;
                                     // 0 else
    double normR = 0.;               // ... what the normalization makes beside the deposit phase's grids, per
                                     // full-grid cell: the regular part's twins (autoTuneStreamsTwinBytes) and the
                                     // stream average's divergence (autoTuneFaceOutputBytes)
    double copyCell = 0.;            // one CPU deposit thread's private copy per sub-grid cell
    double threadScratch = 0.;       // the deposit threads' per-tetrahedron sample lists, in all
    bool flat = false;               // a split's partitions are tessellated and deposited without CGAL's structures (psFlatWanted)
};
