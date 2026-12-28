/* A Gadget HDF5 snapshot read straight into the run's particle list. The general reader (gadget_reader_HDF5.cc) fills one
   array per quantity and repacks them: at its peak the list and most of the arrays coexist, 132 bytes a particle for
   PS-DTFE (72 of them the list), 60 for the standard DTFE (36). Here each block of rows (snapshot_rows.cc) goes into the
   list as it comes: 84 bytes a particle for PS-DTFE with a separate IC file (its table of initial positions, 12, until
   the last block), 36 for the standard DTFE. Same conversions, same order, same bits. Part of input_output.cc. */

#ifdef HDF5

// the snapshots it takes: no scalars (the gas temperature, '--scalar-dataset'), no lattice sites from the IDs, whose reader
// compares every particle with its site. LAMINA_SNAPSHOT_STREAM=0 keeps the general reader (tests).
static bool snapshotStraight(User_options const &u)
{
    if ( Env::integer( "LAMINA_SNAPSHOT_STREAM", 1 ) == 0 or not u.scalarDataset.empty() or not u.readParticleData[0] ) return false;
    for (size_t i = 3; i < u.readParticleData.size(); ++i)
        if ( u.readParticleData[i] ) return false;
#ifdef PHASE_SPACE
    if ( u.psLatticeIds ) return false;
#endif
    return true;
}

// the columns a reader asks for, and where each stands (-1: not asked for)
struct SnapshotColumns
{
    std::vector<SnapshotReader::Column> list;
    int pos = -1, vel = -1, mass = -1, id = -1, lag = -1;
    int add(std::vector<char const *> const &names, int const cols, hid_t const mem, bool const masses = false)
    {
        list.push_back( { names, cols, mem, masses } );
        return int( list.size() ) - 1;
    }
    // Gadget writes 'Mass'; IllustrisTNG and most GADGET-4 outputs write 'Masses'
    void addMasses() { mass = add( { "Mass", "Masses" }, 0, h5Real(), true ); }
};

// True: read (every option the general reader sets is set). False: nothing was changed.
static bool readSnapshotStraight(std::vector<Particle_data> *p, User_options *userOptions)
{
    User_options &u = *userOptions;
    if ( not snapshotStraight( u ) ) return false;
    std::string const &filename = u.inputFilename;

    MESSAGE::Message message( u.verboseLevel );
    Gadget_header header;
    size_t N = 0;
    HDF5_gadgetCounts( filename, userOptions, &header, &N );
    HDF5_checkGadgetSelection( userOptions, N );
    std::vector<SnapshotSegment> segs;
    Gadget_header first;
    snapshotSegments( filename, u, first, segs );
    if ( u.MpcValue != Real(1.) )
        for (size_t i = 0; i < u.boxCoordinates.size(); ++i) u.boxCoordinates[i] /= u.MpcValue;

    SnapshotColumns c;
    c.pos = c.add( { "Coordinates" }, NO_DIM, h5PosReal() );
    if ( u.readParticleData[1] ) c.addMasses();
#ifdef VELOCITY
    if ( u.readParticleData[2] ) c.vel = c.add( { "Velocities" }, NO_DIM, h5Real() );
#endif
#ifdef PHASE_SPACE
    c.id = c.add( { "ParticleIDs" }, 0, H5T_NATIVE_UINT64 );
    InitialPositions initial;
    bool const own = snapshotHas( segs, "InitialCoordinates" );
    u.sayInitialPositions( own );
    if ( own )
    {
        c.lag = c.add( { "InitialCoordinates" }, NO_DIM, h5Real() );
    }
    else
    {
        noInitialPositions( u );
        initial.load( u, N, message );
    }
    long long badLag = 0;
    std::ptrdiff_t missing = std::numeric_limits<std::ptrdiff_t>::max();   // the first row whose ID the IC file lacks
    uint64_t missingID = 0;
    Real const lagUnit = u.MpcValue;
#endif
    PosReal const unit = PosReal( u.MpcValue );
    bool const scale = u.MpcValue != Real(1.);
    long long badPos = 0;

    std::vector<Particle_data>().swap( *p );
    {
        Data_structure::Unfilled const unfilled;   // (the loop below writes every record whole)
        p->resize( N );
    }
    Particle_data *const out = p->data();
    SnapshotReader in( segs, c.list );
    std::string open;
    while ( SnapshotReader::Block const *b = in.next() )
    {
        if ( b->seg->file != open )
        {
            open = b->seg->file;
            message << "Reading GADGET snapshot file '" << MESSAGE::cBlue() << open << MESSAGE::cReset() << "' ...\n" << MESSAGE::Flush;
        }
        PosReal const *const x = b->col<PosReal>( size_t( c.pos ) );
        Real const *const w = c.mass >= 0 and b->has( size_t( c.mass ) ) ? b->col<Real>( size_t( c.mass ) ) : nullptr;
        Real const mass = Real( b->seg->mass );
#ifdef VELOCITY
        Real const *const v = c.vel >= 0 ? b->col<Real>( size_t( c.vel ) ) : nullptr;
        Real const f = b->seg->velocityFactor();
#endif
#ifdef PHASE_SPACE
        uint64_t const *const id = b->col<uint64_t>( size_t( c.id ) );
        Real const *const q = c.lag >= 0 ? b->col<Real>( size_t( c.lag ) ) : nullptr;
        std::ptrdiff_t firstMissing = missing;
        #pragma omp parallel for schedule(static) reduction(+:badPos) reduction(+:badLag) reduction(min:firstMissing)
#else
        #pragma omp parallel for schedule(static) reduction(+:badPos)
#endif
        for (std::ptrdiff_t ii = 0; ii < std::ptrdiff_t( b->n ); ++ii)
        {
            size_t const i = size_t( ii );
            Particle_data o;
            for (int d = 0; d < NO_DIM; ++d)
            {
                PosReal y = x[i * NO_DIM + size_t( d )];
                badPos += std::isfinite( y ) ? 0 : 1;
                if ( scale ) y /= unit;
                o.position( d ) = y;
            }
            if ( w ) o.weight() = w[i];
            else if ( c.mass >= 0 ) o.weight() = mass;
#ifdef VELOCITY
            if ( v )
                for (int d = 0; d < NO_DIM; ++d) o.velocity( d ) = f != Real(1.) ? v[i * NO_DIM + size_t( d )] * f : v[i * NO_DIM + size_t( d )];
#endif
#ifdef PHASE_SPACE
            o.particleID() = id[i];
            Real l[NO_DIM];
            if ( q )
                for (int d = 0; d < NO_DIM; ++d) l[d] = scale ? q[i * NO_DIM + size_t( d )] / lagUnit : q[i * NO_DIM + size_t( d )];
            else
            {
                if ( ii + InitialPositions::AHEAD < std::ptrdiff_t( b->n ) ) initial.soon( id[ii + InitialPositions::AHEAD] );
                if ( not initial.find( id[i], l ) ) { firstMissing = std::min( firstMissing, std::ptrdiff_t( b->at + i ) ); continue; }
            }
            for (int d = 0; d < NO_DIM; ++d)
            {
                badLag += std::isfinite( l[d] ) ? 0 : 1;
                o.lagrangianPosition( d ) = l[d];
            }
#endif
            out[b->at + i] = o;
        }
#ifdef PHASE_SPACE
        if ( firstMissing < missing ) { missing = firstMissing; missingID = id[size_t( missing ) - b->at]; }
#endif
    }
    nonFinitePositions( badPos, N, "position", filename );
#ifdef PHASE_SPACE
    if ( missing < std::numeric_limits<std::ptrdiff_t>::max() )
        throwError( "Particle ID ", missingID, " from main file not found in Lagrangian file." );
    nonFinitePositions( badLag, N, "Lagrangian (initial) position", c.lag >= 0 ? filename : u.lagrangianInputFilename );
#endif
    return true;
}

#endif
