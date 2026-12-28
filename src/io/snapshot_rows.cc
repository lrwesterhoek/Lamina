/* The particles of a Gadget HDF5 snapshot (one file or several) read a block of rows at a time, and the initial positions
   of a separate IC file as a table looked up by ParticleID. The general reader (gadget_reader_HDF5.cc) holds every array
   of the snapshot at once; these hold two blocks, whatever its size. Used by readSnapshotStraight (input_output.cc), the
   particle store (particle_store.cc) and the lattice reader (lattice_sites.cc). Part of input_output.cc. */

#ifdef HDF5

#include "../h5_rows.h"

#include <cstdlib>
#include <future>
#include <memory>
#include <mutex>

namespace snapshotrows
{

// the particles of one species in one file of a snapshot
struct SnapshotSegment
{
    std::string file, group;
    hsize_t rows = 0;
    double  mass = 0.;        // the header's (0: a 'Masses' dataset)
    bool    swift = false;
    double  time = 0.;
    // SWIFT's velocities are peculiar (a dx/dt): the factor into Gadget's convention, a^(-1/2) times that
    Real velocityFactor() const { return swift and time > 0. ? Real( 1. / std::sqrt( time ) ) : Real(1.); }
};

// an open file, group or dataset of the C API, closed when it goes
struct H5Handle
{
    hid_t id;
    herr_t (*close)(hid_t);
    mutable h5rows::Chunks chunks;   // (a dataset's: where they lie, for the reads after the first)
    H5Handle(hid_t const i, herr_t (*c)(hid_t)) : id( i ), close( c ) {}
    ~H5Handle() { if ( id >= 0 ) close( id ); }
    H5Handle(H5Handle const &) = delete;
    H5Handle &operator=(H5Handle const &) = delete;
};

// the segments of a snapshot (one file, or its '%i' files), with the first file's header; false: not HDF5
inline bool snapshotSegments(std::string const &name, User_options const &u, Gadget_header &first, std::vector<SnapshotSegment> &out)
{
    Gadget_header h{};
    bool const single = bfs::exists( name );
    std::string const file0 = single ? name : h.filename( name, 0 );
    if ( H5Fis_hdf5( file0.c_str() ) <= 0 ) return false;
    HDF5_readGadgetHeader( file0, &first );
    if ( single and name == u.inputFilename ) HDF5_refuseSnapshotPart( name, u );   // (initial positions: their count must be the snapshot's)
    int const nf = single ? 1 : first.num_files;
    for (int i = 0; i < nf; ++i)
    {
        std::string const file = single ? name : h.filename( name, i );
        Gadget_header fh{};
        HDF5_readGadgetHeader( file, &fh );
        H5File *f = HDF5_openReadOnly( file, "snapshot file" );
        bool const swift = HDF5_isSwift( f );
        // (the header's int holds 2^31 particles at most)
        std::vector<double> rows;
        {
            Group head = f->openGroup( "/Header" );
            rows = HDF5_readAttributeWhole<double>( head, "NumPart_ThisFile", PredType::NATIVE_DOUBLE );
        }
        delete f;
        for (int t = 0; t < 6; ++t)
        {
            if ( not u.readParticleSpecies[t] or not ( rows.at( size_t( t ) ) > 0. ) ) continue;
            SnapshotSegment s;
            s.file = file;
            s.group = "/PartType" + std::to_string( t );
            s.rows = hsize_t( rows[size_t( t )] );
            s.mass = fh.mass[t];
            s.swift = swift;
            s.time = fh.time;
            out.push_back( s );
        }
    }
    return true;
}

// rows of one dataset, any type HDF5 converts to T; the float32 and unsigned types on file as they are
template <typename T>
void snapshotRows(H5Handle const &ds, hsize_t const lo, hsize_t const m, hid_t const mem, std::vector<T> &out, size_t const cols,
                  SnapshotSegment const &s, char const *name)
{
    out.resize( size_t( m ) * cols );
    if ( not h5rows::read( ds.id, lo, m, mem, out.data(), &ds.chunks ) )
    {
        std::string const why = hdf5filters::missing( ds.id );   // a compression this build has no filter for
        throwError( "HDF5 could not read '" + s.group + "/" + name + "' of '" + s.file + "' (" + ( why.empty() ? "cut short or damaged?" : why ) + ")." );
    }
}

// does every segment hold the dataset 'name'?
inline bool snapshotHas(std::vector<SnapshotSegment> const &segs, char const *name)
{
    size_t with = 0;
    for (auto const &s : segs)
    {
        H5Handle const f( H5Fopen( s.file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT ), H5Fclose );
        if ( f.id >= 0 and H5Lexists( f.id, s.group.c_str(), H5P_DEFAULT ) > 0
             and H5Lexists( f.id, ( s.group + "/" + name ).c_str(), H5P_DEFAULT ) > 0 ) ++with;
    }
    return with == segs.size() and with > 0;
}

inline hid_t h5Real() { return sizeof(Real) == sizeof(double) ? H5T_NATIVE_DOUBLE : H5T_NATIVE_FLOAT; }
inline hid_t h5PosReal() { return sizeof(PosReal) == sizeof(double) ? H5T_NATIVE_DOUBLE : H5T_NATIVE_FLOAT; }

// rows a block: LAMINA_STREAM_ROWS (tests), default 2^21 (two blocks of 48 bytes a row are ~0.2 GB)
inline hsize_t snapshotBlockRows()
{
    long const n = Env::integer( "LAMINA_STREAM_ROWS", 0 );
    return n > 0 ? hsize_t( n ) : hsize_t( 1 ) << 21;
}

/* Any thread may end the run with an error while another is inside HDF5, which exit() takes down. A reader's calls hold
   this gate, and a handler registered after HDF5's own, so that it runs before them, waits for the one under way and lets no
   other start (recursive: a reader may end the run itself). (Never freed: exit() destroys statics.) */
inline std::recursive_mutex &snapshotReadGate() { static std::recursive_mutex *const gate = new std::recursive_mutex; return *gate; }
inline void snapshotReadsEndAtExit()
{
    static int const once = std::atexit( []() { snapshotReadGate().lock(); } );
    (void)once;
}

/* The chosen datasets of every segment, block by block in the snapshot's order (file after file, species after species: the
   general reader's order). The block after the one in use is read on a thread of its own, so the disk works while the caller
   does. No other thread may call HDF5 meanwhile (its library is not thread-safe). */
class SnapshotReader
{
public:
    struct Column
    {
        std::vector<char const *> names;   // the first one a segment holds
        int   cols;                        // values a row; 0: a 1-D dataset
        hid_t mem;                         // the type in memory
        bool  masses = false;              // left out (empty) where the header gives the segment's mass
    };
    struct Block
    {
        size_t at = 0, n = 0;              // its first row in the snapshot, its rows (0: the end)
        SnapshotSegment const *seg = nullptr;
        std::vector<std::vector<char>> data;
        template <typename T> T const *col(size_t const c) const { return reinterpret_cast<T const *>( data[c].data() ); }
        bool has(size_t const c) const { return not data[c].empty(); }
    };

    SnapshotReader(std::vector<SnapshotSegment> const &s, std::vector<Column> const &c) : segs( s ), columns( c ), rows( snapshotBlockRows() )
    {
        snapshotReadsEndAtExit();   // (the headers are read: HDF5's handlers are registered)
        std::lock_guard<std::recursive_mutex> gate( snapshotReadGate() );
        name.assign( segs.size(), std::vector<std::string>( columns.size() ) );
        for (size_t i = 0; i < segs.size(); ++i)   // every shape before any row: a bad file ends the run here
        {
            SnapshotSegment const &g = segs[i];
            H5File *file = HDF5_openReadOnly( g.file, "snapshot file" );
            {
                if ( H5Lexists( file->getId(), g.group.c_str(), H5P_DEFAULT ) <= 0 )
                    throwError( "No '" + g.group + "' in '" + g.file + "', whose header counts " + std::to_string( g.rows ) + " particles of it." );
                Group group = file->openGroup( g.group );
                for (size_t k = 0; k < columns.size(); ++k)
                {
                    if ( columns[k].masses and g.mass != 0. ) continue;
                    std::string all;
                    for (char const *n : columns[k].names)
                    {
                        all += ( all.empty() ? "'" : " nor '" ) + std::string( n ) + "'";
                        if ( name[i][k].empty() and H5Lexists( group.getId(), n, H5P_DEFAULT ) > 0 ) name[i][k] = n;
                    }
                    if ( name[i][k].empty() )
                        throwError( ( columns[k].masses ? "The header gives no common mass for '" + g.group + "' (MassTable = 0), but no "
                                                        : "No " ) + all + " dataset exists in '" + g.group + "' of '" + g.file + "'." );
                    DataSet const ds = group.openDataSet( name[i][k] );
                    HDF5_checkParticleDataset( ds, g.group.c_str(), name[i][k].c_str(), (long long)g.rows, columns[k].cols, g.file.c_str() );
                    std::string const why = hdf5filters::missing( ds.getId() );
                    if ( not why.empty() )
                        throwError( "HDF5 cannot read '" + g.group + "/" + name[i][k] + "' of '" + g.file + "': " + why + "." );
                }
            }
            delete file;
        }
    }
    ~SnapshotReader() { stop(); }
    SnapshotReader(SnapshotReader const &) = delete;
    SnapshotReader &operator=(SnapshotReader const &) = delete;

    // waits for the read under way and closes the files: before the run ends inside a loop over next() (exit() takes HDF5
    // down, and the read thread must not be in it then)
    void stop()
    {
        if ( pending.valid() ) pending.wait();
        std::lock_guard<std::recursive_mutex> gate( snapshotReadGate() );
        closeSegment();
    }

    // the next block, valid until the next call; null at the end
    Block const *next()
    {
        if ( not pending.valid() ) ask();
        std::string const bad = pending.get();
        if ( not bad.empty() ) throwError( bad );
        Block const &b = block[ahead];
        if ( b.n == 0 ) { pending = std::async( std::launch::deferred, []() { return std::string(); } ); return nullptr; }
        ahead ^= 1;
        ask();
        return &b;
    }

private:
    std::vector<SnapshotSegment> segs;
    std::vector<Column> columns;
    std::vector<std::vector<std::string>> name;   // [segment][column]: the dataset's name
    hsize_t rows;
    Block block[2];
    int ahead = 0;                                // the block being read
    std::future<std::string> pending;
    // the read thread's place (one at a time: each read starts after the one before it was taken)
    size_t seg = 0, at = 0;
    hsize_t lo = 0, step = 0;
    hid_t file = -1;
    std::vector<hid_t> ds;
    std::vector<h5rows::Chunks> chunks;           // of each

    void ask()
    {
        Block &b = block[ahead];
        pending = std::async( std::launch::async, [this, &b]() { dtfeAdoptCoreBudget(); return read( b ); } );
    }
    void closeSegment()
    {
        for (hid_t const d : ds) if ( d >= 0 ) H5Dclose( d );
        ds.clear();
        chunks.clear();
        if ( file >= 0 ) H5Fclose( file );
        file = -1;
    }
    std::string read(Block &b)
    {
        std::lock_guard<std::recursive_mutex> gate( snapshotReadGate() );
        b.n = 0;
        if ( seg < segs.size() and lo >= segs[seg].rows ) { closeSegment(); ++seg; lo = 0; }
        if ( seg >= segs.size() ) return "";
        SnapshotSegment const &g = segs[seg];
        if ( file < 0 )
        {
            file = H5Fopen( g.file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT );
            if ( file < 0 ) return "HDF5 cannot open '" + g.file + "'.";
            step = rows;
            chunks.resize( columns.size() );
            for (size_t k = 0; k < columns.size(); ++k)
            {
                ds.push_back( name[seg][k].empty() ? -1 : H5Dopen2( file, ( g.group + "/" + name[seg][k] ).c_str(), H5P_DEFAULT ) );
                h5rows::Layout L;   // whole chunks a block where they are inflated here: none twice
                if ( ds.back() >= 0 and h5rows::compressed( ds.back() ) and h5rows::layoutOf( ds.back(), L ) and L.chunk[0] > 1 )
                    step = std::max( step, ( ( rows + L.chunk[0] - 1 ) / L.chunk[0] ) * L.chunk[0] );
            }
        }
        hsize_t const m = std::min<hsize_t>( step, g.rows - lo );
        b.data.resize( columns.size() );
        for (size_t k = 0; k < columns.size(); ++k)
        {
            if ( name[seg][k].empty() ) { b.data[k].clear(); continue; }
            b.data[k].resize( size_t( m ) * size_t( std::max( 1, columns[k].cols ) ) * H5Tget_size( columns[k].mem ) );
            if ( ds[k] < 0 or not h5rows::read( ds[k], lo, m, columns[k].mem, b.data[k].data(), &chunks[k] ) )
                return "HDF5 cannot read the dataset '" + g.group + "/" + name[seg][k] + "' of '" + g.file
                       + "': the file is damaged (an interrupted download? fetch it again).";
        }
        b.at = at;
        b.n = size_t( m );
        b.seg = &g;
        lo += m;
        at += size_t( m );
        return "";
    }
};


#ifdef PHASE_SPACE
/* The initial positions of '--ps-lagrangian-input', found by ParticleID: 12 bytes a particle (float32, as the file is read)
   where the IDs are N consecutive values, else 20 bytes a particle, sorted. The file is read once: a particle's place in the
   table is its ID modulo N, which N consecutive IDs share out one each whatever the first of them is, and that they are
   consecutive is checked as they come. Other IDs show it in the first block of rows, as a rule. */
class InitialPositions
{
public:
    // reads them; N: the particles of the main file, which must be as many
    void load(User_options const &u, size_t const N, MESSAGE::Message &message)
    {
        std::string const &name = u.lagrangianInputFilename;
        bool const single = bfs::exists( name );
        auto fileOf = [&](int const i) { return single ? name : Gadget_header().filename( name, i ); };
        size_t total = 0;
        int files = readLagrangianFile( fileOf( 0 ), u, nullptr, nullptr, &total );
        if ( single ) files = 1;
        for (int i = 1; i < files; ++i) readLagrangianFile( fileOf( i ), u, nullptr, nullptr, &total );
        if ( total != N )
            throwError( "Particle count mismatch: main file has ", N, " particles, Lagrangian file has ", total, "." );
        message << "\nReading Lagrangian positions from '" << MESSAGE::cBlue() << name << MESSAGE::cReset() << "' ("
                << MESSAGE::cMagenta() << total << MESSAGE::cReset() << " particles, " << files << " file(s)) with ID matching...\n"
                << MESSAGE::Flush;
        unit = u.MpcValue;

        // every (x, id) of the file(s), a block at a time: HDF5 by blocks of rows, a binary file whole
        std::vector<SnapshotSegment> segs;
        Gadget_header header;
        bool const hdf5 = snapshotSegments( name, u, header, segs );
        // (until 'take' returns false)
        auto forBlocks = [&](auto &&take)
        {
            if ( hdf5 )
            {   // ('LatticeCoordinates': the undisplaced sites, which 'lamina zoom' writes beside its perturbed positions)
                SnapshotReader in( segs, { { { "ParticleIDs" }, 0, H5T_NATIVE_UINT64 },
                                           { { "LatticeCoordinates", "Coordinates" }, NO_DIM, H5T_NATIVE_FLOAT } } );
                while ( SnapshotReader::Block const *b = in.next() )
                    if ( not take( b->at, b->n, b->col<uint64_t>( 0 ), b->col<float>( 1 ) ) ) return;
                return;
            }
            std::vector<float> x;
            std::vector<uint64_t> id;
            size_t at = 0;
            for (int i = 0; i < files; ++i)
            {
                size_t n = 0, zero = 0;
                readLagrangianFile( fileOf( i ), u, nullptr, nullptr, &n );
                x.resize( n * NO_DIM );
                id.resize( n );
                readLagrangianFile( fileOf( i ), u, x.data(), id.data(), &zero );
                if ( not take( at, n, id.data(), x.data() ) ) return;
                at += n;
            }
        };

        uint64_t a = ~uint64_t( 0 ), z = 0;
        long long twice = 0;
        count = N;
        byID.reset( new float[N * NO_DIM] );
        std::vector<uint64_t> seen( N / 64 + 1, 0 );
        forBlocks( [&](size_t, size_t const n, uint64_t const *id, float const *x) {
            #pragma omp parallel for schedule(static) reduction(min:a) reduction(max:z)
            for (std::ptrdiff_t i = 0; i < std::ptrdiff_t( n ); ++i) { a = std::min( a, id[i] ); z = std::max( z, id[i] ); }
            if ( z - a >= N ) return false;                    // (more than N values: not consecutive)
            uint64_t const turn = a - a % N;                   // (the IDs are in [turn, turn + 2 N))
            #pragma omp parallel for schedule(static) reduction(+:twice)
            for (std::ptrdiff_t i = 0; i < std::ptrdiff_t( n ); ++i)
            {
                auto placeOf = [&](std::ptrdiff_t const j) { uint64_t const k = id[j] - turn; return size_t( k < N ? k : k - N ); };
                if ( i + AHEAD < std::ptrdiff_t( n ) ) __builtin_prefetch( byID.get() + placeOf( i + AHEAD ) * NO_DIM, 1 );
                size_t const slot = placeOf( i );
                uint64_t const bit = uint64_t( 1 ) << ( slot & 63 );
                if ( __atomic_fetch_or( &seen[slot >> 6], bit, __ATOMIC_RELAXED ) & bit ) { ++twice; continue; }
                for (int d = 0; d < NO_DIM; ++d) byID[slot * NO_DIM + size_t( d )] = x[size_t( i ) * NO_DIM + size_t( d )];
            }
            return true;
        } );
        std::vector<uint64_t>().swap( seen );
        minID = a;
        maxID = z;
        contiguous = maxID - minID + 1 == N;
        if ( contiguous )
        {
            message << "\t ID range is contiguous (" << MESSAGE::cMagenta() << minID << ".." << maxID << MESSAGE::cReset()
                    << "), using direct indexing.\n" << MESSAGE::Flush;
            if ( twice > 0 )
                throwError( twice, " particle(s) of the Lagrangian file '", name, "' repeat an ID another one has." );
            firstPlace = size_t( minID % N );
        }
        else
        {
            message << "\t IDs are non-contiguous, using sort-based matching.\n" << MESSAGE::Flush;
            byID.reset();
            sorted.resize( N );
            forBlocks( [&](size_t const at, size_t const n, uint64_t const *id, float const *x) {
                #pragma omp parallel for schedule(static)
                for (std::ptrdiff_t i = 0; i < std::ptrdiff_t( n ); ++i)
                {
                    Record &r = sorted[at + size_t( i )];
                    r.id = id[i];
                    for (int d = 0; d < NO_DIM; ++d) r.x[d] = x[size_t( i ) * NO_DIM + size_t( d )];
                }
                return true;
            } );
            #pragma omp parallel
            #pragma omp single
            sortByID( sorted.data(), sorted.data() + N );
        }
        message << "\t " << MESSAGE::cGreen() << "Lagrangian positions ready." << MESSAGE::cReset() << "\n" << MESSAGE::Flush;
    }

    // the bytes load() held at its peak
    double bytes() const { return double( count ) * ( contiguous ? 12.125 : double( sizeof(Record) ) ); }

    // a hint that 'find' is asked for this ID soon: the places of a snapshot's particles are all over the table
    static constexpr std::ptrdiff_t AHEAD = 24;
    void soon(uint64_t const id) const
    {
        if ( contiguous and id >= minID and id <= maxID ) __builtin_prefetch( byID.get() + placeOf( id ) * NO_DIM );
    }

    // the initial position of particle 'id' in Mpc (the general reader's arithmetic); false: the file has no such ID
    bool find(uint64_t const id, Real out[NO_DIM]) const
    {
        float const *x = nullptr;
        if ( contiguous )
        {
            if ( id < minID or id > maxID ) return false;
            x = byID.get() + placeOf( id ) * NO_DIM;
        }
        else
        {
            auto const it = std::lower_bound( sorted.begin(), sorted.end(), id, [](Record const &r, uint64_t const v) { return r.id < v; } );
            if ( it == sorted.end() or it->id != id ) return false;
            x = it->x;
        }
        for (int d = 0; d < NO_DIM; ++d)
        {
            out[d] = Real( x[d] );
            if ( unit != Real(1.) ) out[d] /= unit;
        }
        return true;
    }

private:
#pragma pack(push, 4)
    struct Record { uint64_t id; float x[NO_DIM]; };
#pragma pack(pop)
    // (tasks: the halves of a part side by side)
    static void sortByID(Record *const lo, Record *const hi)
    {
        auto const before = [](Record const &p, Record const &q) { return p.id < q.id; };
        if ( hi - lo < std::ptrdiff_t( 1 ) << 16 ) { std::sort( lo, hi, before ); return; }
        Record middle[9];
        for (int i = 0; i < 9; ++i) middle[i] = lo[( hi - lo - 1 ) / 8 * i];
        std::sort( middle, middle + 9, before );
        uint64_t const pivot = middle[4].id;
        Record *const m1 = std::partition( lo, hi, [pivot](Record const &r) { return r.id < pivot; } );
        Record *const m2 = std::partition( m1, hi, [pivot](Record const &r) { return r.id == pivot; } );
        #pragma omp task
        sortByID( lo, m1 );
        sortByID( m2, hi );
        #pragma omp taskwait
    }
    // the place in the table of an ID in [minID, maxID] (load)
    size_t placeOf(uint64_t const id) const { size_t const k = size_t( id - minID ) + firstPlace; return k < count ? k : k - count; }

    bool contiguous = false;
    uint64_t minID = 0, maxID = 0;
    size_t count = 0, firstPlace = 0;
    Real unit = Real(1.);
    std::unique_ptr<float[]> byID;
    std::vector<Record> sorted;
};
#endif

} // namespace snapshotrows
using namespace snapshotrows;

#endif
