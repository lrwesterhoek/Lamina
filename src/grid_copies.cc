// The copies of a run's grids made with them (grid_copies.h): the planes' way into them, their files and their records.
#include "grid_copies.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <numeric>
#include <shared_mutex>
#include <thread>

#include "analysis/base/copy_kernels.cc"      // (this unit's own copy: the programs do not link lamina's objects)
#include "env_knobs.h"
#include "field_table.h"
#include "gb_units.h"
#include "output_staging.h"

namespace gridCopies
{
namespace
{

constexpr size_t BRICK = 32;              // (analysis/grids/bricks.h: kBrick, kBricksFormat)
constexpr char const *BRICKS_FORMAT = "lamina-bricks-1";

double now() { return std::chrono::duration<double>( std::chrono::steady_clock::now().time_since_epoch() ).count(); }

// the field table's row of a grid file, null without one
fieldtable::Row const *rowOf(std::string const &suffix)
{
    std::string const s = suffix.compare( 0, 2, "a_" ) == 0 ? suffix.substr( 2 ) : suffix;
    for (fieldtable::Row const &r : fieldtable::kRows) if ( s == r.suffix ) return &r;
    return nullptr;
}

bool has(std::vector<Grid> const &grids, std::string const &suffix)
{
    return std::any_of( grids.begin(), grids.end(), [&](Grid const &g) { return g.suffix == suffix; } );
}

std::string passOf(std::string const &suffix) { return suffix.compare( 0, 2, "a_" ) == 0 ? "a_" : ""; }

// The rule of a grid's coarse copy (lamina's copy_mode, fieldset.cc, of the files the run writes); "" for none
std::string modeOf(std::string const &suffix, std::vector<Grid> const &grids)
{
    fieldtable::Row const *const row = rowOf( suffix );
    if ( row == nullptr or row->coarse[0] == '\0' ) return "";
    std::string const pass = passOf( suffix ), rule = row->coarse;
    if ( suffix == pass + "vel" ) return has( grids, pass + "den" ) ? "mass-vel" : "mean";
    if ( rule == "gas-mass" ) return has( grids, pass + "gasDen" ) ? rule : "mean";
    if ( rule != "mass" ) return rule;
    if ( not has( grids, pass + "den" ) ) return "mean";
    return has( grids, pass + "vel" ) ? "mass" : "mass-den";
}

bool isBricked(std::string const &suffix, int const fastRead)
{
    if ( fastRead == 1 ) return suffix == "a_den" or suffix == "a_vel" or suffix == "den" or suffix == "vel";
    return fastRead == 2 and rowOf( suffix ) != nullptr;
}

// the levels that divide n, in chains; and the planes of the grid that make whole planes of all of them
std::vector<std::vector<int>> chainsOf(std::vector<int> const &levels, size_t const n)
{
    std::vector<int> good;
    for (int const lv : levels) if ( lv > 0 and size_t( lv ) < n and n % size_t( lv ) == 0 ) good.push_back( lv );
    return lamina::coarse_chains( good );
}
size_t planesOf(std::vector<std::vector<int>> const &chains, size_t const n)
{
    size_t planes = 1;
    for (auto const &c : chains) planes = std::lcm( planes, n / size_t( c.back() ) );
    return planes;
}

size_t bricksAcross(size_t const n) { return ( n + BRICK - 1 ) / BRICK; }

// Memory of zeros (without a pass over it), null where there is none
struct Free { void operator()(char *const p) const { std::free( p ); } };
typedef std::unique_ptr<char, Free> Bytes;
Bytes zeros(size_t const bytes) { return Bytes( static_cast<char*>( std::calloc( bytes, 1 ) ) ); }

bool writeAt(int const fd, void const *const data, size_t bytes, size_t at)
{
    char const *p = static_cast<char const*>( data );
    while ( bytes )
    {
        ssize_t const w = ::pwrite( fd, p, std::min( bytes, size_t( 1 ) << 26 ), off_t( at ) );
        if ( w < 0 and errno == EINTR ) continue;
        if ( w <= 0 ) return false;
        p += w; at += size_t( w ); bytes -= size_t( w );
    }
    return true;
}

struct Stamp { long long size = -1, mtime = -1; };
Stamp stampOf(std::string const &path)          // (lamina's file_stamp, analysis/base/util.cc)
{
    struct stat st;
    Stamp s;
    if ( ::stat( path.c_str(), &st ) != 0 ) return s;
    s.size = (long long)st.st_size;
#if defined(__APPLE__)
    s.mtime = (long long)st.st_mtimespec.tv_sec * 1000000000LL + (long long)st.st_mtimespec.tv_nsec;
#elif defined(_WIN32)
    s.mtime = (long long)st.st_mtime * 1000000000LL;
#else
    s.mtime = (long long)st.st_mtim.tv_sec * 1000000000LL + (long long)st.st_mtim.tv_nsec;
#endif
    return s;
}

std::string quoted(std::string const &s)
{
    std::string q = "\"";
    for (char const c : s)
    {
        if ( c == '"' or c == '\\' ) { q += '\\'; q += c; }
        else if ( (unsigned char)c < 0x20 ) { char b[8]; std::snprintf( b, sizeof b, "\\u%04x", unsigned( (unsigned char)c ) ); q += b; }
        else q += c;
    }
    return q + "\"";
}

bool writeText(std::string const &path, std::string const &text)
{
    std::string const part = outputStageUnfinished( path );
    FILE *f = std::fopen( part.c_str(), "wb" );
    if ( f == nullptr ) return false;
    bool good = std::fwrite( text.data(), 1, text.size(), f ) == text.size();
    good = std::fclose( f ) == 0 and good;
    if ( not good or lamina_rename( part.c_str(), path.c_str() ) != 0 ) { std::remove( part.c_str() ); return false; }
    return true;
}

// the copies in the making (a run has one set), for tryAgain()
std::atomic<Maker::Data*> inTheMaking{ nullptr };

} // namespace

// ------------------------------------------------------------------------------------------------------------------- what it holds

struct Maker::Data
{
    struct Copy { std::string path; int fd = -1; };       // '<path>.unfinished.<pid>'
    struct File
    {
        std::string suffix, mode;                         // (mode: of its coarse copies, "" for none)
        size_t bytes = 0, values = 1;                     // of a cell
        bool bricked = false, out = false;                // (out: not written after all)
        std::vector<std::vector<Copy>> coarse;            // by chain and level
        Copy brick;
        size_t groupAt = 0, rowAt = 0;                    // where its planes begin in a group's memory, and its bricks in a row's
        void const *memory = nullptr;                     // whole()
    };
    // Planes that are made into copies together: a group of x-planes of the coarse copies, or a row of bricks
    struct Block
    {
        Bytes memory;
        size_t cells = 0;                                 // those that are in
        int users = 0;                                    // threads that copy into it
        bool dropped = false;
        size_t touched = 0, begun = 0;                    // on the clock below
    };
    struct Kind
    {
        size_t planes = 0, bytes = 0, files = 0;          // of a block: its planes, its memory, the grids in it
        int most = 0, held = 0;                           // blocks in memory
        size_t clock = 0, lastBegun = 0;                  // ... and when the last one that was completed was begun
        std::map<size_t, std::shared_ptr<Block>> open;
        std::vector<Bytes> spare;
        std::condition_variable written;                  // a block's memory has come back
        enum State : unsigned char { NONE, OPEN, MADE, MISSED };
        std::vector<unsigned char> state;                 // by block
    };

    std::string output;
    size_t n = 0, valueBytes = 4, plane = 0;
    int threads = 1;
    Want want;
    std::vector<std::vector<int>> chains;
    std::vector<File> file;
    Kind group, row;
    std::mutex m;
    std::string error;                                    // the first thing that went wrong: no copies then
    std::atomic<bool> failed{ false };
    std::shared_mutex writing;                            // shared: a thread writes to a copy; whole: the copies' files go
    size_t again = 0;                                     // planes read from the files again
    std::atomic<long> microseconds{ 0 };                  // of the threads that made them
    double againSec = 0.;
    bool inMemory = false;                                // whole()

    ~Data();
    std::string folder(std::string const &name) const
    {
        size_t const slash = output.find_last_of( '/' );
        return ( slash == std::string::npos ? std::string() : output.substr( 0, slash + 1 ) ) + name;
    }
    std::string coarseFolder(int const level) const { return folder( "coarse" + std::to_string( level ) ); }
    std::string base() const { return outputStageBaseOf( output ); }
    template <class F> void eachCopy(F const &f)
    {
        for (File &g : file)
        {
            for (auto &chain : g.coarse) for (Copy &c : chain) f( c );
            f( g.brick );
        }
    }
    void remove(Copy &c)
    {
        if ( c.fd >= 0 ) ::close( c.fd );
        c.fd = -1;
        if ( not c.path.empty() ) std::remove( outputStageUnfinished( c.path ).c_str() );
        c.path.clear();
    }
    void drop() { eachCopy( [&](Copy &c) { remove( c ); } ); }
    // no copies, and none of their files any more: the disk they took is for the grids
    void fail(std::string const &what)
    {
        {
            std::lock_guard<std::mutex> const lock( m );
            if ( error.empty() ) error = what;
            failed = true;
        }
        std::lock_guard<std::shared_mutex> const lock( writing );
        drop();
    }
    bool write(Copy const &c, void const *data, size_t const bytes, size_t const at)
    {
        std::string why;
        {
            std::shared_lock<std::shared_mutex> const lock( writing );
            if ( failed ) return false;
            if ( writeAt( c.fd, data, bytes, at ) ) return true;
            why = "'" + c.path + "' could not be written: " + std::strerror( errno );
        }
        fail( why );
        return false;
    }
    bool open(Copy &c, std::string const &path)
    {
        c.path = path;
        std::string const part = outputStageUnfinished( path );
        c.fd = ::open( part.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644 );
        if ( c.fd >= 0 ) return true;
        fail( "'" + part + "' could not be opened: " + std::strerror( errno ) );
        c.path.clear();
        return false;
    }

    void sizes(std::vector<Grid> const &grids);
    double copyBytes() const;
    bool openFiles();
    File *find(std::string const &suffix)
    {
        for (File &g : file) if ( g.suffix == suffix ) return &g;
        return nullptr;
    }
    // the coarse copies of grid g from group 'at' of its planes: 'data' (and the density's and the velocity's) from its first one on
    void coarse(File const &g, size_t at, char const *data, char const *density, char const *velocity);
    void groupFrom(size_t at, char const *memory);        // ... of all grids, as a block holds them
    void rowFrom(size_t at, char *memory);
    size_t rowBytes(File const &g) const { size_t const nb = bricksAcross( n ); return nb * nb * BRICK * BRICK * BRICK * g.bytes; }
    // Row 'at' of grid g's bricks. The padding is zero as the memory was at first: no cell goes there, but those of a whole row do where
    // the last one has no planes
    bool writeRow(File const &g, size_t const at, char *const memory)
    {
        size_t const planes = std::min( BRICK, n - at * BRICK ), bytes = BRICK * BRICK * g.bytes, nb = bricksAcross( n );
        for (size_t b = 0; b < nb * nb and planes < BRICK; ++b) std::memset( memory + ( b * BRICK + planes ) * bytes, 0, ( BRICK - planes ) * bytes );
        return write( g.brick, memory, rowBytes( g ), at * rowBytes( g ) );
    }

    std::shared_ptr<Block> take(Kind &k, size_t at);
    template <class Make> void put(Kind &k, size_t at, std::shared_ptr<Block> const &b, size_t cells, Make const &make);
    void release(Kind &k, Block &b) { k.spare.push_back( std::move( b.memory ) ); --k.held; k.written.notify_all(); }
    std::vector<size_t> leftOf(Kind const &k) const
    {
        std::vector<size_t> left;
        for (size_t b = 0; b < k.state.size(); ++b) if ( k.state[b] != Kind::MADE ) left.push_back( b );
        return left;
    }
    std::string place();
};

Maker::Data::~Data()
{
    Data *me = this;
    inTheMaking.compare_exchange_strong( me, nullptr );
    drop();
}

void Maker::Data::sizes(std::vector<Grid> const &grids)
{
    chains = chainsOf( want.levels, n );
    group.planes = planesOf( chains, n );
    row.planes = BRICK;
    for (Grid const &g : grids)
    {
        File f;
        f.suffix = g.suffix; f.values = g.values; f.bytes = g.values * valueBytes;
        if ( not chains.empty() ) f.mode = modeOf( g.suffix, grids );
        f.bricked = isBricked( g.suffix, want.fastRead );
        if ( not f.mode.empty() ) { f.groupAt = group.bytes; group.bytes += group.planes * plane * f.bytes; ++group.files; }
        if ( f.bricked ) { f.rowAt = row.bytes; row.bytes += rowBytes( f ); ++row.files; }
        file.push_back( f );
    }
}

double Maker::Data::copyBytes() const
{
    double all = 0.;
    for (File const &g : file)
    {
        if ( not g.mode.empty() )
            for (auto const &c : chains) for (int const lv : c) all += double( lv ) * double( lv ) * double( lv ) * double( g.bytes );
        if ( g.bricked ) all += double( rowBytes( g ) ) * double( bricksAcross( n ) );
    }
    return all;
}

bool Maker::Data::openFiles()
{
    auto const folderFor = [&](std::string const &f)
    {
        if ( ::mkdir( f.c_str(), 0755 ) == 0 or errno == EEXIST ) return true;
        fail( "the folder '" + f + "' could not be made: " + std::strerror( errno ) );
        return false;
    };
    for (auto const &c : chains) for (int const lv : c) if ( group.files and not folderFor( coarseFolder( lv ) ) ) return false;
    if ( row.files and not folderFor( folder( "bricks" ) ) ) return false;
    for (File &g : file)
    {
        if ( not g.mode.empty() )
            for (auto const &c : chains)
            {
                g.coarse.emplace_back( c.size() );
                for (size_t li = 0; li < c.size(); ++li)
                    if ( not open( g.coarse.back()[li], coarseFolder( c[li] ) + "/" + base() + "." + g.suffix ) ) return false;
            }
        if ( g.bricked and not open( g.brick, folder( "bricks" ) + "/" + base() + "." + g.suffix ) ) return false;
    }
    return true;
}

// ------------------------------------------------------------------------------------------------------------------- the copies' bytes

void Maker::Data::coarse(File const &g, size_t const at, char const *const data, char const *const density, char const *const velocity)
{
    static thread_local std::vector<std::vector<char>> made;
    for (size_t ci = 0; ci < chains.size(); ++ci)
    {
        lamina::CoarseRule rule;
        rule.mode = g.mode; rule.n = int64_t( n ); rule.ncomp = int64_t( g.values ); rule.item = int( valueBytes ); rule.levels = chains[ci];
        size_t const planes = size_t( rule.planes() ), nl = rule.levels.size();
        std::vector<void const*> a( planes ), d( planes, nullptr ), v( planes, nullptr );
        std::vector<void*> to( nl );
        made.resize( std::max( made.size(), nl ) );
        for (size_t sub = 0; sub * planes < group.planes; ++sub)      // (the chain's own groups in this one)
        {
            for (size_t p = 0; p < planes; ++p)
            {
                size_t const u = ( sub * planes + p ) * plane;
                a[p] = data + u * g.bytes;
                if ( density ) d[p] = density + u * valueBytes;
                if ( velocity ) v[p] = velocity + u * 3 * valueBytes;
            }
            for (size_t li = 0; li < nl; ++li)
            {
                made[li].resize( size_t( rule.layers( li ) ) * rule.layer_bytes( li ) );
                to[li] = made[li].data();
            }
            lamina::coarse_rows( rule, 0, rule.row_blocks(), a.data(), density ? d.data() : nullptr, velocity ? v.data() : nullptr, to.data() );
            size_t const first = at * ( group.planes / planes ) + sub;
            for (size_t li = 0; li < nl; ++li)
            {
                size_t const bytes = size_t( rule.layers( li ) ) * rule.layer_bytes( li );
                if ( not write( g.coarse[ci][li], made[li].data(), bytes, first * bytes ) ) return;
            }
        }
    }
}

void Maker::Data::groupFrom(size_t const at, char const *const memory)
{
    for (File const &g : file)
    {
        if ( g.mode.empty() or g.out or failed ) continue;
        std::string const pass = passOf( g.suffix );
        bool const weighted = g.mode != "mean" and g.mode != "or";
        File const *const den = weighted ? find( pass + ( g.mode == "gas-mass" ? "gasDen" : "den" ) ) : nullptr, *const vel = g.mode == "mass" ? find( pass + "vel" ) : nullptr;
        coarse( g, at, memory + g.groupAt, den ? memory + den->groupAt : nullptr, vel ? memory + vel->groupAt : nullptr );
    }
}

void Maker::Data::rowFrom(size_t const at, char *const memory)
{
    for (File const &g : file)
        if ( g.bricked and not g.out and not failed ) writeRow( g, at, memory + g.rowAt );
}

// ------------------------------------------------------------------------------------------------------------------- plane by plane

// Block 'at', to copy into: a new one where the memory allows, which it does again once a full one is written; else in the place of one that
// got stuck (a plane of it comes only at the end: the box's first ones); null where there is none, and it is made from the files at the end
std::shared_ptr<Maker::Data::Block> Maker::Data::take(Kind &k, size_t const at)
{
    std::unique_lock<std::mutex> lock( m );
    unsigned char &state = k.state[at];
    k.written.wait( lock, [&]() { return state != Kind::NONE or k.held < k.most or size_t( k.held ) == k.open.size(); } );
    if ( state == Kind::NONE )
    {
        if ( k.held >= k.most )
        {
            auto stuck = k.open.end();
            for (auto i = k.open.begin(); i != k.open.end(); ++i)
                if ( i->second->users == 0 and i->second->begun < k.lastBegun and ( stuck == k.open.end() or i->second->touched < stuck->second->touched ) ) stuck = i;
            if ( stuck != k.open.end() )
            {
                k.state[stuck->first] = Kind::MISSED;
                stuck->second->dropped = true;
                release( k, *stuck->second );
                k.open.erase( stuck );
            }
        }
        if ( k.held < k.most )
        {
            std::shared_ptr<Block> const b = std::make_shared<Block>();
            if ( not k.spare.empty() ) { b->memory = std::move( k.spare.back() ); k.spare.pop_back(); }
            else b->memory = zeros( k.bytes );
            if ( b->memory )
            {
                b->begun = ++k.clock;
                k.open[at] = b;
                ++k.held;
            }
        }
        state = k.open.count( at ) ? Kind::OPEN : Kind::MISSED;
        k.written.notify_all();                           // (who waits for this one too)
    }
    if ( state != Kind::OPEN ) return nullptr;
    std::shared_ptr<Block> const b = k.open[at];
    ++b->users;
    b->touched = ++k.clock;
    return b;
}

// ... whose cells are in it: the copies, once they are all there
template <class Make>
void Maker::Data::put(Kind &k, size_t const at, std::shared_ptr<Block> const &b, size_t const cells, Make const &make)
{
    size_t const planes = std::min( k.planes, n - at * k.planes );
    {
        std::lock_guard<std::mutex> const lock( m );
        --b->users;
        b->cells += cells;
        if ( b->cells < planes * plane * k.files or b->dropped ) return;
        k.open.erase( at );
        k.lastBegun = std::max( k.lastBegun, b->begun );
    }
    make( at, b->memory.get() );
    std::lock_guard<std::mutex> const lock( m );
    if ( k.state[at] == Kind::OPEN ) k.state[at] = Kind::MADE;       // (else changed since)
    release( k, *b );
}

void Maker::cells(std::string const &suffix, size_t const u, size_t const from, size_t const cells, void const *const data)
{
    if ( d->failed ) return;
    Data::File const *const g = d->find( suffix );
    if ( g == nullptr ) return;
    double const t0 = now();
    if ( not g->mode.empty() )
    {
        size_t const at = u / d->group.planes;
        if ( auto const b = d->take( d->group, at ) )
        {
            std::memcpy( b->memory.get() + g->groupAt + ( ( u - at * d->group.planes ) * d->plane + from ) * g->bytes, data, cells * g->bytes );
            d->put( d->group, at, b, cells, [&](size_t const i, char const *const memory) { d->groupFrom( i, memory ); } );
        }
    }
    if ( g->bricked )
    {
        size_t const at = u / BRICK;
        if ( auto const b = d->take( d->row, at ) )
        {
            lamina::brick_cells( b->memory.get() + g->rowAt, data, int64_t( d->n ), int64_t( g->bytes ), int64_t( BRICK ), int64_t( u - at * BRICK ),
                                 int64_t( from ), int64_t( cells ) );
            d->put( d->row, at, b, cells, [&](size_t const i, char *const memory) { d->rowFrom( i, memory ); } );
        }
    }
    d->microseconds += long( 1e6 * ( now() - t0 ) );
}

void Maker::changed(size_t const u)
{
    std::lock_guard<std::mutex> const lock( d->m );
    if ( d->group.files ) d->group.state[u / d->group.planes] = Data::Kind::MISSED;
    if ( d->row.files ) d->row.state[u / BRICK] = Data::Kind::MISSED;
}

void Maker::leaveOut(std::string const &suffix)
{
    Data::File *const g = d->find( suffix );
    if ( g == nullptr ) return;
    g->out = true;
    for (auto &chain : g->coarse) for (Data::Copy &c : chain) d->remove( c );
    d->remove( g->brick );
}

void Maker::finish(Reader const &read)
{
    double const t0 = now();
    std::vector<size_t> const groups = d->group.files ? d->leftOf( d->group ) : std::vector<size_t>(), rows = d->row.files ? d->leftOf( d->row ) : std::vector<size_t>();
    for (Data::Kind *const k : { &d->group, &d->row }) { k->open.clear(); k->spare.clear(); }
    size_t const n = d->n, plane = d->plane;
    if ( not groups.empty() and not d->failed )
    {   // (as many at a time as the copies had memory for)
        [[maybe_unused]] int const at_once = std::max( 1, std::min( d->threads, d->group.most ) );
        std::atomic<size_t> next{ 0 };
        #pragma omp parallel num_threads( at_once )
        {
            Bytes const memory = zeros( d->group.bytes );
            if ( not memory ) d->fail( "no memory for them" );
            for (size_t i; ( i = next++ ) < groups.size() and not d->failed; )
            {
                for (Data::File const &g : d->file)
                    if ( not g.mode.empty() and not g.out and not d->failed
                         and not read( g.suffix, groups[i] * d->group.planes, d->group.planes, memory.get() + g.groupAt ) )
                        d->fail( "'." + g.suffix + "' could not be read again" );
                if ( not d->failed ) d->groupFrom( groups[i], memory.get() );
            }
        }
    }
    if ( not rows.empty() and not d->failed )
        for (Data::File const &g : d->file)                // (one grid's row at a time)
        {
            if ( not g.bricked or g.out ) continue;
            size_t const bytes = d->rowBytes( g );
            Bytes const memory = zeros( bytes );
            if ( not memory ) { d->fail( "no memory for them" ); break; }
            for (size_t const r : rows)
            {
                if ( d->failed ) break;
                long const planes = long( std::min( BRICK, n - r * BRICK ) );
                #pragma omp parallel num_threads( std::max( 1, std::min( d->threads, 4 ) ) )
                {
                    std::vector<char> one( plane * g.bytes );
                    #pragma omp for schedule(dynamic, 1)
                    for (long lx = 0; lx < planes; ++lx)
                    {
                        if ( d->failed ) continue;
                        if ( not read( g.suffix, r * BRICK + size_t( lx ), 1, one.data() ) ) d->fail( "'." + g.suffix + "' could not be read again" );
                        else lamina::brick_cells( memory.get(), one.data(), int64_t( n ), int64_t( g.bytes ), int64_t( BRICK ), lx, 0, int64_t( plane ) );
                    }
                }
                if ( not d->failed ) d->writeRow( g, r, memory.get() );
            }
        }
    d->again = groups.size() * d->group.planes + std::min( rows.size() * BRICK, n );
    d->againSec = now() - t0;
}

// ------------------------------------------------------------------------------------------------------------------- grids in memory

void Maker::whole(std::string const &suffix, void const *const data, size_t const bytes)
{
    Data::File *const g = d->find( suffix );
    d->inMemory = true;
    if ( g == nullptr or d->failed ) return;
    if ( bytes != d->n * d->plane * g->bytes ) return d->fail( "'." + suffix + "' is not " + std::to_string( d->n ) + "^3 cells" );
    double const t0 = now();
    g->memory = data;
    size_t const n = d->n, plane = d->plane;
    char const *const all = static_cast<char const*>( data );
    if ( not g->mode.empty() )
    {
        std::string const pass = passOf( suffix );
        bool const weighted = g->mode != "mean" and g->mode != "or";
        Data::File const *const den = weighted ? d->find( pass + ( g->mode == "gas-mass" ? "gasDen" : "den" ) ) : nullptr,
                         *const vel = g->mode == "mass" ? d->find( pass + "vel" ) : nullptr;
        if ( ( den and den->memory == nullptr ) or ( vel and vel->memory == nullptr ) ) d->fail( "'." + suffix + "' came before the grids that weight it" );
        size_t const f = d->group.planes;
        long const groups = d->failed ? 0 : long( n / f );
        #pragma omp parallel for schedule(dynamic, 1)
        for (long i = 0; i < groups; ++i)
        {
            size_t const at = size_t( i ) * f * plane;
            if ( not d->failed ) d->coarse( *g, size_t( i ), all + at * g->bytes, den ? static_cast<char const*>( den->memory ) + at * d->valueBytes : nullptr,
                                            vel ? static_cast<char const*>( vel->memory ) + at * 3 * d->valueBytes : nullptr );
        }
    }
    if ( g->bricked )
    {
        size_t const nb = bricksAcross( n );
        Bytes const memory = zeros( d->rowBytes( *g ) );
        if ( not memory ) d->fail( "no memory for them" );
        for (size_t r = 0; r < nb and not d->failed; ++r)
        {
            long const planes = long( std::min( BRICK, n - r * BRICK ) );
            #pragma omp parallel for schedule(static)
            for (long by = 0; by < long( nb ); ++by)
                for (long lx = 0; lx < planes; ++lx)
                {
                    size_t const from = size_t( by ) * BRICK * n, cells = std::min( BRICK, n - size_t( by ) * BRICK ) * n;
                    lamina::brick_cells( memory.get(), all + ( ( r * BRICK + size_t( lx ) ) * plane + from ) * g->bytes, int64_t( n ), int64_t( g->bytes ),
                                         int64_t( BRICK ), lx, int64_t( from ), int64_t( cells ) );
                }
            d->writeRow( *g, r, memory.get() );
        }
    }
    d->againSec += now() - t0;
}

// ------------------------------------------------------------------------------------------------------------------- begin and end

bool isGrid(std::string const &suffix) { return rowOf( suffix ) != nullptr; }

Maker::Maker() : d( new Data ) {}
Maker::~Maker() {}

Memory memory(size_t const n, size_t const valueBytes, std::vector<Grid> const &grids, Want const &want, int const threads)
{
    Memory M;
    if ( not want.any() ) return M;
    Maker::Data d;
    d.n = n; d.plane = n * n; d.valueBytes = valueBytes; d.want = want;
    d.sizes( grids );
    double const group = d.group.files ? double( d.group.bytes ) : 0., row = d.row.files ? double( d.row.bytes ) : 0.;
    M.least = 2. * group + 2. * row;
    // (each thread has a group of planes in hand, and hands in up to 8 planes at a time)
    M.most = double( threads + 2 ) * group + ( 2. + std::ceil( 8. * double( threads ) / double( BRICK ) ) ) * row;
    M.most = std::min( M.most, double( n ) * double( n ) * double( n ) * std::accumulate( d.file.begin(), d.file.end(), 0., [](double const s, Maker::Data::File const &g)
                                                    { return s + double( g.bytes ) * ( double( not g.mode.empty() ) + double( g.bricked ) ); } ) );
    M.least = std::min( M.least, M.most );
    return M;
}

std::unique_ptr<Maker> Maker::make(std::string const &output, size_t const n, size_t const valueBytes, std::vector<Grid> const &grids, double const others,
                                   Want const &asked, double const given, int const threads, std::string &said)
{
    double const room = Env::real( "LAMINA_TEST_COPIES_ROOM", given );        // (tests)
    std::unique_ptr<Maker> M;
    if ( not asked.any() ) return M;
    auto const none = [&](std::string const &why) { said = "No coarse or fast-read copies: " + why + "."; M.reset(); return std::move( M ); };
    if ( n == 0 ) return none( "they are made of whole 3D grids with as many cells along each axis, in binary files" );
    if ( not has( grids, "a_den" ) and not has( grids, "den" ) ) return none( "the run writes no density grid" );        // (as lamina has it)
    struct statvfs disk;
    double free = -1.;
    if ( char const *const set = Env::value( "LAMINA_FREE_DISK_GB" ) ) free = std::atof( set ) * gb::kDisk;               // (tests)
    else if ( ::statvfs( outputStageDirOf( output ).c_str(), &disk ) == 0 ) free = double( disk.f_bavail ) * double( disk.f_frsize );
    Want want = asked;
    for (;;)
    {
        M.reset( new Maker );
        Data &d = *M->d;
        d.output = output; d.n = n; d.plane = n * n; d.valueBytes = valueBytes; d.want = want; d.threads = std::max( 1, threads );
        d.sizes( grids );
        if ( d.group.files + d.row.files == 0 ) return said.empty() ? none( "no '--coarse-copies' that divides the grid" ) : ( M.reset(), std::move( M ) );
        // the disk holds the old files beside the new ones until those are whole
        double grown = others, replaced = 0.;
        auto const file = [&](std::string const &path, double const bytes)
        {
            grown += bytes;
            if ( Stamp const old = stampOf( path ); old.size > 0 ) replaced += double( old.size );
        };
        for (Data::File const &g : d.file)
        {
            file( output + "." + g.suffix, double( n ) * double( n * n ) * double( g.bytes ) );
            if ( not g.mode.empty() )
                for (auto const &c : d.chains) for (int const lv : c) file( d.coarseFolder( lv ) + "/" + d.base() + "." + g.suffix, double( lv ) * double( lv ) * double( lv ) * double( g.bytes ) );
            if ( g.bricked ) file( d.folder( "bricks" ) + "/" + d.base() + "." + g.suffix, double( d.rowBytes( g ) * bricksAcross( n ) ) );
        }
        bool const full = free >= 0. and free < grown + gb::kDisk, kept = want.fastRead == 0 or not ( want.keepFree > 0. ) or free < 0. or free - grown + replaced >= want.keepFree;
        if ( not full and kept ) break;
        if ( want.fastRead == 0 ) return none( "the disk has " + gb::disk( free ) + " free, and they take " + gb::disk( d.copyBytes() ) + " beside the grids" );
        said = "No fast-read copies: they would leave less than " + gb::disk( full ? gb::kDisk : want.keepFree ) + " of the disk free.";
        want.fastRead = 0;
        if ( not want.any() ) { M.reset(); return M; }
    }
    Data &d = *M->d;
    if ( not d.openFiles() ) return none( d.error );
    inTheMaking = &d;
    // the blocks that the memory holds: rows of bricks up to half of it, groups of planes in the rest
    double const each[2] = { d.group.files ? double( d.group.bytes ) : 0., d.row.files ? double( d.row.bytes ) : 0. };
    int const rows = each[1] > 0. ? 2 + int( ( 8 * size_t( d.threads ) + BRICK - 1 ) / BRICK ) : 0, groupsMost = each[0] > 0. ? d.threads + 2 : 0;
    d.row.most = each[1] > 0. ? int( std::min( double( rows ), std::floor( ( each[0] > 0. ? std::max( room - double( groupsMost ) * each[0], room / 2. ) : room ) / each[1] ) ) ) : 0;
    d.group.most = each[0] > 0. ? int( std::min( double( groupsMost ), std::floor( ( room - double( d.row.most ) * each[1] ) / each[0] ) ) ) : 0;
    d.row.most = std::max( 0, d.row.most ); d.group.most = std::max( 0, d.group.most );
    for (Data::Kind *const k : { &d.group, &d.row })
        if ( k->files ) k->state.assign( ( n + k->planes - 1 ) / k->planes, Data::Kind::NONE );
    return M;
}

std::string Maker::summary() const
{
    char b[256];
    std::string levels;
    if ( d->group.files )
        for (auto const &c : d->chains) for (int const lv : c) levels += ( levels.empty() ? "" : ", " ) + std::to_string( lv ) + "^3";
    std::string s;
    if ( d->group.files ) s += "coarse copies (" + levels + ") of " + std::to_string( d->group.files ) + " grids";
    if ( d->row.files ) s += ( s.empty() ? "" : " and " ) + std::string( "fast-read copies of " ) + std::to_string( d->row.files );
    std::snprintf( b, sizeof b, ": %s, %.1f s of the threads that computed them", gb::disk( d->copyBytes() ).c_str(), 1e-6 * double( d->microseconds.load() ) );
    s += d->microseconds.load() ? b : ": " + gb::disk( d->copyBytes() );
    if ( d->again ) std::snprintf( b, sizeof b, ", %zu of their planes read back at the end in %.1f s", d->again, d->againSec );
    else if ( d->inMemory ) std::snprintf( b, sizeof b, ", %.1f s", d->againSec );
    return d->again or d->inMemory ? s + b : s;
}

// The copies' own names, then the records that vouch for them: the fields and their order are lamina's (tool_coarse.cc, bricks.cc)
std::string Maker::Data::place()
{
    if ( failed ) return error;
    if ( inMemory )                                       // (a grid that the run only might have written)
        for (File &g : file)
            if ( g.memory == nullptr )
            {
                g.out = true;
                for (auto &chain : g.coarse) for (Copy &c : chain) remove( c );
                remove( g.brick );
            }
    bool closed = true;
    eachCopy( [&](Copy &c) { if ( c.fd >= 0 and ::close( c.fd ) != 0 ) closed = false; c.fd = -1; } );
    if ( not closed ) return std::string( "they could not be written: " ) + std::strerror( errno );
    std::vector<File const*> sorted;                       // by suffix, as lamina's records have them
    for (File const &g : file) if ( not g.out ) sorted.push_back( &g );
    std::sort( sorted.begin(), sorted.end(), [](File const *a, File const *b) { return a->suffix < b->suffix; } );
    auto const stampText = [](Stamp const &s) { return "\"size\": " + std::to_string( s.size ) + ", \"mtime_ns\": " + std::to_string( s.mtime ); };
    auto const put = [&](Copy &c) -> bool
    {
        std::string const part = outputStageUnfinished( c.path );
        if ( lamina_rename( part.c_str(), c.path.c_str() ) != 0 ) return false;
        c.path.clear();
        return true;
    };
    std::map<std::string, Stamp> grid;
    for (File const *const g : sorted) grid[g->suffix] = stampOf( output + "." + g->suffix );
    for (size_t ci = 0; ci < chains.size() and group.files; ++ci)
        for (size_t li = 0; li < chains[ci].size(); ++li)
        {
            std::string const stamp = coarseFolder( chains[ci][li] ) + "/" + base() + ".coarse.json";
            std::remove( stamp.c_str() );                  // (nothing old stays trusted)
            std::string files;
            for (File const *const g : sorted)
            {
                if ( g->mode.empty() ) continue;
                File &mine = *find( g->suffix );
                if ( not put( mine.coarse[ci][li] ) ) return std::string( "a copy could not be put in its place: " ) + std::strerror( errno );
                std::string deps;
                if ( g->mode != "mean" and g->mode != "or" )
                    for (char const *const dep : { "den", "vel", "gasDen" })
                    {
                        std::string const other = passOf( g->suffix ) + dep;
                        if ( ( g->mode == "gas-mass" ) != ( std::string( dep ) == "gasDen" ) or other == g->suffix ) continue;
                        Stamp const s = grid.count( other ) ? grid[other] : stampOf( output + "." + other );
                        if ( s.size >= 0 ) deps += ( deps.empty() ? "" : ", " ) + quoted( other ) + ": {" + stampText( s ) + "}";
                    }
                files += ( files.empty() ? "" : "," ) + std::string( "\n  " ) + quoted( g->suffix ) + ": {" + stampText( grid[g->suffix] ) + ", \"mode\": " + quoted( g->mode )
                         + ( deps.empty() ? "" : ", \"deps\": {" + deps + "}" ) + "}";
            }
            if ( not writeText( stamp, "{\"prefix\": " + quoted( base() ) + ", \"level\": " + std::to_string( chains[ci][li] ) + ", \"n\": " + std::to_string( n )
                                       + ", \"itemsize\": " + std::to_string( valueBytes ) + ", \"files\": {" + files + "\n}}\n" ) )
                return "'" + stamp + "' could not be written: " + std::strerror( errno );
        }
    if ( row.files )
    {
        std::string const stamp = folder( "bricks" ) + "/" + base() + ".bricks.json";
        std::remove( stamp.c_str() );
        std::string files;
        for (File const *const g : sorted)
        {
            if ( not g->bricked ) continue;
            if ( not put( find( g->suffix )->brick ) ) return std::string( "a copy could not be put in its place: " ) + std::strerror( errno );
            fieldtable::Row const *const r = rowOf( g->suffix );
            size_t const values = r != nullptr and g->bytes % size_t( r->ncomp ) == 0 ? size_t( r->ncomp ) : g->values;
            files += ( files.empty() ? "" : "," ) + std::string( "\n  " ) + quoted( g->suffix ) + ": {" + stampText( grid[g->suffix] ) + ", \"ncomp\": " + std::to_string( values )
                     + ", \"itemsize\": " + std::to_string( g->bytes / values ) + ", \"bytes\": " + std::to_string( rowBytes( *g ) * bricksAcross( n ) ) + "}";
        }
        if ( not writeText( stamp, "{\"format\": " + quoted( BRICKS_FORMAT ) + ", \"prefix\": " + quoted( base() ) + ", \"n\": " + std::to_string( n ) + ", \"brick\": "
                                   + std::to_string( BRICK ) + ", \"files\": {" + files + "\n}}\n" ) )
            return "'" + stamp + "' could not be written: " + std::strerror( errno );
    }
    return "";
}

namespace
{
std::unique_ptr<Maker> &waiting()
{
    static std::unique_ptr<Maker> maker;
    return maker;
}
} // namespace

bool tryAgain(int const why, int &tries)
{
    bool full = why == ENOSPC;
#ifdef EDQUOT
    full = full or why == EDQUOT;
#endif
    Maker::Data *const copies = inTheMaking;
    if ( not full or copies == nullptr or tries >= 6 ) return false;
    copies->fail( "the disk is full, and the grids need the rest of it" );
    if ( tries++ ) std::this_thread::sleep_for( std::chrono::milliseconds( 100 << ( tries - 1 ) ) );     // (6 seconds in all)
    return true;
}

bool fullInTest()
{
    static long const first = Env::integer( "LAMINA_TEST_DISK_FULL", 0 );
    static std::atomic<long> writes{ 0 };
    Maker::Data *const copies = inTheMaking;
    return first > 0 and copies != nullptr and not copies->failed and ++writes >= first;
}

void waitForGrids(std::unique_ptr<Maker> maker) { waiting() = std::move( maker ); }

std::string place(bool const good)
{
    std::unique_ptr<Maker> const M = std::move( waiting() );
    if ( not M ) return "";
    if ( not good ) return "No coarse or fast-read copies: the grids are not in their folder.";
    std::string const why = M->d->place();
    if ( not why.empty() ) return "No coarse or fast-read copies: " + why + ". 'lamina coarse' and 'lamina bricks' make them from the grids.";
    return "Made with the grids: " + M->summary() + ".";
}

void cleanStale(std::string const &output)
{
    std::string const dir = outputStageDirOf( output );
    DIR *const f = ::opendir( dir.c_str() );
    if ( f == nullptr ) return;
    std::vector<std::string> folders;
    while ( struct dirent *const e = ::readdir( f ) )
    {
        std::string const name = e->d_name;
        if ( name == "bricks" or ( name.size() > 6 and name.compare( 0, 6, "coarse" ) == 0 and name.find_first_not_of( "0123456789", 6 ) == std::string::npos ) )
            folders.push_back( name );
    }
    ::closedir( f );
    for (std::string const &name : folders) outputStageCleanStale( dir + "/" + name + "/" + outputStageBaseOf( output ) );
}

} // namespace gridCopies
