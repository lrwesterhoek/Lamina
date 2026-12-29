// Gadget's binary snapshots (SnapFormat 1 and 2, either byte order), read record by record. One reader for DTFE and
// PS-DTFE ('--input-format 101', io/gadget_reader_binary.cc; the initial positions of '--ps-lagrangian-input',
// input_output.cc) and for lamina (analysis/tools/tool_quijote.cc). Standard library only; a file that cannot be read is
// thrown as a std::runtime_error in words.
//
// A file is a run of Fortran records, each its length in bytes (4 bytes) before and after the data: the 256-byte
// header, the positions (3 values a particle), the velocities (3), the IDs (1), the masses (1, only of the species
// whose mass the header does not give) and for gas the internal energy. The species follow each other within a record.
// Format 2 puts a 16-byte record with a 4-letter name before each. A value takes 4 or 8 bytes, told from the record's
// length; a length counts modulo 2^32, so a record above 4 GB is known by the particles it must hold. What is wrong with a
// record after the positions is only said when that block is asked for: a run that needs less of a file can use it.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace gadgetbin {

struct Header {
    int32_t npart[6];
    double mass[6];
    double time, redshift;
    int32_t flag_sfr, flag_feedback;
    uint32_t npart_total[6];
    int32_t flag_cooling, num_files;
    double box, omega0, omega_lambda, hubble;
    int32_t flag_age, flag_metals;
    uint32_t npart_total_high[6];   // the totals' upper 32 bits (Gadget-2 and later, 2LPTic, N-GenIC)
    int32_t flag_entropy;
    char fill[60];
};
static_assert( sizeof(Header) == 256, "Gadget's header is 256 bytes" );

template <class T>
inline void swap_bytes(T *x, size_t n)
{
    for (size_t i = 0; i < n; ++i)
    {
        unsigned char *b = reinterpret_cast<unsigned char *>( x + i );
        std::reverse( b, b + sizeof(T) );
    }
}

// The format of a file from its first record length: 1 or 2 (swapped: the other byte order), 0 when it is no binary
// Gadget file (or cannot be read)
inline int format_of(std::string const &path, bool *swapped = nullptr)
{
    std::ifstream f( path, std::ios::binary );
    uint32_t m = 0;
    if ( not f.read( reinterpret_cast<char *>(&m), 4 ) ) return 0;
    for (int s = 0; s < 2; ++s, swap_bytes( &m, 1 ))
        if ( m == 256u or m == 8u )
        {
            if ( swapped ) *swapped = s == 1;
            return m == 256u ? 1 : 2;
        }
    return 0;
}

inline void swap_bytes(Header &h)
{
    swap_bytes( h.npart, 6 ); swap_bytes( h.mass, 6 ); swap_bytes( &h.time, 1 ); swap_bytes( &h.redshift, 1 );
    swap_bytes( &h.flag_sfr, 1 ); swap_bytes( &h.flag_feedback, 1 ); swap_bytes( h.npart_total, 6 );
    swap_bytes( &h.flag_cooling, 1 ); swap_bytes( &h.num_files, 1 ); swap_bytes( &h.box, 1 );
    swap_bytes( &h.omega0, 1 ); swap_bytes( &h.omega_lambda, 1 ); swap_bytes( &h.hubble, 1 );
    swap_bytes( &h.flag_age, 1 ); swap_bytes( &h.flag_metals, 1 ); swap_bytes( h.npart_total_high, 6 );
    swap_bytes( &h.flag_entropy, 1 );
}

// A file's header alone, its records not looked at (nullopt: no binary Gadget file, or cut short)
inline std::optional<Header> header_of(std::string const &path)
{
    bool swapped = false;
    int const format = format_of( path, &swapped );
    if ( format == 0 ) return std::nullopt;
    std::ifstream f( path, std::ios::binary );
    f.seekg( format == 1 ? 0 : 16 );                          // (format 2: a record of 8 bytes with the name before it)
    uint32_t before = 0, after = 0;
    Header h;
    f.read( reinterpret_cast<char *>(&before), 4 );
    f.read( reinterpret_cast<char *>(&h), sizeof(h) );
    if ( not f.read( reinterpret_cast<char *>(&after), 4 ) ) return std::nullopt;
    if ( swapped ) swap_bytes( &before, 1 ), swap_bytes( &after, 1 ), swap_bytes( h );
    return before == 256u and after == 256u ? std::optional<Header>( h ) : std::nullopt;
}

class Reader
{
public:
    enum Block { Positions = 0, Velocities, Ids, Masses, Energy, kBlocks };

    // 'cols': the values a particle has in the position and velocity records (3; a 2D code's own files: 2)
    explicit Reader(std::string const &path, int cols = 3) : path_( path ), cols_( cols )
    {
        format_ = format_of( path, &swapped_ );
        if ( format_ == 0 )
            fail( "it is no binary Gadget snapshot of format 1 or 2 (its first record is neither the 256-byte header nor a "
                  "format 2 name), in either byte order" );
        f_.open( path, std::ios::binary );
        f_.seekg( 0, std::ios::end );
        size_ = int64_t( f_.tellg() );
        int64_t at = locate( 0 );
        if ( mark( at ) != 256u or mark( at + 4 + 256 ) != 256u ) fail( "its header record is not 256 bytes long: the file is damaged" );
        f_.seekg( at + 4 );
        f_.read( reinterpret_cast<char *>(&h_), sizeof(h_) );
        if ( swapped_ ) swap_bytes( h_ );
        for (int t = 0; t < 6; ++t)
            if ( h_.npart[t] < 0 ) fail( "its header gives a negative number of particles: the file is damaged" );
        at += 4 + 256 + 4;
        for (int t = 0; t < 6; ++t) particles_ += h_.npart[t];
        if ( particles_ == 0 ) return;                        // (its records may be there, of no length, or not)
        for (int b = 0; b < kBlocks; ++b)
        {
            if ( values_of( Block(b) ) == 0 ) continue;       // the header gives every mass, or there is no gas: no record
            try { find( Block(b), at ); }
            catch ( std::exception const &e )
            {
                if ( b == Positions ) throw;
                bad_from_ = b;
                why_ = e.what();
                break;
            }
        }
        if ( rec_[Positions].at < 0 ) fail( "it holds no positions" );
    }

    Header const &header() const { return h_; }
    int format() const { return format_; }
    bool swapped() const { return swapped_; }
    std::string const &path() const { return path_; }
    // The snapshot's particles of a species over all of its files, as the header counts them
    int64_t total(int type) const { return int64_t( h_.npart_total[type] ) + ( int64_t( h_.npart_total_high[type] ) << 32 ); }
    // Whether the file has this block (one without particles lacks none); throws when it is there, or should be, and damaged
    bool has(Block b) const
    {
        if ( b >= bad_from_ ) throw std::runtime_error( why_ );
        return particles_ == 0 or rec_[b].at >= 0;
    }
    void require(Block b) const { if ( not has( b ) ) fail( "it holds no " + std::string( name_of( b ) ) ); }
    int width(Block b) const { return rec_[b].width; }          // bytes a value: 4 or 8
    bool odd_length(Block b) const { return rec_[b].odd; }      // the record's length fits neither: read as 4
    int64_t stated_width(Block b) const { return rec_[b].stated; }
    // Whether species 'type' has values in this block (a mass the header gives is in no record)
    bool holds(Block b, int type) const
    {
        return h_.npart[type] > 0 and not ( b == Masses and h_.mass[type] != 0. ) and not ( b == Energy and type != 0 ) and has( b );
    }

    // Particles first .. first + n of species 'type' into 'out' (cols values each for positions and velocities), in
    // the machine's byte order, converted to T
    template <class T>
    void read(Block b, int type, int64_t first, int64_t n, T *out)
    {
        if ( n <= 0 ) return;
        if ( not holds( b, type ) or first < 0 or first + n > h_.npart[type] )
            fail( "it holds no such " + std::string( name_of( b ) ) + " of particle type " + std::to_string( type ) );
        Record const &r = rec_[b];
        int64_t const c = b <= Velocities ? cols_ : 1;
        int64_t skip = first;
        for (int t = 0; t < type; ++t) if ( holds( b, t ) ) skip += h_.npart[t];
        f_.clear();
        f_.seekg( r.at + skip * c * r.width );
        if ( b == Ids ) r.width == 4 ? convert<uint32_t>( n * c, out ) : convert<uint64_t>( n * c, out );
        else            r.width == 4 ? convert<float>( n * c, out ) : convert<double>( n * c, out );
        if ( not f_ ) fail( "its " + std::string( name_of( b ) ) + " could not be read (a disk error, or a file still being written)" );
    }
    template <class T>
    void read(Block b, int type, T *out) { read( b, type, 0, h_.npart[type], out ); }

private:
    struct Record
    {
        int64_t at = -1, stated = 0;    // where its data starts; the bytes a value its length says (odd lengths)
        int width = 0;
        bool odd = false;
    };

    static char const *name_of(Block b)
    {
        static char const *const n[] = {"positions", "velocities", "particle IDs", "masses", "internal energies"};
        return n[b];
    }
    [[noreturn]] void fail(std::string const &why) const { throw std::runtime_error( "'" + path_ + "': " + why + "." ); }

    int64_t values_of(Block b) const
    {
        int64_t n = 0;
        for (int t = 0; t < 6; ++t)
            if ( not ( b == Masses and h_.mass[t] != 0. ) and not ( b == Energy and t != 0 ) ) n += h_.npart[t];
        return b <= Velocities ? n * cols_ : n;
    }
    // where the record at 'at' starts: past its name in format 2
    int64_t locate(int64_t at) const { return format_ == 2 ? at + 16 : at; }
    // format 2: the block that the name before the record at 'start' says it is, whatever its case and padding; -1: none here
    int named(int64_t start)
    {
        char name[5] = {};
        f_.clear();
        f_.seekg( start - 12 );
        f_.read( name, 4 );
        std::string s;
        for (char const *c = name; *c and *c != ' '; ++c) s += char( *c >= 'a' and *c <= 'z' ? *c - 'a' + 'A' : *c );
        static std::pair<char const *, Block> const known[] = {{"POS", Positions}, {"VEL", Velocities}, {"ID", Ids}, {"IDS", Ids}, {"PID", Ids},
                                                               {"MASS", Masses}, {"MAS", Masses}, {"U", Energy}};
        for (auto const &k : known) if ( s == k.first ) return k.second;
        return -1;
    }
    // Block b from the record at 'at' on, which then moves behind it. Not there: 'at' stays (the next block may be) and has()
    // is false. Throws when it is damaged or cut short.
    void find(Block b, int64_t &at)
    {
        int64_t const values = values_of( b );
        std::string const what = name_of( b );
        uint32_t m = 0;
        int64_t start = 0;
        for (;;)
        {
            if ( at + 4 > size_ )
            {
                if ( b <= Velocities ) fail( "it ends before its " + what + ": the file is cut short (an interrupted download?)" );
                return;
            }
            start = locate( at );
            m = mark( start );
            if ( format_ == 1 ) break;
            int const is = named( start );
            if ( is == b or ( is < 0 and ( b <= Velocities or width_of( values, start, m ) > 0 ) ) ) break;    // (by the order, as in format 1)
            if ( is < 0 or is > b ) return;
            at = start + 4 + int64_t( m ) + 4;      // a block that is not needed (masses that the header gives too)
            if ( at > size_ or mark( at - 4 ) != m ) fail( "the records before its " + what + " are damaged" );
        }
        Record &r = rec_[b];
        r.width = width_of( values, start, m );
        if ( r.width == 0 )
        {
            // the length is right, and the end is not
            for (int w : {4, 8})
                if ( length( values * w ) == m )
                    fail( start + 4 + values * w + 4 > size_ ? "its " + what + " end after the file does: the file is cut short (an interrupted download?)"
                                                             : "the lengths before and after its " + what + " differ: the file is damaged" );
            // some writers put a wrong length around float32 data: read it as such, and say so (odd_length)
            if ( start + 4 + values * 4 + 4 > size_ ) fail( "its " + what + " end after the file does: the file is cut short (an interrupted download?)" );
            if ( mark( start + 4 + values * 4 ) != m ) fail( "the lengths before and after its " + what + " differ: the file is damaged" );
            r.width = 4;
            r.odd = true;
            r.stated = int64_t( m ) / values;
        }
        r.at = start + 4;
        at = r.at + values * r.width + 4;
    }
    static uint32_t length(int64_t bytes) { return uint32_t( uint64_t( bytes ) ); }
    // The bytes a value in the record at 'start', whose first length is m: the width whose length it is, and that has the same
    // length after it (2^30 particles make the two widths' lengths equal modulo 2^32); 0: neither
    int width_of(int64_t values, int64_t start, uint32_t m)
    {
        for (int w : {4, 8})
            if ( int64_t const end = start + 4 + values * w; length( values * w ) == m and end + 4 <= size_ and mark( end ) == m ) return w;
        return 0;
    }
    uint32_t mark(int64_t at)
    {
        uint32_t m = 0;
        f_.clear();
        f_.seekg( at );
        f_.read( reinterpret_cast<char *>(&m), 4 );
        if ( not f_ ) fail( "it is cut short (an interrupted download?)" );
        if ( swapped_ ) swap_bytes( &m, 1 );
        return m;
    }
    // the next n values, stored as F
    template <class F, class T>
    void convert(int64_t n, T *out)
    {
        if constexpr ( std::is_same_v<F, T> or ( std::is_integral_v<F> and std::is_integral_v<T> and sizeof(F) == sizeof(T) ) )
        {
            int64_t const block = int64_t( 1 ) << 27;       // (a single read stops at 2 GB on Windows)
            for (int64_t lo = 0; lo < n and f_; lo += block)
                f_.read( reinterpret_cast<char *>(out + lo), std::min( block, n - lo ) * int64_t( sizeof(F) ) );
            if ( swapped_ ) swap_bytes( out, size_t( n ) );
        }
        else
        {
            int64_t const block = 1 << 20;
            std::vector<F> v( size_t( std::min( n, block ) ) );
            for (int64_t lo = 0; lo < n and f_; lo += block)
            {
                int64_t const m = std::min( block, n - lo );
                f_.read( reinterpret_cast<char *>(v.data()), m * int64_t( sizeof(F) ) );
                if ( swapped_ ) swap_bytes( v.data(), size_t( m ) );
                for (int64_t i = 0; i < m; ++i) out[lo + i] = T( v[size_t( i )] );
            }
        }
    }

    std::string path_;
    int cols_, format_ = 0;
    bool swapped_ = false;
    std::ifstream f_;
    int64_t size_ = 0, particles_ = 0;
    Header h_{};
    int bad_from_ = kBlocks;        // the first block whose record is damaged or cut short, and how
    std::string why_;
    Record rec_[kBlocks];
};

}  // namespace gadgetbin
