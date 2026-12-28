/* Rows of a particle dataset read and written with every thread. HDF5 reads, converts and decompresses on one thread. Here
   HDF5 says where a dataset's values lie in its file, and every thread reads a part of them from there: a contiguous dataset,
   chunks without a filter (those of raw snapshots), and byte-shuffled, deflated chunks (the compact snapshots of 'lamina
   twin --code pm'), which are inflated side by side, and written the same way round. The files are plain HDF5 with its two
   standard filters: every reader (h5py, Gadget tools) opens them. Any other dataset, type or file goes through H5Dread.
   Header-only, HDF5's C API and zlib: PS-DTFE and lamina share it. */

#ifndef H5_ROWS_HEADER
#define H5_ROWS_HEADER

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <limits>
#include <system_error>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif
#include <hdf5.h>
#include <zlib.h>

namespace h5rows {

// the bytes of 'n' values of 'w' bytes, byte 0 of each first, then byte 1, ... (HDF5's shuffle), and back
inline void shuffle(unsigned char const *in, unsigned char *out, size_t const n, size_t const w)
{
    for (size_t b = 0; b < w; ++b)
        for (size_t i = 0; i < n; ++i) out[b * n + i] = in[i * w + b];
}
inline void unshuffle(unsigned char const *in, unsigned char *out, size_t const n, size_t const w)
{
    for (size_t b = 0; b < w; ++b)
        for (size_t i = 0; i < n; ++i) out[i * w + b] = in[b * n + i];
}

// 1 or 2 dimensions; a 1-D dataset has one column
struct Layout
{
    int     rank = 0;
    hsize_t dim[2] = { 0, 1 }, chunk[2] = { 0, 1 };
    bool    chunked = false, shuffled = false, deflated = false, other = false;   // other: a filter not known here
    bool    contiguous = false;                                                   // (neither: compact, or virtual)
    hsize_t chunkRows() const { return ( dim[0] + chunk[0] - 1 ) / chunk[0]; }    // of chunks, and the chunks in each
    hsize_t chunkCols() const { return ( dim[1] + chunk[1] - 1 ) / chunk[1]; }
};

inline bool layoutOf(hid_t const ds, Layout &L)
{
    hid_t const sp = H5Dget_space( ds );
    if ( sp < 0 ) return false;
    L.rank = H5Sget_simple_extent_ndims( sp );
    bool ok = L.rank == 1 || L.rank == 2;
    if ( ok ) ok = H5Sget_simple_extent_dims( sp, L.dim, nullptr ) >= 0;
    H5Sclose( sp );
    if ( !ok ) return false;
    hid_t const pl = H5Dget_create_plist( ds );
    if ( pl < 0 ) return false;
    H5D_layout_t const layout = H5Pget_layout( pl );
    L.contiguous = layout == H5D_CONTIGUOUS;
    L.chunked = layout == H5D_CHUNKED && H5Pget_chunk( pl, L.rank, L.chunk ) == L.rank;
    int const nf = H5Pget_nfilters( pl );
    for (int i = 0; i < nf; ++i)
    {
        unsigned flags = 0, cfg = 0;
        size_t n = 0;
        H5Z_filter_t const f = H5Pget_filter2( pl, unsigned( i ), &flags, &n, nullptr, 0, nullptr, &cfg );
        if ( f == H5Z_FILTER_SHUFFLE && i == 0 ) L.shuffled = true;
        else if ( f == H5Z_FILTER_DEFLATE && i == nf - 1 ) L.deflated = true;
        else L.other = true;
    }
    H5Pclose( pl );
    return true;
}

// The values read() takes from the file itself, as this machine writes them, and what it makes of them: the same, or the
// conversions a particle reader asks for (HDF5's own: C's).
enum class Value { other, f4, f8, u4, u8 };
inline Value valueOf(hid_t const type)
{
    return type < 0 ? Value::other : H5Tequal( type, H5T_NATIVE_FLOAT ) > 0 ? Value::f4 : H5Tequal( type, H5T_NATIVE_DOUBLE ) > 0 ? Value::f8
         : H5Tequal( type, H5T_NATIVE_UINT32 ) > 0 ? Value::u4 : H5Tequal( type, H5T_NATIVE_UINT64 ) > 0 ? Value::u8 : Value::other;
}
inline size_t bytesOf(Value const v) { return v == Value::f4 || v == Value::u4 ? 4 : 8; }
inline bool converts(Value const from, Value const to)
{
    return from != Value::other && ( from == to || ( from == Value::f4 && to == Value::f8 ) || ( from == Value::f8 && to == Value::f4 )
                                     || ( from == Value::u4 && to == Value::u8 ) );
}
// ('step', 'step2': from one value to the next, in values)
template <class A, class B>
inline void convertAs(char const *in, size_t const step, char *out, size_t const step2, size_t const n)
{
    for (size_t i = 0; i < n; ++i)
    {
        A a;
        std::memcpy( &a, in + i * step * sizeof(A), sizeof(A) );
        B const b = B( a );
        std::memcpy( out + i * step2 * sizeof(B), &b, sizeof(B) );
    }
}
inline void convert(Value const from, Value const to, char const *in, size_t const step, char *out, size_t const step2, size_t const n)
{
    if ( from == to && step == 1 && step2 == 1 ) std::memcpy( out, in, n * bytesOf( from ) );
    else if ( from == to && bytesOf( from ) == 4 ) convertAs<uint32_t, uint32_t>( in, step, out, step2, n );
    else if ( from == to ) convertAs<uint64_t, uint64_t>( in, step, out, step2, n );
    else if ( from == Value::f4 ) convertAs<float, double>( in, step, out, step2, n );
    else if ( from == Value::f8 ) convertAs<double, float>( in, step, out, step2, n );
    else convertAs<uint32_t, uint64_t>( in, step, out, step2, n );
}

// The descriptor of the dataset's file, where the addresses HDF5 gives are places in it: a plain file opened to be read, with
// nothing before HDF5's own first byte. -1 else.
inline int descriptorOf(hid_t const ds)
{
    int fd = -1;
#ifndef _WIN32
    hid_t const file = H5Iget_file_id( ds );
    if ( file < 0 ) return fd;
    hid_t const made = H5Fget_create_plist( file ), access = H5Fget_access_plist( file );
    hsize_t before = 1;
    unsigned intent = H5F_ACC_RDWR;
    void *handle = nullptr;
    if ( made >= 0 && access >= 0 && H5Pget_userblock( made, &before ) >= 0 && before == 0 && H5Fget_intent( file, &intent ) >= 0
         && intent == H5F_ACC_RDONLY && H5Pget_driver( access ) == H5FD_SEC2 && H5Fget_vfd_handle( file, H5P_DEFAULT, &handle ) >= 0 && handle )
        fd = *static_cast<int const*>( handle );
    if ( access >= 0 ) H5Pclose( access );
    if ( made >= 0 ) H5Pclose( made );
    H5Fclose( file );
#else
    (void)ds;
#endif
    return fd;
}

// all 'n' bytes at 'at' of the file; false on any error
inline bool readBytes(int const fd, char *p, size_t n, uint64_t at)
{
#ifndef _WIN32
    while ( n > 0 )
    {
        ssize_t const got = ::pread( fd, p, n, off_t( at ) );
        if ( got < 0 && errno == EINTR ) continue;
        if ( got <= 0 ) return false;
        p += got; n -= size_t( got ); at += uint64_t( got );
    }
    return true;
#else
    (void)fd; (void)p; (void)at;
    return n == 0;
#endif
}

// f( i, buffers ) for every i below n, each by the next free thread, whose own buffers they are; the count of those that gave
// false. Threads made for this call: a team of OpenMP's would go on spinning beside the caller's, who works on the rows before
// these meanwhile.
struct Buffers { std::vector<char> own, a, b; };
template <class F>
inline size_t sideBySide(size_t const n, F const &f)
{
    std::atomic<size_t> next( 0 ), bad( 0 );
    auto const work = [&]()
    {
        Buffers buffers;
        for (size_t i; ( i = next.fetch_add( 1 ) ) < n; ) if ( !f( i, buffers ) ) ++bad;
    };
    std::vector<std::thread> helpers;
#ifdef _OPENMP
    size_t const most = std::min( n, size_t( std::max( 1, omp_get_max_threads() ) ) );
    for (size_t k = 1; k < most; ++k)
    {
        try { helpers.emplace_back( work ); }
        catch ( std::system_error const & ) { break; }   // (no more threads: those there are do it)
    }
#endif
    work();
    for (std::thread &t : helpers) t.join();
    return bad;
}

// 'n' values at 'at' of the file into 'out', by every thread in pieces of a megabyte or two, one behind the other
inline bool readValues(int const fd, uint64_t const at, Value const from, Value const to, char *out, size_t const n)
{
    size_t const piece = size_t( 1 ) << 18, a = bytesOf( from ), b = bytesOf( to );
    return sideBySide( ( n + piece - 1 ) / piece, [&](size_t const k, Buffers &B)
    {
        size_t const i = k * piece, m = std::min( piece, n - i );
        if ( from != to ) B.own.resize( piece * a );
        char *const into = from == to ? out + i * b : B.own.data();
        if ( !readBytes( fd, into, m * a, at + i * a ) ) return false;
        if ( from != to ) convert( from, to, into, 1, out + i * b, 1, m );
        return true;
    } ) == 0;
}

// H5Dchunk_iter: HDF5 1.10, 1.12 and 1.14 each got it in a release of their own
#if H5_VERSION_GE(1,14,0) || ( H5_VERS_MAJOR == 1 && ( ( H5_VERS_MINOR == 12 && H5_VERS_RELEASE >= 3 ) || ( H5_VERS_MINOR == 10 && H5_VERS_RELEASE >= 10 ) ) )
#define H5_ROWS_CHUNK_ITER
#endif

/* Where the chunks of a dataset lie in its file, from one walk through HDF5's index of them. (H5Dget_chunk_info_by_coord walks that
   index from its start for each chunk it is asked for, in HDF5 1.10 as in 2.0: a dataset of 180,000 chunks took ten minutes so.) Who
   reads a dataset block by block keeps one for it: read() fills it at the first block. */
struct Chunks
{
    struct Place { uint64_t at = 0; uint32_t bytes = 0, skipped = 0; };   // bytes 0: never written; skipped: the filters it did without
    std::vector<Place> place;                                             // row after row of chunks; empty: not known
    bool asked = false;

    void find(hid_t const ds, Layout const &L)
    {
        asked = true;
        place.clear();
#ifdef H5_ROWS_CHUNK_ITER
        hsize_t const most = hsize_t( 1 ) << 21;                          // (32 MB of places)
        if ( !L.chunked || L.dim[0] == 0 || L.chunkRows() > most || L.chunkRows() * L.chunkCols() > most ) return;
        place.resize( size_t( L.chunkRows() * L.chunkCols() ) );
        struct Walk { Layout const &L; std::vector<Place> &place; bool odd; } walk{ L, place, false };
        // (the size's type differs between the versions)
        auto const each = [](hsize_t const *at, unsigned skipped, haddr_t where, auto bytes, void *data) -> int
        {
            Walk &w = *static_cast<Walk*>( data );
            if ( bytes == 0 || where == HADDR_UNDEF ) return H5_ITER_CONT;
            hsize_t const row = at[0], col = w.L.rank == 2 ? at[1] : 0;
            size_t const k = size_t( row / w.L.chunk[0] * w.L.chunkCols() + col / w.L.chunk[1] );
            w.odd = row % w.L.chunk[0] || col % w.L.chunk[1] || col >= w.L.dim[1] || k >= w.place.size() || w.place[k].bytes
                    || uint64_t( bytes ) > std::numeric_limits<uint32_t>::max();
            if ( w.odd ) return H5_ITER_STOP;
            w.place[k].at = uint64_t( where );
            w.place[k].bytes = uint32_t( bytes );
            w.place[k].skipped = uint32_t( skipped );
            return H5_ITER_CONT;
        };
        if ( H5Dchunk_iter( ds, H5P_DEFAULT, each, &walk ) < 0 || walk.odd ) place.clear();
#else
        (void)ds; (void)L;
#endif
    }
};

// is it a dataset read() inflates itself (shuffled or not, deflated, in chunks)?
inline bool compressed(hid_t const ds)
{
    Layout L;
    return layoutOf( ds, L ) && L.chunked && L.deflated && !L.other;
}

#if H5_VERSION_GE(1,10,3)
// the stored bytes of the chunk at 'at', all 'n' of them (HDF5 2 asks for the buffer's size too)
inline bool storedChunk(hid_t const ds, hsize_t const at[2], uint32_t *filters, void *buf, size_t n)
{
#if H5_VERSION_GE(2,0,0)
    size_t have = n;
    return H5Dread_chunk2( ds, H5P_DEFAULT, at, filters, buf, &have ) >= 0 && have == n;
#else
    (void)n;
    return H5Dread_chunk( ds, H5P_DEFAULT, at, filters, buf ) >= 0;
#endif
}
#endif

// Rows [lo, lo + m) of 'ds' (every column) into 'out' as 'mem'. False on a read error. 'kept': the caller's for this dataset, of
// which it reads many blocks.
inline bool read(hid_t const ds, hsize_t const lo, hsize_t const m, hid_t const mem, void *out, Chunks *const kept = nullptr)
{
    if ( m == 0 ) return true;
    Layout L;
    if ( !layoutOf( ds, L ) || lo + m > L.dim[0] ) return false;
    auto plain = [&]() -> bool
    {
        hid_t const fs = H5Dget_space( ds );
        hsize_t const start[2] = { lo, 0 }, count[2] = { m, L.dim[1] };
        hid_t const ms = H5Screate_simple( L.rank, count, nullptr );
        bool const ok = fs >= 0 && ms >= 0 && H5Sselect_hyperslab( fs, H5S_SELECT_SET, start, nullptr, count, nullptr ) >= 0
                        && H5Dread( ds, mem, ms, fs, H5P_DEFAULT, out ) >= 0;
        if ( ms >= 0 ) H5Sclose( ms );
        if ( fs >= 0 ) H5Sclose( fs );
        return ok;
    };
    hid_t const ft = H5Dget_type( ds );
    Value const from = valueOf( ft ), to = valueOf( mem );
    if ( ft >= 0 ) H5Tclose( ft );
    if ( L.other || !converts( from, to ) ) return plain();
    size_t const w = bytesOf( from ), w2 = bytesOf( to ), all = size_t( L.dim[1] );
    char *const o = static_cast<char*>( out );
    int const fd = size_t( m ) * all * w < ( size_t( 1 ) << 16 ) ? -1 : descriptorOf( ds );
    // the first row again, as HDF5 reads it: the addresses were places in this file
    auto agrees = [&]() -> bool
    {
        std::vector<char> row( all * w2 );
        hid_t const fs = H5Dget_space( ds );
        hsize_t const start[2] = { lo, 0 }, count[2] = { 1, L.dim[1] };
        hid_t const ms = H5Screate_simple( L.rank, count, nullptr );
        bool const ok = fs >= 0 && ms >= 0 && H5Sselect_hyperslab( fs, H5S_SELECT_SET, start, nullptr, count, nullptr ) >= 0
                        && H5Dread( ds, mem, ms, fs, H5P_DEFAULT, row.data() ) >= 0;
        if ( ms >= 0 ) H5Sclose( ms );
        if ( fs >= 0 ) H5Sclose( fs );
        return ok && std::memcmp( row.data(), o, row.size() ) == 0;
    };
    if ( L.contiguous )
    {
        haddr_t const at = fd < 0 ? HADDR_UNDEF : H5Dget_offset( ds );
        if ( at != HADDR_UNDEF && readValues( fd, uint64_t( at ) + uint64_t( lo ) * all * w, from, to, o, size_t( m ) * all ) && agrees() ) return true;
        return plain();
    }
#if H5_VERSION_GE(1,10,3)
    if ( !L.chunked ) return plain();
    bool const whole = L.shuffled || L.deflated;       // (a chunk is one piece then; else its rows lie in the file as they are)
    size_t const wide = size_t( L.chunk[1] ), vals = size_t( L.chunk[0] ) * wide, raw = vals * w;
    hsize_t const r0 = lo / L.chunk[0], r1 = ( lo + m - 1 ) / L.chunk[0] + 1, nc = L.chunkCols();
    size_t const total = size_t( ( r1 - r0 ) * nc ), first = size_t( r0 * nc );
    // the chunks' places: the caller's, or from a walk for this read alone, unless the dataset is far larger than what it reads
    Chunks own;
    Chunks &chunks = kept ? *kept : own;
    if ( fd >= 0 && !chunks.asked && ( kept || L.chunkRows() / 64 <= r1 - r0 ) ) chunks.find( ds, L );
    bool const direct = fd >= 0 && first + total <= chunks.place.size();
    if ( direct )
    {
        for (size_t i = first; i < first + total; ++i)
            if ( chunks.place[i].bytes == 0 || ( !whole && chunks.place[i].bytes != raw ) ) return plain();   // (never written: the fill value)
    }
    else if ( !L.deflated ) return plain();
    // 256 MB of chunks at a time, and no more than one chunk a thread (each has buffers for one); without the places HDF5 hands out
    // the stored bytes, of some hundred chunks at a time
    struct Stored { uint32_t skipped = 0; std::vector<char> data; };
    size_t const batch = std::max<size_t>( 1, std::min<size_t>( direct ? total : 512, ( size_t(1) << 28 ) / raw ) );
    std::vector<Stored> in( direct ? 0 : std::min( batch, total ) );
    for (size_t b0 = 0; b0 < total; b0 += batch)
    {
        size_t const nb = std::min( batch, total - b0 );
        for (size_t i = 0; i < nb && !direct; ++i)
        {
            hsize_t const at[2] = { ( r0 + ( b0 + i ) / nc ) * L.chunk[0], ( ( b0 + i ) % nc ) * L.chunk[1] };
            hsize_t bytes = 0;
            if ( H5Dget_chunk_storage_size( ds, at, &bytes ) < 0 ) return false;
            if ( bytes == 0 ) return plain();
            in[i].data.resize( size_t( bytes ) );
            if ( !storedChunk( ds, at, &in[i].skipped, in[i].data.data(), in[i].data.size() ) ) return false;
        }
        size_t const bad = sideBySide( nb, [&](size_t const i, Buffers &B)
        {
            Chunks::Place const c = direct ? chunks.place[first + i] : Chunks::Place{ 0, uint32_t( in[i].data.size() ), in[i].skipped };
            hsize_t const row = ( r0 + ( b0 + i ) / nc ) * L.chunk[0], col = ( ( b0 + i ) % nc ) * L.chunk[1];
            hsize_t const a0 = std::max( row, lo ), a1 = std::min( row + L.chunk[0], lo + m );
            size_t const cols = size_t( std::min( L.chunk[1], L.dim[1] - col ) ), rows = size_t( a1 - a0 );
            char *const to0 = o + ( size_t( a0 - lo ) * all + size_t( col ) ) * w2;
            char const *p = direct ? nullptr : in[i].data.data();   // the chunk's first row; then the first wanted
            if ( !whole )
            {
                size_t const skip = size_t( a0 - row ) * wide * w, need = rows * wide * w;
                bool const inPlace = from == to && wide == all;
                if ( !inPlace ) B.own.resize( need );
                if ( !readBytes( fd, inPlace ? to0 : B.own.data(), need, c.at + skip ) ) return false;
                if ( inPlace ) return true;
                p = B.own.data();
            }
            else
            {
                if ( direct )
                {
                    B.own.resize( c.bytes );
                    if ( !readBytes( fd, B.own.data(), c.bytes, c.at ) ) return false;
                    p = B.own.data();
                }
                if ( L.deflated && !( c.skipped & ( L.shuffled ? 2u : 1u ) ) )
                {
                    B.a.resize( raw );
                    uLongf n = uLongf( raw );
                    if ( uncompress( reinterpret_cast<Bytef*>( B.a.data() ), &n, reinterpret_cast<Bytef const*>( p ), uLong( c.bytes ) ) != Z_OK
                         || size_t( n ) != raw ) return false;
                    p = B.a.data();
                }
                else if ( c.bytes != raw ) return false;
                if ( L.shuffled && !( c.skipped & 1u ) )
                {
                    B.b.resize( raw );
                    unshuffle( reinterpret_cast<unsigned char const*>( p ), reinterpret_cast<unsigned char*>( B.b.data() ), vals, w );
                    p = B.b.data();
                }
                p += size_t( a0 - row ) * wide * w;
            }
            if ( wide == all ) convert( from, to, p, 1, to0, 1, rows * all );
            else for (size_t k = 0; k < cols; ++k) convert( from, to, p + k * w, wide, to0 + k * w2, all, rows );
            return true;
        } );
        if ( bad ) return direct ? plain() : false;    // (HDF5 says what is wrong with it, or reads it)
    }
    return !direct || L.deflated || agrees() || plain();   // (zlib has checked what it inflated)
#else
    return plain();
#endif
}

// A dataset of 'rows' x 'cols' values (cols 0: 1-D) in chunks of 'chunkRows' x 1 with the shuffle and deflate filters.
// Returns its id (< 0: failed), the caller's to close.
inline hid_t createCompressed(hid_t const loc, char const *name, hid_t const type, hsize_t const rows, hsize_t const cols,
                              hsize_t chunkRows, int const level = 1)
{
    int const rank = cols ? 2 : 1;
    hsize_t const dims[2] = { rows, cols }, chunk[2] = { std::max<hsize_t>( 1, std::min( chunkRows, rows ) ), 1 };
    hid_t const sp = H5Screate_simple( rank, dims, nullptr ), pl = H5Pcreate( H5P_DATASET_CREATE );
    hid_t ds = -1;
    if ( sp >= 0 && pl >= 0 && H5Pset_chunk( pl, rank, chunk ) >= 0 && H5Pset_shuffle( pl ) >= 0
         && H5Pset_deflate( pl, unsigned( level ) ) >= 0 )
        ds = H5Dcreate2( loc, name, type, sp, H5P_DEFAULT, pl, H5P_DEFAULT );
    if ( pl >= 0 ) H5Pclose( pl );
    if ( sp >= 0 ) H5Sclose( sp );
    return ds;
}

// Rows [lo, lo + m) of a dataset createCompressed made, from 'in' (the dataset's own type). 'lo' starts a chunk, and
// the rows end one or the dataset. False on a write error (or rows that do not).
inline bool writeCompressed(hid_t const ds, hsize_t const lo, hsize_t const m, void const *in, int const level = 1)
{
    if ( m == 0 ) return true;
    Layout L;
    if ( !layoutOf( ds, L ) || !L.chunked || !L.shuffled || !L.deflated || L.other || L.chunk[1] != 1 ) return false;
    if ( lo % L.chunk[0] || lo + m > L.dim[0] || ( ( lo + m ) % L.chunk[0] && lo + m != L.dim[0] ) ) return false;
#if H5_VERSION_GE(1,10,3)
    hid_t const ft = H5Dget_type( ds );
    size_t const w = ft >= 0 ? H5Tget_size( ft ) : 0;
    if ( ft >= 0 ) H5Tclose( ft );
    if ( !w ) return false;
    size_t const vals = size_t( L.chunk[0] ), raw = vals * w, cols = size_t( L.dim[1] );
    size_t const total = size_t( ( m - 1 ) / L.chunk[0] + 1 ) * cols, batch = std::max<size_t>( 1, std::min<size_t>( 512, ( size_t(1) << 28 ) / raw ) );
    std::vector<std::vector<unsigned char>> out( std::min( batch, total ) );
    std::vector<size_t> bytes( out.size() );
    for (size_t b0 = 0; b0 < total; b0 += batch)
    {
        size_t const nb = std::min( batch, total - b0 );
        int bad = 0;
        #pragma omp parallel reduction(+:bad)
        {
            std::vector<unsigned char> a( raw ), b( raw );
            #pragma omp for schedule(dynamic, 1)
            for (long ii = 0; ii < long( nb ); ++ii)
            {
                size_t const i = size_t( ii ), k = ( b0 + i ) / cols, c = ( b0 + i ) % cols;
                hsize_t const row = k * L.chunk[0], n = std::min<hsize_t>( L.chunk[0], m - row );
                unsigned char const *p = static_cast<unsigned char const*>( in );
                for (hsize_t r = 0; r < n; ++r) std::memcpy( a.data() + r * w, p + ( ( row + r ) * cols + c ) * w, w );
                if ( n < L.chunk[0] ) std::memset( a.data() + n * w, 0, raw - size_t( n ) * w );
                shuffle( a.data(), b.data(), vals, w );
                uLongf got = compressBound( uLong( raw ) );
                if ( out[i].size() < size_t( got ) ) out[i].resize( size_t( got ) );
                if ( compress2( out[i].data(), &got, b.data(), uLong( raw ), level ) != Z_OK ) { ++bad; continue; }
                bytes[i] = size_t( got );
            }
        }
        if ( bad ) return false;
        for (size_t i = 0; i < nb; ++i)
        {
            hsize_t const at[2] = { lo + hsize_t( ( b0 + i ) / cols ) * L.chunk[0], hsize_t( ( b0 + i ) % cols ) };
            if ( H5Dwrite_chunk( ds, H5P_DEFAULT, 0, at, bytes[i], out[i].data() ) < 0 ) return false;
        }
    }
    return true;
#else
    hid_t const type = H5Dget_type( ds ), fs = H5Dget_space( ds );
    hsize_t const start[2] = { lo, 0 }, count[2] = { m, L.dim[1] };
    hid_t const ms = H5Screate_simple( L.rank, count, nullptr );
    bool const ok = type >= 0 && fs >= 0 && ms >= 0
                    && H5Sselect_hyperslab( fs, H5S_SELECT_SET, start, nullptr, count, nullptr ) >= 0
                    && H5Dwrite( ds, type, ms, fs, H5P_DEFAULT, in ) >= 0;
    (void)level;
    if ( ms >= 0 ) H5Sclose( ms );
    if ( fs >= 0 ) H5Sclose( fs );
    if ( type >= 0 ) H5Tclose( type );
    return ok;
#endif
}

}   // namespace h5rows

#endif
