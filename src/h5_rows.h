/* Rows of a particle dataset read and written with every thread. HDF5 runs its compression on one thread; a dataset of
   byte-shuffled, deflated chunks (the compact snapshots of 'lamina twin --code pm') is read here by taking the stored
   chunks as they are and inflating them side by side, and written the same way round. The files are plain HDF5 with its
   two standard filters: every reader (h5py, Gadget tools) opens them. Any other dataset goes through H5Dread.
   Header-only, HDF5's C API and zlib: PS-DTFE and lamina share it. */

#ifndef H5_ROWS_HEADER
#define H5_ROWS_HEADER

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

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
    L.chunked = H5Pget_layout( pl ) == H5D_CHUNKED && H5Pget_chunk( pl, L.rank, L.chunk ) == L.rank;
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

// Rows [lo, lo + m) of 'ds' (every column) into 'out' as 'mem'. False on a read error.
inline bool read(hid_t const ds, hsize_t const lo, hsize_t const m, hid_t const mem, void *out)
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
#if H5_VERSION_GE(1,10,3)
    if ( !L.chunked || !L.deflated || L.other ) return plain();
    hid_t const ft = H5Dget_type( ds );
    bool const same = ft >= 0 && H5Tequal( ft, mem ) > 0;
    if ( ft >= 0 ) H5Tclose( ft );
    if ( !same )
    {   // the two widenings a particle reader asks for: float32 to double, 32-bit IDs to 64 bits
        hid_t const t2 = H5Dget_type( ds );
        bool const f4 = H5Tequal( t2, H5T_NATIVE_FLOAT ) > 0 && H5Tequal( mem, H5T_NATIVE_DOUBLE ) > 0;
        bool const u4 = H5Tequal( t2, H5T_NATIVE_UINT32 ) > 0 && H5Tequal( mem, H5T_NATIVE_UINT64 ) > 0;
        H5Tclose( t2 );
        if ( !f4 && !u4 ) return plain();
        long const vals4 = long( m * L.dim[1] );
        std::vector<uint32_t> tmp( static_cast<size_t>( vals4 ) );
        if ( !read( ds, lo, m, f4 ? H5T_NATIVE_FLOAT : H5T_NATIVE_UINT32, tmp.data() ) ) return false;
        #pragma omp parallel for schedule(static)
        for (long i = 0; i < vals4; ++i)
        {
            if ( u4 ) { static_cast<uint64_t*>( out )[i] = tmp[size_t( i )]; continue; }
            float v;
            std::memcpy( &v, &tmp[size_t( i )], 4 );
            static_cast<double*>( out )[i] = double( v );
        }
        return true;
    }
    size_t const w = H5Tget_size( mem ), vals = size_t( L.chunk[0] * L.chunk[1] ), raw = vals * w;
    hsize_t const r0 = lo / L.chunk[0], r1 = ( lo + m - 1 ) / L.chunk[0] + 1, nc = ( L.dim[1] - 1 ) / L.chunk[1] + 1;
    size_t const total = size_t( ( r1 - r0 ) * nc ), batch = std::max<size_t>( 1, std::min<size_t>( 512, ( size_t(1) << 28 ) / raw ) );
    std::vector<std::vector<unsigned char>> in( std::min( batch, total ) );
    std::vector<uint32_t> skipped( in.size() );
    for (size_t b0 = 0; b0 < total; b0 += batch)
    {
        size_t const nb = std::min( batch, total - b0 );
        for (size_t i = 0; i < nb; ++i)
        {
            hsize_t const at[2] = { ( r0 + ( b0 + i ) / nc ) * L.chunk[0], ( ( b0 + i ) % nc ) * L.chunk[1] };
            hsize_t bytes = 0;
            if ( H5Dget_chunk_storage_size( ds, at, &bytes ) < 0 ) return false;
            if ( bytes == 0 ) return plain();   // (never written: the fill value)
            in[i].resize( size_t( bytes ) );
            if ( !storedChunk( ds, at, &skipped[i], in[i].data(), in[i].size() ) ) return false;
        }
        int bad = 0;
        #pragma omp parallel reduction(+:bad)
        {
            std::vector<unsigned char> a( raw ), b( raw );
            #pragma omp for schedule(dynamic, 1)
            for (long ii = 0; ii < long( nb ); ++ii)
            {
                size_t const i = size_t( ii );
                unsigned const deflateBit = L.shuffled ? 2u : 1u;
                unsigned char const *p = in[i].data();
                if ( !( skipped[i] & deflateBit ) )
                {
                    uLongf n = uLongf( raw );
                    if ( uncompress( a.data(), &n, in[i].data(), uLong( in[i].size() ) ) != Z_OK || size_t( n ) != raw ) { ++bad; continue; }
                    p = a.data();
                }
                else if ( in[i].size() != raw ) { ++bad; continue; }
                if ( L.shuffled && !( skipped[i] & 1u ) ) { unshuffle( p, b.data(), vals, w ); p = b.data(); }
                hsize_t const row = ( r0 + ( b0 + i ) / nc ) * L.chunk[0], col = ( ( b0 + i ) % nc ) * L.chunk[1];
                hsize_t const a0 = std::max( row, lo ), a1 = std::min( row + L.chunk[0], lo + m );
                size_t const cols = size_t( std::min( L.chunk[1], L.dim[1] - col ) );
                unsigned char *o = static_cast<unsigned char*>( out );
                if ( w == 4 && cols == 1 )
                    for (hsize_t r = a0; r < a1; ++r)
                        std::memcpy( o + ( ( r - lo ) * L.dim[1] + col ) * 4, p + ( r - row ) * L.chunk[1] * 4, 4 );
                else
                    for (hsize_t r = a0; r < a1; ++r)
                        std::memcpy( o + ( ( r - lo ) * L.dim[1] + col ) * w, p + ( r - row ) * L.chunk[1] * w, cols * w );
            }
        }
        if ( bad ) return false;
    }
    return true;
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
