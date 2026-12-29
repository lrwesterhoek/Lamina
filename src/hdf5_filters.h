// Compressed HDF5 snapshots: Blosc (HDF5 filter 32001), which Quijote and CAMELS store their snapshots with (hdf5plugin's
// Blosc: a transpose, then zstandard), decompressed in this program when it was built with c-blosc (Makefile BLOSC);
// any other build, and every other filter, needs HDF5's own plug-ins (HDF5_PLUGIN_PATH). C API only: DTFE and PS-DTFE
// (io/gadget_reader_HDF5.cc) and lamina (analysis/base/h5util.cc) share it. Reading only: nothing here compresses.
#pragma once
#include <cstdlib>
#include <string>

#include <hdf5.h>
#ifdef LAMINA_HAVE_BLOSC
#include <blosc.h>
#endif

namespace hdf5filters {

constexpr H5Z_filter_t kBlosc = 32001;

#ifdef LAMINA_HAVE_BLOSC
// One chunk: a Blosc buffer says its own uncompressed size. HDF5 hands over a malloc'ed buffer and takes one back; 0 is
// an error (HDF5 then fails the read).
inline size_t blosc_chunk(unsigned flags, size_t, unsigned const *, size_t nbytes, size_t *buf_size, void **buf)
{
    if ( not ( flags & H5Z_FLAG_REVERSE ) ) return 0;
    size_t size = 0;
    if ( nbytes < BLOSC_MIN_HEADER_LENGTH or blosc_cbuffer_validate( *buf, nbytes, &size ) < 0 or size == 0 ) return 0;
    void *out = std::malloc( size );
    if ( out == nullptr ) return 0;
    if ( blosc_decompress_ctx( *buf, out, size, 1 ) != int( size ) ) { std::free( out ); return 0; }
    std::free( *buf );
    *buf = out;
    *buf_size = size;
    return size;
}
#endif

// Make Blosc's datasets readable in this process (once; before the first read of a file that may hold them).
inline void enable()
{
#ifdef LAMINA_HAVE_BLOSC
    static bool const done = [] {
        static H5Z_class2_t const filter = { H5Z_CLASS_T_VERS, kBlosc, 0, 1, "blosc", nullptr, nullptr, blosc_chunk };
        return H5Zregister( &filter ) >= 0;
    }();
    (void)done;
#endif
}

// The words for a dataset whose compression this program cannot undo ("" when it can: the read failed otherwise)
inline std::string missing(hid_t dset)
{
    std::string why;
    hid_t const plist = H5Dget_create_plist( dset );
    if ( plist < 0 ) return why;
    int const n = H5Pget_nfilters( plist );
    for (int i = 0; i < n and why.empty(); ++i)
    {
        unsigned flags = 0, config = 0;
        size_t cd = 0;
        char name[64] = {};
        H5Z_filter_t const id = H5Pget_filter2( plist, unsigned( i ), &flags, &cd, nullptr, sizeof(name), name, &config );
        htri_t avail = -1;
        H5E_BEGIN_TRY { avail = H5Zfilter_avail( id ); } H5E_END_TRY
        if ( id < 0 or avail > 0 ) continue;
        why = "it is compressed with " + ( id == kBlosc ? std::string( "Blosc" ) : "'" + std::string( name ) + "'" ) + " (HDF5 filter "
              + std::to_string( int( id ) ) + "), which this build cannot undo: "
              + ( id == kBlosc ? std::string( "install c-blosc (brew install c-blosc, apt-get install libblosc-dev) and build again, or " ) : std::string() )
              + "point HDF5_PLUGIN_PATH at its plug-in (pip install hdf5plugin; export HDF5_PLUGIN_PATH=\"$(python3 -c 'import "
                "hdf5plugin; print(hdf5plugin.PLUGIN_PATH)')\")";
    }
    H5Pclose( plist );
    return why;
}

}  // namespace hdf5filters
