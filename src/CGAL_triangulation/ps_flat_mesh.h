/* A partition's FLAT MESH ('--flat-mesh'): the tetrahedra the partition owns (those that pass the point evaluation's own filter
   chain, psFilterCell), their vertices' numbers and a cell index, as plain arrays in one file of the tessellation cache
   ('<cache file>.flat', with or without that cache file beside it). The server ('--serve --flat-mesh') maps the file instead of
   loading the tessellation, so a request reads only the pages it needs and no partition is ever reloaded; a cell is read through
   FlatCell, a view with the reads of a CGAL cell handle, so the evaluation runs the same arithmetic on the same numbers.
   A grid run writes it from the partition it tessellates itself (ps_flat_partition.h), the server from a tessellation it builds
   or loads (ps_serve.cc writeFlatMesh, writeFlatPartition), and a '--grid-window' run without a cached tessellation deposits from
   the part of it that reaches the window (readFlatWindow).

   Layout (native byte order; written and read by the same build):
       MAGIC (8 bytes)   uint32 FORMAT   uint32 L   descriptor (L bytes: TessellationCache::makeDescriptor, the cache's identity)
       FlatHeader                                    (at the next multiple of 8; FORMAT 2: FlatHeader2)
       sections, each at a multiple of 4096 from the file start (FlatHeader::off / len, in bytes):
         LAG    double[nv][NO_DIM]      the vertices' Lagrangian positions (the triangulation's points)
         EULER  PosReal[nv][NO_DIM]     their stored (unwrapped) Eulerian positions (double: define.h; FORMAT 2)
         DEN    Real[nv]                their densities
         VEL    Real[nv][noVelComp]     their velocities
         SCAL   Real[nv][noScalarComp]  their scalars
         PID    uint64[nv]              their ParticleIDs
         CMASS  double[nv]              --ps-vertex-mass's c_v (prepareVertexMass), always stored
         CELLS  uint32[nc][NO_DIM+1]    the kept cells' vertices, in the cell's own vertex order (the canonical one,
                                        ps_vertex_order.h); the cells along a Morton curve through the buckets of the cell index,
                                        so those of one region lie together (FORMAT 2: in the tessellation's order)
         ISTART uint64[prod(nb)+1]      the cell index (CSR over a bucket grid of nb per axis): bucket b's cells are
         IMEMB  uint32[...]                 IMEMB[ISTART[b] .. ISTART[b+1])
         OCC    uint64[OCC words]       the partition's occupancy map (the composite server's routing bits)
         WEIGHT Real[nv]                the vertices' weights       (FORMAT 3, for the deposit of a '--grid-window' run)
         DEGREE int32[nv]               the depositing tetrahedra around each (FORMAT 3)
   The vertices are numbered by first use in CELLS. */

#ifndef PS_FLAT_MESH_HEADER
#define PS_FLAT_MESH_HEADER

#ifdef PHASE_SPACE

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "../posix_compat.h"

#include "../cache_key_lines.h"
#include "../define.h"

namespace psFlat {

static const char     MAGIC[8] = { 'D','T','F','E','F','L','A','T' };
static const uint32_t FORMAT   = 3;   // 2: EULER in PosReal (double); 3: WEIGHT, DEGREE, massBound. A FORMAT 1 file is written again,
                                      // a FORMAT 2 one still answers points
static const uint64_t ALIGN    = 4096;

enum Section { LAG, EULER, DEN, VEL, SCAL, PID, CMASS, CELLS, ISTART, IMEMB, OCC, WEIGHT, DEGREE, NSEC };
static const int NSEC2 = OCC + 1;           // FORMAT 2's sections

struct FlatCounts
{
    uint32_t noDim, realBytes, noVel, noScal;
    uint64_t nv, nc;
    int32_t  nb[3];
    uint32_t pad;
    uint64_t dtVertices;                     // the tessellation's own vertex count (the server reports it)
};
struct FlatHeader
{
    FlatCounts n;
    double   massBound;                      // psVertexMassBound's, of the tessellation the file was made from
    double   alpha;                          // what the descriptor does not say of the cell filter: the --ps-alpha-shape radius
    uint64_t flatTets;                       //   (0: none), and whether --ps-flat-tets kept the flat tetrahedra (FlatFilter::kept)
    uint64_t off[NSEC], len[NSEC];
};
struct FlatHeader2 { FlatCounts n; uint64_t off[NSEC2], len[NSEC2]; };

// One partition's flat mesh: arrays read from a mapped file (or, while it is written, from the writer's vectors).
struct FlatMesh
{
    uint64_t nv = 0, nc = 0, dtVertices = 0;
    int      nb[NO_DIM];
    double   invW[NO_DIM];
    double   const *lag = nullptr;
    PosReal  const *euler = nullptr;
    Real     const *den = nullptr, *vel = nullptr, *scal = nullptr;
    uint64_t const *pid = nullptr;
    double   const *cmass = nullptr;
    uint32_t const *cells = nullptr;
    uint64_t const *istart = nullptr;
    uint32_t const *imemb = nullptr;
    uint64_t const *occ = nullptr;
    Real     const *weight = nullptr;        // (null: a FORMAT 2 file)
    int32_t  const *degree = nullptr;
    size_t   occWords = 0;
    uint64_t fileBytes = 0;

    void  *map = nullptr;
    size_t mapBytes = 0;

    FlatMesh() = default;
    FlatMesh(FlatMesh const &) = delete;
    FlatMesh &operator=(FlatMesh const &) = delete;
    ~FlatMesh() { if ( map ) ::munmap( map, mapBytes ); }

    size_t nBuckets() const
    {
        size_t n = 1;
        for (int d = 0; d < NO_DIM; ++d) n *= size_t( nb[d] );
        return n;
    }
};

// A vertex of a flat cell, read as a CGAL vertex is: v->point()[d], v->info().density(), ...
struct FlatPoint
{
    double const *p;
    double operator[](int const d) const { return p[d]; }
};
struct FlatInfo
{
    FlatMesh const *m;
    uint32_t i;
    Real     density() const { return m->den[i]; }
    Real     velocity(size_t const j) const { return m->vel[size_t(i) * noVelComp + j]; }
    Real     scalar(int const j) const { return m->scal[size_t(i) * noScalarComp + size_t(j)]; }
    double   volumeAccumulator() const { return m->cmass[i]; }
    uint64_t particleID() const { return m->pid[i]; }
    PosReal  eulerianPosition(int const d) const { return m->euler[size_t(i) * NO_DIM + size_t(d)]; }
    bool     isDummy() const { return false; }   // a cell with a padding-test vertex is never kept
};
struct FlatVertex
{
    FlatMesh const *m;
    uint32_t i;
    FlatVertex const *operator->() const { return this; }
    FlatPoint point() const { return FlatPoint{ m->lag + size_t(i) * NO_DIM }; }
    FlatInfo  info() const { return FlatInfo{ m, i }; }
};
struct FlatCell
{
    FlatMesh const *m;
    uint64_t c;
    FlatCell *operator->() { return this; }
    FlatCell const *operator->() const { return this; }
    FlatVertex vertex(int const v) const { return FlatVertex{ m, m->cells[c * (NO_DIM + 1) + uint64_t(v)] }; }
};

// '<cache file>.flat'
inline std::string flatPathOf(std::string const &cacheFile) { return cacheFile + ".flat"; }

// Reads and checks a flat mesh's header from its first bytes 'b' (n of them, or the whole file; the descriptor is at most 1 MB) of
// a file of 'bytes' bytes: this build's, for 'descriptor' (cacheDescriptorMatches), its cells filtered as 'filter' says. False,
// with why, otherwise. FORMAT 2's lands in the same struct, without what it lacks.
struct FlatFilter
{
    double alpha = 0.;
    bool flatTets = false;
    uint64_t kept() const { return flatTets ? 2 : 0; }      // (1: an index without what thickens them)
};
inline bool readFlatHeader(char const *b, size_t const n, uint64_t const bytes, std::string const &descriptor, FlatFilter const &filter,
                           uint32_t &fmt, FlatHeader &h, std::string &why)
{
    auto fail = [&](char const *w) { why = w; return false; };
    if ( n < 16 ) return fail( "unreadable" );
    uint32_t L = 0;
    std::memcpy( &fmt, b + 8, 4 );
    std::memcpy( &L, b + 12, 4 );
    if ( std::memcmp( b, MAGIC, 8 ) != 0 ) return fail( "not a flat mesh" );
    if ( fmt != FORMAT and fmt != 2 ) return fail( "another format" );
    uint64_t const hdrAt = ( 16 + uint64_t(L) + 7 ) / 8 * 8;
    size_t const headerBytes = fmt == 2 ? sizeof(FlatHeader2) : sizeof(FlatHeader);
    if ( hdrAt + headerBytes > n ) return fail( "truncated" );
    if ( not cacheDescriptorMatches( std::string( b + 16, L ), descriptor ) ) return fail( "written for other inputs" );
    std::memset( &h, 0, sizeof h );
    if ( fmt == 2 )
    {
        FlatHeader2 o;
        std::memcpy( &o, b + hdrAt, sizeof o );
        h.n = o.n;
        for (int s = 0; s < NSEC2; ++s) { h.off[s] = o.off[s]; h.len[s] = o.len[s]; }
    }
    else std::memcpy( &h, b + hdrAt, sizeof h );
    if ( h.n.noDim != NO_DIM or h.n.realBytes != sizeof(Real) or h.n.noVel != noVelComp or h.n.noScal != noScalarComp )
        return fail( "written by another build" );
    if ( fmt != 2 and ( h.alpha != filter.alpha or h.flatTets != filter.kept() ) ) return fail( "written with another cell filter" );
    for (int s = 0; s < NSEC; ++s)
        if ( h.off[s] % ALIGN != 0 or h.off[s] > bytes or h.len[s] > bytes - h.off[s] ) return fail( "truncated" );
    uint64_t nBuck = 1;
    for (int d = 0; d < NO_DIM; ++d)
    {
        if ( h.n.nb[d] < 1 or h.n.nb[d] > 65536 ) return fail( "damaged" );
        nBuck *= uint64_t( h.n.nb[d] );
    }
    uint64_t const nv = h.n.nv, nc = h.n.nc;
    if ( h.len[LAG] != nv * NO_DIM * sizeof(double) or h.len[EULER] != nv * NO_DIM * sizeof(PosReal)
         or h.len[DEN] != nv * sizeof(Real) or h.len[VEL] != nv * noVelComp * sizeof(Real)
         or h.len[SCAL] != nv * noScalarComp * sizeof(Real) or h.len[PID] != nv * sizeof(uint64_t)
         or h.len[CMASS] != nv * sizeof(double) or h.len[CELLS] != nc * (NO_DIM + 1) * sizeof(uint32_t)
         or h.len[ISTART] != (nBuck + 1) * sizeof(uint64_t) or h.len[OCC] % sizeof(uint64_t) != 0
         or ( fmt != 2 and ( h.len[WEIGHT] != nv * sizeof(Real) or h.len[DEGREE] != nv * sizeof(int32_t) ) ) )
        return fail( "damaged" );
    why.clear();
    return true;
}

// Maps 'path' when it is a flat mesh of this build for 'descriptor' (cacheDescriptorMatches); false (with why) otherwise.
inline bool mapFlat(std::string const &path, std::string const &descriptor, FlatFilter const &filter, FlatMesh &m, std::string &why)
{
    int const fd = ::open( path.c_str(), O_RDONLY );
    if ( fd < 0 ) { why = "absent"; return false; }
    struct stat st;
    if ( ::fstat( fd, &st ) != 0 or st.st_size < 16 ) { ::close( fd ); why = "unreadable"; return false; }
    size_t const bytes = size_t( st.st_size );
    void *base = ::mmap( nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0 );
    ::close( fd );
    if ( base == MAP_FAILED ) { why = "could not be mapped"; return false; }
    auto fail = [&](char const *w) { ::munmap( base, bytes ); why = w; return false; };
    char const *b = static_cast<char const *>( base );
    uint32_t fmt = 0;
    FlatHeader h;
    if ( not readFlatHeader( b, bytes, bytes, descriptor, filter, fmt, h, why ) ) { ::munmap( base, bytes ); return false; }
    uint64_t nBuck = 1;
    for (int d = 0; d < NO_DIM; ++d) nBuck *= uint64_t( h.n.nb[d] );
    uint64_t const nv = h.n.nv, nc = h.n.nc;
    m.map = base;
    m.mapBytes = bytes;
    m.fileBytes = bytes;
    m.nv = nv;
    m.nc = nc;
    m.dtVertices = h.n.dtVertices;
    for (int d = 0; d < NO_DIM; ++d) m.nb[d] = h.n.nb[d];
    m.lag    = reinterpret_cast<double const *>( b + h.off[LAG] );
    m.euler  = reinterpret_cast<PosReal const *>( b + h.off[EULER] );
    m.den    = reinterpret_cast<Real const *>( b + h.off[DEN] );
    m.vel    = reinterpret_cast<Real const *>( b + h.off[VEL] );
    m.scal   = reinterpret_cast<Real const *>( b + h.off[SCAL] );
    m.pid    = reinterpret_cast<uint64_t const *>( b + h.off[PID] );
    m.cmass  = reinterpret_cast<double const *>( b + h.off[CMASS] );
    m.cells  = reinterpret_cast<uint32_t const *>( b + h.off[CELLS] );
    m.istart = reinterpret_cast<uint64_t const *>( b + h.off[ISTART] );
    m.imemb  = reinterpret_cast<uint32_t const *>( b + h.off[IMEMB] );
    m.occ    = reinterpret_cast<uint64_t const *>( b + h.off[OCC] );
    m.occWords = size_t( h.len[OCC] / sizeof(uint64_t) );
    if ( fmt != 2 )
    {
        m.weight = reinterpret_cast<Real const *>( b + h.off[WEIGHT] );
        m.degree = reinterpret_cast<int32_t const *>( b + h.off[DEGREE] );
    }
    if ( m.istart[nBuck] * sizeof(uint32_t) != h.len[IMEMB] ) { m.map = nullptr; return fail( "damaged" ); }
    for (uint64_t k = 0; k < nc * (NO_DIM + 1); ++k)
        if ( m.cells[k] >= nv ) { m.map = nullptr; return fail( "damaged" ); }
    why.clear();
    return true;
}

// The arrays a writer fills, then writes as one flat file (temp name, fsync, rename).
struct FlatArrays
{
    std::vector<double>   lag, cmass;
    std::vector<PosReal>  euler;
    std::vector<Real>     den, vel, scal, weight;
    std::vector<uint64_t> pid, istart, occ;
    std::vector<uint32_t> cells, imemb;
    std::vector<int32_t>  degree;
    int nb[NO_DIM];
    uint64_t dtVertices = 0;
    double   massBound = 0.;
    FlatFilter filter;

    // a FlatMesh reading these vectors (for the index and occupancy passes before the file exists)
    void view(FlatMesh &m) const
    {
        m.nv = uint64_t( den.size() );
        m.nc = uint64_t( cells.size() / (NO_DIM + 1) );
        m.dtVertices = dtVertices;
        for (int d = 0; d < NO_DIM; ++d) m.nb[d] = nb[d];
        m.lag = lag.data(); m.euler = euler.data(); m.den = den.data(); m.vel = vel.data(); m.scal = scal.data();
        m.pid = pid.data(); m.cmass = cmass.data(); m.cells = cells.data();
        m.istart = istart.data(); m.imemb = imemb.data(); m.occ = occ.data(); m.occWords = occ.size();
        m.weight = weight.data(); m.degree = degree.data();
    }

    uint64_t fileBytes(std::string const &descriptor, FlatHeader *hOut = nullptr) const
    {
        FlatHeader h;
        std::memset( &h, 0, sizeof h );
        h.n.noDim = NO_DIM; h.n.realBytes = sizeof(Real); h.n.noVel = noVelComp; h.n.noScal = noScalarComp;
        h.n.nv = uint64_t( den.size() );
        h.n.nc = uint64_t( cells.size() / (NO_DIM + 1) );
        for (int d = 0; d < 3; ++d) h.n.nb[d] = d < NO_DIM ? nb[d] : 1;
        h.n.dtVertices = dtVertices;
        h.massBound = massBound;
        h.alpha = filter.alpha;
        h.flatTets = filter.kept();
        uint64_t const lens[NSEC] = {
            lag.size() * sizeof(double), euler.size() * sizeof(PosReal), den.size() * sizeof(Real), vel.size() * sizeof(Real),
            scal.size() * sizeof(Real), pid.size() * sizeof(uint64_t), cmass.size() * sizeof(double),
            cells.size() * sizeof(uint32_t), istart.size() * sizeof(uint64_t), imemb.size() * sizeof(uint32_t),
            occ.size() * sizeof(uint64_t), weight.size() * sizeof(Real), degree.size() * sizeof(int32_t) };
        uint64_t at = ( 16 + uint64_t( descriptor.size() ) + 7 ) / 8 * 8 + sizeof(FlatHeader);
        for (int s = 0; s < NSEC; ++s)
        {
            at = ( at + ALIGN - 1 ) / ALIGN * ALIGN;
            h.off[s] = at;
            h.len[s] = lens[s];
            at += lens[s];
        }
        if ( hOut ) *hOut = h;
        return at;
    }

    // false (with why) when the file could not be written; nothing is left behind then
    bool write(std::string const &path, std::string const &descriptor, std::string &why) const
    {
        FlatHeader h;
        uint64_t const total = fileBytes( descriptor, &h );
        std::string const tmp = path + ".part." + std::to_string( long( ::getpid() ) );
        int const fd = ::open( tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644 );
        if ( fd < 0 ) { why = "cannot create " + tmp; return false; }
        bool ok = true;
        auto put = [&](uint64_t const at, void const *p, uint64_t n)
        {
            char const *c = static_cast<char const *>( p );
            uint64_t done = 0;
            while ( ok and done < n )
            {
                ssize_t const w = ::pwrite( fd, c + done, size_t( std::min<uint64_t>( n - done, uint64_t(1) << 30 ) ),
                                            off_t( at + done ) );
                if ( w <= 0 ) ok = false;
                else done += uint64_t( w );
            }
        };
        uint32_t const L = uint32_t( descriptor.size() );
        put( 0, MAGIC, 8 );
        put( 8, &FORMAT, 4 );
        put( 12, &L, 4 );
        put( 16, descriptor.data(), L );
        put( ( 16 + uint64_t(L) + 7 ) / 8 * 8, &h, sizeof h );
        void const *data[NSEC] = { lag.data(), euler.data(), den.data(), vel.data(), scal.data(), pid.data(), cmass.data(),
                                   cells.data(), istart.data(), imemb.data(), occ.data(), weight.data(), degree.data() };
        for (int s = 0; s < NSEC; ++s)
            if ( h.len[s] ) put( h.off[s], data[s], h.len[s] );
        if ( ok and ::ftruncate( fd, off_t( total ) ) != 0 ) ok = false;
        if ( ok and ::fsync( fd ) != 0 ) ok = false;
        if ( ::close( fd ) != 0 ) ok = false;
        if ( ok and lamina_rename( tmp.c_str(), path.c_str() ) != 0 ) ok = false;
        if ( not ok )
        {
            ::unlink( tmp.c_str() );
            why = "could not write " + path;
        }
        return ok;
    }
};

} // namespace psFlat

#endif // PHASE_SPACE
#endif
