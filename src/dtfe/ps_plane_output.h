/* The planes of a grid that is made plane by plane: their memory, the sums a cell keeps, and the run's fields made from them, into its
   output files at once (output_planes.h) or into its grids. For the lattice run (ps_lattice_run.cc) and the sweep of the Delaunay
   tetrahedra (ps_grid_sweep.cc). */

#ifndef PS_PLANE_OUTPUT_HEADER
#define PS_PLANE_OUTPUT_HEADER

#include <algorithm>
#include <cstdlib>
#include <vector>
#ifndef _WIN32
#include <sys/mman.h>
#endif

#include "../output_planes.h"

namespace psPlanes {

// Memory that reads zero and takes room only as it is written to; never a '--scratch-dir' file. In 2 MB pages where the system has them
// to give (Linux): the sums are written all over a plane
template <typename T>
struct ZeroPages
{
    T *p = nullptr;
    void *map = nullptr;
    size_t bytes = 0;
    explicit ZeroPages(size_t const n)
    {
        if ( n == 0 ) return;
#ifdef _WIN32
        map = std::calloc( n, sizeof(T) );
        p = static_cast<T*>( map );
#else
        size_t const page = size_t( 1 ) << 21;
        bytes = n * sizeof(T) + page;
        map = ::mmap( nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0 );
        if ( map == MAP_FAILED ) map = nullptr;
        else p = reinterpret_cast<T*>( ( reinterpret_cast<uintptr_t>( map ) + page - 1 ) / page * page );
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if ( p ) ::madvise( p, n * sizeof(T), MADV_HUGEPAGE );
#endif
#endif
        if ( !p ) throwError( "No memory for the grid's sums (", double( n * sizeof(T) ) / gb::kMemory, " GB)." );
    }
    ~ZeroPages()
    {
#ifdef _WIN32
        std::free( map );
#else
        if ( map ) ::munmap( map, bytes );
#endif
    }
    ZeroPages(ZeroPages const &) = delete;
    ZeroPages &operator=(ZeroPages const &) = delete;
    T *data() const { return p; }
};

// The sums of the cells, [place][y][z]. (Point values: the density and the streams in 'sum', and sums over the streams beyond)
struct PlaneSums
{
    double *sum = nullptr, *mv = nullptr;                  // per cell: mass and volume (2), volume x velocity (3)
    // volume x velocity gradient (9, 'gradient_a'); mass (null: that of 'sum'), mass x velocity (3) and mass x velocity second moment (6);
    // the orientations seen (bit 0 positive, 1 folded: '--ps-caustics')
    double *grad = nullptr, *dW = nullptr, *dM = nullptr, *dS = nullptr;
    double *scalar = nullptr, *scalarSlope = nullptr;      // volume x scalar (3: of a particle's scalars), volume x its gradient (9)
    uint32_t *caus = nullptr;
    // the Delaunay sweep's from the cells' faces, as they are: the mean flow's gradient (9) in place of 'grad'; the streams' own (9), or
    // its trace alone; the mass flux's divergence
    double *mean = nullptr, *streams = nullptr, *trace = nullptr, *flux = nullptr;
    double *slope = nullptr, *slopeRho = nullptr;          // ... the gradient of the density (3) and of the density-weighted velocity (9)
    double cellVol = 1.;
};

// The dispersion of a cell about its mass-weighted mean velocity, <v v^T>_m - mu mu^T with a diagonal >= 0: from its mass, mass x velocity and
// mass x velocity second moment. 'close': psCloseDispersion too
inline Pvector<Real,noDispComp> dispersionOf(double const w, double const *const dM, double const *const dS, bool const close)
{
    Pvector<Real,noDispComp> s;
    double mu[3] = { 0., 0., 0. };
    if ( w > 0. ) for (int j = 0; j < 3; ++j) mu[j] = dM[j] / w;
    int k = 0;
    for (int d = 0; d < 3; ++d)
        for (int e = d; e < 3; ++e, ++k)
        {
            double v = w > 0. ? dS[k] / w - mu[d] * mu[e] : 0.;
            if ( d == e && v < 0. ) v = 0.;
            s[k] = Real( v );
        }
    if ( close ) psCloseDispersion( s, Real( 1. ) );
    return s;
}

/* The run's fields from them, a plane at a time and in any order, from any thread: into its grids, or straight into its output files
   (output_planes.h), with what writeOutputData and web_fields.cc make of the grids at the end made here */
class PlaneOutput
{
public:
    double denNorm = 1.;                      // a cell's mass to its density

    // whose planes: the lattice elements' averages; the Delaunay tetrahedra's, with the diagnostics that their deposit writes (the hidden
    // streams, the caustic strata); the values at the cell centres ('--point-values'), in the plain fields' files
    enum Kind { ELEMENTS, DELAUNAY, CENTRES };
    // bytes of a cell of its grids, or of what each thread has of them at a time ('toFiles'): size() below
    static double bytes(User_options const &u, Field const &f, Kind const kind, bool const toFiles)
    {
        bool const grad = f.velocity_gradient || f.velocity_divergence || f.velocity_shear || f.velocity_vorticity;
        unsigned const t = kind == DELAUNAY ? twins( u, f ) : 0u;
        return sizeof( Real ) * ( 2. + 3. * f.velocity + 9. * grad + 6. * f.velocity_dispersion + 1. * f.velocity_std + 3. * f.momentum + 3. * f.density_gradient
                                  + 3. * f.velocity_rho + 1. * f.divergence_rho + 5. * f.shear_rho + 3. * f.vorticity_rho
                                  + double( noScalarComp ) * ( 1. * f.scalar + 3. * f.scalar_gradient ) + 1. * u.psCaustics
                                  + 1. * ( kind == DELAUNAY && !u.psNoDiagnostics ) + ( toFiles ? 1. * f.velocity_dispersion : 0. )
                                  + 9. * ( ( t & 1u ) != 0 ) + 5. * ( ( t & 2u ) != 0 ) + 3. * ( ( t & 4u ) != 0 ) + 1. * ( ( t & 8u ) != 0 )
                                  + 1. * ( kind == DELAUNAY && grad && !u.psNoMassFlux ) )
               + ( toFiles ? derivedBytes( f ) : 0. );
    }
    // the averages of the streams' own gradients that a run with these fields writes: bits 0 to 3, the gradient, shear, vorticity
    // and divergence (writeOutputData; User_options::psStreamsTwins has the first three)
    static unsigned twins(User_options const &u, Field const &f)
    {
        if ( u.psNoStreamAverage || !( f.velocity_gradient || f.velocity_divergence || f.velocity_shear || f.velocity_vorticity ) ) return 0u;
        return ( ( f.velocity_gradient ? 1u : 0u ) | ( f.velocity_shear ? 2u : 0u ) | ( f.velocity_vorticity ? 4u : 0u ) | 8u ) & u.psStreamTwinsAllowed;
    }
    // ... and of those made from the gradient: of grids in memory at the end, when the sums are gone
    static double derivedBytes(Field const &f) { return sizeof( Real ) * ( 1. * f.velocity_divergence + 5. * f.velocity_shear + 3. * f.velocity_vorticity ); }
    // 'fields': the options' '_a' ones (CENTRES: the plain ones); 'threads' hand planes in
    PlaneOutput(User_options const &options, Field const &fields, Kind const kind, Quantities &grids, bool const toFiles, size_t const planes,
                size_t const cells, int const threads)
        : u( options ), a( fields ), all( grids ), direct( toFiles ), counted( fields.density || ( kind != ELEMENTS && !options.psCausticsAlone ) ),
          nCells( cells ), mass( planes, 0. ), own( toFiles ? size_t( std::max( 1, threads ) ) : 0 ),
          tetrahedra( kind == DELAUNAY ), hidden( kind == DELAUNAY && !options.psNoDiagnostics && !options.psCausticsAlone ), own4( kind == DELAUNAY ? twins( options, fields ) : 0u ), told( planes )
    {
        bool const plain = kind == CENTRES;
        gradient = a.velocity_gradient || a.selectedVelocityDerivatives();
        massFlux = kind == DELAUNAY && gradient && !u.psNoMassFlux;
        if ( !direct ) { size( all, planes * cells ); return; }
        for (Own &o : own) size( o.q, 0 );
        files.plane = cells;
        files.planes = planes;
        // (the names of writeOutputData, input_output.cc)
        auto const file = [&](bool const wanted, char const *const name, char const *const what, size_t const values)
        {
            if ( wanted ) files.add( u.outputFilename + ( plain ? "." : ".a_" ) + name, std::string( plain ? "" : "volume averaged " ) + what, values * sizeof( Real ) );
            return wanted ? long( files.file.size() ) - 1 : -1l;
        };
        den = file( a.density, "den", "density", 1 );
        vel = file( a.velocity, "vel", "velocity", noVelComp );
        grad = file( a.velocity_gradient, "velGrad", "velocity gradient", noGradComp );
        div = file( a.velocity_divergence, "velDiv", "velocity divergence", 1 );
        shear = file( a.velocity_shear, "velShear", "velocity shear", noShearComp );
        vort = file( a.velocity_vorticity, "velVort", "velocity vorticity", noVortComp );
        deviation = file( a.velocity_std, "velStd", "velocity standard deviation", 1 );
        trace = file( a.velocity_dispersion, "velDisp", "velocity dispersion (trace sigma^2)", 1 );
        tensor = file( a.velocity_dispersion, "velDispTensor", "velocity dispersion tensor", noDispComp );
        tracer = file( a.scalar, "scalar", "scalar", noScalarComp );
        tracerGrad = file( a.scalar_gradient, "scalarGrad", "scalar gradient", noScalarGradComp );
        mom = file( a.momentum, "momentum", "momentum (rho/rho_bar) v (exact)", noVelComp );
        denGrad = file( a.density_gradient, "denGrad", "density gradient grad(rho/rho_bar) (exact, per Mpc)", NO_DIM );
        auto const one = [&](bool const wanted, char const *const name, char const *const what, size_t const values = 1)
        {
            if ( wanted ) files.add( u.outputFilename + name, what, values * sizeof( Real ) );
            return wanted ? long( files.file.size() ) - 1 : -1l;
        };
        velRho = one( a.velocity_rho, ".a_velRho", "density-weighted velocity sum_s rho_s v_s / sum_s rho_s (exact)", noVelComp );
        divRho = one( a.divergence_rho, ".a_velDivRho", "density-weighted velocity divergence (exact, face sums)" );
        shearRho = one( a.shear_rho, ".a_velShearRho", "density-weighted velocity shear (exact, face sums)", noShearComp );
        vortRho = one( a.vorticity_rho, ".a_velVortRho", "density-weighted velocity vorticity (exact, face sums)", noVortComp );
        streams = one( counted, plain ? ".streams" : ".a_streams", plain ? "stream count" : "averaged stream count" );
        missed = one( hidden, ".a_hidden_streams", "averaged-grid hidden-stream flags" );
        ownDiv = one( ( own4 & 8u ) != 0, ".a_velDivStreams", "stream-averaged velocity divergence (--face-gradient: the streams' own; the mean flow's is '.a_velDiv')" );
        ownGrad = one( ( own4 & 1u ) != 0, ".a_velGradStreams", "stream-averaged velocity gradient (--face-gradient: the streams' own; the mean flow's is '.a_velGrad')", noGradComp );
        ownShear = one( ( own4 & 2u ) != 0, ".a_velShearStreams", "stream-averaged velocity shear (--face-gradient: the streams' own; the mean flow's is '.a_velShear')", noShearComp );
        ownVort = one( ( own4 & 4u ) != 0, ".a_velVortStreams", "stream-averaged velocity vorticity (--face-gradient: the streams' own; the mean flow's is '.a_velVort')", noVortComp );
        fluxDiv = one( massFlux, ".a_massFluxDiv", "mass flux divergence div(sum rho_s v_s) (--face-gradient; rho/rho_bar x velocity / length)" );
        strata = one( u.psCaustics && kind == DELAUNAY, ".causticClass", "caustic stratification mask" );
        fold = one( u.psCaustics && !u.psNoDiagnostics, ".caustic", "fold-caustic cell flag" );
        if ( !files.open() ) throwError( "The output files '", u.outputFilename, ".*' could not be opened for writing: ", std::strerror( errno ), "." );
    }

    // the coarse and the fast-read copies with them ('--coarse-copies', '--fast-read-copies'), in 'room' bytes
    void copy(double const room) { if ( direct ) files.copy( u, int( own.size() ), room ); }

    // plane p of the window, or of it the 'some' cells from cell 'first' on, their sums from cell c0 on; by thread 'thread' (a plane's
    // parts one after the other)
    void plane(size_t const p, PlaneSums const &S, size_t const c0, int const thread, size_t const first = 0, size_t const some = 0)
    {
        size_t const nPart = some ? some : nCells;
        Own *const mine = direct ? &own[size_t( thread )] : nullptr;
        Quantities &q = direct ? mine->q : all;
        size_t const at = direct ? 0 : p * nCells + first;
        if ( direct && mine->q.density.size() < nPart ) size( mine->q, nPart );
        bool const velocity = a.velocity, dispersion = a.velocity_dispersion;
        double total = 0.;
        Told &t = told[p];
        for (size_t i = 0; i < nPart; ++i)
        {
            size_t const c = c0 + i, g = at + i;
            double const vol = S.sum[2*c+1];
            Real const rho = Real( S.sum[2*c] * denNorm );
            total += double( rho );
            q.density[g] = rho;
            Real const streams = q.stream_count[g] = Real( vol / S.cellVol );
            t.covered += streams > Real( 0. );
            t.multi += streams > Real( 1. ) + PS_STREAM_TOL;
            t.most = std::max( t.most, streams );
            // (Quantities::finalizeHiddenStreams: a turned tetrahedron in a cell whose count is one stream's)
            if ( hidden ) q.hidden_streams[g] = Real( ( S.caus[c] & 2u ) != 0 && !( streams > Real( 1. ) + PS_STREAM_TOL ) ? 1 : 0 );
            if ( velocity )
                for (int j = 0; j < 3; ++j) q.velocity[g][j] = vol > 0. ? Real( S.mv[3*c + j] / vol ) : Real( 0. );
            // the gradient volume-weighted, as the velocity ([j*3 + i] = d v_j / d x_i)
            if ( S.mean )
                for (int k = 0; k < 9; ++k) q.velocity_gradient[g][k] = Real( S.mean[9*c + k] );
            else if ( gradient )
                for (int k = 0; k < 9; ++k) q.velocity_gradient[g][k] = vol > 0. ? Real( S.grad[9*c + k] / vol ) : Real( 0. );
            if ( own4 & 7u )
            {   // (the derivations of web_fields.cc, as Quantities::psStreamsTwinsCell has them)
                Pvector<Real,noGradComp> e;
                for (int k = 0; k < 9; ++k) e[k] = Real( S.streams[9*c + k] );
                if ( own4 & 1u ) q.velocity_gradient_streams[g] = e;
                if ( own4 & 2u ) q.velocity_shear_streams[g] = velocityShear( e );
                if ( own4 & 4u ) q.velocity_vorticity_streams[g] = velocityVorticity( e );
                if ( own4 & 8u ) q.velocity_divergence_streams[g] = velocityDivergence( e );
            }
            else if ( own4 ) q.velocity_divergence_streams[g] = Real( S.trace[c] );
            if ( massFlux ) q.mass_flux_divergence[g] = Real( S.flux[c] );
            if ( a.momentum )
                for (int j = 0; j < 3; ++j) q.momentum[g][j] = Real( S.dM[3*c + j] * denNorm );
            if ( a.velocity_rho )
                for (int j = 0; j < 3; ++j) q.velocity_rho[g][j] = S.sum[2*c] > 0. ? Real( S.dM[3*c + j] / S.sum[2*c] ) : Real( 0. );
            if ( a.scalar )
                for (size_t j = 0; j < noScalarComp; ++j) q.scalar[g][j] = vol > 0. ? Real( S.scalar[3*c + j] / vol ) : Real( 0. );
            if ( a.scalar_gradient )
                for (size_t j = 0; j < noScalarGradComp; ++j) q.scalar_gradient[g][j] = vol > 0. ? Real( S.scalarSlope[9*c + j] / vol ) : Real( 0. );
            if ( a.density_gradient )
                for (int j = 0; j < 3; ++j) q.density_gradient[g][j] = Real( S.slope[3*c + j] );
            if ( S.slopeRho )
            {
                Pvector<Real,noGradComp> e;
                for (int k = 0; k < 9; ++k) e[k] = Real( S.slopeRho[9*c + k] );
                if ( a.divergence_rho ) q.velocity_divergence_rho[g] = velocityDivergence( e );
                if ( a.shear_rho ) q.velocity_shear_rho[g] = velocityShear( e );
                if ( a.vorticity_rho ) q.velocity_vorticity_rho[g] = velocityVorticity( e );
            }
            // (the standard deviation is the root of the dispersion's trace)
            if ( dispersion || a.velocity_std )
            {
                Pvector<Real,noDispComp> const s = dispersionOf( S.dW ? S.dW[c] : S.sum[2*c], S.dM + 3 * c, S.dS + 6 * c, tetrahedra );
                if ( dispersion ) q.velocity_dispersion[g] = s;
                if ( a.velocity_std ) q.velocity_std[g] = std::sqrt( s[0] + s[3] + s[5] );
            }
            if ( u.psCaustics ) { q.caustic_bits[g] = Real( S.caus[c] ); t.bits |= S.caus[c]; }
        }
        mass[p] = first ? mass[p] + total : total;
        if ( !direct ) return;
        // the files
        auto const put = [&](long const file, void const *const data) { if ( file >= 0 ) files.write( size_t( file ), p, first, nPart, data ); };
        put( den, q.density.data() ); put( streams, q.stream_count.data() ); put( vel, q.velocity.data() ); put( grad, q.velocity_gradient.data() );
        if ( div >= 0 )
        {
            for (size_t i = 0; i < nPart; ++i) q.velocity_divergence[i] = velocityDivergence( q.velocity_gradient[i] );
            put( div, q.velocity_divergence.data() );
        }
        if ( shear >= 0 )
        {
            for (size_t i = 0; i < nPart; ++i) q.velocity_shear[i] = velocityShear( q.velocity_gradient[i] );
            put( shear, q.velocity_shear.data() );
        }
        if ( vort >= 0 )
        {
            for (size_t i = 0; i < nPart; ++i) q.velocity_vorticity[i] = velocityVorticity( q.velocity_gradient[i] );
            put( vort, q.velocity_vorticity.data() );
        }
        put( deviation, q.velocity_std.data() );
        if ( dispersion )
        {
            mine->trace.resize( nPart );
            for (size_t i = 0; i < nPart; ++i)
            {
                Pvector<Real,noDispComp> const &t = q.velocity_dispersion[i];
                Real sum = Real( 0. );
                sum += t[0]; sum += t[3]; sum += t[5];
                mine->trace[i] = sum;
            }
            put( trace, mine->trace.data() );
            put( tensor, q.velocity_dispersion.data() );
        }
        put( tracer, q.scalar.data() ); put( tracerGrad, q.scalar_gradient.data() );
        put( mom, q.momentum.data() ); put( denGrad, q.density_gradient.data() ); put( velRho, q.velocity_rho.data() );
        put( divRho, q.velocity_divergence_rho.data() ); put( shearRho, q.velocity_shear_rho.data() ); put( vortRho, q.velocity_vorticity_rho.data() );
        put( missed, q.hidden_streams.data() );
        put( ownDiv, q.velocity_divergence_streams.data() ); put( ownGrad, q.velocity_gradient_streams.data() );
        put( ownShear, q.velocity_shear_streams.data() ); put( ownVort, q.velocity_vorticity_streams.data() );
        put( fluxDiv, q.mass_flux_divergence.data() );
        put( strata, q.caustic_bits.data() );
        if ( fold >= 0 )
        {
            for (size_t i = 0; i < nPart; ++i) q.caustic_bits[i] = ( int( q.caustic_bits[i] ) & 3 ) == 3 ? Real( 1. ) : Real( 0. );
            put( fold, q.caustic_bits.data() );
        }
    }

    bool failed() const { return files.failed; }
    // the mean density over the window, the planes added up in order
    double mean() const
    {
        double sum = 0.;
        for (double const m : mass) sum += m;
        return sum / double( mass.size() * nCells );
    }
    // of the streams, over the window: the cells with any, those with several, the most there are
    struct Told { size_t covered = 0, multi = 0; Real most = Real( 0. ); uint32_t bits = 0; };
    Told streamsSeen() const
    {
        Told s;
        for (Told const &t : told) { s.covered += t.covered; s.multi += t.multi; s.most = std::max( s.most, t.most ); s.bits |= t.bits; }
        return s;
    }
    // the run is done: the files whole ('true'), or the grids without what nobody asked for
    bool finish()
    {
        if ( direct )
        {   // (nothing above the two orientations: no strata, as writeOutputData has it)
            if ( strata >= 0 && ( streamsSeen().bits & ~3u ) == 0 ) files.leaveOut( size_t( strata ) );
            files.finish( u );
            return true;
        }
        if ( !a.density ) all.density.clear();
        if ( !counted ) all.stream_count.clear();
        return false;
    }
    void check() { files.stopOnError(); }
    void beside(std::function<void()> const &drop) { files.dropBeside = drop; }       // (OutputPlanes)

private:
    struct Own { Quantities q; std::vector<Real> trace; };       // a thread's plane
    User_options const &u;
    Field a;
    Quantities &all;
    bool const direct, counted;               // (the streams are written beside any field; the lattice elements' with their density)
    bool gradient = false;
    size_t const nCells;                      // of a plane
    std::vector<double> mass;                 // the density summed over each plane
    std::vector<Own> own;
    bool const tetrahedra, hidden;
    unsigned const own4;                      // twins()
    bool massFlux = false;
    std::vector<Told> told;                   // plane by plane
    OutputPlanes files;
    long ownDiv = -1, ownGrad = -1, ownShear = -1, ownVort = -1, fluxDiv = -1;
    long tracer = -1, tracerGrad = -1, denGrad = -1, velRho = -1, divRho = -1, shearRho = -1, vortRho = -1;
    long missed = -1, strata = -1, den = -1, vel = -1, grad = -1, div = -1, shear = -1, vort = -1, trace = -1, tensor = -1, deviation = -1, mom = -1, streams = -1, fold = -1;

    void size(Quantities &q, size_t const n) const
    {
        q.density.assign( n, Real(0.) );
        q.stream_count.assign( n, Real(0.) );
        if ( a.velocity ) q.velocity.assign( n, Pvector<Real,noVelComp>() );
        if ( gradient ) q.velocity_gradient.assign( n, Pvector<Real,noGradComp>::zero() );
        if ( a.velocity_dispersion ) q.velocity_dispersion.assign( n, Pvector<Real,noDispComp>::zero() );
        if ( a.velocity_std ) q.velocity_std.assign( n, Real(0.) );
        if ( a.momentum ) q.momentum.assign( n, Pvector<Real,noVelComp>::zero() );
        if ( a.scalar ) q.scalar.assign( n, Pvector<Real,noScalarComp>::zero() );
        if ( a.scalar_gradient ) q.scalar_gradient.assign( n, Pvector<Real,noScalarGradComp>::zero() );
        if ( a.density_gradient ) q.density_gradient.assign( n, Pvector<Real,NO_DIM>::zero() );
        if ( a.velocity_rho ) q.velocity_rho.assign( n, Pvector<Real,noVelComp>::zero() );
        if ( a.divergence_rho ) q.velocity_divergence_rho.assign( n, Real(0.) );
        if ( a.shear_rho ) q.velocity_shear_rho.assign( n, Pvector<Real,noShearComp>::zero() );
        if ( a.vorticity_rho ) q.velocity_vorticity_rho.assign( n, Pvector<Real,noVortComp>::zero() );
        if ( u.psCaustics ) q.caustic_bits.assign( n, Real(0.) );
        if ( hidden ) q.hidden_streams.assign( n, Real(0.) );
        if ( own4 & 1u ) q.velocity_gradient_streams.assign( n, Pvector<Real,noGradComp>::zero() );
        if ( own4 & 2u ) q.velocity_shear_streams.assign( n, Pvector<Real,noShearComp>::zero() );
        if ( own4 & 4u ) q.velocity_vorticity_streams.assign( n, Pvector<Real,noVortComp>::zero() );
        if ( own4 & 8u ) q.velocity_divergence_streams.assign( n, Real(0.) );
        if ( massFlux ) q.mass_flux_divergence.assign( n, Real(0.) );
        if ( !direct ) return;                // (web_fields.cc makes these)
        if ( a.velocity_divergence ) q.velocity_divergence.assign( n, Real(0.) );
        if ( a.velocity_shear ) q.velocity_shear.assign( n, Pvector<Real,noShearComp>::zero() );
        if ( a.velocity_vorticity ) q.velocity_vorticity.assign( n, Pvector<Real,noVortComp>::zero() );
    }
};

} // namespace psPlanes

#endif
