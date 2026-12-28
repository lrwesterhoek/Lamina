/*
 *  Copyright (c) 2011       Marius Cautun
 *
 *                           Kapteyn Astronomical Institute
 *                           University of Groningen, the Netherlands
 *
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program.  If not, see <http://www.gnu.org/licenses/>.
 *
 */


/* Quantities member functions: copy/accumulate field results across partitions and (PS-DTFE) turn
   the summed weighted moments into means. */

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <functional>
#include <string>

#include "quantities.h"
#include "scratch_alloc.h"
#include "message.h"
#include "thread_count.h"
#ifdef PHASE_SPACE
#include "web_fields.h"
#endif




// Copies one Quantities field from the subgrid results into the matching block of the main grid.
template<typename T>
void copyField(T const &subgridResults,
                T *mainGridResults,
                bool toCopy,
                std::vector<size_t> const &mainGrid,
                std::vector<size_t> const &subgrid,
                std::vector<size_t> const &subgridOffset)
{
    if ( not toCopy )
        return;
    
    size_t totalSubgrid = 1;
    for (size_t d=0; d<NO_DIM; ++d) totalSubgrid *= subgrid[d];
    // a selected field that the interpolation did not compute leaves an empty grid, which the copy would read past
    if ( subgridResults.size() != totalSubgrid )
        throwError( "A selected field holds ", subgridResults.size(), " values for a sub-grid of ", totalSubgrid,
                    " cells: the chosen interpolation method does not compute it (see '--field' in the help)." );

    // row by row (each cell is written once, whatever the threads)
    size_t const rowLength = subgrid[NO_DIM-1];
    if ( totalSubgrid == 0 ) return;
    poolRanges( totalSubgrid / rowLength, std::max<size_t>( 1, ( size_t(1) << 16 ) / rowLength ), CorePool::total(), [&](size_t const r0, size_t const r1)
    {
        for (size_t row=r0; row<r1; ++row)
        {
            size_t at[NO_DIM] = {}, rem = row;
            for (int d=NO_DIM-2; d>=0; --d)
            {
                at[d] = rem % subgrid[d];
                rem /= subgrid[d];
            }
            size_t indexMain = 0;
            for (int d=0; d<NO_DIM; ++d) indexMain = indexMain * mainGrid[d] + at[d] + subgridOffset[d];
            std::copy_n( subgridResults.begin() + std::ptrdiff_t( row * rowLength ), rowLength, mainGridResults->begin() + std::ptrdiff_t( indexMain ) );
        }
    } );
}

// Copies '--partition' subgrid results into the full-grid results ('subgrid', 'subgridOffset' from subpartition.h).
void Quantities::copyFromSubgrid(Quantities const &subgridResults,
                                 Field const &field,
                                 std::vector<size_t> const &mainGrid,
                                 std::vector<size_t> const &subgrid,
                                 std::vector<size_t> const &subgridOffset)
{
    // every grid a Field flag asks for (the PS-DTFE accumulators have none: a standard partition holds none of them)
    forEachField( [&](FieldInfo const &fi, auto, auto member)
    {
        if ( fi.flag )
            copyField( subgridResults.*member, &(this->*member), field.*(fi.flag), mainGrid, subgrid, subgridOffset );
    } );
}



// Errors out if 'object' is non-empty and its size differs from the running expected size; updates *expectedSize.
template< typename T>
void fieldSize(T const & object,
                size_t *expectedSize)
{
    if( not object.empty() )
    {
        if ( (*expectedSize)!=0 and (*expectedSize)!=object.size() )
            throwError( "Two or more objects of class 'Quantities' have different sizes. All objects in this class should be empty or have the same size." );
        else
            (*expectedSize) = object.size();
    }
}

// Returns the size of any non-empty member (all non-empty members share the same size).
size_t Quantities::size() const
{
    size_t temp = 0;
    forEachField( [&](FieldInfo const &, auto, auto member) { fieldSize( this->*member, &temp ); } );
    return temp;
}


// Element-wise adds 'src' into 'dst'; used to sum PS-DTFE partition results across partitions.
template<typename T>
void addField(std::vector<T> const &src, std::vector<T> *dst)
{
    if (src.empty()) return;
    // Grow an unsized dst (zero-filled) so accumulation starts from zero.
    if (dst->size() < src.size())
        ScratchAlloc::zeroResize(*dst, src.size(), T());   // (scratch: an empty dst's zeros write nothing)
    for (size_t i = 0; i < src.size(); ++i)
        (*dst)[i] += src[i];
}

// Bitwise-OR accumulate for bit-mask fields stored as Real (small exact integers, e.g. the
// caustic orientation bits). OR is commutative AND idempotent, so -- unlike '+=' -- the merge
// is invariant under the partitions' completion order and under a stream being seen by the
// deposit any number of times.
void orField(std::vector<Real> const &src, std::vector<Real> *dst)
{
    if (src.empty()) return;
    if (dst->size() < src.size())
        ScratchAlloc::zeroResize(*dst, src.size(), Real(0.));
    for (size_t i = 0; i < src.size(); ++i)
        (*dst)[i] = Real( int((*dst)[i]) | int(src[i]) );
}

#ifdef PHASE_SPACE
// Adds one cell of 'from' to one of 'to' in the dispersion's second moments, which each side holds about its own mean velocity
// (psCentralMoments): the sum about the common mean has the two means' difference d too, as m1 m2 / (m1 + m2) d d. Called with
// the cells' second moments, before the masses and the momenta it reads are added; 'all' adds those as well (where two cells of
// 'from' go to one of 'to', the second must see the first).
struct DispersionMerge
{
    Quantities &to;
    Quantities const &from;
    bool all;
    static bool holds(Quantities const &q) { return !q.velocity_dispersion.empty() && !q.disp_weight.empty() && !q.disp_velocity.empty(); }
    void operator()(Pvector<Real,noDispComp> &d, Pvector<Real,noDispComp> const &v) const
    {
        size_t const i = size_t( &d - to.velocity_dispersion.data() ), k = size_t( &v - from.velocity_dispersion.data() );
        double const m1 = to.disp_weight[i], m2 = from.disp_weight[k];
        if ( m1 > 0. && m2 > 0. )
        {
            double u[NO_DIM];
            for (int a = 0; a < NO_DIM; ++a)
                u[a] = double( to.disp_velocity[i][a] ) / m1 - double( from.disp_velocity[k][a] ) / m2;
            double const f = m1 / ( m1 + m2 ) * m2;
            size_t c = 0;
            for (int a = 0; a < NO_DIM; ++a)
                for (int b = a; b < NO_DIM; ++b, ++c) d[c] = Real( double( d[c] ) + double( v[c] ) + f * u[a] * u[b] );
        }
        else d += v;
        if ( all )
        {
            to.disp_weight[i] += from.disp_weight[k];
            to.disp_velocity[i] += from.disp_velocity[k];
        }
    }
};
#endif

// Accumulates every field of 'other' into this object (PS-DTFE: one partition's results summed into the whole): the
// summed grids '+=', the bit masks OR (never '+='); the web labels are made after the merge, only their eigenvalues sum.
void Quantities::addFrom(Quantities const &other)
{
#ifdef PHASE_SPACE
    if ( DispersionMerge::holds( other ) )
    {
        size_t const n = other.velocity_dispersion.size();
        auto const grow = [n](auto &dst)
        {
            using T = typename std::decay<decltype( dst )>::type::value_type;
            if ( dst.size() < n ) ScratchAlloc::zeroResize( dst, n, T() );
        };
        grow( velocity_dispersion ); grow( disp_weight ); grow( disp_velocity );
        DispersionMerge const add{ *this, other, false };
        for (size_t i = 0; i < n; ++i) add( velocity_dispersion[i], other.velocity_dispersion[i] );
    }
#endif
    forEachField( [&](FieldInfo const &fi, auto merge, auto member)
    {
        (void)fi;
#ifdef PHASE_SPACE
        if ( fi.flag == &Field::velocity_dispersion && DispersionMerge::holds( other ) ) return;   // (above)
#endif
        if constexpr ( decltype( merge )::value == FIELD_SUM )
            addField( other.*member, &(this->*member) );
        else if constexpr ( decltype( merge )::value == FIELD_OR )
            orField( other.*member, &(this->*member) );
    } );
}

/* zeroResize for a grid of the whole box. Most of the time that takes is the system's, which makes and clears the pages as they are
   first written: the free cores do that first, side by side, and the vector's own fill then finds them there. (Not with '--scratch-dir',
   whose large grids are files.) */
template <typename T>
void zeroGrid(std::vector<T> &v, size_t const n)
{
    size_t const page = 4096, bytes = n * sizeof(T);
    if ( v.empty() and bytes >= size_t(1) << 26 and not ScratchAlloc::scratchOn() )
    {
        v.reserve( n );
        char volatile *const p = reinterpret_cast<char volatile *>( v.data() );
        poolRanges( bytes / page, 4096, CorePool::total(), [&](size_t const lo, size_t const hi) { for (size_t k = lo; k < hi; ++k) p[k * page] = 0; } );
    }
    ScratchAlloc::zeroResize( v, n, T() );
}

#ifdef PHASE_SPACE
// '.hidden_streams' bit 1 is marked per partition from the geometry alone (a flipped tet overlaps the
// cell); whether the SAMPLES missed it is only known once every partition's samples are summed
// into stream_count. Where '.streams' already reads multi-stream the samples saw it, so the bit
// is cleared: bit 1 then means exactly "multi-stream volume that '.streams' does not show".
void Quantities::finalizeHiddenStreams()
{
    if ( hidden_streams.empty() || stream_count.size() != hidden_streams.size() ) return;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < hidden_streams.size(); ++i)
    {
        int const bits = int(hidden_streams[i]);
        if ( (bits & 1) && stream_count[i] > Real(1.) + PS_STREAM_TOL )
            hidden_streams[i] = Real(bits & ~1);
    }
}
#endif


#ifdef PHASE_SPACE
// PS-DTFE partition path: partitions accumulate weighted moments sum(w_s f_s) and weights sum(w_s); divide once here
// after all partitions are summed (averaging is non-linear). The weight is the mass_weight grid or, when the partitions
// aliased it to the density field, density * weightFromDensityScale (undoing the rho/rho_bar conversion).
void Quantities::normalizePhaseSpace(Field const &field, Real const weightFromDensityScale,
                                     unsigned const streamsTwins, double const massToDensity,
                                     size_t const gridCells)
{
    // 'momentum_a', 'densityGradient_a': from the sums, ahead of the returns below (they need no moment weight)
    {
        size_t const nx = gridCells > 0 ? gridCells
                        : not this->density.empty() ? this->density.size()
                        : not this->disp_velocity.empty() ? this->disp_velocity.size()
                        : not this->face_density.empty() ? this->face_density.size()
                        : not this->face_density_lo.empty() ? this->face_density_lo.size() : this->mass_weight.size();
        psExactExtras( field, nx, massToDensity, this->disp_velocity, this->disp_weight );
    }
    bool const fromDensity = this->mass_weight.empty();
    if ( fromDensity and (weightFromDensityScale <= Real(0.) or this->density.empty()) )
        return;   // no weighted moment was deferred (or nothing to reconstruct the weight from)
    size_t const n = fromDensity ? this->density.size() : this->mass_weight.size();
    // velocity holds sum(rho v). A dispersion-only VOLUME-WEIGHTED run never allocates it --
    // the dispersion carries its own mean in disp_velocity (nonempty disp_weight is that
    // configuration's signature), so infer the gate from the data actually present.
    bool const haveVel = field.velocity
                         || (field.velocity_dispersion and this->disp_weight.empty());
    if ( haveVel and this->velocity.empty() )
        return;   // no weighted moments were accumulated (e.g. density-only field selection)
    // --face-gradient: the gradient of the mean flow from the face sums (psFaceGradientCell), with the volume weights
    bool const face = psFaceOn() and field.velocity_gradient;
    if ( face ) psFaceGradientBegin( n, streamsTwins );
    // every cell on its own (the same arithmetic per cell): split over the free cores (thread_count.h poolRanges)
    poolRanges( n, size_t(1) << 16, CorePool::total(), [&](size_t const lo, size_t const hi)
    {
    for (size_t i = lo; i < hi; ++i)
    {
        Real const w = fromDensity ? this->density[i] * weightFromDensityScale : this->mass_weight[i];
        if ( w <= Real(0.) ) continue;
        Real const inv = Real(1.) / w;
        if ( haveVel )                 this->velocity[i]          *= inv;   // <v> = sum(w v)/sum(w)
        if ( field.velocity_gradient ) this->velocity_gradient[i] *= inv;
        if ( face )                    psFaceGradientCell( i );
        if ( field.scalar )            this->scalar[i]            *= inv;
        if ( field.scalar_gradient )   this->scalar_gradient[i]   *= inv;
        if ( field.velocity_dispersion and this->disp_weight.empty() )
        {
            // sigma_ij = <v_i v_j> - <v_i><v_j>, using the now-normalized <v>. Same weighting
            // for both moments here, so 'velocity' IS the right mean.
            Pvector<Real,noVelComp> const &vbar = this->velocity[i];
            size_t c = 0;
            for (int a = 0; a < NO_DIM; ++a)
                for (int b = a; b < NO_DIM; ++b)
                {
                    Real s = this->velocity_dispersion[i][c] * inv - vbar[a]*vbar[b];
                    if ( a == b and s < Real(0.) ) s = Real(0.);   // variance: clamp FP-noise negatives
                    this->velocity_dispersion[i][c] = s;
                    ++c;
                }
        }
    }
    } );

    // the dispersion's own normalizer: the dispersion carries MASS-weighted moments, about their own mass-weighted
    // mean (psCentralMoments, DispersionMerge), while 'velocity' above was normalized by the VOLUME weight -- a
    // separate pass over its own normalizer.
    if ( field.velocity_dispersion and not this->disp_weight.empty() )
    {
        size_t const nd = this->disp_weight.size();
        poolRanges( nd, size_t(1) << 16, CorePool::total(), [&](size_t const lo, size_t const hi)
        {
        for (size_t i = lo; i < hi; ++i)
        {
            Real const wm = this->disp_weight[i];
            if ( wm <= Real(0.) ) continue;
            psCloseDispersion( this->velocity_dispersion[i], Real(1.) / wm );
        }
        } );
    }

    if ( face ) psFaceGradientEnd();
    // these three are internal to this normalization and never written out -- release for real
    std::vector<Real>().swap( this->mass_weight );
    std::vector<Real>().swap( this->disp_weight );
    std::vector< Pvector<Real,noVelComp> >().swap( this->disp_velocity );
}


void Quantities::psExactExtras(Field const &field, size_t const n, double const massToDensity,
                               std::vector< Pvector<Real,noVelComp> > const &massVelocity,
                               std::vector<Real> const &massWeight)
{
    // (a grid asked for whose sums did not arrive is this program's bug: an error, never a grid of zeros or none)
    if ( ( field.momentum or field.density_gradient ) and n == 0 )
        throwError( "internal: the size of the grid of '", field.momentum ? "momentum_a" : "densityGradient_a",
                    "' is unknown; nothing is written (please report this run's command)." );
    if ( field.momentum and n > 0 and massVelocity.size() != n )
        throwError( "internal: 'momentum_a' has ", massVelocity.size(), " cells of mass-weighted velocity sums for ",
                    std::to_string( n ) + " cells; nothing is written (please report this run's command)." );
    if ( field.density_gradient and n > 0 and not psFaceDensityOn() )
        throwError( "internal: 'densityGradient_a' has no face sums of the density; nothing is written (please report "
                    "this run's command)." );
    if ( field.velocity_rho and n > 0 and ( massVelocity.size() != n or massWeight.size() != n ) )
        throwError( "internal: 'velocityRho_a' has " + std::to_string( massVelocity.size() ) + " cells of mass-weighted "
                    "velocity sums and " + std::to_string( massWeight.size() ) + " of mass sums for " + std::to_string( n )
                    + " cells; nothing is written (please report this run's command)." );
    bool const rhoDerivs = field.divergence_rho or field.shear_rho or field.vorticity_rho;
    if ( rhoDerivs and n > 0 and ( not psFaceDensityOn() or ( face_momentum3.empty() and face_momentum3_lo.empty() ) ) )
        throwError( "internal: the density-weighted derivatives have no face sums of the momentum and the density; nothing "
                    "is written (please report this run's command)." );
    if ( field.momentum and n > 0 )
    {   // the cell average of (rho/rho_bar) v: sum over the streams' pieces of m_s <v_s>, over rho_bar V_cell
        this->momentum.assign( n, Pvector<Real,noVelComp>::zero() );
        if ( massVelocity.size() == n )
            poolRanges( n, size_t(1) << 16, CorePool::total(), [&](size_t const lo, size_t const hi)
            {
                for (size_t i = lo; i < hi; ++i)
                    for (size_t j = 0; j < noVelComp; ++j)
                        this->momentum[i][j] = Real( double( massVelocity[i][j] ) * massToDensity );
            } );
    }
    if ( field.density_gradient and n > 0 )
    {   // the cell average of grad(rho/rho_bar) by Gauss: the face sums' difference over the cell volume
        this->density_gradient.assign( n, Pvector<Real,NO_DIM>::zero() );
        if ( psFaceDensityOn() )
            poolRanges( n, size_t(1) << 16, CorePool::total(), [&](size_t const lo, size_t const hi)
            {
                for (size_t i = lo; i < hi; ++i) psFaceDensityGradientCell( i );
            } );
    }
    if ( field.velocity_rho and n > 0 )
    {   // the density-weighted velocity: sum m_s <v_s> / sum m_s, the cell's momentum over its mass (0 in an empty cell)
        this->velocity_rho.assign( n, Pvector<Real,noVelComp>::zero() );
        poolRanges( n, size_t(1) << 16, CorePool::total(), [&](size_t const lo, size_t const hi)
        {
            for (size_t i = lo; i < hi; ++i)
            {
                double const m = double( massWeight[i] );
                if ( !( m > 0. ) ) continue;
                for (size_t j = 0; j < noVelComp; ++j)
                    this->velocity_rho[i][j] = Real( double( massVelocity[i][j] ) / m );
            }
        } );
    }
    if ( rhoDerivs and n > 0 )
    {   // its derivatives from the face sums (psFaceRhoGradientCell); the shear and vorticity by web_fields.cc's functions
        if ( field.divergence_rho ) this->velocity_divergence_rho.assign( n, Real(0.) );
        if ( field.shear_rho ) this->velocity_shear_rho.assign( n, Pvector<Real,noShearComp>::zero() );
        if ( field.vorticity_rho ) this->velocity_vorticity_rho.assign( n, Pvector<Real,noVortComp>::zero() );
        poolRanges( n, size_t(1) << 16, CorePool::total(), [&](size_t const lo, size_t const hi)
        {
            for (size_t i = lo; i < hi; ++i)
            {
                Pvector<Real,noGradComp> g = psFaceRhoGradientCell( i );
                if ( field.divergence_rho ) this->velocity_divergence_rho[i] = g[0] + g[NO_DIM+1] + g[2*NO_DIM+2];
                if ( field.shear_rho ) this->velocity_shear_rho[i] = velocityShear( g );
                if ( field.vorticity_rho ) this->velocity_vorticity_rho[i] = velocityVorticity( g );
            }
        } );
    }
    std::vector< Pvector<Real,2*NO_DIM> >().swap( this->face_density );
    std::vector< Pvector<Real,NO_DIM> >().swap( this->face_density_lo );
    std::vector< Pvector<Real,2*NO_DIM*noVelComp> >().swap( this->face_momentum3 );
    std::vector< Pvector<Real,NO_DIM*noVelComp> >().swap( this->face_momentum3_lo );
}


// --face-gradient, cell i: the regular part's gradient g (normalized, before the mean flow's replaces it) and the shear
// and vorticity web_fields.cc derives from a stored gradient -- the same functions on the same values, so the bytes are
// a run's without the face gradient (tests/ps_face_gradient_check.sh P15)
void Quantities::psStreamsTwinsCell(size_t const i, Pvector<Real,noGradComp> g)
{
    if ( not velocity_gradient_streams.empty() )  velocity_gradient_streams[i]  = g;
    if ( not velocity_shear_streams.empty() )     velocity_shear_streams[i]     = velocityShear( g );
    if ( not velocity_vorticity_streams.empty() ) velocity_vorticity_streams[i] = velocityVorticity( g );
}


// The cell map of a sub-grid merge (addFromSubgrid): 'src' is a sub-grid (dims m, origin o) of 'full' or of this grid's
// own window of it (--grid-window); subgridTarget (quantities.h) sends each local cell to a destination, axis by axis
// (-1 outside the window). The merge runs ROW by row, cut into runs where the wrap or window breaks it, and the rows
// split over threads: each destination cell gets the one '+=' (or OR) it got before, so the sums are bit-identical.
struct SubgridRowMap
{
    std::vector<long> axis[NO_DIM];
    size_t m[NO_DIM], dims[NO_DIM];   // the source's dims, the destination's (full or window)
    size_t nRows = 1, rowLen = 1, dstTotal = 1;
    bool oneToOne = true;             // no two source cells share a destination cell (every sub-grid axis <= full)
    struct Run { size_t c0, len; long g0; };   // local [c0, c0+len) of a row -> destination [g0, g0+len) of its row
    std::vector<Run> runs;

    SubgridRowMap(size_t const *o, size_t const *mm, size_t const *full, size_t const *mainOrigin, size_t const *mainDims)
    {
        for (int d = 0; d < NO_DIM; ++d)
        {
            m[d] = mm[d];
            dims[d] = mainOrigin ? mainDims[d] : full[d];
            dstTotal *= dims[d];
            oneToOne = oneToOne && m[d] <= full[d];
            axis[d].resize( m[d] );
            for (size_t c = 0; c < m[d]; ++c)
            {
                size_t const gl = (c + o[d]) % full[d];   // the global index, as subgridTarget wraps it
                long g = long(gl);
                if ( mainOrigin )
                {
                    long ml = long(gl) - long(mainOrigin[d]);
                    if ( ml < 0 ) ml += long(full[d]);
                    g = ( ml < 0 || ml >= long(mainDims[d]) ) ? -1 : ml;
                }
                axis[d][c] = g;
            }
        }
        for (int d = 0; d < NO_DIM - 1; ++d) nRows *= m[d];
        rowLen = m[NO_DIM-1];
        std::vector<long> const &a = axis[NO_DIM-1];
        for (size_t c = 0; c < rowLen; )
        {
            if ( a[c] < 0 ) { ++c; continue; }
            size_t e = c + 1;
            while ( e < rowLen && a[e] == a[e-1] + 1 ) ++e;
            runs.push_back( Run{ c, e - c, a[c] } );
            c = e;
        }
    }

    // row r's first destination index (the flat index of its row with last coordinate 0); false outside the window
    bool rowStart(size_t const r, size_t &g) const
    {
        size_t c[NO_DIM], rem = r;
        for (int d = NO_DIM - 2; d >= 0; --d) { c[d] = rem % m[d]; rem /= m[d]; }
        g = 0;
        for (int d = 0; d < NO_DIM - 1; ++d)
        {
            long const x = axis[d][c[d]];
            if ( x < 0 ) return false;
            g = g * dims[d] + size_t(x);
        }
        g *= dims[NO_DIM-1];
        return true;
    }
};

// rows [r0, r1) of 'src' into 'dst' with op(dst element, src element): '+=' for the summed grids, OR for the masks
template <typename T, class Op>
void mergeSubgridRows(std::vector<T> const &src, std::vector<T> &dst, SubgridRowMap const &map,
                      size_t const r0, size_t const r1, Op const &op)
{
    for (size_t r = r0; r < r1; ++r)
    {
        size_t g;
        if ( !map.rowStart( r, g ) ) continue;
        T const *s = src.data() + r * map.rowLen;
        T *dRow = dst.data() + g;
        for (SubgridRowMap::Run const &run : map.runs)
        {
            T const *sp = s + run.c0;
            T *dp = dRow + run.g0;
            for (size_t k = 0; k < run.len; ++k) op( dp[k], sp[k] );
        }
    }
}

// the same, cell by cell in local order: a sub-grid wider than the full grid on some axis sends two of its cells to
// one destination cell, whose adds must keep their order
template <typename T, class Op>
void mergeSubgridCells(std::vector<T> const &src, std::vector<T> &dst, size_t const *o, size_t const *m,
                       size_t const *full, size_t const *mainOrigin, size_t const *mainDims, Op const &op)
{
    size_t subTotal = 1; for (int d = 0; d < NO_DIM; ++d) subTotal *= m[d];
    for (size_t l = 0; l < subTotal; ++l)
    {
        size_t rem = l, c[NO_DIM];
        for (int d = NO_DIM - 1; d >= 0; --d) { c[d] = rem % m[d]; rem /= m[d]; }   // local coords
        size_t g;
        if (!subgridTarget(c, o, full, mainOrigin, mainDims, g)) continue;
        op( dst[g], src[l] );
    }
}

// Accumulates 'other' (which holds only its Eulerian sub-box) into the full grid, mapping each cell by
// global index -- or into THIS grid's own window of it (mainOrigin/mainDims, --grid-window).
void Quantities::addFromSubgrid(Quantities const &other, size_t const *fullGrid, size_t const *mainOrigin, size_t const *mainDims)
{
    if (other.ps_subDims[0] == 0) { this->addFrom(other); return; }   // 'other' spans the full grid
    size_t const *o = other.ps_subOrigin;
    size_t const *m = other.ps_subDims;
    // the main grid is a window only when both are given: every field then goes through the window-aware mapping
    bool const window = mainOrigin && mainDims;
    size_t const *wo = window ? mainOrigin : nullptr;
    size_t const *wd = window ? mainDims : nullptr;
    SubgridRowMap const map( o, m, fullGrid, wo, wd );
    // Grow every unsized destination (zero-filled, so accumulation starts from zero) HERE, on the merging thread and
    // before any row is merged: each block is fully grown, its zero-fill scope (ScratchAlloc) closed, before a thread
    // writes into it. (scratch: an empty dst's zeros write nothing)
    forEachField( [&](FieldInfo const &, auto merge, auto member)
    {
        if constexpr ( decltype( merge )::value == FIELD_SUM || decltype( merge )::value == FIELD_OR )
        {
            auto &dst = this->*member;
            if ( !( other.*member ).empty() && dst.size() < map.dstTotal ) zeroGrid( dst, map.dstTotal );
        }
    } );
    // the summed grids '+=', the masks OR (bit masks stored as Real: small exact integers, see orField)
    auto add = [](auto &d, auto const &v) { d += v; };
    auto bitOr = [](Real &d, Real const v) { d = Real( int(d) | int(v) ); };
    bool const dispersion = DispersionMerge::holds( other );   // (before the masses and the momenta it reads)
    auto mergeAll = [&](size_t const r0, size_t const r1)
    {
        if ( dispersion )
            mergeSubgridRows( other.velocity_dispersion, velocity_dispersion, map, r0, r1, DispersionMerge{ *this, other, false } );
        forEachField( [&](FieldInfo const &fi, auto merge, auto member)
        {
            auto const &src = other.*member;
            if ( src.empty() || ( dispersion && fi.flag == &Field::velocity_dispersion ) ) return;
            if constexpr ( decltype( merge )::value == FIELD_SUM )
                mergeSubgridRows( src, this->*member, map, r0, r1, add );
            else if constexpr ( decltype( merge )::value == FIELD_OR )
                mergeSubgridRows( src, this->*member, map, r0, r1, bitOr );
        } );
    };
    if ( !map.oneToOne )
    {   // (not a sub-box of the full grid: cell-by-cell order, on this thread)
        if ( dispersion )
            mergeSubgridCells( other.velocity_dispersion, velocity_dispersion, o, m, fullGrid, wo, wd, DispersionMerge{ *this, other, true } );
        forEachField( [&](FieldInfo const &fi, auto merge, auto member)
        {
            auto const &src = other.*member;
            void const *const p = &src;
            if ( src.empty() || ( dispersion && ( fi.flag == &Field::velocity_dispersion || p == &other.disp_weight
                                                  || p == &other.disp_velocity ) ) ) return;
            if constexpr ( decltype( merge )::value == FIELD_SUM )
                mergeSubgridCells( src, this->*member, o, m, fullGrid, wo, wd, add );
            else if constexpr ( decltype( merge )::value == FIELD_OR )
                mergeSubgridCells( src, this->*member, o, m, fullGrid, wo, wd, bitOr );
        } );
        return;
    }
    // the rows over this thread and the free cores (at most 8: the merge is bound by memory bandwidth), a few
    // thousand cells per thread at least
    poolRanges( map.nRows, std::max<size_t>( 1, ( size_t(1) << 15 ) / std::max<size_t>( 1, map.rowLen ) ), 8, mergeAll );
}
#endif


// Reserves and zero-fills main-grid memory for each requested quantity ('--partition' option): one pass over the
// field list by each grid's sizing tag (quantities.h), one zero fill.
void Quantities::reserveMemory(size_t *gridSize, Field &field, User_options const *psRun)
{
    size_t totalSize = 1;
    for (size_t i=0; i<NO_DIM; ++i)
        totalSize *= gridSize[i];
    bool const anyField = field.selected();
    (void)psRun;
    (void)anyField;
    std::vector<std::function<void()>> sized;

    forEachField( [&](FieldInfo const &fi, auto, auto member)
    {
        bool want = false;
        switch ( fi.sizing )
        {
        case SIZE_FIELD:       want = field.*(fi.flag); break;
        case SIZE_VELOCITY:    want = field.*(fi.flag) || field.velocity_dispersion; break;   // dispersion needs <v> too
#ifdef PHASE_SPACE
        case SIZE_PS_ANY:      want = psRun and anyField; break;
        case SIZE_PS_CAUSTICS: want = psRun and psRun->psCaustics and anyField; break;
        case SIZE_PS_EXACT:    want = psRun and psRun->psExactDeposit and anyField; break;
#endif
        default:               break;   // SIZE_AT_MERGE: the merge grows it
        }
#ifdef PHASE_SPACE
        // '--ps-no-diagnostics': no hidden-stream flags; the tet-touch count only where User_options::psTetTouchOut
        // (pass_close.cc psExportStreams)
        if ( want and psRun and psRun->psNoDiagnostics and std::strcmp( fi.name, "hidden_streams" ) == 0 )
            want = false;
        if ( want and psRun and not psRun->psTetTouchOut() and std::strcmp( fi.name, "tet_touch" ) == 0 )
            want = false;
#endif
        if ( want )
        {
            auto &v = this->*member;
            sized.push_back( [&v, totalSize]() { zeroGrid( v, totalSize ); } );
        }
    } );
    // each grid by a thread of its own (std::vector fills on one), beside the others while there are free cores. With '--scratch-dir'
    // one after the other: on macOS a grid is in memory until its zeros are all written (ScratchAlloc::ZeroFillScope), and the
    // memory plans count one such grid, the largest
    int const extra = sized.size() > 1 and not ScratchAlloc::scratchOn() ? CorePool::take( int( sized.size() ) - 1 ) : 0;
    std::atomic<size_t> next( 0 );
    try { parallelRanges( size_t( extra ) + 1, extra + 1, [&](size_t, size_t) { for (size_t k; ( k = next.fetch_add( 1 ) ) < sized.size(); ) sized[k](); } ); }
    catch (...) { CorePool::give( extra ); throw; }
    CorePool::give( extra );
}


