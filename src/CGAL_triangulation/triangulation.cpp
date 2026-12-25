/*
 *  Copyright (c) 2011       Marius Cautun
 *                           Erwin Platen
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

/* Top-level DTFE driver: builds the Delaunay triangulation, estimates per-vertex
   densities, and dispatches field interpolation (standard, Voronoi, or PS-DTFE). */

#include <memory>
#include "triangulation_common.h"
#include <CGAL/Simple_cartesian.h>
#include <CGAL/Cartesian_converter.h>
#include <CGAL/Exact_rational.h>
#include "../engine_note.h"
#include <atomic>
#include <thread>
#if defined(PARALLEL_TRIANGULATION)
#include <tbb/scalable_allocator.h>
#endif
#if defined(PARALLEL_TRIANGULATION) && NO_DIM==3
#include <tbb/task_arena.h>
#include <cstdlib>
#include "../thread_count.h"
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
#endif
#ifdef OPEN_MP
#include <omp.h>
#endif

/* Hands back the memory the TBB allocator keeps from released tessellations (with PARALLEL_TRIANGULATION their cells
   and vertices come from tbbmalloc, which keeps an unpredictable part of the blocks), so the footprint is the live
   memory the auto-tuner books. Both programs call it after each partition and one-domain run (PS-DTFE also where a
   grid pass clears its tessellation). Safe beside other tessellations in flight: only blocks none holds are returned. */
void dtfeReleaseTessellationMemory()
{
#if defined(PARALLEL_TRIANGULATION)
    // a run without a tessellation ('--cic'): the allocator has no per-thread key before its first block, and would read
    // another library's
    static bool const ready = [] { scalable_free( scalable_malloc( 1 ) ); return true; }();
    (void) ready;
    scalable_allocation_command( TBBMALLOC_CLEAN_ALL_BUFFERS, nullptr );
#endif
}

// Interpolation functions defined in separate compilation units.
void interpolateGrid(DT &dt, User_options &userOptions, Quantities *quantities);
void interpolateRedshiftCone(DT &dt, User_options &userOptions, Quantities *quantities);
void interpolateUserSampling(DT &dt, vector<Sample_point> &samples, User_options &userOptions, Quantities *quantities);
void interpolateGrid_averaged_1(DT &dt, User_options &userOptions, Quantities *quantities);
void interpolateGrid_averaged_2(DT &dt, User_options &userOptions, Quantities *quantities);
void interpolateRedshiftCone_averaged_2(DT &dt, User_options &userOptions, Quantities *quantities);
void interpolateUserSampling_averaged_2(DT &dt, vector<Sample_point> &samples, User_options &userOptions, Quantities *quantities);
#ifdef PHASE_SPACE
// mayClearDT: this call is the triangulation's LAST use and dt is internally owned -> the
// deposit may free it early (right after its last read) instead of at partition scope end.
void interpolateGrid_phaseSpace(DT &dt, User_options &userOptions, Quantities *quantities, Field &field, int nSub, bool mayClearDT = false);
#endif
// --sample-points point evaluation, both binaries (ps_point_eval.cc): PS build = one stream
// per folded tetrahedron; standard build = the Eulerian DTFE interpolant, 0/1 coverage.
#include "../ps_point_eval.h"
#include "tessellation_cache.h"
#include "../env_knobs.h"
#include "../engine_note.h"
#ifdef PHASE_SPACE
#include "ps_vertex_order.h"
#include "ps_cell_filter.h"
#endif
#ifdef PHASE_SPACE
void interpolatePoints_phaseSpace(DT &dt, User_options &userOptions);   // ps_point_eval.cc
#else
void interpolatePoints_standard(DT &dt, User_options &userOptions);    // ps_point_eval.cc
#endif
[[noreturn]] void psServe(DT &dt, User_options &userOptions);          // ps_serve.cc (--serve)
bool psOccupancyAfterBuild(DT &dt, User_options &partOpts);           // ps_serve.cc (partition maps, late window crop)
#ifdef PHASE_SPACE
bool psWriteFlatMesh(DT &dt, User_options &opts, std::string &why);   // ps_serve.cc ('--flat-mesh' in a grid run)
bool psLoadFlatWindow(DT &dt, User_options const &opts, std::string &why);   // ... (a --grid-window partition from its flat mesh)
#endif


void delaunayTriangulation(DT *dt,
                           vector<Particle_data> *p,
                           int const verboseLevel,
                           bool const parallelAllowed,
                           bool const parallelForced = false);

void vertexDensity(DT & dt,
                User_options &userOptions);



// The tessellation and its per-vertex payload: loaded from '--tessellation-cache' when a file for
// exactly these inputs exists, otherwise triangulated, given its vertex densities and (with the
// flag) saved. Frees the particles either way. Shared by DTFE_interpolation and the composite
// '--serve' builder (ps_serve.cc); returns true on a cache hit.
bool buildTessellation(vector<Particle_data> *p,
                       User_options &userOptions,
                       DT &dt)
{
    Timer t;

    // '--tessellation-cache': the tessellation, its dummy points and its vertex densities are one
    // cached unit (the file is written after all three), so a hit skips this whole block. A miss --
    // including a stale-input mismatch -- just falls through and builds. See tessellation_cache.h.
    bool tessellationLoaded = false;
    if ( not userOptions.tessellationCacheDir.empty() )
    {
        t.start();
        // a --grid-window deposit may load only the cells within reach of its window (TessellationCache::windowLoadWanted
        // says when; not for point evaluation, and only where the partition's occupancy map is written already: a map
        // made from part of the cells would be wrong, so a partition without one loads in full and writes it)
#ifdef PHASE_SPACE
        bool const windowAllowed = not psPointEvalActive() and psOccupancyMapPresent( userOptions );
#else
        bool const windowAllowed = false;
#endif
        tessellationLoaded = TessellationCache::tryLoad( dt, userOptions, windowAllowed );
        if ( tessellationLoaded )
        {
            printComputationTime( &t, &userOptions, "tessellation load (--tessellation-cache hit)" );
            MESSAGE::Message message( userOptions.verboseLevel );
            message << "Reused the cached tessellation (" << dt.number_of_vertices()
                    << " vertices, read with " << TessellationCache::chunkCodecName()
                    << "): triangulation and vertex-density passes skipped.\n" << MESSAGE::Flush;
#if NO_DIM == 3
            if ( auto const w = TessellationCache::windowLoaded( dt ) )
            {
                char pct[32];
                std::snprintf( pct, sizeof pct, "%.1f%%",
                               100. * double( w->nCellsLoaded - 1 ) / double( std::max<uint64_t>( 1, w->cellsInFile ) ) );
                message << "\t window load: " << w->nCellsLoaded - 1 << " of the " << w->cellsInFile
                        << " cells are within reach of the window (" << pct << "); the others were not built.\n"
                        << MESSAGE::Flush;
            }
#endif
            engineNote::tessellation( "cached Delaunay" );
            // only NOW are the particles redundant -- on a miss they are the triangulation's input
            vector<Particle_data>().swap(*p);
            // (PS-DTFE: the file holds the canonical vertex order -- the save below follows psVertexOrderPass)
        }
#if defined(PHASE_SPACE) && NO_DIM==3
        // ... or, where the cache keeps the partition as its flat mesh alone, that mesh's cells within the window's reach
        std::string why;
        if ( not tessellationLoaded and userOptions.psWindowOn and psLoadFlatWindow( dt, userOptions, why ) )
        {
            tessellationLoaded = true;
            printComputationTime( &t, &userOptions, "window load (flat mesh of --tessellation-cache)" );
            auto const w = TessellationCache::windowLoaded( dt );
            MESSAGE::Message message( userOptions.verboseLevel );
            message << "Reused the cached flat mesh: " << ( w ? w->nCellsLoaded - 1 : 0 ) << " of its " << ( w ? w->cellsInFile : 0 )
                    << " cells are within reach of the window; the others were not read.\n" << MESSAGE::Flush;
            engineNote::tessellation( "cached Delaunay" );
            vector<Particle_data>().swap(*p);
        }
        if ( not why.empty() and userOptions.psCacheOnly ) throwError( why );
#endif
        if ( not tessellationLoaded ) { t.stop(); t.reset(); }
    }

#ifdef PHASE_SPACE
    // the batch loop skipped this partition's particle selection because its cache header matched:
    // a load that fails anyway (a damaged file) must stop the run -- building from the empty
    // particle list would leave the partition's streams silently out of the result
    if ( not tessellationLoaded and userOptions.psCacheOnly )
        throwError( "the cached tessellation '", TessellationCache::cachePath( userOptions ),
                    "' matched this partition's descriptor but could not be read back (a damaged or truncated file?). "
                    "Delete it (the run then rebuilds and rewrites it) or run without '--tessellation-cache'." );
#endif
    if ( not tessellationLoaded )
    {
    t.start();
    engineNote::tessellation( "CGAL Delaunay" );
    delaunayTriangulation( &dt, p, userOptions.verboseLevel,
                           userOptions.psParallelTriangulation || Env::isSet( "LAMINA_TRIANGULATION_THREADS" ),
                           userOptions.parallelTriangulationForced || Env::isSet( "LAMINA_TRIANGULATION_THREADS" ) );
    printComputationTime( &t, &userOptions, "triangulation" );
    vector<Particle_data>().swap(*p);  // data lives in the triangulation now; swap-with-empty actually frees the input array (clear() keeps capacity)
#ifdef PHASE_SPACE
    // before the vertex densities (their per-cell volumes are formed in each cell's vertex-0 frame) and before the
    // cache, which then stores the canonical numbering (ps_vertex_order.h)
    psVertexOrderPass( dt, userOptions );
#endif

    // Skip the padding test under PS-DTFE: dummy points use Eulerian coords, which corrupt the Lagrangian triangulation.
#if defined(TEST_PADDING) && !defined(PHASE_SPACE)
    if ( userOptions.testPaddedBoundaries )
    {
        t.start();
        insertDummyTestParticles( dt, userOptions );
        printComputationTime( &t, &userOptions, "insertion of dummy points" );
    }
#endif


    t.start();
    vertexDensity( dt, userOptions );
    printComputationTime( &t, &userOptions, "vertex density computation" );

#ifdef PHASE_SPACE
    // (a grid run with '--flat-mesh' keeps its partitions that way and no tessellation file: below)
    bool const flatOnly = userOptions.psServeFlat and not userOptions.psServe;
    if ( flatOnly and not psKeepsFlatMesh( userOptions ) )
    {
        MESSAGE::Message message( userOptions.verboseLevel );
        message << "PS-DTFE: this run is not in partitions: its tessellation is not kept ('--flat-mesh' keeps partitions).\n" << MESSAGE::Flush;
    }
#else
    bool const flatOnly = false;
#endif
    if ( not userOptions.tessellationCacheDir.empty() and not flatOnly )
    {
        t.start();
        TessellationCache::save( dt, userOptions );
        printComputationTime( &t, &userOptions, "tessellation save (--tessellation-cache)" );
    }
    }
#ifdef PHASE_SPACE
    // '--flat-mesh': the partition's flat mesh instead (from a tessellation loaded from the cache too)
    if ( psKeepsFlatMesh( userOptions ) and not psFlatMeshPresent( userOptions ) )
    {
        t.start();
        std::string why;
        psWriteFlatMesh( dt, userOptions, why );      // (what was not written is told after the loop: psFlatMeshesWritten)
        printComputationTime( &t, &userOptions, "flat mesh (--flat-mesh)" );
    }
#endif
    return tessellationLoaded;
}


#ifdef PHASE_SPACE
// The Lagrangian volume of the tetrahedra that a deposit of these particles keeps (psFilterCell), of the region that 'userOptions'
// names or all of them.
double psKeptLagrangianVolume(vector<Particle_data> *p, User_options &userOptions)
{
    DT dt;
    delaunayTriangulation( &dt, p, userOptions.verboseLevel,
                           userOptions.psParallelTriangulation || Env::isSet( "LAMINA_TRIANGULATION_THREADS" ),
                           userOptions.parallelTriangulationForced || Env::isSet( "LAMINA_TRIANGULATION_THREADS" ) );
    vector<Particle_data>().swap( *p );
    double volume = 0.;
#if NO_DIM==2
    for (DT::Finite_faces_iterator itC = dt.finite_faces_begin(); itC != dt.finite_faces_end(); ++itC)
#elif NO_DIM==3
    for (DT::Finite_cells_iterator itC = dt.finite_cells_begin(); itC != dt.finite_cells_end(); ++itC)
#endif
    {
        Cell_handle cell = itC;
        PSCellGeometry geometry;
        if ( !psFilterCell( cell, userOptions, userOptions.boxCoordinates, true, NULL, geometry ) ) continue;
#if NO_DIM==2
        volume += std::fabs( dt.triangle( cell ).area() );
#elif NO_DIM==3
        volume += std::fabs( dt.tetrahedron( cell ).volume() );
#endif
    }
    return volume;
}
#else
// The centre of a cell's circumscribed sphere, a corner of its vertices' Voronoi cells: exact where the cell is so flat that
// double rounding would lose it.
static K::Vector_3 cellCentre(DT &dt, Cell_handle const &cell)
{
    typedef CGAL::Simple_cartesian<CGAL::Exact_rational> E;
    CGAL::Cartesian_converter<K, E> const exact;
    CGAL::Cartesian_converter<E, K> const rounded;
#if NO_DIM==2
    K::Triangle_2 const own = dt.triangle( cell );
    Point centre = CGAL::circumcenter( own );
    if ( not ( own.area() > 1.e-5 * CGAL::squared_distance( centre, own[0] ) ) ) centre = rounded( CGAL::circumcenter( exact( own ) ) );
    return K::Vector_3( centre.x(), centre.y(), 0. );
#elif NO_DIM==3
    K::Tetrahedron_3 const own = dt.tetrahedron( cell );
    Point centre = CGAL::circumcenter( own );
    double const r2 = CGAL::squared_distance( centre, own[0] );
    if ( not ( own.volume() > 1.e-5 * r2 * std::sqrt( r2 ) ) ) centre = rounded( CGAL::circumcenter( exact( own ) ) );
    return centre - CGAL::ORIGIN;
#endif
}

// The volume of each vertex's Voronoi cell, into its volumeAccumulator(): the facet halfway along an edge, whose corners are the
// centres of the cells around the edge, is the base of one pyramid (2D: triangle) in the Voronoi cell of either end. -1: a cell
// without an end (a vertex on the hull).
static void voronoiVolumes(DT &dt)
{
    for (DT::Finite_vertices_iterator vIT = dt.finite_vertices_begin(); vIT != dt.finite_vertices_end(); ++vIT)
        vIT->info().volumeAccumulator() = 0.;
    std::vector<Cell_handle> around;
    std::vector<K::Vector_3> corner;
    for (DT::Finite_edges_iterator eIT = dt.finite_edges_begin(); eIT != dt.finite_edges_end(); ++eIT)
    {
#if NO_DIM==2
        Vertex_handle const v = eIT->first->vertex( DT::cw( eIT->second ) ), w = eIT->first->vertex( DT::ccw( eIT->second ) );
        around = { eIT->first, eIT->first->neighbor( eIT->second ) };
#elif NO_DIM==3
        Vertex_handle const v = eIT->first->vertex( eIT->second ), w = eIT->first->vertex( eIT->third );
        around.clear();
        DT::Cell_circulator c = dt.incident_cells( *eIT ), first = c;
        do around.push_back( c ); while ( ++c != first );
#endif
        bool closed = true;
        for (Cell_handle const &cell : around) closed = closed and not dt.is_infinite( cell );
        corner.clear();
        if ( closed ) for (Cell_handle const &cell : around) corner.push_back( cellCentre( dt, cell ) );
        double volume = 0.;
#if NO_DIM==2
        double const dx = w->point().x() - v->point().x(), dy = w->point().y() - v->point().y();
        if ( closed ) volume = std::fabs( dx * ( corner[1].y() - corner[0].y() ) - dy * ( corner[1].x() - corner[0].x() ) ) / 4.;
#elif NO_DIM==3
        K::Vector_3 area = CGAL::NULL_VECTOR;       // twice the facet's, along the edge
        for (size_t i = 2; i < corner.size(); ++i)
            area = area + CGAL::cross_product( corner[i-1] - corner[0], corner[i] - corner[0] );
        volume = std::fabs( area * ( w->point() - v->point() ) ) / 12.;
#endif
        for (Vertex_handle const &end : { v, w })
        {
            double &sum = end->info().volumeAccumulator();
            sum = closed and sum >= 0. ? sum + volume : -1.;
        }
    }
}

// '--voronoi': every grid cell takes the density of the particle nearest to its centre, the particle's mass over the volume of its
// Voronoi cell; 0 where that cell has no end (the hull). The same for 'density' and 'density_a'.
static void voronoiDensityGrid(DT &dt, User_options &userOptions, Quantities *uQuantities, Quantities *aQuantities)
{
    MESSAGE::Message message( userOptions.verboseLevel );
    message << "\nComputing the volumes of the particles' Voronoi cells, and the density of the nearest particle in each grid cell ... " << MESSAGE::Flush;
    size_t const *nGrid = &(userOptions.gridSize[0]);
    size_t cells = 1;
    for (int d=0; d<NO_DIM; ++d) cells *= nGrid[d];
    Box const &box = userOptions.region;
    std::vector<Real> density( cells, Real(0.) );
    if ( dt.dimension() < NO_DIM ) cells = 0;       // too few particles for one tetrahedron: no Voronoi cell has an end
    else voronoiVolumes( dt );
#ifdef TEST_PADDING
    vector<size_t> incomplete;                      // nearest to a particle whose Voronoi cell reaches the padding's edge
#endif
    Vertex_handle nearest = dt.finite_vertices_begin();
    for (size_t i=0; i<cells; ++i)
    {
        double x[NO_DIM];
        size_t rest = i;
        for (int d=NO_DIM-1; d>=0; --d)
        {
            double const lo = box.coords[2*d];
            x[d] = lo + ( double( rest % nGrid[d] ) + 0.5 ) * ( box.coords[2*d+1] - lo ) / double( nGrid[d] );
            rest /= nGrid[d];
        }
#if NO_DIM==2
        nearest = dt.nearest_vertex( Point( x[0], x[1] ), nearest->face() );
#elif NO_DIM==3
        nearest = dt.nearest_vertex( Point( x[0], x[1], x[2] ), nearest->cell() );
#endif
        vertexData &info = nearest->info();
        double const volume = info.volumeAccumulator();
#ifdef TEST_PADDING
        if ( info.hasDummyNeighbor() ) updateDummyGridCells( i, &incomplete );
        if ( info.isDummy() ) continue;
#endif
        if ( volume > 0. ) density[i] = Real( double( info.weight() ) / ( volume * double( userOptions.averageDensity ) ) );
    }
#ifdef TEST_PADDING
    showCellsContainingDummyPoints( &incomplete, userOptions, userOptions.outputFilename+"_density", "density" );
#endif
    if ( userOptions.uField.density ) uQuantities->density = density;
    if ( userOptions.aField.density ) aQuantities->density = std::move( density );
    message << "Done.\n" << MESSAGE::Flush;
}
#endif


// Builds the Delaunay triangulation, computes vertex densities, and interpolates the requested fields.
// uQuantities = per-point (unaveraged) fields, aQuantities = cell-volume-averaged fields.
void DTFE_interpolation(vector<Particle_data> *p,
                        vector<Sample_point> &samples,
                        User_options &userOptions,
                        Quantities *uQuantities,
                        Quantities *aQuantities,
                        DT &dt)
{
    intervalCheck( userOptions.method, 1, 2, "'userOptions.method' in function 'DTFE_interpolation' must have values from 1 to 2");


    Timer t;
#ifdef PHASE_SPACE
    if ( not userOptions.psTessellationPrebuilt and not userOptions.psFlat )   // the partition look-ahead built it already (below)
#else
    if ( not userOptions.stdTessellationPrebuilt )  // the standard loop's look-ahead built it already (below)
#endif
    buildTessellation( p, userOptions, dt );
#ifdef PHASE_SPACE
    // a partition of a batch run: its occupancy map, once, left beside a cached tessellation that has none (a later
    // --grid-window run can skip it), and the --grid-window crop of a partition that had no map to plan it by
    // (ps_serve.cc psOccupancyAfterBuild)
    if ( userOptions.psUseSubgrid and not userOptions.psServe and not userOptions.psFlat   // (a flat partition: dt is empty)
         and ( not userOptions.tessellationCacheDir.empty() or userOptions.psWindowCropLate ) )
    {
        t.start();
        psOccupancyAfterBuild( dt, userOptions );
        printComputationTime( &t, &userOptions, "occupancy map" );
    }
#endif


    // approxPSD: form the phase-space density f_i = rho_i (spatial density) * g_i (velocity-space density, in scalar(0)).
#if defined(SCALAR) && !defined(PHASE_SPACE)
    if ( userOptions.approxPSD )
    {
        for (DT::Finite_vertices_iterator vIT = dt.finite_vertices_begin();
             vIT != dt.finite_vertices_end(); ++vIT)
        {
#ifdef TEST_PADDING
            if ( vIT->info().isDummy() ) continue;
#endif
            Real rho = vIT->info().density();
            Real g   = vIT->info().scalar(0);
            if ( rho > Real(0.) && g > Real(0.) )
                vIT->info().scalar(0) = rho * g;
            else
                vIT->info().scalar(0) = Real(0.);
        }
    }
#endif


    // --serve: the tessellation and its vertex densities are complete -- answer point requests
    // from it until the client closes stdin, then end the process (no grid is computed)
    if ( userOptions.psServe )
        psServe( dt, userOptions );

    // arbitrary-point evaluation (--sample-points): collect this triangulation's stream
    // contributions for every query point; results accumulate across the Lagrangian
    // partitions (PS; the standard binary always evaluates a single triangulation) and are
    // reduced once by psPointEvalFinalize() (called from DTFE()).
#ifdef PHASE_SPACE
    bool const pointsDone = userOptions.psFlat != nullptr;   // (a flat partition's: psPointEvalFlat, before its deposit)
#else
    bool const pointsDone = false;
#endif
    if ( psPointEvalActive() and not pointsDone )
    {
        engineNote::deposit( "points" );
        t.start();
#ifdef PHASE_SPACE
        interpolatePoints_phaseSpace( dt, userOptions );
#else
        interpolatePoints_standard( dt, userOptions );
#endif
        printComputationTime( &t, &userOptions, "point evaluation (--sample-points)" );
    }

#ifndef PHASE_SPACE
    if ( userOptions.Voronoi )   // instead of the interpolation
    {
        engineNote::deposit( "nearest particle" );
        t.start();
        voronoiDensityGrid( dt, userOptions, uQuantities, aQuantities );
        printComputationTime( &t, &userOptions, "Voronoi densities of the nearest particles" );
        return;
    }
#endif


    if ( userOptions.uField.selected() )    // unaveraged fields at the sampling points
    {
        t.start();
#ifdef PHASE_SPACE
        // PS-DTFE iterates over cells to handle multi-stream regions; the triangulation may
        // be torn down after the LAST of the (up to two) grid passes when dt is internally owned
        if ( not userOptions.redshiftConeOn and not userOptions.userDefinedSampling )
            interpolateGrid_phaseSpace( dt, userOptions, uQuantities, userOptions.uField, 1,
                                        userOptions.psMayClearDT and not userOptions.aField.selected() );
        else
            throwError( "PS-DTFE currently only supports regular grid interpolation (no redshift cone or user-defined sampling)." );
#else
        engineNote::deposit( "points" );
        if ( not userOptions.redshiftConeOn and not userOptions.userDefinedSampling )   // interpolate on a regular grid
            interpolateGrid( dt, userOptions, uQuantities );
        else if ( userOptions.redshiftConeOn and not userOptions.userDefinedSampling )  // interpolate on a redshift cone grid
            interpolateRedshiftCone( dt, userOptions, uQuantities );
        else if ( userOptions.userDefinedSampling )
            interpolateUserSampling( dt, samples, userOptions, uQuantities );
#endif
        printComputationTime( &t, &userOptions, "field interpolation (per-point / unaveraged)" );
    }
    
    if ( userOptions.aField.selected() )    // fields volume-averaged inside the grid cells
    {
        t.start();
#ifdef PHASE_SPACE
        // PS-DTFE averaged fields: sub-sample each grid cell nSub^NO_DIM times (--subsamples, default 1; the exact
        // deposit clips instead, its slivers sampled at the count resolveAverageMode leaves it)
        if ( not userOptions.redshiftConeOn and not userOptions.userDefinedSampling )
            interpolateGrid_phaseSpace( dt, userOptions, aQuantities, userOptions.aField, userOptions.psAvgSubsamples,
                                        userOptions.psMayClearDT );
        else
            throwError( "PS-DTFE averaged fields support only regular-grid interpolation (no redshift cone or user-defined sampling)." );
#else
        if ( userOptions.redshiftConeOn or userOptions.userDefinedSampling or userOptions.method!=1 ) engineNote::deposit( "samples" );
        if ( not userOptions.redshiftConeOn and not userOptions.userDefinedSampling )   // interpolate on a regular grid
        {
            if ( userOptions.method==1 )
                interpolateGrid_averaged_1( dt, userOptions, aQuantities );
            else if ( userOptions.method==2 )
                interpolateGrid_averaged_2( dt, userOptions, aQuantities );
            else throwError( "Unknown averaging method '", userOptions.method, "' when volume averaging the fields on a regular grid." );
        }
        else if ( userOptions.redshiftConeOn and not userOptions.userDefinedSampling )  // interpolate on a redshift cone grid
        {
            if ( userOptions.method==2 )
                interpolateRedshiftCone_averaged_2( dt, userOptions, aQuantities );
            else throwError( "Unknown averaging method '", userOptions.method, "' when volume averaging the fields on a redshift cone grid. The only available redshift cone grid averaging method is '2'." );
        }
        else if ( userOptions.userDefinedSampling )
        {
            if ( userOptions.method==2 )
                interpolateUserSampling_averaged_2( dt, samples, userOptions, aQuantities );
            else throwError( "Unknown averaging method '", userOptions.method, "' when volume averaging the fields on a user defined grid. The only available user defined grid averaging method is '2'." );
        }
#endif
        printComputationTime( &t, &userOptions, "field interpolation (volume-averaged '_a')" );
    }
}

// Convenience overload for callers that do not need the Delaunay triangulation back.
void DTFE_interpolation(vector<Particle_data> *p,
                        vector<Sample_point> &samples,
                        User_options &userOptions,
                        Quantities *uQuantities,
                        Quantities *aQuantities)
{
    DT dt;
#ifdef PHASE_SPACE
    // dt is owned here, so the last PS grid pass may clear it right after its deposit: that frees the triangulation
    // during the stats/merge phase instead of holding it until this scope ends
    userOptions.psMayClearDT = true;
#endif
    DTFE_interpolation( p, samples, userOptions, uQuantities, aQuantities, dt );
#if NO_DIM == 3
    TessellationCache::forgetWindowLoad( dt );   // (dt goes with this scope)
#endif
}




#ifdef PHASE_SPACE
// The partition look-ahead (DTFE.cpp): partition k+1's tessellation and vertex densities are built
// here on a CPU thread while partition k deposits, and handed back as an opaque handle (DTFE.cpp does not see
// CGAL). buildTessellation is the very call DTFE_interpolation makes, so the tessellation is the same.
std::shared_ptr<void> psPrebuildTessellation(vector<Particle_data> *p, User_options &userOptions)
{
    std::shared_ptr<DT> dt = std::make_shared<DT>();
    buildTessellation( p, userOptions, *dt );
    // its occupancy map here too, beside the deposit of the partition before it (DTFE_interpolation's call then finds the
    // map written and the crop set: nothing left to do)
    if ( userOptions.psUseSubgrid and not userOptions.psServe
         and ( not userOptions.tessellationCacheDir.empty() or userOptions.psWindowCropLate ) )
        psOccupancyAfterBuild( *dt, userOptions );
    return dt;
}

// ... and its grid passes, exactly as the owning DTFE_interpolation overload runs them; frees the tessellation
void psInterpolatePrebuilt(std::shared_ptr<void> &tessellation, vector<Sample_point> &samples,
                           User_options &userOptions, Quantities *uQuantities, Quantities *aQuantities)
{
    DT &dt = *static_cast<DT*>( tessellation.get() );
    vector<Particle_data> none;
    userOptions.psMayClearDT = true;            // owned here, like the convenience overload's
    userOptions.psTessellationPrebuilt = true;
    DTFE_interpolation( &none, samples, userOptions, uQuantities, aQuantities, dt );
    userOptions.psTessellationPrebuilt = false;
#if NO_DIM == 3
    TessellationCache::forgetWindowLoad( dt );   // (dt goes with the handle)
#endif
    tessellation.reset();
}
#endif
#ifndef PHASE_SPACE
// The standard partition loop's look-ahead (DTFE.cpp): the same pair for one THREAD SUB-DOMAIN of the
// next partition (a standard partition is split into the threads' sub-boxes, each its own tessellation; under
// '--sample-points' or on one thread it is one). buildTessellation is the very call DTFE_interpolation makes, cache
// included, so the tessellation and its vertex densities are the ones it would have built.
std::shared_ptr<void> dtfePrebuildTessellation(vector<Particle_data> *p, User_options &userOptions)
{
    std::shared_ptr<DT> dt = std::make_shared<DT>();
    buildTessellation( p, userOptions, *dt );
    return dt;
}

// ... and its interpolation, exactly as the owning DTFE_interpolation overload runs it; frees the tessellation
void dtfeInterpolatePrebuilt(std::shared_ptr<void> &tessellation, vector<Sample_point> &samples,
                             User_options &userOptions, Quantities *uQuantities, Quantities *aQuantities)
{
    DT &dt = *static_cast<DT*>( tessellation.get() );
    vector<Particle_data> none;
    userOptions.stdTessellationPrebuilt = true;
    DTFE_interpolation( &none, samples, userOptions, uQuantities, aQuantities, dt );
    userOptions.stdTessellationPrebuilt = false;
    tessellation.reset();
}
#endif


// How many tessellations a partition loop builds at once, and how many it has left (DTFE.cpp sets both before the
// loop; each partition counts itself off). The parallel insertion shares the cores among min(concurrency, remaining)
// builds: a PLANNED bound, not a live count (the first partition to insert would otherwise take every core on top of
// the others' sequential inserts). PS-DTFE counts only a concurrency that leaves a build 2+ cores (delaunayTriangulation).
std::atomic<int> dtfeTriangulationConcurrency{0};
std::atomic<int> dtfeTriangulationsRemaining{0};
std::atomic<int> dtfePartitionsInFlight{0};   // (thread_count.h: the dynamic PS loop's)

#if defined(PARALLEL_TRIANGULATION) && NO_DIM==3
// The cores the parallel insertion may use: the PERFORMANCE cores only, at most six. CGAL's parallel insert is
// lock-coupled, so a thread on an efficiency core stalls the others, and more threads mostly add lock contention.
// LAMINA_TRIANGULATION_THREADS overrides the cap.
static int parallelInsertCores()
{
    if ( long const v = Env::integer( "LAMINA_TRIANGULATION_THREADS", 0 ); v > 0 )
        return int( v );
    int cores = dtfeHardwareThreads();
#ifdef __APPLE__
    int perf = 0;
    size_t sz = sizeof(perf);
    if ( sysctlbyname( "hw.perflevel0.logicalcpu", &perf, &sz, nullptr, 0 ) == 0 && perf > 0 )
        cores = std::min( cores, perf );
#endif
    return std::max( 1, std::min( cores, 6 ) );
}
#endif

#ifndef PHASE_SPACE
/* Particles at one place make one vertex, which holds the data of one of them: gives it their mass together and their mean
   velocity and scalar, as the sweep does (std_sweep.cc merge). point(i), data(i): the i-th of the n inserted particles.
   Only the comparison of the counts where no two share a place. */
template <class PointOf, class DataOf>
static void mergeSamePlace(DT &dt, size_t const n, PointOf const &point, DataOf const &data, MESSAGE::Message &message)
{
    if ( size_t( dt.number_of_vertices() ) >= n ) return;
    std::vector<size_t> order( n );
    for (size_t i = 0; i < n; ++i) order[i] = i;
    auto const samePlace = [&](size_t const a, size_t const b)
    {
        for (int d = 0; d < NO_DIM; ++d) if ( point( a )[d] != point( b )[d] ) return false;
        return true;
    };
    // at one place by weight and velocity: the same sum whatever order the particles come in
    std::sort( order.begin(), order.end(), [&](size_t const a, size_t const b)
    {
        for (int d = 0; d < NO_DIM; ++d) if ( point( a )[d] != point( b )[d] ) return point( a )[d] < point( b )[d];
        if ( data( a ).weight() != data( b ).weight() ) return data( a ).weight() < data( b ).weight();
#ifdef VELOCITY
        for (int d = 0; d < noVelComp; ++d) if ( data( a ).velocity( d ) != data( b ).velocity( d ) ) return data( a ).velocity( d ) < data( b ).velocity( d );
#endif
        return false;
    } );
    size_t merged = 0;
    for (size_t i = 0, j; i < n; i = j)
    {
        for (j = i + 1; j < n and samePlace( order[i], order[j] ); ) ++j;
        if ( j == i + 1 ) continue;
        double m = 0.;
#ifdef VELOCITY
        double v[noVelComp] = {};
#endif
#ifdef SCALAR
        double s[noScalarComp] = {};
#endif
        for (size_t k = i; k < j; ++k)
        {
            Data_structure &p = data( order[k] );
            m += double( p.weight() );
#ifdef VELOCITY
            for (int d = 0; d < noVelComp; ++d) v[d] += double( p.weight() ) * double( p.velocity( d ) );
#endif
#ifdef SCALAR
            for (int d = 0; d < noScalarComp; ++d) s[d] += double( p.weight() ) * double( p.scalar( d ) );
#endif
        }
        merged += j - i - 1;
        if ( not ( m > 0. ) ) continue;
        vertexData &vertex = dt.nearest_vertex( point( order[i] ) )->info();
        vertex.weight() = Real( m );
#ifdef VELOCITY
        for (int d = 0; d < noVelComp; ++d) vertex.velocity( d ) = Real( v[d] / m );
#endif
#ifdef SCALAR
        for (int d = 0; d < noScalarComp; ++d) vertex.scalar( d ) = Real( s[d] / m );
#endif
    }
    message << merged << " particle(s) at another one's place, their mass added to it.\n" << MESSAGE::Flush;
}
#endif


// Inserts every particle into the Delaunay triangulation one by one, in spatial-sort order.
// Under PS-DTFE the points are the Lagrangian (initial-condition) coordinates; otherwise the
// Eulerian positions.
static void insertSequential(DT *dt, vector<Particle_data> *p, MESSAGE::Message &message)
{
    // spatial_sort speeds up insertion by keeping consecutive points spatially close (better locality hints).
    message << "\nSorting the points to be spatially close yet randomly distributed ... " << MESSAGE::Flush;
    CGAL::spatial_sort( p->begin(), p->end(), Particle_data_sort_traits() );
    message << "Done.\n";

    message << "Constructing the Delaunay triangulation.\n\t Done: " << MESSAGE::Flush;
    size_t prev = 0, amount100 = 0, count = 0;
    size_t const noPoints = p->size();
    Vertex_handle vh;
    for (vector<Particle_data>::iterator it=p->begin(); it!=p->end(); ++it)
    {
#ifdef PHASE_SPACE
        // PS-DTFE builds the triangulation in Lagrangian (initial-condition) space
#if NO_DIM==2
        vh = dt->insert( Point(it->lagPos[0],it->lagPos[1]) );
#elif NO_DIM==3
        vh = dt->insert( Point(it->lagPos[0],it->lagPos[1],it->lagPos[2]), vh );
#endif
#else
#if NO_DIM==2
        vh = dt->insert( Point(it->pos[0],it->pos[1]) );
#elif NO_DIM==3
        vh = dt->insert( Point(it->pos[0],it->pos[1],it->pos[2]), vh );
#endif
#endif
        vh->info().setData( *it );

        amount100 = (100 * count++)/ noPoints;
        if (prev < amount100)
            message.updateProgress( ++prev );
    }
    message << "100\%.\n" << MESSAGE::Flush;
}

// Inserts every particle: in parallel (CGAL's lock grid) for at least 1000000 points (minPoints) when more than one
// core is free, or when forced ('--parallel-triangulation', LAMINA_TRIANGULATION_THREADS=N); '--sequential-triangulation'
// (or N=1) is bit-reproducible. The parallel insert's cell order differs run to run, so CPU sums in that order move at
// rounding; integer sums (fixed_units.h) and PS-DTFE's canonical vertex order (ps_vertex_order.h) do not. It inserts
// a COPY of the points, so the particles are freed once it exists (auto_tune.h budgets it).
void delaunayTriangulation(DT *dt,
                           vector<Particle_data> *p,
                           int const verboseLevel,
                           bool const parallelAllowed,
                           bool const parallelForced)
{
    MESSAGE::Message message( verboseLevel );

#if defined(PARALLEL_TRIANGULATION) && NO_DIM==3
    int threads = parallelAllowed ? parallelInsertCores() : 1;
    // A count given with LAMINA_TRIANGULATION_THREADS is an explicit lever: like OMP_NUM_THREADS and '--max-concurrent'
    // it beats a run mode's lowered thread budget, keeping the caps it has without a mode (the OpenMP default and the
    // hardware threads shared among the builds). The rule's own count follows the mode.
    RunModeState const &mode = runModeState();
    bool const pinnedOverMode = mode.budgetLowered && Env::integer( "LAMINA_TRIANGULATION_THREADS", 0 ) > 0;
#ifdef OPEN_MP
    threads = std::min( threads, pinnedOverMode ? std::max( 1, mode.ompDefault ) : dtfeOmpMax() );
#endif
    // a partition loop: its planned concurrency already fills the cores. Near its end the cores are shared among the
    // builds left, in PS-DTFE only where the concurrency leaves each build 2 or more: the auto-tuner books the insert's
    // copies per count in flight (auto_tune.cc parInsertBytes), so an insert that is sequential at that concurrency
    // stays sequential to the loop's end. (Standard DTFE always shares among the builds left: a team starts together.)
    int const concurrency = dtfeTriangulationConcurrency.load();
    int const hardware = pinnedOverMode ? machine_limits::usable_cpus( int( std::thread::hardware_concurrency() ) )
                                        : dtfeHardwareThreads();
#ifdef PHASE_SPACE
    bool const keepShare = concurrency > 0 && hardware / concurrency < 2;
#else
    bool const keepShare = false;
#endif
    int const planned = keepShare ? concurrency : std::min( concurrency, dtfeTriangulationsRemaining.load() );
    threads = std::max( 1, std::min( threads, hardware / std::max( 1, planned ) ) );
    // the size threshold of the default rule (see above): below it the sequential insert is as fast or faster
    if ( threads > 1 && !parallelForced )
    {
        constexpr long minPoints = User_options::parallelInsertMinPoints;
        if ( long(p->size()) < minPoints )
        {
            message << "\n(the parallel insert is for tessellations of at least " << minPoints << " points; this one has "
                    << p->size() << ": sequential)" << MESSAGE::Flush;
            threads = 1;
        }
    }
    if ( threads > 1 )
    {
        message << "\nConstructing the Delaunay triangulation (parallel, TBB, " << threads << " threads) ... " << MESSAGE::Flush;
        double bb[2*NO_DIM];
        for (int d = 0; d < NO_DIM; ++d) { bb[2*d] = 1.e300; bb[2*d+1] = -1.e300; }
        std::vector< std::pair<Point, vertexData> > pts;
        pts.reserve( p->size() );
        for (vector<Particle_data>::iterator it = p->begin(); it != p->end(); ++it)
        {
#ifdef PHASE_SPACE
            double c[NO_DIM] = { double(it->lagPos[0]), double(it->lagPos[1]), double(it->lagPos[2]) };
#else
            double c[NO_DIM] = { double(it->pos[0]), double(it->pos[1]), double(it->pos[2]) };
#endif
            vertexData info;
            info.setData( *it );
            pts.push_back( std::make_pair( Point(c[0], c[1], c[2]), info ) );
            for (int d = 0; d < NO_DIM; ++d)
            { if (c[d] < bb[2*d]) bb[2*d] = c[d]; if (c[d] > bb[2*d+1]) bb[2*d+1] = c[d]; }
        }
        vector<Particle_data>().swap( *p );   // everything the vertices need is in 'pts' now
        // Pad the bbox so every point lies strictly inside the lock grid.
        for (int d = 0; d < NO_DIM; ++d)
        { double e = (bb[2*d+1]-bb[2*d])*1.e-3 + 1.e-9; bb[2*d] -= e; bb[2*d+1] += e; }
        Bbox lockBox( bb[0], bb[2], bb[4], bb[1], bb[3], bb[5] );
        DT::Lock_data_structure lock( lockBox, 50 );
        dt->set_lock_data_structure( &lock );
        tbb::task_arena arena( threads );
        {   // (the arena's other threads hold cores the pool's users must not take: thread_count.h)
            CorePool::Hold const hold( threads - 1 );
            arena.execute( [&]{ dt->insert( pts.begin(), pts.end() ); } );
        }
        dt->set_lock_data_structure( nullptr );   // lock grid is only needed during concurrent insertion
        message << "Done.\n"
            << "The triangulation has " << dt->number_of_vertices() << " points.\n" << MESSAGE::Flush;
#ifndef PHASE_SPACE
        mergeSamePlace( *dt, pts.size(), [&](size_t const i) -> Point const& { return pts[i].first; },
                        [&](size_t const i) -> Data_structure& { return pts[i].second; }, message );
#endif
        return;
    }
#else
    (void)parallelAllowed; (void)parallelForced;
#endif
    insertSequential( dt, p, message );
    message << "The triangulation has " << dt->number_of_vertices() << " points.\n" << MESSAGE::Flush;
#ifndef PHASE_SPACE
#if NO_DIM==2
    auto const point = [&](size_t const i) { return Point( (*p)[i].pos[0], (*p)[i].pos[1] ); };
#else
    auto const point = [&](size_t const i) { return Point( (*p)[i].pos[0], (*p)[i].pos[1], (*p)[i].pos[2] ); };
#endif
    mergeSamePlace( *dt, p->size(), point, [&](size_t const i) -> Data_structure& { return (*p)[i]; }, message );
#endif
}


#ifndef PHASE_SPACE
// The marks of vertexDensityStarSums in a vertex's high limb (vertexData::markVolumeLimbs). No star sum reaches them:
// a sum stays below 2^126, so its high limb below 2^62.
static int64_t const STAR_HULL   = INT64_MIN;       // a convex-hull vertex: out of the sums, its density undefined
static int64_t const STAR_DOUBLE = INT64_MIN + 1;   // a vertex with a cell beyond the share cap: the double sum

/* vertexDensity's exact star sums, the standard binary (RunUnits::starSums says when). Each finite cell adds its volume
   (canonicalTetVolume's, whatever CGAL's labelling) as ONE integer in the run-wide unit 2^-K to its vertices' 128-bit
   sums (vertexData::volumeLimbs). Integer adds commute, so a sum does not depend on the cell order. A sum stays below
   2^126: each integer is below the cap 2^94 units, a vertex has fewer than 2^32 cells. A cell with no integer below the
   cap marks its vertices STAR_DOUBLE: they get the double sum in cell order. Each sum is converted once (fxToReal). */
static void vertexDensityStarSums(DT &dt, User_options &userOptions, Real const factor)
{
    RunUnits const &ru = userOptions.runUnits;
    int const K = ru.K[RU_VERTEX_VOLUME];
    double const scale = ru.scaleD( RU_VERTEX_VOLUME ), cap = ru.cap( RU_VERTEX_VOLUME );

    // 1. zero the sums, then mark every vertex of an infinite cell -- the convex hull -- STAR_HULL
    for (DT::Finite_vertices_iterator vIT = dt.finite_vertices_begin(); vIT != dt.finite_vertices_end(); ++vIT)
        vIT->info().setVolumeLimbs( 0 );
    {
        std::vector<Cell_handle> infiniteCells;
#if NO_DIM==2
        DT::Face_circulator fc = dt.incident_faces( dt.infinite_vertex() );
        if ( fc != 0 )
        {
            infiniteCells.push_back( fc++ );
            for (; fc != infiniteCells[0]; ++fc)
                infiniteCells.push_back( fc );
        }
#elif NO_DIM==3
        dt.incident_cells( dt.infinite_vertex(), std::back_inserter(infiniteCells) );
#endif
        for (size_t c = 0; c < infiniteCells.size(); ++c)
            for (int v = 0; v <= NO_DIM; ++v)
            {
                Vertex_handle vh = infiniteCells[c]->vertex(v);
                if ( dt.is_infinite(vh) ) continue;
                vh->info().markVolumeLimbs( STAR_HULL );
                vh->info().setDummyNeighbor();
            }
    }

    // 2. one pass over the finite cells: each cell's volume as one integer into its vertices' sums
    size_t overCap = 0;   // cells whose volume has no integer below the cap
#if NO_DIM==2
    for (DT::Finite_faces_iterator itC = dt.finite_faces_begin(); itC != dt.finite_faces_end(); ++itC)
#elif NO_DIM==3
    for (DT::Finite_cells_iterator itC = dt.finite_cells_begin(); itC != dt.finite_cells_end(); ++itC)
#endif
    {
        Cell_handle cell = itC;
        __int128 q = 0;
        bool const ok = fxShare( canonicalTetVolume( cell ) * scale, cap, q );
        if ( not ok ) ++overCap;
#ifdef TEST_PADDING
        bool const dummyCell = hasDummyVertex( cell );
#endif
        for (int v = 0; v <= NO_DIM; ++v)
        {
            vertexData &info = cell->vertex(v)->info();
#ifdef TEST_PADDING
            if ( dummyCell ) info.setDummyNeighbor();
#endif
            int64_t const high = info.volumeHighLimb();
            if ( high == STAR_HULL or high == STAR_DOUBLE ) continue;   // out of the sums / the double sum below
            if ( ok ) info.setVolumeLimbs( info.volumeLimbs() + q );
            else info.markVolumeLimbs( STAR_DOUBLE );
        }
    }

    // 3. the vertices marked STAR_DOUBLE: the other path's double sum, in cell order, in the double scratch (which
    //    markVolumeLimbs left at 0.)
    if ( overCap > 0 )
    {
#if NO_DIM==2
        for (DT::Finite_faces_iterator itC = dt.finite_faces_begin(); itC != dt.finite_faces_end(); ++itC)
#elif NO_DIM==3
        for (DT::Finite_cells_iterator itC = dt.finite_cells_begin(); itC != dt.finite_cells_end(); ++itC)
#endif
        {
            Cell_handle cell = itC;
            bool marked = false;
            for (int v = 0; v <= NO_DIM; ++v)
                marked = marked or cell->vertex(v)->info().volumeHighLimb() == STAR_DOUBLE;
            if ( not marked ) continue;
#if NO_DIM==2
            double const vol = double( dt.triangle( cell ).area() );
#elif NO_DIM==3
            double const vol = double( dt.tetrahedron( cell ).volume() );
#endif
            for (int v = 0; v <= NO_DIM; ++v)
            {
                vertexData &info = cell->vertex(v)->info();
                if ( info.volumeHighLimb() != STAR_DOUBLE ) continue;
                double &acc = info.volumeAccumulator();
                if ( acc >= 0. ) acc += vol;
            }
        }
    }

    // 4. the densities: each sum converted once, then the other path's expression
    size_t doubleVertices = 0;
    for (DT::Finite_vertices_iterator vIT = dt.finite_vertices_begin(); vIT != dt.finite_vertices_end(); ++vIT)
    {
        vertexData &info = vIT->info();
        int64_t const high = info.volumeHighLimb();
        if ( high == STAR_DOUBLE ) ++doubleVertices;
        double const acc = high == STAR_HULL ? -1. : high == STAR_DOUBLE ? info.volumeAccumulator()
                                                                         : fxToReal<double>( info.volumeLimbs(), K );
        info.setVolumeLimbs( 0 );
        info.volumeAccumulator() = acc;   // the double scratch, as the other path leaves it
#ifdef TEST_PADDING
        if ( info.isDummy() ) continue;
#endif
        if ( acc < 0. ) { info.setDensity( 0. ); continue; }   // convex hull: density undefined
        info.setDensity( acc > 0. ? Real( double(info.weight()) * double(factor) / acc ) : Real(0.) );
    }
    if ( overCap > 0 )
    {
        MESSAGE::Warning warning( userOptions.verboseLevel );
        warning << overCap << " Delaunay cell(s) had a volume without an integer below the exact star sums' cap "
                << "(2^22 times the mean star volume, or not finite); their " << doubleVertices << " vertices take the "
                << "double star sums, whose last bit can depend on the partition split.\n" << MESSAGE::EndWarning;
    }
}
#endif


// Estimates the density at each vertex: standard DTFE (mass-conservation factor) / volume of the incident cells;
// PS-DTFE avgDensity * V_Lagrangian / V_Eulerian. Sums run over the CELLS in cell order in double (the standard
// binary's exact star sums replace them); hull vertices (an incident infinite cell) are marked first and stay out.
void vertexDensity(DT & dt,
                  User_options &userOptions)
{
    MESSAGE::Message message( userOptions.verboseLevel );
    message << "\nComputing the density at each particle position ... " << MESSAGE::Flush;
    if ( userOptions.averageDensity<=0. )
    {
        MESSAGE::Error error;
        error << "The member 'averageDensity' of class 'User_options' must be positive since it represents the average density. Error found in function 'vertexDensity'." << MESSAGE::EndError;
    }
    if ( dt.number_of_vertices()<NO_DIM+1 )
    {
        MESSAGE::Warning warning(1);
        warning << "Because there are less than " << NO_DIM+1 << " vertices in the Delaunay triangulation there is no cell and hence there is no information that can be used to compute the density associated to each vertex. All vertex density values will be initialized to 0.\n" << MESSAGE::EndWarning;
        return;
    }
    Real const factor = (NO_DIM+1.) / userOptions.averageDensity;  // mass-conservation normalization; NO_DIM+1 = vertices per Delaunay cell
#ifndef PHASE_SPACE
    // the exact star sums (vertexDensityStarSums above); the double sums below otherwise
    if ( userOptions.runUnits.starSums( double( userOptions.averageDensity ) ) )
    {
        vertexDensityStarSums( dt, userOptions, factor );
        message << "Done.\n" << MESSAGE::Flush;
        return;
    }
#endif

    // 1. zero the accumulators, then mark every vertex of an infinite cell -- the convex hull -- with -1
    for (DT::Finite_vertices_iterator vIT = dt.finite_vertices_begin(); vIT != dt.finite_vertices_end(); ++vIT)
        vIT->info().volumeAccumulator() = 0.;
    {
        std::vector<Cell_handle> infiniteCells;
#if NO_DIM==2
        DT::Face_circulator fc = dt.incident_faces( dt.infinite_vertex() );
        if ( fc != 0 )
        {
            infiniteCells.push_back( fc++ );
            for (; fc != infiniteCells[0]; ++fc)
                infiniteCells.push_back( fc );
        }
#elif NO_DIM==3
        dt.incident_cells( dt.infinite_vertex(), std::back_inserter(infiniteCells) );
#endif
        for (size_t c = 0; c < infiniteCells.size(); ++c)
            for (int v = 0; v <= NO_DIM; ++v)
            {
                Vertex_handle vh = infiniteCells[c]->vertex(v);
                if ( dt.is_infinite(vh) ) continue;
                vh->info().volumeAccumulator() = -1.;
                vh->info().setDummyNeighbor();
            }
    }

    // one pass over the finite cells: the Delaunay cell's own volume, or (PS-DTFE) its Eulerian one
    auto cellPass = [&](bool const delaunayVolume)
    {
#if NO_DIM==2
        for (DT::Finite_faces_iterator itC = dt.finite_faces_begin(); itC != dt.finite_faces_end(); ++itC)
#elif NO_DIM==3
        for (DT::Finite_cells_iterator itC = dt.finite_cells_begin(); itC != dt.finite_cells_end(); ++itC)
#endif
        {
            Cell_handle cell = itC;
            double vol = 0.;
            if ( delaunayVolume )
            {
#if NO_DIM==2
                vol = double( dt.triangle( cell ).area() );
#elif NO_DIM==3
                vol = double( dt.tetrahedron( cell ).volume() );
#endif
            }
#ifdef PHASE_SPACE
            else
                vol = double( eulerianVolume( cell ) );
#endif
#ifdef TEST_PADDING
            bool const dummyCell = delaunayVolume && hasDummyVertex( cell );
#endif
            for (int v = 0; v <= NO_DIM; ++v)
            {
                vertexData &info = cell->vertex(v)->info();
#ifdef TEST_PADDING
                if ( dummyCell ) info.setDummyNeighbor();
#endif
                double &acc = info.volumeAccumulator();
                if ( acc >= 0. ) acc += vol;       // hull vertices (-1) stay out
            }
        }
    };

    // 2. the Delaunay volumes: the standard density, or PS-DTFE's V_lag (parked in the density field)
    cellPass( true );
    for (DT::Finite_vertices_iterator vIT = dt.finite_vertices_begin(); vIT != dt.finite_vertices_end(); ++vIT)
    {
        vertexData &info = vIT->info();
#ifdef TEST_PADDING
        if ( info.isDummy() ) continue;
#endif
        double const acc = info.volumeAccumulator();
        if ( acc < 0. ) { info.setDensity( 0. ); continue; }   // convex hull: density undefined
#ifdef PHASE_SPACE
        info.setDensity( Real(acc) );
        info.volumeAccumulator() = 0.;
#else
        info.setDensity( acc > 0. ? Real( double(info.weight()) * double(factor) / acc ) : Real(0.) );
#endif
    }
#ifdef PHASE_SPACE
    // 3. the Eulerian volumes: rho = rho_bar * V_lag / V_eul
    cellPass( false );
    for (DT::Finite_vertices_iterator vIT = dt.finite_vertices_begin(); vIT != dt.finite_vertices_end(); ++vIT)
    {
        vertexData &info = vIT->info();
#ifdef TEST_PADDING
        if ( info.isDummy() ) continue;
#endif
        double const volEuler = info.volumeAccumulator();
        if ( volEuler < 0. ) continue;             // hull: density already 0
        info.setDensity( volEuler > 0. ? Real( double(userOptions.averageDensity) * double(info.density()) / volEuler ) : Real(0.) );
    }
#else
    (void)factor;
#endif

    message << "Done.\n" << MESSAGE::Flush;
}


#if defined(VELOCITY) && defined(SCALAR) && !defined(PHASE_SPACE)
// Estimates each particle's velocity-space density g_i via a Delaunay tessellation in velocity
// coordinates, storing it in scalar(0). Used by --approx-phase-space-density to form f_i = rho_i * g_i.
void computeVelocitySpaceDensity(vector<Particle_data> &particles,
                                  User_options &userOptions)
{
    MESSAGE::Message message( userOptions.verboseLevel );
    message << "\nApproximate PSD: Computing velocity-space density.\n" << MESSAGE::Flush;

    size_t const N = particles.size();
    if (N < NO_DIM + 2)
    {
        MESSAGE::Warning warning(1);
        warning << "Too few particles (" << N << ") for velocity tessellation. "
                << "Setting all velocity-space densities to 0.\n" << MESSAGE::EndWarning;
        for (size_t i = 0; i < N; ++i)
            particles[i].scalar(0) = Real(0.);
        return;
    }

    // Velocity-space bounding box and total mass.
    Real vMin[NO_DIM], vMax[NO_DIM];
    for (int d = 0; d < NO_DIM; ++d)
    {
        vMin[d] = particles[0].velocity(d);
        vMax[d] = particles[0].velocity(d);
    }
    Real totalMass = Real(0.);
    for (size_t i = 0; i < N; ++i)
    {
        totalMass += particles[i].weight();
        for (int d = 0; d < NO_DIM; ++d)
        {
            if (particles[i].velocity(d) < vMin[d]) vMin[d] = particles[i].velocity(d);
            if (particles[i].velocity(d) > vMax[d]) vMax[d] = particles[i].velocity(d);
        }
    }
    // Pad the box with a small margin to avoid a zero-volume (degenerate) bounding box.
    for (int d = 0; d < NO_DIM; ++d)
    {
        Real range = vMax[d] - vMin[d];
        if (range < Real(1.e-10))
        { vMin[d] -= Real(1.); vMax[d] += Real(1.); }
        else
        { vMin[d] -= range * Real(1.e-4); vMax[d] += range * Real(1.e-4); }
    }
    Real velBoxVol = Real(1.);
    for (int d = 0; d < NO_DIM; ++d)
        velBoxVol *= (vMax[d] - vMin[d]);
    Real avgVelDensity = totalMass / velBoxVol;

    message << "  Velocity bounds: ";
    for (int d = 0; d < NO_DIM; ++d)
        message << "[" << vMin[d] << ", " << vMax[d] << "] ";
    message << "\n  Average velocity-space density: " << avgVelDensity << "\n" << MESSAGE::Flush;

    // Build the Delaunay tessellation in velocity space.
    DT velDT;
    std::vector<Vertex_handle> velVertices(N);
    Vertex_handle hint;

    message << "  Building velocity-space Delaunay tessellation.\n\t Done: " << MESSAGE::Flush;
    size_t prev = 0, amount100 = 0;
    for (size_t i = 0; i < N; ++i)
    {
#if NO_DIM==2
        Point vp(particles[i].velocity(0), particles[i].velocity(1));
        hint = velDT.insert(vp);
#elif NO_DIM==3
        Point vp(particles[i].velocity(0), particles[i].velocity(1), particles[i].velocity(2));
        hint = velDT.insert(vp, hint);
#endif
        velVertices[i] = hint;
        hint->info().weight() = particles[i].weight();

        amount100 = (100 * i) / N;
        if (prev < amount100)
            message.updateProgress(++prev);
    }
    message << "100\%.\n  Velocity tessellation has " << velDT.number_of_vertices()
            << " vertices (from " << N << " particles).\n" << MESSAGE::Flush;

    // Reusing vertexDensity yields the correct g_i once avgDensity is set to totalMass/velBoxVol.
    User_options velOpt = userOptions;
    velOpt.averageDensity = avgVelDensity;
    velOpt.verboseLevel = (userOptions.verboseLevel > 0) ? 1 : 0;
    vertexDensity(velDT, velOpt);

    // Copy g_i from the velocity-tessellation vertices back into each particle's scalar field.
    size_t nBoundary = 0;
    for (size_t i = 0; i < N; ++i)
    {
        Real gi = velVertices[i]->info().density();
        particles[i].scalar(0) = gi;
        if (gi <= Real(0.)) ++nBoundary;
    }

    if (nBoundary > 0)
        message << "  Note: " << nBoundary << " particles have g_i=0 (velocity convex hull).\n" << MESSAGE::Flush;

    message << "  Velocity-space tessellation complete.\n" << MESSAGE::Flush;
}
#endif



