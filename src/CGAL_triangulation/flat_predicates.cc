/* The exact predicates of flat_delaunay.h: CGAL's, and the symbolic perturbation of its Delaunay_triangulation_3 (Devillers and
   Teillaud), so that points on one sphere are tessellated as CGAL does. An object of its own, with the flags CGAL's interval
   arithmetic needs. */

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>

#include <algorithm>

#include "flat_delaunay.h"

namespace flatDelaunay
{
typedef CGAL::Exact_predicates_inexact_constructions_kernel K;
typedef K::Point_3 P;
static inline P point(double const *a) { return P( a[0], a[1], a[2] ); }

int exactOrientation(double const *a, double const *b, double const *c, double const *d)
{
    return int( K().orientation_3_object()( point( a ), point( b ), point( c ), point( d ) ) );
}

int exactInSphere(double const *a, double const *b, double const *c, double const *d, double const *e)
{
    P const p[5] = { point( a ), point( b ), point( c ), point( d ), point( e ) };
    int const side = int( K().side_of_oriented_sphere_3_object()( p[0], p[1], p[2], p[3], p[4] ) );
    if ( side != 0 ) return side;
    for (int i = 0; i < 4; ++i) if ( p[i] == p[4] ) return 0;
    P const *q[5] = { &p[0], &p[1], &p[2], &p[3], &p[4] };
    std::sort( q, q + 5, [](P const *s, P const *t) { return CGAL::compare_xyz( *s, *t ) == CGAL::SMALLER; } );
    auto const orientation = K().orientation_3_object();
    for (int i = 4; i > 2; --i)
    {
        if ( q[i] == &p[4] ) return -1;
        int o = 0;
        if ( q[i] == &p[3] ) o = int( orientation( p[0], p[1], p[2], p[4] ) );
        else if ( q[i] == &p[2] ) o = int( orientation( p[0], p[1], p[4], p[3] ) );
        else if ( q[i] == &p[1] ) o = int( orientation( p[0], p[4], p[2], p[3] ) );
        else o = int( orientation( p[4], p[1], p[2], p[3] ) );
        if ( o != 0 ) return o;
    }
    return -1;
}
}
