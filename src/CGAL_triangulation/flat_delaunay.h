/* A Delaunay tessellation of points in space as flat arrays, for the blocks of the fast grid runs. It gives the tetrahedra CGAL
   gives, ties included: every sign the arithmetic below cannot vouch for comes from CGAL's exact predicates, with CGAL's own
   perturbation (flat_predicates.cc).

   Points go in one at a time (Bowyer-Watson), in rounds of growing size each along a Hilbert curve, so a point lies next to the
   one before it. A cell keeps the CENTRE of its circumsphere and the squared radius less and plus the error of both, in single
   precision: a point closer than 'in' is inside, one farther than 'out' is not. Between them the determinant in double precision
   decides, and the exact predicate where that cannot. The tests are most of the work, and one is a distance; all of a cell is one
   cache line.

   The first cell is a tetrahedron far around the points (vertices n .. n+3). A cell that holds one of them is no cell of the
   tessellation, and neither, near the points' hull, is every other one: the caller keeps those whose circumsphere lies inside
   the region it knows all points of (circumsphere()). */
#ifndef FLAT_DELAUNAY_HEADER
#define FLAT_DELAUNAY_HEADER

#include <cstddef>
#include <cstdint>
#include <vector>

namespace flatDelaunay
{
struct alignas(64) Cell
{
    int32_t v[4];     // positively oriented; v[0] < 0: a dead cell
    int32_t n[4];     // across the face opposite v[i]: 4 x the neighbour + the face's number there; < 4: the outside
    float c[3];       // the circumsphere's centre, less the tessellation's own origin
    float in, out;    // of the squared distance to it: < in inside, > out outside
    uint32_t mark, spare[2];
};

// CGAL's exact predicates (flat_predicates.cc), on points of three doubles
int exactOrientation(double const *a, double const *b, double const *c, double const *d);
// +1: e lies inside the circumsphere of the positively oriented a b c d, ties by CGAL's perturbation; 0: e is one of the four
int exactInSphere(double const *a, double const *b, double const *c, double const *d, double const *e);

class Tessellation
{
public:
    // n points, three doubles each (equal points: the later ones are left out, 'left'). Keeps its storage from call to call.
    // 'box' (its lower corner, then its upper one; null: the points' own): every point still to come lies in it too
    void build(double const *points, size_t n, double const *box = nullptr);
    // m more points, numbered from next() on (the outer tetrahedron keeps its numbers outer() .. + 3, among the points')
    void add(double const *points, size_t m);
    std::vector<int32_t> made;             // the cells that add() made or made anew (some of them dead again, some twice)

    size_t points() const { return n_; }
    size_t next() const { return slotOf.size(); }
    int32_t outer() const { return outer_; }
    bool isOuter(int32_t const v) const { return uint32_t( v - outer_ ) < 4u; }
    size_t cells() const { return nCells; }                     // the places in use, dead cells among them
    Cell const &at(size_t const c) const { return cell[c]; }
    // a mark of the caller's on a cell: gone when an insertion makes the cell anew
    uint32_t &note(size_t const c) { return cell[c].spare[0]; }
    void circumsphere(size_t c, double (&centre)[3], double &radius) const;
    // a sphere around the cell's circumsphere, errors included: its centre and squared radius
    void sphereBound(size_t const c, double (&centre)[3], double &r2) const
    {
        for (int d = 0; d < 3; ++d) centre[d] = origin[d] + double( cell[c].c[d] );
        r2 = double( cell[c].out );
    }
    double const *point(size_t const i) const { return &x[3 * i]; }
    std::vector<uint32_t> left;            // the points equal to an earlier one
    size_t nExact = 0, nDouble = 0, nWalk = 0;

private:
    size_t n_ = 0;
    int32_t outer_ = 0;
    std::vector<double> x;                 // the points, then the outer tetrahedron's vertices
    std::vector<Cell> cell;
    double origin[3] = { 0., 0., 0. };
    std::vector<int32_t> freeCells;
    std::vector<uint32_t> order;
    struct Face { int32_t v[3], out; };    // a boundary face: its vertices, and the neighbour beyond it (as Cell::n)
    std::vector<Face> face;
    std::vector<int32_t> cavity, rim, created;
    std::vector<uint64_t> slotOf;          // vertex -> the insertion (high half) and its number on that cavity's boundary
    std::vector<uint32_t> slots;           // the faces' vertices by these numbers
    std::vector<int32_t> table;            // edge (from, to) -> the new cell's face on it
    size_t nCells = 0;
    uint32_t stamp = 0;
    int32_t hint = 0;
    bool adding = false;

    void sortPoints(size_t first, size_t m, bool rounds);
    int conflict(int32_t c, double const *p);
    int unsure(int32_t c, double const *p);
    int32_t locate(double const *p);
    bool insert(int32_t i);
    void spheres(double const *p, size_t m);
};
}

#endif
