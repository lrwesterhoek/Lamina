/* A Delaunay tessellation of points in space as flat arrays, for the blocks of the fast grid runs. It gives the tetrahedra CGAL
   gives, ties included: every sign the arithmetic below cannot vouch for is formed exactly, with CGAL's own perturbation of ties
   (flat_predicates.cc).

   Points go in one at a time (Bowyer-Watson), in rounds of growing size each along a Hilbert curve, so a point lies next to the
   one before it; while they do they stand in memory in that order. A cell keeps the CENTRE of its circumsphere and the squared
   radius less and plus the error of both, in single precision: a point closer than 'in' is inside, one farther than 'out' is not.
   Between them the determinant in double precision decides, and the exact predicate where that cannot. So a test is a distance, and
   four of them are made at a time; all of a cell is one cache line.

   The first cell is a tetrahedron far around the points (vertices n .. n+3). A cell that holds one of them is no cell of the
   tessellation, and neither, near the points' hull, is every other one: the caller keeps those whose circumsphere lies inside
   the region it knows all points of (circumsphere()). */
#ifndef FLAT_DELAUNAY_HEADER
#define FLAT_DELAUNAY_HEADER

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace flatDelaunay
{
struct alignas(64) Cell
{
    int32_t v[4];     // positively oriented; v[0] < 0: a dead cell
    int32_t n[4];     // across the face opposite v[i]: 4 x the neighbour + the face's number there; < 4: the outside
    float c[3];       // the circumsphere's centre in the tessellation's own coordinates: less an origin, times a power of two
    float in, out;    // of the squared distance to it: < in inside, > out outside
    uint32_t mark, spare[2];
};

// How many signs the exact predicates gave: from whole numbers of a fixed width, and from longer ones
struct Signs
{
    size_t narrow = 0, wide = 0;
    Signs &operator+=(Signs const &s) { narrow += s.narrow; wide += s.wide; return *this; }
    std::string line() const     // (of the whole log)
    { return "  exact signs of the tessellations: " + std::to_string( narrow ) + " from whole numbers of a fixed width, " + std::to_string( wide ) + " from longer ones\n"; }
};
// The exact predicates (flat_predicates.cc), on points of three doubles; 'asked' counts them
int exactOrientation(double const *a, double const *b, double const *c, double const *d, Signs &asked);
// +1: e lies inside the circumsphere of the positively oriented a b c d, ties by CGAL's perturbation; 0: e is one of the four
int exactInSphere(double const *a, double const *b, double const *c, double const *d, double const *e, Signs &asked);

class Tessellation
{
public:
    // n points, three doubles each (equal points: the later ones are left out, 'left'). Keeps its storage from call to call.
    // 'box' (its lower corner, then its upper one; null: the points' own): every point still to come lies in it too.
    // 'arranged': the points stand in the order that arrange() gives, which saves going there and back
    void build(double const *points, size_t n, double const *box = nullptr, bool arranged = false);
    // The order in which build() puts n points in: number order[k] is the k-th. It is one in which neighbours in space are
    // neighbours in memory, for whatever is done with the tetrahedra too
    void arrange(double const *points, size_t n, std::vector<uint32_t> &order);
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
        double const back = 1. / scale;
        for (int d = 0; d < 3; ++d) centre[d] = origin[d] + double( cell[c].c[d] ) * back;
        r2 = double( cell[c].out ) * back * back;
    }
    // A box in the cells' own coordinates, a little smaller by their rounding; whether a cell's circumsphere lies in it
    struct Walls { float lo[3], hi[3]; };
    Walls walls(double const (&lo)[3], double const (&hi)[3]) const;
    static bool within(Cell const &C, Walls const &W)
    {
        float least = C.c[0] - W.lo[0];      // the centre's distance from the nearest wall
        for (int d = 0; d < 3; ++d)
        {
            float const a = C.c[d] - W.lo[d], b = W.hi[d] - C.c[d];
            least = a < least ? a : least;
            least = b < least ? b : least;
        }
        return least > 0.f && least * least > 1.000001f * C.out;
    }
    double const *point(size_t const i) const { return &x[3 * i]; }
    std::vector<uint32_t> left;            // the points equal to an earlier one
    Signs signs;                           // of the points so far
    size_t nDouble = 0, nWalk = 0;

private:
    size_t n_ = 0;
    int32_t outer_ = 0;
    std::vector<double> x;                 // the points, then the outer tetrahedron's vertices
    std::unique_ptr<Cell[]> cell;          // 'room' of them, nCells in use
    size_t nCells = 0, room = 0;
    double origin[3] = { 0., 0., 0. }, scale = 1.;
    std::vector<int32_t> freeCells;
    struct Place { uint64_t key; uint32_t point; };
    std::vector<Place> order, other;       // the points in the order they go in
    // of one insertion: the ways into the cavity's cells and out of it (as Cell::n)
    std::vector<int32_t> cavity, rim;
    std::vector<int32_t> created;          // the new cells
    struct Face { uint32_t s[3]; };        // a boundary face's vertices by their numbers on the boundary
    std::vector<Face> face;
    std::vector<int32_t> corner;           // the vertices with these numbers
    std::vector<float> side;               // ... less the new point, and their distances: 4 each
    std::vector<int32_t> slotOf;           // vertex -> its number on the boundary (-1: it is not on it)
    std::vector<int32_t> table;            // edge (from, to) -> the new cell's face on it
    std::vector<uint64_t> hashed;          // ... of a boundary with very many vertices: the edges by their hash
    uint32_t stamp = 0;
    int32_t hint = 0;
    bool adding = false;

    void sortPoints(double const *p, size_t n, bool rounds);
    void makeRoom(size_t cells);
    int conflict(int32_t c, double const *p);
    int unsure(int32_t c, double const *p);
    int32_t locate(double const *p, float const (&at)[4]);
    bool insert(int32_t i);
};
}

#endif
