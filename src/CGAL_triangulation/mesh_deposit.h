/* The shared-face deposit (mesh_faces.h says how): a partition's kept tetrahedra, as flat arrays, into the pass's fixed-point
   words. Compiled on its own (mesh_deposit.cc), without CGAL. */

#ifndef MESH_DEPOSIT_HEADER
#define MESH_DEPOSIT_HEADER

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace meshDeposit
{

/* Where a face lies exactly along a line of the grid (particles on a lattice that fits it), rounding would put its two chords there
   on different sides of the line, and a piece as large as the cell's side in the wrong cell. So whoever makes a mesh moves it against
   the grid by these parts of a cell, far below single precision, whose ratios are those of no lattice (offGrid), when all else that
   it reads the positions for is done. */
constexpr double GENERIC[3] = { 1.0e-9, 1.6180339887e-9, 2.4142135624e-9 };

// The tetrahedra: four vertex indices each, positively oriented in Lagrangian space
struct Mesh
{
    std::vector<double> x;        // 3 per vertex: its position in grid cells from the grid's origin (not wrapped)
    std::vector<float> v;         // 3 per vertex: its velocity
    std::vector<float> q;         // 3 per vertex: its Lagrangian position from the mesh's corner, in mean particle spacings
    std::vector<uint32_t> tet;    // 4 per tetrahedron
    std::vector<double> mass;     // 1 per tetrahedron
    std::vector<uint16_t> bits;   // 1 per tetrahedron: its caustic bits (empty: none asked for)
    std::vector<double> rho;      // 1 per vertex: the density there, linear in between (LinearDeposit; then no 'mass')
    std::vector<float> more;      // 'values' per vertex: whatever else is linear in between
    size_t values = 0;
    size_t tets() const { return tet.size() / 4; }
    // up to three of these, from 'first' on, as a velocity
    void asVelocity(size_t const first, size_t const lanes, std::vector<float> &to) const
    {
        to.assign( x.size(), 0.f );
        for (size_t i = 0; i < x.size() / 3; ++i) for (size_t d = 0; d < lanes; ++d) to[3 * i + d] = more[i * values + first + d];
    }
    void offGrid() { for (size_t i = 0; i < x.size(); ++i) x[i] += GENERIC[i % 3]; }
};

struct Grid
{
    long n[3];          // the whole grid
    long origin[3];     // the pass's sub-box: its first cell (it may wrap a periodic axis) ...
    long dims[3];       // ... and its cells
    bool periodic = true;
    double spacing;     // the grid's cells per mean particle spacing (the size of the blocks)
    double mean = 0.;   // the mass per cell at the mean density
};

// A sum's words: value times 'scale' to the nearest integer, or (Target's momentum, momentumWeight, second, faceDensity and faceMomentum) to 2^-16 of one:
// 'low', where it is not null, holds the 16 bits below each word. Null: not summed
struct Words
{
    int64_t *w = nullptr;
    double scale = 0.;
    uint16_t *low = nullptr;
};

/* What the pass sums (cells in the sub-box's order, z fastest). The mass in the input's unit; every volume and area in CELL
   units, so 'scale' carries the cell's size too. */
struct Target
{
    Words mass, volume, weight;          // 1 word per cell each (weight: the volume again, the velocity's divisor)
    Words velocity;                      // 3: volume integral
    Words faceVelocity[3];               // the plane below the cell on axis a: words 9 c + 3 a .. + 2
    Words faceArea[3];                   // ... 3 c + a
    Words faceFlux[3];                   // ... 3 c + a: density (mass per cell) x normal velocity
    Words openFaces[3];                  // the open faces' share of the streams' own gradient (mesh_faces.h, OpenFace), along axis
                                         // a: words 9 c + 3 i + a, i the velocity's component. Wants the faces' velocity too
    Words openTrace[3];                  // ... in place of these (StackDeposit): 1 word per cell, its trace, each axis with a scale of its own
    // the sums weighted by the density, that is by mass (mesh_faces.h, Weighted)
    Words momentum;                      // 3: mass times velocity
    Words momentumWeight;                // 1: the mass again, the divisor of these
    Words second;                        // 6: mass times velocity times velocity (xx, xy, xz, yy, yz, zz)
    Words faceDensity[3];                // the plane below the cell on axis a: words 3 c + a: the density (mass per cell)
    Words faceMomentum[3];               // ... words 9 c + 3 a .. + 2: density times velocity
    uint16_t *bits = nullptr;            // the caustic bits of the tetrahedra that overlap the cell with positive volume
    unsigned char *flipped = nullptr;    // 1 where a tetrahedron with 'flippedBit' does
    uint16_t flippedBit = 0;
    int *covered = nullptr;              // 1 where any does
    bool scalars = false;                // (StackDeposit) the velocity's sums are those of the mesh's three further values, and there are no others
};

struct Report
{
    size_t blocks = 0, faces = 0, open = 0, edges = 0, steep = 0;   // faces cut (on a fold or a block's boundary; cut to polygons)
    size_t inside = 0;                                               // tetrahedra summed whole, in one cell (LinearDeposit)
    size_t whole = 0, pieces = 0;                                    // ... their density-weighted sums alone: in one cell; cut to pieces
    int threads = 1;
    double threadSec = 0., gatherSec = 0., cutSec = 0., flushSec = 0.;
};

/* Deposits the mesh. 'far' receives the tetrahedra left out because their box alone is too large for a block's scratch (the caller
   deposits them its own way: their neighbours' faces were cut as the boundary they then are). */
Report run(Mesh const &mesh, Grid const &grid, Target const &target, int maxThreads, bool grow, std::vector<uint32_t> &far);

/* A STACK of the grid's planes along one axis, made plane by plane (dtfe/ps_plane_sweep.cc): of the grid only 'held' planes are in
   memory, plane k at k mod held, and a block of tetrahedra is deposited once, when all its planes are there. The density, the
   volumes, the caustic bits and, where the target has room for them, the velocity and the sums over the cells' lower faces (the
   velocity, the area, the mass flux, the open faces' share); the words are the caller's, who reads and clears a plane once no block
   that reaches it is left. */

struct SweepBlock
{
    size_t at;                    // its tetrahedra: at .. at + n - 1
    uint32_t n;
    long first[3], cells[3];      // its box, in cells of the unwrapped grid
};
// Halves, in place, the tetrahedra that reach over more than 'tall' planes along 'axis' or whose box is too large for a block: the
// same linear field on both halves, half the mass each. 'wanted': whether any of a box's cells are (those of a window). Of a
// tetrahedron to be halved the parts without one are left out: in a deep zoom it spans thousands of cells a side, the window a few.
// 'weighted': for the sums weighted by the density too, whose blocks are smaller. 'most': the cells of a box that is not too large (0: by the
// sums). 'part' (of a mesh without masses): only the cells 0 .. part - 1 along each axis are wanted. A large box most of whose cells are not
// counts as too large as well, and an edge that reaches far beyond the part is cut there, not halved
void halveTall(Mesh &mesh, int axis, long tall, std::function<bool(SweepBlock const &)> const &wanted = nullptr, bool weighted = false, size_t most = 0,
               long const *part = nullptr);

// The mesh in blocks of at most 'tall' planes, its tetrahedra put in their order; 'faces', 'weighted': of the size that the sums over
// faces, and those weighted by the density, take
void sweepBlocks(Mesh &mesh, Grid const &grid, int axis, long tall, std::vector<SweepBlock> &blocks, bool faces = false, bool weighted = false);

// The bytes of a thread's blocks for these sums (Target: the velocity; over the cells' faces, 'open' with their open ones; the momentum, the second
// moments and the density-weighted sums over the faces) on a grid of 'spacing' cells per mean particle spacing; or, 'most', of a block of so many cells
double blockBytes(double spacing, bool velocity, bool faces, bool open, bool momentum, bool second, bool faceMomentum, size_t most = 0);
// The most cells of a block of several tetrahedra for these sums: with halveTall's 'most' the same, of any block
size_t blockCells(bool velocity, bool faces, bool second);

class StackDeposit
{
public:
    // 'grid': its origin and dims are the sub-box, 'held' planes along the axis. The sweep makes the planes lo .. hi - 1. 'most': the cells of the
    // largest block, whose room each thread's then has at one place from the start (0: not known)
    StackDeposit(Grid const &grid, Target const &target, int axis, long held, long lo, long hi, int threads, size_t most = 0);
    ~StackDeposit();
    // one block, by thread 'thread'; its planes moved by 'shift' (whole periods). What lies outside the sweep's planes is left out
    void block(int thread, Mesh const &mesh, SweepBlock const &b, long shift);
    bool full() const;            // a sum has come near the end of its word: its planes are wrong
    Report report() const;
private:
    struct Impl;
    std::unique_ptr<Impl> I;
};

/* STANDARD DTFE's sums (std_sweep.cc): the tetrahedra fill space once, and the density at their vertices is linear in between, as
   the velocity is. A cell's words, one after the other: the density's volume integral; the velocity's, three ('velocity': words 1 ..);
   over the lower face on axis a the velocity's, three each ('faces': words 4 + 3 a ..), and the density's ('densityFaces' + a); and the
   volume integral of the density times the velocity, three ('momentum' ..).
   All volumes and areas in cell units. Of the mesh's further values up to three go in a pass of their own, in the velocity's place. */
struct Part
{
    size_t first, lanes;                 // these of Mesh::more
    size_t word;                         // their integrals' words, then those over the faces, 'lanes' an axis
    bool faces;
    double scale;
};
struct Planes
{
    int fields = 13;                     // words per cell
    bool velocity = true, faces = true;  // (faces: with the velocity)
    int densityFaces = 0, momentum = 0;  // (0: not summed)
    long n[3];                           // the grid
    bool periodic = true;                // (along y and z; not: what lies outside goes nowhere)
    std::vector<int64_t*> at;            // the planes x = 0 .. of the unwrapped grid (n[0] and on: images of 0 ..); null: not made
    double densityScale, velocityScale;  // what a word counts: value times scale
    double faceScale, momentumScale;     // ... of the density's over a face
    std::vector<Part> parts;
};

class LinearDeposit
{
public:
    LinearDeposit(Planes const &planes, int threads);
    ~LinearDeposit();
    // the mesh's tetrahedra (x, v, rho, tet), by thread 'thread'; the planes they reach from 'lowest' on must have been made, and
    // none below is touched
    void mesh(int thread, Mesh &mesh, long lowest);
    Report report() const;
private:
    struct Impl;
    std::unique_ptr<Impl> I;
};

} // namespace meshDeposit

#endif
