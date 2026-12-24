/* The exact deposit of a BLOCK of a lattice's tetrahedra (dtfe/ps_lattice_run.cc): (cx, cy, cz) sub-cubes of six Kuhn tetrahedra each,
   whose faces and edges are followed through the grid once (mesh_faces.h, the kernel that the Delaunay mesh's deposit has too). What
   meets where is known here without a search: an edge goes from a point to the corner of the cube beyond it, in one of seven directions.

   A block's sums end at its own outside, where a face has a tetrahedron on one side only. So do they around a tetrahedron too thin
   for the faces (det = 0): its neighbours' faces are cut as open ones, and the caller deposits it by itself. */

#ifndef LATTICE_FACES_HEADER
#define LATTICE_FACES_HEADER

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

namespace latticeFaces
{

// the 6 Kuhn tetrahedra of a cube, as corner bit masks (bit d = +1 along axis d)
constexpr int KUHN[6][4] = { { 0, 1, 3, 7 }, { 0, 1, 5, 7 }, { 0, 2, 3, 7 }, { 0, 2, 6, 7 }, { 0, 4, 5, 7 }, { 0, 4, 6, 7 } };

// The points move against the grid by these parts of a cell (mesh_deposit.h's GENERIC, and for its reason; smaller, as the numbers here
// are, counted from the block's own corner). A block's cells have room for it
constexpr double GENERIC[3] = { 1.0e-11, 1.6180339887e-11, 2.4142135624e-11 };

// which sums a block keeps: density and volume; the velocity's too; its gradient's too
enum Sums { SUM_DENSITY, SUM_VELOCITY, SUM_GRADIENT };

struct Point { double x[3], v[3]; int c[3]; };     // position in cells from the block's corner, the velocity, the cell

// where the blocks' cells go, [x][y][z]
struct Slab
{
    double *sums = nullptr, *velocity = nullptr, *gradient = nullptr;   // mass and volume [2], volume x velocity [3], volume x d v_j / d x_i [3 j + i]
    size_t ny = 0, nz = 0;
    double cellVol = 1., dx[3] = { 1., 1., 1. };
    double mean = 1.;                               // the mean mass of a cell
};

// One lock per column of the slab (shared by hash): a column's sums are added under it, so the adds are plain ones
struct ColumnLocks
{
    static constexpr size_t N = size_t( 1 ) << 14;
    std::vector<std::atomic<unsigned char>> flag = std::vector<std::atomic<unsigned char>>( N );
    struct Guard
    {
        std::atomic<unsigned char> &f;
        Guard(ColumnLocks &l, size_t const col) : f( l.flag[( uint64_t( col ) * 0x9E3779B97F4A7C15ull ) >> 50] )
        {
            for (int spins = 0; f.exchange( 1, std::memory_order_acquire ) != 0; )
                while ( f.load( std::memory_order_relaxed ) != 0 )
                    if ( ++spins > 200 ) std::this_thread::yield();
        }
        ~Guard() { f.store( 0, std::memory_order_release ); }
        Guard(Guard const&) = delete;
        Guard& operator=(Guard const&) = delete;
    };
};

// One thread's scratch
class Worker
{
public:
    Worker();
    ~Worker();
    Worker(Worker &&) noexcept;

    /* The block's tetrahedra: np points an axis (pt[i][j][k]), 'mass' each. det: six times each one's signed volume in cells
       ([cube][6], z fastest), 0 for one thinner than a millionth of its length or of a cell, and for those lower than 'thin'
       (in the units of its longest edge, or of a cell). Returns how many are not */
    size_t tetrahedra(Sums what, Point const *pt, int const np[3], double mass, double thin, std::vector<double> &det);

    /* ... into the slab: n cells an axis, place[d][i] = where cell i of axis d lies in the slab (-1: outside). Returns the cells
       added to */
    long long deposit(int const n[3], int const *const place[3], Slab const &slab, ColumnLocks &locks);

private:
    struct Impl;
    std::unique_ptr<Impl> own;
};

} // namespace latticeFaces

#endif
