/* The start-up memory of '--scratch-dir' on macOS, where a full grid on a scratch file is plain memory until its zeros are written
   (src/scratch_alloc.h ZeroFillScope; SCRATCH_ZERO_FILL_ANYWHERE has the same here): Quantities::reserveMemory must size such grids one
   after the other, since the memory plans count the largest one only. Built and run by tests/ps_scratch_check.sh:
     scratch_fill_check FOLDER */

#define SCRATCH_ZERO_FILL_ANYWHERE
#include "../src/scratch_alloc.cc"
#include "../src/quantities.cc"
#include "../src/web_fields.cc"

#include <cstdio>

std::atomic<int> dtfePartitionsInFlight( 0 ), dtfeTriangulationConcurrency( 0 ), dtfeTriangulationsRemaining( 0 );

int main(int argc, char **argv)
{
    if ( argc != 2 ) return 2;
    size_t side[NO_DIM], cells = 1;
    for (int d = 0; d < NO_DIM; ++d) { side[d] = NO_DIM == 3 ? 128 : 1448; cells *= side[d]; }
    Field f;
    f.density = f.velocity = f.velocity_gradient = f.velocity_divergence = f.velocity_shear = f.velocity_vorticity = true;
    ScratchAlloc::scratchArm( argv[1], cells * sizeof(Real) );
    Quantities q;
    q.reserveMemory( side, f );
    long const moved = ScratchAlloc::scratchZeroFillMoves();
    double const most = double( ScratchAlloc::scratchZeroFillPeak() ), largest = double( cells ) * sizeof(Real) * noGradComp;
    bool zero = q.density.size() == cells and q.velocity_gradient.size() == cells;
    for (Real const x : q.density) zero = zero and x == Real( 0. );
    std::printf( "%ld grids on files, in memory at one time at most %.2f of the largest one's bytes%s\n", moved, most / largest,
                 zero ? "" : "; a grid is not all zeros" );
    return not ( moved >= 6 and most >= largest and most < 1.01 * largest and zero );
}
