/* The SMOOTH SHEET of a PS-DTFE run ('--ps-elements smooth'): the dark-matter sheet between the particles.

   Every particle says where its starting position went and how fast it moves. The straight tetrahedra of the Delaunay
   tessellation join these values linearly, so a run with few particles shows each one as a polygon of constant density. Here
   the displacement and the velocity are the smoothest fields through the particles' values: the most probable ones given the
   values, for a random field with the power spectrum (k^2 + k0^2)^-3 (kriging), k0 = 0.3 of the particles' Nyquist wave
   number. Nothing is averaged over a length: at the particles the fields keep the particles' own values, up to a noise
   allowance (kNoise, a share of the prior's variance), and between them they add no structure the particles do not show. Where
   neighbours move together the allowance is nothing to speak of; in a halo, whose particles go their own ways, the fields miss
   the displacements by some 5 to 15 per cent of the scatter among neighbours and the velocities by some 20 to 30.
   They are read off on a lattice of starting positions, which the engine for curved cells takes (dtfe/ps_lattice_run.cc).

   The fields are cubic B-splines on a mesh of two nodes a particle spacing. For the values f at the starting positions q
   the particles' weights x solve

       ( S P S^T + noise ) x = ( f - trend ) / amplitude,

   S^T the spreading onto the mesh, P the prior's convolution (Fourier transforms), S the reading off at the particles. The
   trend is f smoothed over one spacing and the amplitude its local scatter about that, smoothed over 0.6: without them the
   scatter of a halo's particles rings into the void beside it. Conjugate gradients solve it in some 12 rounds, with the
   sparse inverse factor of the kernel from each particle's 20 nearest neighbours of lower rank (a random order; Vecchia's
   approximation) as the preconditioner.

   A large box goes block by block, each with a border of particles around it (kPad spacings, beyond which the kernel no
   longer reaches: 2e-3 spacings rms against the box in one piece); neighbours blend over kBlend spacings to either side.

   Only the number of particles sets the blocks and the mesh, never the machine: the same fields on every one. */

#ifndef DTFE_SMOOTH_SHEET_H
#define DTFE_SMOOTH_SHEET_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace smoothSheet {

struct Particles
{
    std::vector<uint32_t> q;      // [N][3] the starting position: the fraction of the (cubic) box, times 2^32
    std::vector<float>    disp;   // [N][3] the displacement from it (any unit)
    std::vector<float>    vel;    // [N][3] the velocity (any unit)
    size_t size() const { return q.size() / 3; }
};

// how a box of N particles is cut and what that takes
struct Plan
{
    double spacings = 0.;     // particle spacings along the box
    long   mesh = 0;          // mesh nodes along the box
    long   blocks = 1;        // blocks an axis
    long   blockMesh = 0;     // mesh nodes along a block, its border with it
    double blockBytes = 0.;   // the most memory a block takes, beside the particles and the lattice
};
Plan plan(size_t N);

// the lattice sites an axis for 'perSpacing' of them a particle spacing: even (the curved cells span two spacings of it)
size_t sitesPerAxis(size_t N, double perSpacing);

struct Report
{
    int    rounds = 0;        // the most rounds a field took
    double residual = 0.;     // the largest relative residual left
    bool   converged = true;
};

// The fields at the sites of an n^3 lattice, site (i, j, k) = entry (i n + j) n + k at the starting position (i, j, k) / n of the
// box, in the units of the particles' values. 'done' hears of every finished step (of how many), from the calling thread.
Report solve(Particles const &p, size_t n, std::vector<float> &disp, std::vector<float> &vel,
             std::function<void(int, int)> const &done);

} // namespace smoothSheet

#endif
