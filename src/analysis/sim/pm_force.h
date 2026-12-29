// The particle-mesh force of a lattice twin (twin_pm.cc) on one mesh, slab by slab: F = -grad lap^-1 delta of the
// cloud-in-cell density, put on the particles' momenta as it is made.
//
// One in-place mesh holds everything, and each force takes one deposit and 12 passes of one-dimensional transforms (4 whole
// transforms' worth; two meshes took as many, one mesh 6 and three deposits):
//   deposit; z and y transforms of each plane; along x: forward, 1 / k^2, back: phi(x; ky, kz)
//   a few planes at a time: F_y + i F_z in one complex transform of the plane, interpolated to the particles there
//   along x: forward, i kx, back; y and z transforms of each plane, in place: F_x, interpolated to the particles
// The particles stay in lattice order; the planes that each run of lattice neighbours reaches tell which particles are near a
// block of planes. The deposit goes block by block, each by one thread and in lattice order, so its sums, and the whole
// force, do not depend on the number of threads.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "../base/batch_fft.h"

namespace lamina {

class PmForce {
public:
    // n^3 particles, mesh^3 cells (mesh a multiple of n), a box of side 'box'; threads: OpenMP's
    PmForce(int n, int mesh, double box);
    ~PmForce();
    PmForce(const PmForce&) = delete;
    PmForce& operator=(const PmForce&) = delete;

    // p += (ka + kb) F at the sites displaced by s (3 floats a particle, both), with the mesh moved by off (cells).
    // lattice_modes: only the modes inside the particle lattice's Nyquist cube (and only their transforms).
    // later: p += ka F alone, and p + kb F goes here (3 floats a particle), the values of a second kick(s, p, off, kb, 0)
    void kick(const float* s, float* p, const double off[3], float ka, float kb, bool lattice_modes, float* later = nullptr);

    double t_deposit = 0., t_fft = 0., t_interpolate = 0.;   // seconds spent
    // bytes beside the particles: the mesh, the planes of F_y and F_z, the runs' planes
    static double bytes(double n3, int mesh, int threads);

private:
    struct Impl;
    std::unique_ptr<Impl> d;
};

}  // namespace lamina
