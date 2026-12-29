/* The interpolation methods, what else DTFE.cpp calls of triangulation.cpp, and the random sampling functions (defined in
   their .cc files). */

#ifndef INTERPOLATIONS_HEADER
#define INTERPOLATIONS_HEADER

#include <vector>
#include "define.h"
#include "particle_data.h"
#include "quantities.h"
#include "user_options.h"

// DTFE and PS-DTFE: builds the Delaunay triangulation and interpolates the fields onto the grid (triangulation.cpp)
void DTFE_interpolation(std::vector<Particle_data> *particles,
                        std::vector<Sample_point> &samples,
                        User_options &userOptions,
                        Quantities *uQuantities,
                        Quantities *aQuantities);
// the TBB allocator's kept tessellation blocks back to the system
void dtfeReleaseTessellationMemory();
#ifdef PHASE_SPACE
// the Lagrangian volume of the tetrahedra a run keeps; frees the particles
double psKeptLagrangianVolume(std::vector<Particle_data> *particles, User_options &userOptions);
#else
// the velocity-space DTFE density g_i of the approximate phase-space density (--approx-phase-space-density)
void computeVelocitySpaceDensity(std::vector<Particle_data> &particles, User_options &userOptions);
#endif

// NGP (Nearest Grid Point) interpolation
void NGP_interpolation(std::vector<Particle_data> *particles,
                       std::vector<Sample_point> &samples,
                       User_options &userOptions,
                       Quantities *q);

// CIC (Cloud In Cell) interpolation
void CIC_interpolation(std::vector<Particle_data> *particles,
                       std::vector<Sample_point> &samples,
                       User_options &userOptions,
                       Quantities *q);

// TSC (Triangular Shaped Cloud) interpolation
void TSC_interpolation(std::vector<Particle_data> *particles,
                       std::vector<Sample_point> &samples,
                       User_options &userOptions,
                       Quantities *q);

// PCS (Piecewise Cubic Spline) interpolation
void PCS_interpolation(std::vector<Particle_data> *particles,
                       std::vector<Sample_point> &samples,
                       User_options &userOptions,
                       Quantities *q);

// SPH (Smoothed Particle Hydrodynamics) interpolation
void SPH_interpolation(std::vector<Particle_data> *particles,
                       std::vector<Sample_point> &samples,
                       User_options &userOptions,
                       Quantities *q);

// Random subsample of the input particles (fraction from User_options::randomSample).
void randomSample(std::vector<Particle_data> particles,
                  std::vector<Particle_data> *subSample,
                  User_options userOptions);

// Poisson (uniform-random) particle field in a unit box.
void randomParticles(std::vector<Particle_data> *particles,
                     User_options *userOptions);


#endif
