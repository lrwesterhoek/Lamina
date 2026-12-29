/* What the interpolation units call of each other and that takes the tessellation itself; the functions without it are in
   ../interpolations.h. */

#ifndef TRIANGULATION_HEADER
#define TRIANGULATION_HEADER

#include <string>
#include <vector>
#include "../define.h"
#if NO_DIM==2
    #include "CGAL_include_2D.h"
#elif NO_DIM==3
    #include "CGAL_include_3D.h"
#endif
#include "../particle_data.h"
#include "../quantities.h"
#include "../user_options.h"

// triangulation.cpp: as in ../interpolations.h, but the caller keeps the tessellation
void DTFE_interpolation(std::vector<Particle_data> *p, std::vector<Sample_point> &samples, User_options &userOptions,
                        Quantities *uQuantities, Quantities *aQuantities, DT &dt);
// '--tessellation-cache' load or build of a tessellation plus its vertex densities, the first half of DTFE_interpolation;
// true when it came from the cache. Frees the particles.
bool buildTessellation(std::vector<Particle_data> *p, User_options &userOptions, DT &dt);

// unaveraged_interpolation.cc, averaged_interpolation_1.cc and averaged_interpolation_2.cc
void interpolateGrid(DT &dt, User_options &userOptions, Quantities *quantities);
void interpolateRedshiftCone(DT &dt, User_options &userOptions, Quantities *quantities);
void interpolateUserSampling(DT &dt, std::vector<Sample_point> &samples, User_options &userOptions, Quantities *quantities);
void interpolateGrid_averaged_1(DT &dt, User_options &userOptions, Quantities *quantities);
void interpolateGrid_averaged_2(DT &dt, User_options &userOptions, Quantities *quantities);
void interpolateRedshiftCone_averaged_2(DT &dt, User_options &userOptions, Quantities *quantities);
void interpolateUserSampling_averaged_2(DT &dt, std::vector<Sample_point> &samples, User_options &userOptions, Quantities *quantities);

// ps_point_eval.cc, '--sample-points': one stream per folded tetrahedron in PS-DTFE, the Eulerian DTFE interpolant with
// 0/1 coverage in DTFE
#ifdef PHASE_SPACE
void interpolatePoints_phaseSpace(DT &dt, User_options &userOptions);
#else
void interpolatePoints_standard(DT &dt, User_options &userOptions);
#endif

// ps_serve.cc
[[noreturn]] void psServe(DT &dt, User_options &userOptions);               // '--serve'
bool psOccupancyAfterBuild(DT &dt, User_options &partOpts);                 // partition maps, late window crop

#ifdef PHASE_SPACE
bool psWriteFlatMesh(DT &dt, User_options &opts, std::string &why);         // '--flat-mesh' in a grid run
bool psLoadFlatWindow(DT &dt, User_options const &opts, std::string &why);  // a --grid-window partition from its flat mesh

// ps_interpolation.cc. mayClearDT: this call is the tessellation's last use and dt is internally owned, so the deposit
// may free it right after its last read.
void interpolateGrid_phaseSpace(DT &dt, User_options &userOptions, Quantities *quantities, Field &field, int nSub,
                                bool mayClearDT = false);
#endif

#endif
