/* Derived velocity fields (web_fields.cc): the velocity divergence, shear and vorticity from the stored velocity
   gradient, and postProcessWebFields, which runs them after the interpolation (called by both DTFE() overloads in
   DTFE.cpp). */

#ifndef DTFE_WEB_FIELDS_HEADER
#define DTFE_WEB_FIELDS_HEADER

#include "define.h"
#include "user_options.h"
#include "quantities.h"
void computeDivergenceShearVorticity(Field &fields,
                                     int const verboseLevel,
                                     Quantities *quantities);

// The traceless symmetric and the antisymmetric part of a stored velocity gradient ([j*NO_DIM+i] = dv_j/dx_i): the
// shear and vorticity grids, and PS-DTFE's regular-part twins of them (Quantities::psStreamsTwinsCell)
Real velocityDivergence(Pvector<Real,noGradComp> &velGrad);
Pvector<Real,noShearComp> velocityShear(Pvector<Real,noGradComp> &velGrad);
Pvector<Real,noVortComp> velocityVorticity(Pvector<Real,noGradComp> &velGrad);

void postProcessWebFields(User_options &userOptions,
                          Quantities *uQuantities,
                          Quantities *aQuantities);

#endif
