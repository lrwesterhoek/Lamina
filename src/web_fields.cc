/*
 *  Copyright (c) 2011       Marius Cautun
 *
 *                           Kapteyn Astronomical Institute
 *                           University of Groningen, the Netherlands
 *
 *  Copyright (c) 2026       Luuk Westerhoek
 *
 *                           Kapteyn Astronomical Institute
 *                           University of Groningen, the Netherlands
 *
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program.  If not, see <http://www.gnu.org/licenses/>.
 *
 */

/* The velocity divergence, shear and vorticity derived from the stored velocity gradient after the interpolation
   (postProcessWebFields, called by both DTFE() overloads in DTFE.cpp). */

#include <vector>
#include <chrono>

#include "define.h"
#include "user_options.h"
#include "quantities.h"
#include "message.h"
#include "web_fields.h"


using namespace std;


// Post-processing shared by both DTFE() overloads: derive the velocity divergence, shear and vorticity for the
// unaveraged and averaged quantities.
void postProcessWebFields(User_options &userOptions,
                          Quantities *uQuantities,
                          Quantities *aQuantities)
{
    auto const start = std::chrono::steady_clock::now();
    bool const any = ( not uQuantities->velocity_gradient.empty() and userOptions.uField.selectedVelocityDerivatives() )
                     or ( not aQuantities->velocity_gradient.empty() and userOptions.aField.selectedVelocityDerivatives() );
    computeDivergenceShearVorticity( userOptions.uField, userOptions.verboseLevel, uQuantities );
    computeDivergenceShearVorticity( userOptions.aField, userOptions.verboseLevel, aQuantities );
    if ( any )
    {
        MESSAGE::Message message( userOptions.verboseLevel );
        message << "  >>> Time: " << std::chrono::duration<double>( std::chrono::steady_clock::now() - start ).count()
                << " sec. (velocity divergence, shear and vorticity from the gradient)\n" << MESSAGE::Flush;
    }
}


// Computes the velocity divergence from the velocity gradient.
Real velocityDivergence(Pvector<Real,noGradComp> &velGrad)
{
    Real div = 0.;
    for (int d=0; d<NO_DIM; ++d)
        div += velGrad[d*NO_DIM+d];
    return div;
}

// Computes the (traceless symmetric) velocity shear from the velocity gradient.
Pvector<Real,noShearComp> velocityShear(Pvector<Real,noGradComp> &velGrad)
{
    Pvector<Real,noShearComp> temp;
    size_t index = 0;
    for (int i=0; i<NO_DIM-1; ++i)
        for (int j=i; j<NO_DIM; ++j)
            temp[index++] = (velGrad[i*NO_DIM+j] + velGrad[j*NO_DIM+i]) / 2.;

    // remove the trace (the divergence) so only the shear remains; the shear tensor is traceless by definition
    Real trace = velGrad[(NO_DIM-1)*NO_DIM+(NO_DIM-1)];
    for (int d=0; d<NO_DIM-1; ++d)
        trace += temp[d*NO_DIM - d*(d-1)/2];
    trace /= NO_DIM;
    for (int d=0; d<NO_DIM-1; ++d)
        temp[d*NO_DIM - d*(d-1)/2] -= trace;
    return temp;
}

// Computes the velocity vorticity from the velocity gradient.
Pvector<Real,noVortComp> velocityVorticity(Pvector<Real,noGradComp> &velGrad)
{
    Pvector<Real,noVortComp> temp;
    size_t index = 0;
    for (int i=0; i<NO_DIM; ++i)
        for (int j=i+1; j<NO_DIM; ++j)
            temp[index++] = (velGrad[i*NO_DIM+j] - velGrad[j*NO_DIM+i]) / 2.;
    return temp;
}



// Fills the velocity divergence/shear/vorticity vectors requested in 'fields' from the stored gradient.
void computeDivergenceShearVorticity(Field &fields,
                                     int const verboseLevel,
                                     Quantities *q)
{
    if ( q->velocity_gradient.empty() ) return;

    // every cell on its own (the same arithmetic as one after another), in parallel, into arrays sized first
    std::vector< Pvector<Real,noGradComp> > &grad = q->velocity_gradient;
    size_t const N = grad.size();
    if ( fields.velocity_divergence )
    {
        q->velocity_divergence.assign( N, Real(0.) );
#ifdef OPEN_MP
        #pragma omp parallel for
#endif
        for (size_t i = 0; i < N; ++i) q->velocity_divergence[i] = velocityDivergence( grad[i] );
    }

    if ( fields.velocity_shear )
    {
        q->velocity_shear.assign( N, Pvector<Real,noShearComp>::zero() );
#ifdef OPEN_MP
        #pragma omp parallel for
#endif
        for (size_t i = 0; i < N; ++i) q->velocity_shear[i] = velocityShear( grad[i] );
    }

    if ( fields.velocity_vorticity )
    {
        q->velocity_vorticity.assign( N, Pvector<Real,noVortComp>::zero() );
#ifdef OPEN_MP
        #pragma omp parallel for
#endif
        for (size_t i = 0; i < N; ++i) q->velocity_vorticity[i] = velocityVorticity( grad[i] );
    }

    
    // free the gradient unless it is an output itself; swap-with-empty because clear() keeps the capacity resident
    if ( not fields.velocity_gradient )
        std::vector< Pvector<Real,noGradComp> >().swap( q->velocity_gradient );
}
