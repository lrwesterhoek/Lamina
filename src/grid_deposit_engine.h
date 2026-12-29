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

#ifndef GRID_DEPOSIT_ENGINE_H
#define GRID_DEPOSIT_ENGINE_H

/* Shared regular-grid mass-assignment engine for the CIC / TSC / PCS methods. Each method supplies a kernel policy:
   STENCIL (cells per dimension), PAD_CELLS (kernel reach, sets the outer selection box), CELL_OFFSET, name() and
   interiorWeights(). At the grid's edge the same stencil is clipped to it.
   The loop nesting and accumulation order are part of the contract: they decide the outputs' last bits. */

#include <vector>
#include <string>
#include <cmath>

#include "define.h"
#include "particle_data.h"
#include "quantities.h"
#include "box.h"
#include "user_options.h"
#include "message.h"
#include "elapsed_time.h"


// Scatters each particle's mass and momentum via the kernel, then divides momentum by cell
// mass for velocity and normalizes density to the background mean.
template <typename Kernel>
void gridDeposit_regular_grid(std::vector<Particle_data> &particles,
                              User_options &userOptions,
                              Quantities *q)
{
    int const S = Kernel::STENCIL;

    size_t const *nGrid = &(userOptions.gridSize[0]);
    MESSAGE::Message message( userOptions.verboseLevel );
    message << "\nInterpolating the fields to the grid using the " << Kernel::name() << " method. The interpolation takes place inside the box of coordinates " << userOptions.region.print()
            << " on a " << MESSAGE::printElements( nGrid, NO_DIM, "*" ) << " grid ... " << MESSAGE::Flush;
    boost::timer t;
    t.restart();


    size_t reserveSize = 1;
    for (int d=0; d<NO_DIM; ++d) reserveSize *= nGrid[d];
    q->density.assign( reserveSize, Real(0.) );
    if ( userOptions.aField.velocity ) q->velocity.assign( reserveSize, Pvector<Real,noVelComp>::zero() );


    // grid spacing, plus inner/outer boxes selecting particles that contribute to the region
    Box box = userOptions.region,
        outerBox = userOptions.region,
        innerBox = userOptions.region;
    Real dx[NO_DIM], outerPadding[2*NO_DIM], innerPadding[2*NO_DIM];
    for (int i=0; i<NO_DIM; ++i)
    {
        dx[i] = (box[2*i+1]-box[2*i]) / nGrid[i];
        outerPadding[2*i] = Kernel::PAD_CELLS * dx[i];
        outerPadding[2*i+1] = Kernel::PAD_CELLS * dx[i];
    }
    for (int i=0; i<2*NO_DIM; ++i)
        innerPadding[i] = -1.1*outerPadding[i];    // slightly larger than the kernel reach to account for numerical uncertainties
    outerBox.addPadding( outerPadding );  // only particles in this box give contributions in 'userOptions.region'
    innerBox.addPadding( innerPadding );  // the contribution of particles in this box is limited to the region of interest


    auto const scatter = [&](Particle_data &p)
    {
        int cell[NO_DIM][S], count[NO_DIM];     // the cells of the grid that the particle reaches along each axis ...
        Real weight[NO_DIM][S];                 // ... and their weights
        for (int j=0; j<NO_DIM; ++j)
        {
            Real temp = ( p.position(j) - box[2*j] ) / dx[j] - Real(Kernel::CELL_OFFSET);
            int const host = int(std::floor( temp ));
            temp -= host + 0.5;                 // distance of particle from the center of its host cell
            Real all[S];
            Kernel::interiorWeights( temp, all );
            count[j] = 0;
            for (int k=0; k<S; ++k)
                if ( int const c = host - 1 + k; c >= 0 and c < int(nGrid[j]) )
                {
                    cell[j][count[j]] = c;
                    weight[j][count[j]++] = all[k];
                }
            if ( count[j] == 0 ) return;
        }
        for (int ni[NO_DIM] = {}; ni[0] < count[0]; )
        {
            size_t index = 0;
            Real result = p.weight();
            for (int d=0; d<NO_DIM; ++d) { index = index * nGrid[d] + size_t(cell[d][ni[d]]); result *= weight[d][ni[d]]; }
            q->density[index] += result;
            if ( userOptions.aField.velocity ) q->velocity[index] += p.velocity() * result;
            int d = NO_DIM-1;
            for (++ni[d]; d > 0 and ni[d] == count[d]; ++ni[--d]) ni[d] = 0;
        }
    };
    // first the particles whose whole stencil lies in the grid, then those at its edges: the order decides the last digits
    for (Particle_data &p : particles) if ( innerBox.isParticleInBox( p ) ) scatter( p );
    for (Particle_data &p : particles) if ( not innerBox.isParticleInBox( p ) and outerBox.isParticleInBox( p ) ) scatter( p );


    // convert accumulated momentum to velocity by dividing by cell mass
    if ( userOptions.aField.velocity )
    {
        for (size_t i=0; i<reserveSize; ++i)
            if ( q->density[i]!=Real(0.) )
                q->velocity[i] /= q->density[i];
            else
                q->velocity[i] = Pvector<Real,noVelComp>::zero();
    }

    // normalize the density to the average background density
    if ( userOptions.aField.density )
    {
        Real factor = Real( q->density.size() ) / box.volume() / userOptions.averageDensity;
        for (std::vector<Real>::iterator it=q->density.begin(); it!=q->density.end(); ++it)
            (*it) *= factor;
    }
    else
        q->density.clear();

    message << "Done.\n" << MESSAGE::Flush;
    printElapsedTime( &t, &userOptions, std::string(Kernel::name()) + " interpolation" );
}

#endif
