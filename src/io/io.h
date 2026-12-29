#ifndef IO_HEADER
#define IO_HEADER

/* Public interface of the I/O layer: top-level routines to read the input particles and to write
the computed fields. */

#include <vector>
#include <string>
#include "../define.h"
#include "../particle_data.h"
#include "../quantities.h"
#include "../user_options.h"
void readInputData(std::vector<Particle_data> *p,
                   std::vector<Sample_point> *samplingCoordinates,
                   User_options *userOptions);

// '--auto-tune-plan': the box and the particle count (psPresetN) from an HDF5 snapshot's header, no particle read.
void planInputHeader(User_options *userOptions);

// A '--ps-elements ... --ps-lattice-ids' run of PS-DTFE: the snapshot read straight onto the lattice's sites
// (io/lattice_sites.cc). False: nothing done, readInputData takes the run.
bool readLatticeSites(User_options *userOptions);

// A '--ps-elements smooth' run: the smooth sheet through the snapshot's particles, on the sites of a lattice
// (io/smooth_sites.cc). False: not such a run.
bool readSmoothSites(User_options *userOptions);

// Writes the requested unaveraged and volume-averaged fields to the output file(s).
void writeOutputData(Quantities &uQuantities,
                     Quantities &aQuantities,
                     User_options const &userOptions);

// '<output>.extent.json' beside grids that are not known to be the whole periodic box ('--grid-window', '--region',
// '--partition-index', a box given with '--box'): the box that they cover and the window of it, for 'lamina'
// (src/analysis/grids/fieldset.h grid_extent), which else takes the snapshot's box. dropExtent: a run of the whole box deletes an
// earlier run's.
bool writesExtent(User_options const &userOptions);
void writeExtent(User_options const &userOptions);
void dropExtent(User_options const &userOptions);

#endif
