/* THE PARTICLES OF A STANDARD DTFE SWEEP ON DISK ('--particle-store'), where a list of them would pass the memory budget: 33 bytes each, 60 GB
   for TNG300-2's 1250^3. The sweep (dtfe/std_sweep_run.cc) works on a few layers of the box at a time, so a few per cent of that will do.

   OPEN (main(), in place of the general reader; io/std_particle_store.cc). One pass over the snapshot: a block of rows at a time is sorted by
   groups of layers along x and written, 12 to 28 bytes a particle, while the particles of every cell are counted.
   READ (the sweep). A group's particles, in the snapshot's order: a piece from each block. The sweep then sorts them by cells, so each cell
   holds what it holds in a run with the list in memory, in the same order, and the grids are byte-identical.

   The file is unlinked as it is made: any exit gives the space back.

   A PART OF THE BOX ('--region'). The sweep needs the particles in it and near it alone (stdSweep::near). A first pass reads the positions and
   counts the cells' particles, which tells how near; a second one reads, of the rows of the snapshot among which such particles are, the
   positions and the velocities, and keeps the particles that are: in memory, or on disk as above. */

#ifndef STD_PARTICLE_STORE_HEADER
#define STD_PARTICLE_STORE_HEADER

#include "define.h"

#if !defined(PHASE_SPACE) && NO_DIM==3

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "CGAL_triangulation/std_sweep.h"
#include "particle_passes.h"

struct User_options;

class StdParticleStore : public stdSweep::Source
{
public:
    ParticleFacts facts;                   // what the setup takes from the list
    bool velocities = false, weights = false;
    float weight = 1.f;                    // every particle's (without 'weights')
    // a record: the position, the velocity, the weight, in floats
    size_t record() const { return sizeof(float) * ( 3 + ( velocities ? 3 : 0 ) + ( weights ? 1 : 0 ) ); }

    void read(size_t group, char *records) const override;
    ~StdParticleStore() override;

    size_t kept = 0;                             // the particles in it: of a part of the box fewer than facts.n
    bool inMemory = false;                       // ... 'held' has them, and there is no file
    std::vector<char> held;

    std::string dir;
    int fd = -1;
    std::vector<std::vector<uint64_t>> pieces;   // [block]: where each group's begins in the file, and the block's end
};

// Opens the store for the run 'userOptions' asks for: '--particle-store DIR' always (a disk without the room ends the run), 'auto' when the
// particles in memory would pass the memory budget, or leave so little of it that fewer threads could work. True: the options hold the box,
// the mean density, the count (psPresetN) and the store. False: nothing was changed, and the general reader takes the run.
bool stdOpenParticleStore(User_options *userOptions);

// The box, and the part of it that the grid is of, for the sweep
void stdSweepBox(User_options const &userOptions, stdSweep::Input &in);

// The predicted peak of a sweep of N particles, of which it takes 'kept', in memory and with records of 'record' bytes on disk, how many times as
// fast it goes with the room that the disk leaves (more threads, more planes that may wait), what a partitioned run takes, and
// the budget (dtfe/std_sweep_run.cc). False: the box is none for a sweep
struct StdMemoryPlan { double inMemory = 0., onDisk = 0., gain = 0., partitions = 0., budget = 0.; };
bool stdMemoryPlan(User_options const &userOptions, size_t N, size_t record, size_t kept, StdMemoryPlan &plan);

#endif
#endif
