/* The PARTICLE STORE: a partitioned PS-DTFE run whose particle list does not fit in memory keeps it on disk
   ('--particle-store'). A run needs its particles one partition's share at a time, yet the list of all of them, 72 bytes
   each, stays in memory until the last partition is selected: 54 GB for TNG100-2's 910^3, 141 GB for TNG300-2's 1250^3.
   With the store no list is ever made:

   OPEN (main(), in place of the general reader; io/particle_store.cc). One pass over the snapshot gives what the setup
   takes from the list: the count, the mean density, the extent of the initial positions, and a sample of the particles for
   the planner's and the ETA's estimates. Where the initial positions come from an IC file, its table by ParticleID (12
   bytes a particle) stays in memory until BEGIN is done, if the memory budget holds it beside the full grids. Else it is
   there for this pass only, before any grid is allocated, and each particle's own go to a file in the snapshot's order.
   BEGIN (psPartitionedRun, once the split and the partitions to compute are known). The snapshot is read again and every
   particle written to the partitions whose padded box selects it, 52 bytes a copy, a block of rows at a time and each block
   sorted by partition. When the disk does not hold all partitions at once they are written in rounds: the next partitions'
   particles over the ones before, once these have been loaded (and the first round writes the file of initial positions
   for the others, where a table was kept). The disk is shared: the store leaves the '--scratch-dir'
   grids their unwritten pages and, where it can, the checkpoint its place, and takes its own room before it writes.
   LOAD (one partition's 'prepare'). Its originals, in the snapshot's order, as the general reader would have them; the
   selection with periodic images then runs on them as it does on the whole list. Same particles in the same order, so the
   grids are byte-identical to an in-memory run's.

   The files are unlinked as they are made: any exit gives the space back. */

#ifndef PS_PARTICLE_STORE_HEADER
#define PS_PARTICLE_STORE_HEADER

#include "define.h"

#ifdef PHASE_SPACE

#include <memory>
#include <string>
#include <vector>

#include "box.h"
#include "io/store_files.h"
#include "particle_data.h"
#include "ps_start_marks.h"

struct User_options;

// The bounding box of the initial positions from their smallest and largest values: a margin of 1e-6 of its width, so
// that the particles on its faces are strictly inside (computeLagrangianBoundingBox, dtfe/ps_partition_plan.cc).
inline void psLagrangianBoxMargin(Box &lagBox)
{
    for (int d=0; d<NO_DIM; ++d)
    {
        Real const eps = (lagBox[2*d+1] - lagBox[2*d]) * Real(1.e-6);
        lagBox[2*d]   -= eps;
        lagBox[2*d+1] += eps;
    }
}

class PSParticleStore
{
public:
    size_t N = 0;                          // the particles of the snapshot
    double totalMass = 0.;                 // their mass, summed in the snapshot's order
    Real   lagExtent[2*NO_DIM] = {};       // the smallest and largest initial position per axis (xMin, xMax, yMin, ...)
    bool   anyID = false;                  // one of the IDs is not 0
    bool   numbered = false;               // load() gives IDs 1 .. N in the snapshot's order (set before begin(); all are 0)
    std::vector<Particle_data> sample;     // one particle, as the general reader gives it, of every 'sampleStep'
    size_t sampleStep = 1;
    std::string refusal;                   // what the disk said to a write 'begin' gave up on, or 'capped' (none: "")
    bool   capped = false;                 // ... it gave up on LAMINA_PARTICLE_STORE_GB, not on the disk
    // the particles over a coarse grid of their initial positions (modulo the box, z fastest): how many a cell has, and the least and the
    // most they come to beside it along each axis (empty: not measured; y and z are for a '--grid-window' and a '--ps-stack'). What a sweep of the box
    // asks before it has any of them (dtfe/ps_plane_sweep.cc)
    static constexpr int COARSE = 128;
    std::vector<uint32_t> coarseCount;
    std::vector<float> coarseLow[NO_DIM], coarseHigh[NO_DIM];
    double coarseBytes() const
    {
        double sum = 4. * double( coarseCount.size() );
        for (int d = 0; d < NO_DIM; ++d) sum += 4. * double( coarseLow[d].size() + coarseHigh[d].size() );
        return sum;
    }
    void forgetCoarse()
    {
        std::vector<uint32_t>().swap( coarseCount );
        for (int d = 0; d < NO_DIM; ++d) { std::vector<float>().swap( coarseLow[d] ); std::vector<float>().swap( coarseHigh[d] ); }
    }
    PSStartMarks marks;                    // ... and which cells of a far finer grid hold one
    double fastest = 0.;                   // the largest velocity component of all ('begin')
    std::string bad;                       // ... and what is wrong with the first particle whose velocity or mass cannot be used (ParticleFault; "": none)
    double openPeak = 0.;                  // the memory the pass took: the table of initial positions, the sample, two blocks
    double tableBytes = 0.;                // ... and what of it stays until 'begin' has written the first round: the table

    using Claim = particlestore::Claim;    // (io/store_files.h)

    // The split's geometry: 'lo' and 'hi' [axis][slab], the padded box of each slab of partitions (partition = the slabs'
    // indices in C order), and the box lengths the periodic images are shifted by. Counts each partition's copies on the
    // sample; frees the sample. 'own': partitions with another box than their slabs', and those numbered beyond the slabs' product
    struct Own { int partition; Box box; };
    void split(std::vector<Real> const (&lo)[NO_DIM], std::vector<Real> const (&hi)[NO_DIM], Real const eulerLen[], std::vector<Own> const &own = {});
    // the partitions that will be loaded, in the order they will be: writes the first round. False: no folder has the room,
    // and the particles must be read into memory after all (a folder named by '--particle-store': the run ends, unless 'otherWay': it
    // has another that asks less of the disk). A partition may be there more than once, for as many loads
    bool begin(std::vector<int> const &partitions, std::vector<Claim> const &claims, int verboseLevel, bool otherWay = false);
    // partition pi's originals: those a periodic image of which lies in its padded box. Once for each of its places in the order ('time': 0,
    // 1, ...), from any thread; nullptr: they are not needed after all
    void load(int pi, std::vector<Particle_data> *out, int time = 0);
    // the originals of any box, from the snapshot once more: a rare partition that turns out to need more than its padded box. From any thread
    void loadWide(User_options const &userOptions, Box const &box, Real const eulerLen[], std::vector<Particle_data> &out);
    void close();                          // gives the files back (the last partition's load does too)

    PSParticleStore();
    ~PSParticleStore();
    struct Impl;
    std::unique_ptr<Impl> impl;            // io/particle_store.cc
};

// Opens the store for the run 'userOptions' asks for: '--particle-store DIR' always, 'auto' when the particles in memory
// would pass the memory budget. True: the options hold the box, the mean density and the count (psPresetN,
// psPresetLagBox, psParticlesDeferred) and the store (psParticleStore). False: nothing was changed, and the general reader
// takes the run (psStoreNoRoom: it was wanted, and no folder had room). 'planned': the predicted peak of a run already planned
// without its particles, which the list then comes on top of (0: not planned yet; infinite: no list can hold them); 'listNow': the bytes of a list in memory
// while the store is opened.
bool psOpenParticleStore(User_options *userOptions, double planned = 0., double listNow = 0.);
// Why a run cannot use it, whatever room there is ("": it can)
std::string psParticleStoreRefusal(User_options const &userOptions);

// After the general reader: a list whose run, planned with the partitions' sub-grids measured on it, passes the budget after
// all goes to the store too ('auto'). True: as above, and the list is freed.
bool psMoveToStore(User_options *userOptions, std::vector<Particle_data> *particles);

// The plan of this run with its N particles in memory, from the headers' numbers (dtfe/setup.cc); with the particles or a
// sample of them their sub-grids are measured on it. False where the tuner plans none.
struct PSMemoryPlan
{
    double predicted = 0., budget = 0.;    // its peak, the memory budget
    double fullGrids = 0.;                 // the bytes of its full grids
    double pts = 0., streams = 0.;         // ... of its sample points, and the streams each is budgeted (0: not estimated)
    int partitions = 1;
    std::vector<size_t> given;             // the split the user gave, or a resumed run's checkpoint (empty: the tuner's)
};
bool psInMemoryPlan(User_options const &userOptions, size_t N, PSMemoryPlan &plan, std::vector<Particle_data> const *sample = nullptr);

#endif
#endif
