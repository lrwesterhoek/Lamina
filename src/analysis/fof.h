// Friends-of-friends groups of a periodic box's particles (Davis et al. 1985): two particles closer than the linking
// length belong to one group. The particles are binned into cells whose diagonal is the linking length, so a cell's
// particles are friends without a test and only pairs of nearby cells are searched, until the first link; the cells are
// joined with a lock-free union-find whose roots are the lowest cell of each group: the same groups at any thread count.
#pragma once
#include <cstdint>
#include <vector>

namespace lamina {

struct FofGroups {
    std::vector<int32_t> group;      // each particle's group, -1 in none (or in one below min_particles)
    std::vector<int64_t> size;       // the groups' particle counts, largest first (ties: the lowest particle first)
};

// x: (n, 3) positions in [0, box] (box itself taken as 0), link: the linking length in the same units. Memory beside x:
// about 28 bytes a particle at the peak.
FofGroups fof_groups(const std::vector<float>& x, double box, double link, int64_t min_particles);

}  // namespace lamina
