// The SubLink main branches and mergers of many subhalos of one snapshot at once (lamina halo-assembly): the trees
// are read chunk by chunk, each chunk whole once, and every asked subhalo in it walked there. The mergers follow
// lamina halos (TreeSet.mergers_along_branch, ratio_at 'maxpast', Rodriguez-Gomez et al. 2015): a secondary
// progenitor's largest mass along its own main branch over the main branch's mass at that snapshot; the merger counts
// at the snapshot of the descendant it merged into.
#pragma once
#include <cstdint>
#include <vector>

#include "sublink.h"

namespace lamina {

struct BranchMerger {
    int64_t snap = -1;       // the snapshot the merger completes at
    double ratio = 0;        // maxpast secondary / main mass
};

struct BranchSet {
    std::vector<uint8_t> found;                       // per asked subhalo: in the trees
    std::vector<std::vector<int64_t>> snap;           // its main branch, from the start snapshot back
    std::vector<std::vector<double>> mass;            // SubhaloMass along it, raw units (1e10 Msun/h)
    std::vector<std::vector<BranchMerger>> mergers;   // ratio >= min_ratio, late to early
    // with want_m200m: the FoF group's Group_M_Mean200 where the branch's subhalo is its group's central, NaN where it
    // is a satellite (raw units, 1e10 Msun/h)
    std::vector<std::vector<double>> m200m;
};

// The branches of the subhalos 'subfind' (SubfindIDs at 'snap'; -1 = none). Throws std::runtime_error when a link
// leaves its chunk (damaged trees) or a column is missing.
BranchSet walk_branches(const SubLinkTrees& trees, int64_t snap, const std::vector<int64_t>& subfind, double min_ratio,
                        bool want_m200m = false);

// The accretion rate Gamma = d ln M / d ln a over the last 'dlna' in ln a of a branch (lna[k], mass[k] from the start
// snapshot back, lna[0] = lna0): ln M interpolated in ln a between the two snapshots about lna0 - dlna (Diemer &
// Kravtsov 2014). NaN when the branch ends first or a mass there is not positive.
double accretion_rate(const std::vector<double>& lna, const std::vector<double>& mass, double lna0, double dlna);

}  // namespace lamina
