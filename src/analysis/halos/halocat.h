// The halos of one snapshot for the halo analyses (lamina void-halos, ...): FoF groups, central subhalos or all
// subhalos, from the group catalogue (the fof_subhalo_tab chunks or the merged file) or from the SubLink trees, which
// list every subhalo at every snapshot with its group's properties (the snapshots without a catalogue on disk). Units
// are h-free: comoving Mpc and Msun.
#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace lamina {

struct HaloRequest {
    std::string source = "auto";     // auto (the catalogue when it has the halos, else the trees) | catalogue | trees
    std::string kind = "groups";     // groups | centrals | subhalos
    std::string mass;                // m200c | m200m | fof | subhalo; '' = the kind's default (default_mass_of)
    std::string trees_dir;           // '' = SubLinkTrees::find_dir of the simulation
    bool want_subfind = false;       // fill HaloSet::subfind (groups: their central subhalo; needs GroupFirstSub)
    bool want_radius = false;        // fill HaloSet::r_mpc (Group_R_Crit200, or Group_R_Mean200 for m200m)
};

// The kind's default mass: m200c for groups, subhalo for centrals and subhalos.
std::string default_mass_of(const std::string& kind);
// '' when the kind and mass go together, else the reason: subhalos have only their own mass, groups no subhalo mass.
std::string halo_request_problem(const HaloRequest& r);

struct HaloSet {
    std::string source, kind, mass, origin;          // origin: the catalogue file(s) or the tree folder read
    std::vector<int64_t> id;                         // the group number (groups), else the SubfindID
    std::vector<std::array<double, 3>> pos_mpc;      // comoving Mpc, wrapped into [0, box)
    std::vector<double> mass_msun;                   // by 'mass' (0 where the catalogue has none, e.g. no M200c)
    std::vector<int64_t> n_particles;                // GroupLen (groups), else SubhaloLen
    std::vector<int64_t> subfind;                    // want_subfind: the SubfindID the merger trees follow (groups:
                                                     // the central subhalo, -1 when the group has none; else id)
    std::vector<double> r_mpc;                       // want_radius: the group's R200 (crit, or mean for m200m) in
                                                     // comoving Mpc; NaN for satellites and where it is 0
    double hubble = 0, box_mpc = 0;
    double particle_mass_msun = 0;                   // total mass / total length of the rows read (dark matter only)
    int64_t n_groups_without_central = -1;           // trees: catalogue groups the trees miss, when known (else -1)
    size_t size() const { return id.size(); }
};

// The halos of snapshot 'snap' of the simulation folder 'sim_root' (its snapdir_NNN holds the snapshot). Throws
// std::runtime_error with a one-line reason (no catalogue and no trees, a column missing, ...).
HaloSet read_halos(const std::filesystem::path& sim_root, int64_t snap, const HaloRequest& r);

}  // namespace lamina
