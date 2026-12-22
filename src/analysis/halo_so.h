// Clusters in a snapshot whose particles may have several masses (a lattice twin's, or a zoom's): friends-of-friends
// groups of the equal-mass particles, their centre by the shrinking-sphere method (Power et al. 2003) and the
// spherical-overdensity mass around it from all particles.
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "expansion.h"

namespace lamina {

constexpr double kRhoCrit10 = 27.7536627;            // the critical density today, 1e10 h^2 Msun / Mpc^3

// A snapshot's particles, lengths in Mpc/h and masses in 1e10 Msun/h.
struct SoSnapshot {
    std::filesystem::path file;
    double box = 0., a = 0., omega_m = 0., omega_l = 0.;
    DarkEnergy de;
    std::array<int64_t, 7> first{};                  // where each type's particles start (first[6]: how many in all)
    std::vector<float> x;                            // 3 a particle, in [0, box)
    std::array<double, 6> mass{};                    // a type's particle mass (0: in 'm')
    std::vector<float> m;                            // PartType5's own masses
    int64_t count() const { return first[6]; }
    double mass_of(int type, int64_t i) const { return mass[size_t(type)] > 0. ? mass[size_t(type)] : double(m[size_t(i - first[size_t(type)])]); }
    double rho_crit() const;                         // at the snapshot's time in comoving units, 1e10 h^2 Msun / Mpc^3
};
// 'cosmology': a file whose header has Omega0 and OmegaLambda where the snapshot's has none (Gadget-4 keeps them elsewhere)
SoSnapshot read_so_snapshot(const std::filesystem::path& file, const std::filesystem::path& cosmology);
SoSnapshot read_so_header(const std::filesystem::path& file, const std::filesystem::path& cosmology);   // its box, time and cosmology only

struct SoHalo {
    int64_t particles = 0;                           // in the friends-of-friends group (0: not from one)
    std::array<double, 3> centre{};
    double m200 = 0., r200 = 0., m500 = 0., r500 = 0.;   // 200 and 500 times the critical density
    double m200_coarse = 0.;                         // the part of m200 in particles other than type 1
    double nearest_coarse = 0.;                      // the distance to the first such particle (up to the radius searched)
    double next = 0.;                                // the nearest at least as massive halo of the list, Mpc/h (0: none)
};

// (distance, mass, type) of every particle within r of a point, by distance
struct SoShell {
    float r, m;
    int32_t type;
};
std::vector<SoShell> so_particles(const SoSnapshot& s, const std::array<double, 3>& c, double r);
// the radius within which the mean density is 'delta' times critical, going out from the centre, and the mass inside:
// (0, 0) when the particles never reach it, and also when they still have it at their largest radius
std::pair<double, double> so_mass(const std::vector<SoShell>& p, double delta, double rho_crit);
// the centre of the type 1 particles near 'start': their centre of mass in a sphere shrunk by 2.5% at a time until it
// holds 1% of the first one's particles (at least 'keep')
std::array<double, 3> shrinking_centre(const SoSnapshot& s, std::array<double, 3> start, double r, int64_t keep = 50);
// centre (shrinking sphere from 'start'), masses, contamination
SoHalo so_halo(const SoSnapshot& s, const std::array<double, 3>& start, double r_search, double r_max);
// The most massive clusters of a snapshot by m200 (friends of friends at 0.2 of the mean spacing, then spheres): at least
// 'most' of them and all heavier than 'down_to' when the snapshot has them; an entry's number does not depend on either
std::vector<SoHalo> find_clusters(const SoSnapshot& s, size_t most, int64_t min_particles, double down_to = 0.);

}  // namespace lamina
