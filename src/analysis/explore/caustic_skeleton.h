// The caustic skeleton of a simulation: the walls, filaments and nodes of the cosmic web as surfaces and lines, found in
// the initial conditions and carried to a snapshot (Feldbrugge et al. 2018; Hertzsch, Feldbrugge & van de Weygaert 2026).
//
// The initial density contrast, smoothed with a Gaussian, gives the displacement potential Psi of linear theory; its second
// derivatives have the eigenvalues l1 >= l2 >= l3 and the directions v1, v2, v3. Matter folds along v1 where l1 reaches 1
// (Psi scaled to the snapshot's linear growth). In the initial conditions the skeleton is
//   walls      v1 . grad l1 = 0 on the ridges of l1 (v1 . grad (v1 . grad l1) < 0), where l1 >= 1: triangles
//   filaments  the walls' edges, where v1 . grad (v1 . grad l1) = 0 (swallowtail): segments
//              l1 = l2 (umbilic): segments
// Each point is then moved by the simulation's own displacement, the snapshot's particles minus the initial ones, matched
// by ID and averaged on the mesh.
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "../base/expansion.h"
#include "explore_data.h"
#include "volume3d.h"

namespace lamina::explore::skel {

struct Skeleton {
    double smoothing = 0, box = 0, growth = 0;   // Mpc, Mpc; the linear growth from the initial conditions to the snapshot
    double matched = 0;                          // the share of the snapshot's particles found in the initial conditions
    double follows = 0;                          // the correlation of their motion with the initial density: 1 for one run's files
    int nodes = 0;                               // the mesh's nodes a side
    std::vector<float> x;                        // the walls' corners, 3 each, as fractions of the box in [0, 1)
    std::vector<int8_t> normal;                  // their normals, 3 each, times 127 (either side)
    std::vector<float> l1;                       // l1 there
    std::vector<uint32_t> tri;                   // 3 corners a triangle; a triangle may cross the box's edge
    std::vector<float> swallowtail, umbilic;     // segments: 2 points of 3 fractions, the first in [0, 1)
    int64_t triangles() const { return int64_t(tri.size() / 3); }
    int64_t bytes() const;
};

// the files an output's skeleton comes from
struct Inputs {
    std::string snapshot, ics;
    double box = 0;                              // Mpc
    double growth = 0;                           // D(snapshot) / D(initial conditions)
    int64_t particles = 0;
    double a = 1;                                // the snapshot's scale factor
    theory::FoundCosmo cosmo;                    // its cosmology: what the growth is of
};
// nullopt and 'why' when it cannot be made: no snapshot, no initial conditions, not a whole periodic box
std::optional<Inputs> inputs(const OutputSet& o, const std::string& ics, const std::vector<std::string>& ic_roots,
                             std::string* why = nullptr);
// the same from the files themselves; 'box' in Mpc, the redshift the snapshot header's unless given
std::optional<Inputs> inputs_of(const std::string& snapshot, const std::string& ics, double box, std::string* why = nullptr,
                                std::optional<double> redshift = std::nullopt);

// When matter folded, in linear theory: l1 goes with the linear growth, so that matter with l1 at the snapshot had 1 at the
// redshift z where D(z) = D(snapshot) / l1
class FoldTimes {
public:
    explicit FoldTimes(const Inputs& in);
    double redshift(double l1) const;            // the snapshot's own for l1 <= 1
    double l1(double redshift) const;            // ... and back

private:
    std::vector<double> x_, d_;                  // ln a and ln (D(a) / D(snapshot)), rising
};

inline constexpr double kNodesPerLength = 4.5;   // the mesh's nodes per smoothing length
inline constexpr int kMostNodes = 512;
inline constexpr int64_t kMostTriangles = 8'000'000;    // of the walls: more are refused
double least_smoothing(const Inputs& in);        // Mpc: what the particles and the largest mesh resolve
double default_smoothing(const Inputs& in);      // 3 Mpc in a box of 110 Mpc, with the square root of the box
int nodes_for(double box, double smoothing);

double need_bytes(const Inputs& in, double smoothing);  // compute()'s memory
Skeleton compute(const Inputs& in, double smoothing, vol::Progress* progress = nullptr);
// the steps of compute(), for the tests: the walls and lines in the initial conditions, in nodes of the mesh
struct Sheets {
    int n = 0;
    std::vector<double> x;                       // corners, 3 each, in nodes (in [0, n))
    std::vector<float> l1;
    std::vector<uint32_t> tri;
    std::vector<double> swallowtail, umbilic;    // segments: 2 points of 3, in nodes (not wrapped)
};
// from the six second derivatives (xx xy xz yy yz zz) at the n^3 nodes of a periodic mesh, used up; throws past 'most'
// triangles
Sheets sheets(std::array<std::vector<float>, 6>& hessian, int n, vol::Progress* progress = nullptr, int64_t most = INT64_MAX);

void write(const Skeleton& s, const Inputs& in, const std::string& path);
Skeleton read(const std::string& path);

// The skeleton of an output, kept: the last two in memory, and on disk (lamina's cache folder) until the snapshot or the
// initial conditions change.
std::string kept_file(const Inputs& in, double smoothing);
bool kept(const Inputs& in, double smoothing);
std::shared_ptr<const Skeleton> skeleton(const Inputs& in, double smoothing, vol::Progress* progress = nullptr);
int64_t held();                                  // the bytes of those in memory
int64_t drop();                                  // forget them; the bytes freed

}  // namespace lamina::explore::skel
