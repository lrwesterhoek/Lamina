// A TreePM N-body solver for lamina twin --code tree and lamina zoom: dark matter particles of any masses in a periodic
// comoving box. The force is split at r_s (Bagla 2002): the smooth part on one periodic mesh, the rest, exp-cut at a few
// r_s, from an octree with monopoles and quadrupoles, evaluated for groups of neighbouring particles at once so that the
// compiler's vector instructions do the sums. Every particle has its own time step, a power of two below the mesh
// force's (kick-drift-kick, as Gadget-2: Springel 2005). Shared memory only (OpenMP). Given a GPU, that makes the tree's
// moments and forces (treepm_gpu_tree.h, treepm_gpu.h).
//
// Units as twin_pm.cc: comoving x in Mpc/h, time in 1/H0, momentum p = a^2 dx/dt in 100 km/s. A mass is the volume it
// has at the mean matter density, (Mpc/h)^3, so G = 1.5 Omega_m / (4 pi) and dp/dt = g / a with g = G sum m r / r^3.
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "../base/constants.h"
#include "../base/expansion.h"
#include "../runs/run_lines.h"
#include "treepm_gpu.h"

namespace lamina {

class GpuTree;

// The force on a set of particles: the tree and the mesh.
class TreePm {
public:
    struct Params {
        double box = 0.;                 // Mpc/h
        double omega_m = kTngOmegaM;
        int mesh = 0;                    // mesh cells per axis
        double asmth = 1.25;             // r_s in mesh cells
        double rcut = 5.;                // the tree force's range in r_s (its force there: 0.6% of Newton's)
        double alpha = 0.005;            // a node is used when its estimated error is below alpha x the particle's force
        double theta = 0.8;              // ... and its radius is below theta x its distance
        int leaf = 16, group = 96;       // particles in a leaf, and in a group that shares its interaction lists (the CPU's)
        double rebuild = 0.25;           // renew() builds the tree again after this many forces a particle
    };
    explicit TreePm(const Params& p, std::unique_ptr<GravityGpu> gpu = nullptr);
    ~TreePm();
    TreePm(const TreePm&) = delete;
    TreePm& operator=(const TreePm&) = delete;

    // the particles, in the tree's order after build()
    // Their owner may change them at any time after a build() or a refit() and before the next push(), but tells a tree
    // that is kept with refit(); from the first push() on until the next build() a GPU's tree moves only those that it
    // needs, and p and bin change in finish().
    std::vector<double> x;               // 3 a particle; wrapped into the box by build(), free to leave it in between
    std::vector<float> p;                // 3 a particle: momentum, a^2 dx/dt
    std::vector<float> m;                // volume at the mean density
    std::vector<float> h;                // where the softened force becomes Newton's: 2.8 x the Plummer-equivalent softening
    std::vector<uint8_t> bin;            // the time step: the base step / 2^bin
    std::vector<uint32_t> orig;          // the particle's place in the initial conditions
    std::vector<float> as, al;           // the tree's and the mesh's part of g, 3 a particle
    size_t size() const { return m.size(); }

    void build();                        // all particles moved up to now, sorted along the tree, the tree built, moments
    void refit();                        // the same tree with the particles where they are now, after a change of x, p or bin
    // the particles of bin >= first_bin get p += kick[bin] x as, and then all drift: x += p dr
    void push(int first_bin, const float* kick, double dr);
    // f(which, lo, hi) for sets of particles that have all those of bin >= first_bin: which[lo] to which[hi - 1], or lo to
    // hi - 1 themselves when 'which' is null. It may change p and bin of these, to bins >= first_bin, and returns the
    // largest bin of the set. Returned: that of all.
    int finish(int first_bin, const std::function<int(const uint32_t* which, size_t lo, size_t hi)>& f);
    // before the forces of the particles of bin >= first_bin: build() when many forces were made since the last one and
    // the particles have mixed (a GPU's tree: only where that is), else the moments again
    void renew(int first_bin);
    // as for the particles of bin >= first_bin; |as + al| from before is the force the error is measured against.
    // A GPU works on them between the two calls (long_forces may come between: it changes al only); the CPU's are ready
    // after the first. A GPU that gives up leaves its work to the CPU, which may sort the particles again.
    void begin_short_forces(int first_bin);
    void end_short_forces();
    void short_forces(int first_bin) { begin_short_forces(first_bin), end_short_forces(); }
    // al for every particle; 'offset' moves the mesh by a fraction of a cell on each axis
    void long_forces(const std::array<double, 3>& offset);

    double r_s() const { return rs_; }
    const GravityGpu* gpu() const;       // the GPU at work, if any; gpu_lost says why one gave up on the way
    std::string gpu_lost;
    // since the last reset
    struct Stats {
        double t_sort = 0., t_moments = 0., t_walk = 0., t_mesh = 0.;   // (with a GPU t_walk is the CPU's part and its waiting)
        double t_move = 0.;                                   // push() and finish(), and moving a GPU's particles in renew()
        double targets = 0., pp = 0., pc = 0., opened = 0.;   // forces made, their interactions, nodes looked at
        double groups = 0., steps = 0.;                       // a GPU's groups of particles, and the steps of their walks
        double mended = 0.;                                   // trees' worth of particles that a GPU's renew() sorted again
        int64_t builds = 0, refits = 0;
    };
    Stats stats;

private:
    struct Node {
        double c[3];           // centre of mass
        float m, b, h;         // mass, radius around c, the particles' largest h
        uint32_t skip;         // the next node when this one is not opened (its first child is the next one)
        uint32_t first, count; // a leaf's particles; count 0: not a leaf
    };
    using Quad = std::array<float, 6>;   // sum m d_i d_j about c: xx yy zz xy xz yz
    struct Block { uint32_t lo, hi; };   // nodes of a subtree built and refitted by one thread
    struct Group { uint32_t first, count; };
    void cpu_build(const std::vector<uint64_t>& key);
    void moments();
    void node_moments(uint32_t i);
    void cpu_short_forces(int first_bin);
    void lose_gpu(const std::string& why);   // (every particle is moved up to now)
    GravParams gpu_params() const;

    Params p_;
    double g_, rs_, rcut_, stray_ = 0., since_ = 0.;   // since_: forces a particle since the last build()
    int first_bin_ = 0;
    std::vector<float> poly_;            // H(w) in powers of t = 2 w / w_max - 1 (treepm.cc), H', H''
    std::vector<Node> node_;
    std::vector<Quad> quad_;
    std::vector<Block> block_;
    std::vector<uint32_t> top_;          // the nodes above the blocks, parents first
    std::vector<Group> group_list_;
    float *rho_ = nullptr, *comp_ = nullptr;
    void *fwd_ = nullptr, *inv_ = nullptr;   // FFTW plans
    std::unique_ptr<GpuTree> gpu_;
};

struct TreeRun {
    std::filesystem::path ics;      // Gadget HDF5, PartType1 to 5, masses from the MassTable or PartTypeN/Masses
    std::filesystem::path outdir;   // writes snapshot_NNN.hdf5 in the ICs' layout and particle order
    double omega_m = kTngOmegaM, omega_l = kTngOmegaL;
    DarkEnergy de;
    double sigma8 = 0.;             // for the snapshot headers (0: not written)
    TreePm::Params force;           // (box and omega_m are filled in)
    double softening = 1. / 40;     // Plummer-equivalent, comoving, in a particle's own mean spacing (cube root of its volume)
    double eta = 0.025;             // time step sqrt(2 eta a eps / |acceleration|), as Gadget's ErrTolIntAccuracy
    double max_step = 0.03;         // the longest step, in ln a
    std::vector<double> out_a;      // output scale factors, ascending
    int first_output = 0;
    int threads = 0;                // (a GPU is used where there is one, unless LAMINA_GPU=0)
    bool double_coords = true;      // the snapshots' Coordinates in float64 (a zoom's small softening in a large box)
    std::filesystem::path restart_file;   // as PmRun's: the state in one file, replaced as the run goes on
    double restart_every = 1800.;
    bool resume = false;
    double stop_after = 0.;
    bool* on_gpu = nullptr;         // set to whether the tree forces run on a GPU
};

// what a restart file holds of its run's settings
struct TreeRestart {
    int64_t particles = 0;
    int mesh = 0;
    double box = 0., a = 0., softening = 0.;
    double omega_m = 0., omega_l = 0., alpha = 0., eta = 0., max_step = 0.;
    DarkEnergy de;
    std::vector<double> out_a;
};
TreeRestart read_tree_restart(const std::filesystem::path& file);

// GB for n particles and one mesh^3 potential with its force component (with a GPU's share where one may be used)
double treepm_memory_gb(double n, int mesh);

// true: ran to the last output; false: stopped at stop_after, with restart_file to go on from
bool run_treepm(const TreeRun& run, const RunLines& say);

}  // namespace lamina
