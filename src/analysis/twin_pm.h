// lamina twin --code pm: a particle-mesh run of the twin's lattice ICs with FastPM's kick and drift factors
// (Feng et al. 2016, arXiv:1603.00476), which make the linear (Zel'dovich) growth exact at any step size, so tens of
// steps from z = 127 to 0 replace Gadget-4's thousands. One cloud-in-cell mesh force (no short-range tree): halo
// interiors are softer than a TreePM run's below a few mesh cells; the cosmic web and voids follow the same field.
#pragma once

#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "expansion.h"

namespace lamina {

struct PmRun {
    std::filesystem::path ics;      // monofonIC's Gadget HDF5 ICs: a cubic lattice, IDs (i n + j) n + k (+ a constant)
    std::filesystem::path start;    // empty: from the ICs; else a snapshot of this twin (lattice IDs) to continue from,
    double a_ics = 1. / 128.;       // ... whose run began at this scale factor (its steps are kept)
    std::filesystem::path outdir;   // writes snapshot_NNN.hdf5 (Gadget-4's layout: Mpc/h, velocities v / sqrt(a))
    double omega_m = 0.3089, omega_l = 0.6911;   // omega_l = 0: no dark energy, and no curvature for it
    DarkEnergy de;                  // the dark energy's equation of state (expansion.h)
    double sigma8 = 0.;             // the run's own sigma_8 today, for the snapshot headers (0: not written)
    int mesh = 0;                   // PM mesh cells per axis (a whole number per particle spacing)
    int meshes = 2;                 // 2: the density's transform kept for the 3 force components; 1: half the memory,
                                    // 3 density transforms a step
    double offset = -1.;            // the mesh's offset from the lattice in mesh cells (0: sites on nodes; < 0: a new one each step)
    double a_filter = 0.1;          // before this scale factor, forces from the particle lattice's Nyquist cube only
    int first_output = 0;           // the first output's NNN
    int steps = 80;                 // steps from the ICs to a = 1 (the outputs split a step where they fall inside);
                                    // past a = 1 as long in log a as the last of them
    double a_lin = 0.1;             // steps uniform in log a before this scale factor, uniform in a after it
    std::vector<double> out_a;      // output scale factors (past 1: the future)
    int threads = 0;                // 0: the hardware threads
    // the state (24 bytes a particle) in one file, replaced as the run goes on and removed when it finishes
    std::filesystem::path restart_file;   // empty: none
    double restart_every = 1800.;   // seconds between them (0: only when the run stops at stop_after)
    bool resume = false;            // go on from restart_file (its mesh, steps and outputs must be this run's)
    double stop_after = 0.;         // stop with a restart file before this many seconds have passed (0: no limit)
};

// what a restart file holds of its run's settings
struct PmRestart {
    int n = 0, mesh = 0, steps = 0;   // particles and mesh cells per axis; PmRun::steps
    int done = 0, total = 0;          // steps made, and in all
    double box = 0., a = 0., a_lin = 0., a_filter = 0., offset = 0.;   // a: the scale factor reached
    double a_start = 0., a_ics = 0.;  // the run's own start (its ICs, or the snapshot it went on from), and the ICs'
    int first_output = 0;             // > 0: it went on from output/snapshot_NNN, NNN one less
    double omega_l = 0.6911;
    DarkEnergy de;
    std::vector<double> out_a;
};
PmRestart read_pm_restart(const std::filesystem::path& file);

// the mesh: a whole number of cells (the factor, rounded) per particle spacing
int pm_mesh_size(double factor, int particles);
// GB: the meshes (1 or 2) and 36 bytes a particle (displacement, momentum, force)
double pm_memory_gb(double n3, int mesh, int meshes);
// the step boundaries (ascending scale factors) from a0 to 1, or to the last output past 1, with every output time in them
std::vector<double> pm_steps(double a0, int steps, double a_lin, const std::vector<double>& out_a);

// true: ran to the last output; false: stopped at stop_after, with restart_file to go on from
bool run_pm(const PmRun& run, const std::function<void(const std::string&)>& say);

}  // namespace lamina
