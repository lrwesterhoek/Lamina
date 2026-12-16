// The grids of one DTFE / PS-DTFE output, as python/dtfelib/io.py reads them: which field lives in which file, the
// snapshot header's box and density, the u-units of the velocities, and the stamps that vouch for the files written
// from a run's grids afterwards (the mean-field grids, the coarse copies).
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "util.h"

namespace lamina {

struct FieldInfo {
    std::string name, suffix;
    int ncomp = 1;
    bool ps_only = false;
};
// io.FIELDS, in its order
const std::vector<FieldInfo>& fields_table();
const FieldInfo* field_info(const std::string& name);
// The u-units -> peculiar km/s exponent of a(1+z)^-1 for a field (0.5 first moments, 1.0 the dispersion), or nullopt.
std::optional<double> velocity_scale_exp(const std::string& name);

// 'ps' or 'dtfe' for the output '<dir>/<prefix>' (io.output_estimator).
std::string output_estimator(const std::string& root);

// The mean-field divergence and shear written once for a velocity grid (io.MEAN_FIELD_FILES).
std::map<std::string, std::string> mean_field_paths(const std::string& velocity);
std::string mean_field_stamp_path(const std::string& velocity);
void write_mean_field_stamp(const std::string& velocity, double box_mpc, const std::vector<std::string>& names);
std::map<std::string, std::string> mean_field_files(const std::string& velocity, double box_mpc);

// The coarse copies (io.COARSE_LEVELS, coarse_mode, coarse_dir, coarse_files).
inline const std::vector<int> kCoarseLevels{512, 256};
std::string coarse_mode(const std::string& suffix);          // "mean" | "or" | "mode" | "mass"
// The rule the copy of '<root>.<suffix>' takes: coarse_mode, the dispersion's "mass" with the same pass's density and
// velocity beside it, "mass-den" with the density alone, else "mean"; the velocity's "mass-vel" (sum rho v / sum rho)
// with its density beside it. A copy is vouched for only under today's rule, its weighting grids unchanged ("deps").
std::string copy_mode(const std::string& root, const std::string& suffix);
std::string coarse_dir(const std::string& root, int level);
std::string coarse_stamp_path(const std::string& root, int level);
std::map<std::string, std::string> coarse_files(const std::string& root, int level);

// Run-log readers (io.run_face_gradient).
bool run_face_gradient(const std::string& runlog);
// io.run_lambda_th: the last '--lambda-th X' in the run log, else the binary's '(lambda_th = X)', else 0.3.
double run_lambda_th(const std::string& runlog);

// io.run_velocity_weighting: how a run's velocity grid was deposited ('volume' | 'mass') and how that is known, from
// its run log ('<prefix>.runlog').
std::pair<std::string, std::string> run_velocity_weighting(const std::string& method, const std::string& runlog);
// (n, bytes) of a raw n^3 x ncomp float32 / float64 grid file from its size; n = 0 when it is neither.
std::pair<int64_t, int> grid_shape_of(const std::string& path, int ncomp);

struct SnapshotMeta {
    double box_mpc = 0, redshift = 0, hubble_h = 0, particle_mass = 0, rho_bar = 0;
    int64_t n_particles = 0;
};
// The header of a combined_*.hdf5 (FieldSet._read_meta): h-free Mpc and 1e10 Msun.
SnapshotMeta read_snapshot_meta(const std::string& combined);
std::string first_combined_in(const std::string& dir);       // sorted combined_*.hdf5, '' when none

// The data root and simulation folders (dtfelib.cli): LAMINA_DATA_ROOT (~ expanded; throws without one), a simulation's
// folder flat <root>/<sim> or per family <root>/<family>/<sim> (an existing one wins), its snapdir_NNN.
std::string require_data_root();
std::string sim_dir(const std::string& sim);
std::string snapdir_path(const std::string& sim, int snap);
// The simulation: 'sim' when given, else LAMINA_SIM; throws "no simulation given: ..." without either.
std::string require_sim(const std::string& sim);

class FieldSet {
public:
    // method "auto" | "ps" | "dtfe"; prefix '' = the method's default (ps_output. / output.)
    FieldSet(const std::string& snapdir, const std::string& method = "auto", bool averaged = true,
             const std::string& prefix = "");
    std::string snapdir, method, prefix;     // prefix with its trailing '.'
    bool averaged = true;
    SnapshotMeta meta;

    std::string field_path(const std::string& name) const;    // throws for an unknown / PS-only field
    bool has(const std::string& name) const;
    bool face_gradient() const;
    int64_t grid_n() const;
    int dtype_bytes(const std::string& name) const;           // 4 or 8
    std::string root() const;                                 // '<snapdir>/<prefix without the dot>'
    // The u-units -> km/s factor for 'name' as float32 (1 at z = 0 or for a field without velocity units).
    float scale_factor32(const std::string& name) const;
    // The whole field as load(name) gives it, widened to double: a float32 grid scaled by scale_factor32 in float32, a
    // float64 one by that factor in double.
    std::vector<double> load(const std::string& name, bool scaled = true) const;
    // The density in rho/rho_bar as FieldSet.density(units='mean') (a physical grid divided by rho_bar).
    std::vector<double> density_mean() const;
    std::string describe() const;                             // FieldSet.__repr__

private:
    bool has_fields(const std::string& prefix) const;
    mutable int64_t n_ = 0;
};

}  // namespace lamina
