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

// The mean-field grids written once for a velocity grid (io.MEAN_FIELD_FILES, io.EXTRA_FIELDS): the default four
// beside it ('<prefix>.a_velDivMean' ...) and the optional extras 'lamina meanfield --extra' writes ('<prefix>.a_phi',
// '<prefix>.a_velQ' ...), all vouched for by one stamp '<prefix>.meanfield.json'.
struct ExtraField {
    std::string name, suffix;   // the field; its file '<prefix>.<a_><suffix>' (the velocity's own a_ or none)
    int ncomp;
    bool density;               // made from the density grid (the stamp then records the density grid too)
};
const std::vector<ExtraField>& extra_fields();
const ExtraField* extra_field(const std::string& name);
// The --extra / MEAN_FIELD_EXTRA options, each one or two fields ('helmholtz': the curl-free and rotational parts).
const std::vector<std::pair<std::string, std::vector<std::string>>>& extra_options();
// The fields of a space- or comma-separated option list; throws on an unknown option. "all": every one.
std::vector<std::string> extra_fields_of(const std::string& options);
std::map<std::string, std::string> mean_field_paths(const std::string& velocity);
// The record that vouches for them: the "meanfield" section of the output's manifest (manifest.h), else the stamp
// '<prefix>.meanfield.json' that lamina wrote before the manifest (still read; removed when the section is written).
// mean_field_stamp_path: the file holding it now (the manifest when it has the section, else the old stamp's path).
std::string mean_field_stamp_path(const std::string& velocity);
std::string mean_field_old_stamp_path(const std::string& velocity);   // '<prefix>.meanfield.json'
std::optional<json::object> mean_field_record(const std::string& velocity);
// 'density': the density grid the extras with ExtraField::density were made from ('' when none of 'names' needs it).
// 'gradient': the run's own velocity-gradient grid the fields 'from_gradient' were made from (tool_meanfield_write.cc
// run_gradient_grid; '' when none was): those are vouched for only while it is unchanged too. 'factors': of those of
// 'names' that hang on the cosmology (tool_meanfield_write.cc cosmo_factors), for the tool to compare with today's.
void write_mean_field_stamp(const std::string& velocity, double box_mpc, const std::vector<std::string>& names,
                            const std::string& density = "", const std::string& gradient = "",
                            const std::vector<std::string>& from_gradient = {}, const std::map<std::string, double>& factors = {});
// The factors a record has for fields that hang on the cosmology (its "factors" object: field -> number; {} when none).
std::map<std::string, double> mean_field_factors(const json::object& record);
// The fields a record says were made from the run's own gradient grid (its "gradient" object; {} when none).
std::vector<std::string> mean_field_from_gradient(const json::object& record);
void clear_mean_field_stamp(const std::string& velocity);   // nothing vouched for (while the step writes)
// box_mpc <= 0: the box is not checked (an output whose box is not known; the velocity grid's stamp still is). With
// them the extras the run wrote itself (run_exact_extras), which no meanfield record lists.
std::map<std::string, std::string> mean_field_files(const std::string& velocity, double box_mpc);
// The extras a run wrote itself, exact ('--field momentum_a densityGradient_a': '.a_momentum', '.a_denGrad'), name ->
// path, while the output's run record lists each file as it is now (size, mtime). 'lamina meanfield' keeps them.
std::map<std::string, std::string> run_exact_extras(const std::string& velocity);
// The default four 'lamina meanfield' writes for a PS-DTFE output, (name, components), in the stamp's order.
const std::vector<std::pair<std::string, int>>& mean_field_defaults();
// Those of the four among 'fields', a run's FIELDS words ("divergence_a") or their names, in their order.
std::vector<std::string> mean_field_wanted(const std::vector<std::string>& fields);
std::vector<std::string> mean_field_wanted();             // all four
// What one 'lamina meanfield' pass writes and stages (tool_meanfield_write.cc; the disk plan asks it before the run,
// disk_plan.h): those of the default four in 'wanted' less those the run wrote itself ('run_wrote', a face-gradient run), the
// extras' fields ('extras': extra_fields' names), less those a stamp vouches for ('have'). Throws for an unknown extra.
struct MeanFieldWork {
    std::vector<std::string> grad_names, helm_names, den_names;   // by pass: the gradient's, the Helmholtz split's, the density's
    int comps = 0;          // the components written, each an n^3 cube in the velocity grid's precision
    int staged_cubes = 0;   // the n^3 cubes the stage folder holds at once
    bool empty() const { return grad_names.empty() && helm_names.empty() && den_names.empty(); }
    std::vector<std::string> names() const;   // the passes' order
};
MeanFieldWork mean_field_work(const std::vector<std::string>& wanted, const std::vector<std::string>& run_wrote,
                              const std::vector<std::string>& extras, const std::map<std::string, std::string>& have);

// The coarse copies (io.COARSE_LEVELS, coarse_mode, coarse_dir, coarse_files).
inline const std::vector<int> kCoarseLevels{512, 256};
// The grid files 'lamina coarse' copies, by suffix without the dot ('a_den', 'den', ...): io.FIELDS' files of both
// passes, the scalar's, the velocity's spread and the mean-field divergence and shear.
std::vector<std::string> coarse_grid_suffixes();
std::string coarse_mode(const std::string& suffix);          // "mean" | "or" | "mass" | "gas-mass"
// The rule the copy of '<root>.<suffix>' takes: coarse_mode, the dispersion's "mass" with the same pass's density and
// velocity beside it, "mass-den" with the density alone, else "mean"; the velocity's "mass-vel" (sum rho v / sum rho)
// with its density beside it; "gas-mass" with the gas's density beside it, else "mean". A copy is vouched for only under today's rule, its weighting grids unchanged ("deps").
std::string copy_mode(const std::string& root, const std::string& suffix);
std::string coarse_dir(const std::string& root, int level);
bool is_coarse_file(const std::string& path);       // (one of the grids in such a folder)
// A level's record: the manifest's "coarse" section under the level ("512"), and over it the stamp
// 'coarse<L>/<prefix>.coarse.json' of a run that made copies of its grids itself ('--coarse-copies', ../grid_copies.h), or of lamina before
// the manifest. 'lamina coarse' moves a stamp into the manifest. coarse_stamp_path: the file to watch for a change of the record (the stamp
// where there is one or the manifest has no such level).
std::string coarse_stamp_path(const std::string& root, int level);
std::string coarse_own_stamp_path(const std::string& root, int level);
// a record of copies with those of a later one of the same grids put over it, file by file (else the later one alone)
json::object newer_copies_record(const json::object& older, const json::object& newer);
std::optional<json::object> coarse_record(const std::string& root, int level);
void write_coarse_record(const std::string& root, int level, const json::object& record);
void clear_coarse_record(const std::string& root, int level);
bool coarse_copies_missing(const std::string& root);         // whether 'lamina coarse' has something to write (tool_coarse.cc)
std::map<std::string, std::string> coarse_files(const std::string& root, int level);

// Run-log readers (io.run_face_gradient).
bool run_face_gradient(const std::string& runlog);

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
std::optional<SnapshotMeta> own_file_meta(const std::string& root);     // the same of a file of one's own ('<root>.gui.json')
std::string first_combined_in(const std::string& dir);       // sorted combined_*.hdf5, '' when none
// What the programs write beside grids of a part of a box ('<root>.extent.json', src/input_output.cc writeExtent)
struct GridExtent {
    std::vector<double> box_mpc;            // x0 x1 y0 y1 [z0 z1]
    bool window = false;                    // only a --grid-window of that box
    bool periodic = false;                  // the whole periodic box, which the run was given
};
std::optional<GridExtent> grid_extent(const std::string& root);
// A snapshot folder's grid set named '<base><size>' (ps_output1024.*, output512.*) when it has no plain '<base>.*' set:
// the prefix whose density grid (.a_den, else .den) is the largest file (the finest grid; equal sizes: the first name),
// '' when there is none.
std::string sized_grid_prefix(const std::string& dir, const std::string& base);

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
    // The same values in T (float or double): load_as<float> holds a float32 grid in half the memory, each value the
    // one load gives; a float64 grid is refused there (it would round). 'row' (of a scalar field; 0: its n) values are kept
    // for each row of n, zeros behind them: a Fourier transform in place needs 2 (n / 2 + 1).
    template <class T>
    std::vector<T> load_as(const std::string& name, bool scaled = true, int64_t row = 0) const;
    // The density in rho/rho_bar as FieldSet.density(units='mean') (a physical grid divided by rho_bar).
    std::vector<double> density_mean() const;
    template <class T>
    std::vector<T> density_mean_as(int64_t row = 0) const;   // in T, as load_as
    std::string describe() const;                             // FieldSet.__repr__

private:
    bool has_fields(const std::string& prefix) const;
    mutable int64_t n_ = 0;
};

}  // namespace lamina
