// The launcher's run jobs: what a Grids job (and, through the same base, the Pipeline and Custom jobs) asks for, the
// checks before it runs, and the commands it runs (run_ps_dtfe.sh / run_dtfe.sh or 'lamina stack' with the driver
// knobs pinned). The Qt app's run tabs build on these. The launcher's Python (tests/reference/gui/runspec.py) does the same
// until the Qt app replaces it; tests/py_lamina_jobs_test.py holds the two to the same answers.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "machine.h"
#include "runlog.h"

namespace lamina::jobs {

namespace json = boost::json;

// ---- where things are: the repository (its scripts and program builds) and the analysis Python
struct Places {
    std::string repo;          // REPO_ROOT, resolved
    std::string python;        // the analysis Python as the launcher names it in commands ('' = python3 on PATH)
};
const Places& places();
void set_places(Places p);     // once, at start (the app, 'lamina job')

// ---- tables (runspec.py's constants)
inline const char* const kQualities[] = {"exact", "fast"};
inline constexpr const char* kQualityDefault = "exact";
inline const char* const kFavors[] = {"speed", "accuracy"};
inline constexpr const char* kFavorDefault = "accuracy";
inline constexpr const char* kFavorGpuShare = "0.4";
inline const char* const kOutputs[] = {"grids", "stack"};
inline const char* const kRunModes[] = {"gentle", "balanced", "performance"};
inline const char* const kAdvancedKeys[] = {"gpu", "nsub", "face_gradient", "partition", "max_concurrent",
                                            "mem_budget_gb", "parallel_triangulation", "ordered_merge", "precision"};
inline constexpr const char* kDeviceMixed = "mixed";
inline constexpr const char* kAutomatic = "Automatic";
extern const std::vector<std::string> kDefaultFields;          // both drivers' FIELDS default
extern const std::vector<std::string> kDtfeAllowedFields;      // what the standard binary computes
extern const std::vector<std::string> kStackDefaultFields;
struct StackField {
    const char* name;
    const char* label;
    int bytes;
};
extern const std::vector<StackField> kStackFields;
std::string quality_name(const std::string& q);    // 'Exact' / 'Fast'
std::string favor_name(const std::string& f);      // 'Speed' / 'Accuracy'
std::string advanced_row(const std::string& key);  // the Advanced group's row titles
std::string advanced_name(const std::string& key); // ... and their names in a one-line list

// ---- builds and machine facts
std::string binary_name(const std::string& estimator, const std::string& precision = "single", int dim = 3);
bool binary_built(const std::string& estimator, const std::string& precision = "single", int dim = 3);
std::string build_hint(const std::string& precision = "single", int dim = 3);
bool gpu_built(const std::string& estimator, const std::string& precision = "single", int dim = 3);
std::string gpu_backend(const std::string& estimator, const std::string& precision = "single", int dim = 3);
bool tbb_built(const std::string& precision = "single", int dim = 3);
double machine_ram_gb();
std::string sim_dir(const std::string& sim, const std::string& data_root);   // runspec.sim_dir, as str(Path)
bool root_ok(const std::string& data_root);

// ---- a job's quality and overrides
struct QualityMode {
    std::string deposit;              // 'exact' | 'sampled'
    int64_t nsub = 1;
    std::optional<bool> gpu;          // nullopt: Automatic
    bool face_gradient = true, vertex_mass = true, parallel_triangulation = false, ordered_merge = true;
    std::string gpu_share = "auto";
    std::string favor;
};
QualityMode quality_mode(const std::string& quality);

using Problem = std::pair<std::string, std::string>;     // (level, message)
using Problems = std::vector<Problem>;

// An environment as the launcher builds one: keys in the order they were first set (a dict's update keeps a key's
// place).
class Env {
public:
    void set(const std::string& k, const std::string& v);
    void update(const Env& o);
    const std::string* get(const std::string& k) const;
    bool has(const std::string& k) const { return get(k) != nullptr; }
    const std::vector<std::pair<std::string, std::string>>& items() const { return items_; }
    bool empty() const { return items_.empty(); }
    json::object to_json() const;

private:
    std::vector<std::pair<std::string, std::string>> items_;
};

struct Step {
    std::string label;
    std::vector<std::string> argv;
    Env env;
    std::string tee, after;
    std::string line() const;
    json::object to_json() const;
};

// The fields every run job shares (duck-typed in the Python): a Grids, Pipeline or Custom job overrides what differs.
class JobSpec {
public:
    virtual ~JobSpec() = default;
    virtual std::unique_ptr<JobSpec> clone() const = 0;
    virtual std::string kind() const = 0;                          // 'grids', 'pipeline', 'custom'
    virtual std::string estimator() const { return "ps"; }
    virtual int dim() const { return 3; }
    virtual std::optional<std::string> own_precision() const { return std::nullopt; }   // a Custom job's field
    virtual std::string output() const { return "grids"; }
    virtual double halo_release() const { return 0.0; }
    virtual std::set<std::string> extra_device_flags() const { return {}; }
    virtual std::optional<bool> extra_names_route() const { return std::nullopt; }      // nullopt: the job has none
    virtual std::optional<bool> extra_names_merge() const { return std::nullopt; }
    virtual bool is_custom() const { return false; }
    virtual std::vector<std::string> advanced_keys() const;        // the override keys the job takes
    virtual QualityMode mode() const;
    virtual json::object to_dict() const = 0;
    virtual std::string memory_key() const = 0;

    std::string quality = kQualityDefault, favor = kFavorDefault, run_mode = "balanced";
    std::vector<std::string> fields;
    bool caustics = true, caustic_cusps = false, start_over = false;
    std::string tess_cache;
    bool keep_tess = true;   // each snapshot's tessellation kept for Explore's zoom (KEEP_TESSELLATION; not Custom)
    bool brick_grids = true; // fast-read copies of the density and velocity for Explore (BRICK_GRIDS; not Custom)
    bool mean_field_grids = true;   // a PS-DTFE run's divergence, shear, vorticity, gradient (MEAN_FIELD_GRIDS; not Custom)
    // the optional mean-field fields written after each snapshot, space-separated lamina meanfield --extra options
    // (MEAN_FIELD_EXTRA; not Custom; none by default)
    std::string mean_field_extra;
    // the face gradient's stream-average twins, space-separated PS_STREAM_TWINS words (divergence gradient shear
    // vorticity; not Custom; none by default, Luuk's choice of 16 Dec)
    std::string stream_twins;
    // PS-DTFE's density-weighted velocity and its derivatives (Hahn, Angulo & Abel 2015), space-separated
    // PS_DENSITY_WEIGHTED words (velocity divergence shear vorticity; not Custom; none by default, Luuk's choice of 17 Dec)
    std::string density_weighted;
    json::value advanced = json::object();   // as saved; cleaned where read (job_advanced)
};

// the Advanced overrides, cleaned (known keys in kAdvancedKeys order, each value in its row's range)
using Advanced = std::vector<std::pair<std::string, json::value>>;
std::optional<json::value> advanced_value(const std::string& key, const json::value& v);
Advanced clean_advanced(const json::value& raw, const std::vector<std::string>& keys);
Advanced job_advanced(const JobSpec& s);
json::object advanced_object(const Advanced& a);

std::string refusal(const JobSpec& s, const std::string& key, const json::value& value, const std::string& deposit);
QualityMode apply_advanced(QualityMode mode, const JobSpec& s);
bool favor_applies(const JobSpec& s, std::optional<std::string> deposit = std::nullopt);
std::string job_favor(const JobSpec& s);
bool job_mixes(const JobSpec& s, const QualityMode* m = nullptr, const std::string& reported = "");
std::string job_precision(const JobSpec& s);
bool job_gpu_built(const JobSpec& s);
int64_t job_partition(const JobSpec& s);
int64_t job_concurrency(const JobSpec& s);
double job_memory_budget(const JobSpec& s);
std::vector<std::pair<std::string, std::string>> advanced_refused(const JobSpec& s);
std::string advanced_value_text(const std::string& key, const json::value& v);
std::vector<std::pair<json::value, std::string>> advanced_choices(const JobSpec& s, const std::string& key);
std::vector<std::string> advanced_rows(const JobSpec& s);
std::string advanced_text(const JobSpec& s);
std::string advanced_count_text(int64_t n);
std::string automatic_text(const JobSpec& s, const std::string& key, const json::object* checks = nullptr);
Problems advanced_problems(const JobSpec& s);
std::string reported_device(const JobSpec& s, const json::object* checks = nullptr);
std::string runs_on_text(const JobSpec& s, const json::object* checks = nullptr);
std::string runs_on_tip(const JobSpec& s, const json::object* checks = nullptr);
void keep_run_count(JobSpec& s, const runlog::RunRecord& rec);

bool face_gradient_applies(const JobSpec& s);
std::string face_gradient_env(const JobSpec& s);
bool face_route_on(const JobSpec& s);
Problems quality_problems(const JobSpec& s, bool derivatives = true);
Problems ps_option_problems(const JobSpec& s);
Problems run_option_problems(const JobSpec& s);
Env run_option_env(const JobSpec& s);
Env gpu_pin_env(std::optional<bool> gpu);
Env ps_run_env(const JobSpec& s);
Env ps_exact_env(bool exact);
Problems root_problems(const std::string& data_root);
Problems busy_problems();
Problems scratch_problems(const std::string& scratch_dir);
Problems precision_problems(const std::string& estimator, const std::string& precision, int dim = 3);
std::vector<std::string> dtfe_fields(const std::vector<std::string>& fields);
// 'twins': the face gradient's stream-average twins as PS_STREAM_TWINS words ('all': the binary's default, a Custom
// run's; 'none' or empty: none and no stream average deposited)
// 'density_weighted': PS_DENSITY_WEIGHTED words (empty or 'none': none)
double grids_gb(int64_t grid, const std::vector<std::string>& fields, const std::string& precision = "single",
                int dim = 3, bool face = false, const std::string& twins = "all",
                const std::string& density_weighted = "");
std::string num(double v);                        // runspec._num
std::string size_gb(double bytes);                // '1,234 GB' / '3.4 GB' / '< 0.1 GB'
std::string snaps_text(const std::vector<int64_t>& snaps);
std::string g_text(double v);                     // f'{v:g}'

// ---- commands as text
std::string q(const std::string& s);              // a shell word, quoted where needed
std::string display_path(const std::string& a);
std::string shell(const std::vector<std::string>& argv, const Env& env);
std::string script_text(const std::vector<Step>& steps);
std::string export_script(const std::vector<Step>& steps, const std::string& title, const json::object* slurm,
                          const std::string& now_text);

// ---- memory checks
std::vector<std::pair<int64_t, json::object>> parse_reports(const std::string& text);
std::string report_split_text(const json::object& rec, const std::string& estimator, int dim = 3);
std::string strip_ansi(const std::string& s);

// ---- slice stacks
struct StackState {
    std::optional<std::string> error;
    std::string method;
    std::vector<std::string> fields;
    int64_t slices = 0, nu = 0, nv = 0, written = 0;
};
std::optional<StackState> stack_state(const std::string& path);
std::vector<std::pair<int64_t, std::string>> stack_writers(double max_age = 2.0);
bool writes_stack(const std::string& args, const std::string& sim, int64_t snap, int64_t grid, const std::string& folder,
                  const std::string& method = "exact");
bool stack_process(const std::string& args);       // _STACK_PROCESS

// ---- the Grids job
class RunSpec : public JobSpec {
public:
    RunSpec();
    static RunSpec from_dict(const json::object& d);
    void normalise();                               // __post_init__
    std::unique_ptr<JobSpec> clone() const override { return std::make_unique<RunSpec>(*this); }
    std::string kind() const override { return "grids"; }
    std::string estimator() const override { return estimator_; }
    std::string output() const override { return output_; }
    json::object to_dict() const override;
    std::string memory_key() const override;

    bool is_stack() const { return output_ == "stack"; }
    std::string sim_path() const { return sim_dir(sim, data_root); }
    Problems problems() const;
    double grid_gb() const;
    std::pair<std::vector<std::string>, Env> command() const;
    std::string shell_line() const;
    Step check_step() const;
    std::vector<Step> steps() const;
    std::string stack_dir(int64_t snap) const;
    int64_t stack_bytes() const;
    bool stack_sweeps() const;                       // one PS-DTFE run makes the whole stack ('lamina stack' run_sweep)
    int64_t stack_slices_per_run() const;
    int64_t stack_run_bytes() const;
    struct StackRow {
        int64_t snap;
        std::string dir, status;
        std::optional<StackState> state;
        int64_t left = 0, columns = 0;
    };
    std::vector<StackRow> stack_plan() const;
    std::vector<std::string> stack_fields_of(int64_t snap) const;
    std::pair<std::vector<std::string>, Env> stack_command(int64_t snap) const;
    std::vector<Step> stack_steps() const;
    Problems stack_problems() const;
    std::string stack_estimate() const;
    std::string summary() const;                    // job_summary('grids', ...)

    std::string data_root, sim;
    std::vector<int64_t> snapshots;
    std::string estimator_ = "ps";
    int64_t grid = 512;
    std::string slice_plane;
    bool slice_vel_grad = true;
    std::string scratch_dir, output_prefix = "ps_output";
    std::string output_ = "grids";
    std::vector<std::string> stack_fields;
    bool stack_columns = false;
    std::string stack_method = "exact";
};

// The settings that change a run's memory, as a string (a job's memory checks are kept per key): its to_dict without
// 'ignore', an Advanced override it does not pass left out, as json.dumps(..., sort_keys=True)
std::string memory_key_of(const JobSpec& s, const std::vector<std::string>& ignore);

// ---- what the Pipeline, Custom and Plots jobs share
inline constexpr int64_t kAdaptiveMinNu = 1024;            // the adaptive plane size never goes below this
inline constexpr double kPointevalDerivativeSmooth = 10.0; // dtfelib.pointeval.DERIVATIVE_SMOOTH
inline const char* const kPointevalFields[] = {"density", "streams", "speed",    "dispTrace", "dispMag",
                                               "velDiv",  "velShear", "velVort", "denGradMag"};
inline constexpr int64_t kPlaneGhostingMin = 16;          // lamina plane: fewer planes across a slab ghost
inline const char* const kPipelineRenderKeys[] = {"render", "render_fields", "render_project", "render_smooth",
                                                  "render_smooth_derivatives", "render_fixed_range", "render_force"};
inline const char* const kPipelineOnlyKeys[] = {"SIMS",       "SNAPS",       "NU",           "AXIS",
                                                "CENTER",     "PLANES",      "THICKNESS",    "SUPERSAMPLE",
                                                "PLANE_WINDOW", "GRID_SIZE", "FORCE",        "DRY_RUN", "PYTHON"};
std::string figures_root();                        // dtfelib.cli.FIGURES_ROOT: $LAMINA_FIGURES_ROOT, else python/figures
std::string analysis_python();                     // the Python the commands name (places().python, else python3)
std::vector<std::string> words(const std::string& text);   // a typed list: commas and spaces alike
Env plot_env(const std::string& data_root, const std::string& sim);
std::string py_repr(const std::string& s);         // repr(str)
// [u0, u1, v0, v1] from a 'u0 u1 v0 v1' window (Mpc); nullopt when blank; std::invalid_argument (Python's message)
// when malformed
std::optional<std::vector<double>> window_values(const std::string& text);
// does an image plane's sidecar ('lamina plane''s .json) describe this geometry (dtfelib.io.plane_geometry_matches)
bool plane_geometry_matches(const json::value& side, std::optional<double> center, int64_t planes, double thickness,
                            int64_t supersample, const std::optional<std::vector<double>>& window);
int64_t plane_points(const std::string& path);    // points in a raw float64 x3 --sample-points file (0: unreadable)

// ---- the Pipeline job: scripts/run_ps_pipeline.sh, the grids and an image plane for every stale snapshot of the
// chosen simulations, then plot_pointeval.py per simulation
class PipelineSpec : public JobSpec {
public:
    PipelineSpec();
    static PipelineSpec from_dict(const json::object& d);
    void normalise();
    std::unique_ptr<JobSpec> clone() const override { return std::make_unique<PipelineSpec>(*this); }
    std::string kind() const override { return "pipeline"; }
    json::object to_dict() const override;
    std::string memory_key() const override;

    std::string plane_json(const std::string& sim, int64_t nu = 0) const;
    std::vector<int64_t> adaptive_sizes() const;
    std::optional<int64_t> planned_nu(const std::string& sim, int64_t snap) const;
    std::optional<std::vector<double>> window() const { return window_values(window_); }
    int64_t plane_points(int64_t nu = 0) const;
    std::optional<bool> plane_matches(const std::string& sim, int64_t nu = 0) const;   // nullopt: malformed
    Step check_step(const std::string& sim, const std::vector<int64_t>& snaps, int64_t nu) const;
    std::pair<std::vector<int64_t>, int64_t> stale(const std::string& sim, int64_t nu = 0) const;
    Problems problems() const;
    std::pair<std::vector<std::string>, Env> command() const;
    std::vector<std::pair<int64_t, std::vector<int64_t>>> adaptive_groups(const std::string& sim) const;
    std::vector<Step> steps() const;
    std::string summary() const;

    std::string data_root;
    std::vector<std::string> sims;
    int64_t nu = 8192;
    std::string axis = "z", center;
    int64_t planes = 1;
    double thickness = 2.0;
    int64_t supersample = 1;
    std::string window_;
    bool vel_grad = true;
    int64_t grid = 512;
    std::string output_prefix = "ps_output", scratch_dir;
    bool force = false, plan_only = false, render = true;
    std::string render_fields, render_project = "plane";
    double render_smooth = 0.0, render_smooth_derivatives = kPointevalDerivativeSmooth;
    bool render_fixed_range = false, render_force = false;
    std::string figures_root_;
    bool adaptive = false;
    json::value plan = json::object();    // {sim: {"NNN": nu}} from the memory check
    std::string plan_key;

private:
    Step render_step(const std::string& sim, int64_t nu, const std::vector<int64_t>* snaps) const;
};

// ---- the Custom job: the program itself on the user's own snapshot file (Gadget HDF5 / binary or text), every
// assumption the TNG scripts make (layout, units, the initial-conditions file) spelled out as options
inline constexpr double kStandardPadding = 15.0;       // dtfelib.estimator.STANDARD_PADDING
inline const int64_t kInputTypes[] = {105, 101, 111, 112};
std::string custom_out_default();                      // ~/DTFE-output
std::optional<int> snapshot_dim(const std::string& path, int64_t input_type = 105);   // 2 or 3; nullopt: cannot tell
std::optional<double> hdf5_boxsize(const std::string& path);
std::optional<double> hdf5_redshift(const std::string& path);
std::optional<bool> hdf5_has(const std::string& path, const std::string& dataset);    // nullopt: cannot tell
std::vector<std::string> extra_options(const std::string& text);   // shlex.split, [] when the quotes do not close

class CustomSpec : public JobSpec {
public:
    CustomSpec();
    static CustomSpec from_dict(const json::object& d);
    void normalise();
    std::unique_ptr<JobSpec> clone() const override { return std::make_unique<CustomSpec>(*this); }
    std::string kind() const override { return "custom"; }
    std::string estimator() const override { return estimator_; }
    int dim() const override { return int(dim_); }
    std::optional<std::string> own_precision() const override { return precision; }
    double halo_release() const override { return halo_release_; }
    std::set<std::string> extra_device_flags() const override;
    std::optional<bool> extra_names_route() const override;
    std::optional<bool> extra_names_merge() const override;
    bool is_custom() const override { return true; }
    json::object to_dict() const override;
    std::string memory_key() const override;

    std::string name() const;
    std::string output_root() const;
    std::string binary() const;
    std::vector<std::string> own_command() const;
    std::vector<std::string> command() const;          // own_command + the extra options
    bool demo_pending() const;
    Env run_env() const;
    Step check_step() const;
    std::vector<Step> steps() const;
    json::object settings_sidecar() const;
    Problems problems() const;
    std::string summary() const;

    std::string input_file;
    int64_t input_type = 105, dim_ = 3;
    double mpc_unit = 1.0;
    bool periodic = true;
    std::vector<double> box;
    std::string estimator_ = "ps", lagrangian = "file", lagrangian_file;
    int64_t grid = 128;
    bool vertex_mass = false;
    std::string precision = "single";
    double alpha_shape = 3.0;
    std::string scalar_dataset, output_dir, output_name, scratch_dir;
    std::string sample_points;
    bool pts_vel_grad = true;
    std::vector<double> window;
    double halo_release_ = 0.0;
    bool per_stream = false, per_stream_ids = false;
    // PS-DTFE's cells and per-stream values (the Qt app, 20 Dec; written in the settings only when set, so a job without
    // them reads and saves as the launcher's): 'elements' delaunay (the default), quadratic (curved cells on the
    // particle lattice) or lattice-linear (straight ones), cut 'subdivide' times per spacing; 'lattice_sites' where
    // each particle's site comes from: positions (its initial position), ids (its ParticleID, N-GenIC's order) or
    // ids_auto (its ParticleID, the tiling found from the initial positions); 'cell_streams' K > 0: each cell's
    // streams, at most K, and their maps; 'flat_tets': thicken the flattest tetrahedra instead of dropping them
    std::string elements = "delaunay", lattice_sites = "positions";
    int64_t subdivide = 2, cell_streams = 0;
    bool flat_tets = false;
    bool lattice() const { return estimator_ == "ps" && elements != "delaunay"; }
    std::string extra_args;
    int64_t demo_n = 0;
    std::string demo_file;
};
double window_share(const CustomSpec& s);              // the part of the box a PS-DTFE grid window covers (1: no window)
inline constexpr const char* kElements[] = {"delaunay", "quadratic", "lattice-linear"};
inline constexpr const char* kLatticeSites[] = {"positions", "ids", "ids_auto"};
inline constexpr int64_t kCellStreamsDefault = 16;      // the run panel's cap when per-stream values are ticked
// the first-run demo: a synthetic 32^3 crossed-wave snapshot (streams 1/3/9/27) and a quick PS-DTFE run on it at the
// default quality, Exact, with no download (output_dir '' = ~/DTFE-output/demo)
CustomSpec demo_spec(const std::string& output_dir = "");

// ---- the Data job: download_snapshots.sh (snapshots, group catalogues, merger trees, initial conditions), then
// 'lamina merge' (h-free combined files); only what is not merged yet
inline constexpr int64_t kRawBytesPerParticle = 64, kMergedBytesPerParticle = 52;
std::string api_key_file();                       // ~/.tng_api_key

// ---- the first-run setup (setup_wizard.py; jobs_setup.cc)
struct Status {
    bool ok = false;
    std::string text;      // one line
};
Status binary_status(const std::string& name);    // ./DTFE, ./PS-DTFE, their -double pair or the -2d programs
Status lamina_status();
Status python_status();                           // the analysis Python imports numpy, h5py, matplotlib, scipy
bool has_packages(const std::string& python);     // ... located, not imported (tens of ms)
std::string find_analysis_python();               // $PYTHON, else the python3 on PATH or the GUI venv with the packages
// make for both binaries (Metal on a Mac, else CPU-only) plus ./lamina; double_pair: the -double pair; dim 2: the 2D ones
std::vector<std::string> build_command(bool double_pair = false, int dim = 3);
inline const char* const kBinaries[] = {"PS-DTFE", "DTFE"};
inline const char* const kDoubleBinaries[] = {"PS-DTFE-double", "DTFE-double"};
inline const char* const kTwoDBinaries[] = {"PS-DTFE-2d", "DTFE-2d"};
std::vector<std::string> cache_move_command(const std::string& folder);    // analyze.py cache --move FOLDER --yes
void save_api_key(const std::string& key, const std::string& path = "");   // 0600; throws (invalid_argument: empty)
bool in_icloud(const std::string& path);
std::string local_cache_dir();                    // the Python launcher's cache folder while it exists, else cache_root()
std::optional<std::string> icloud_cache_offer();  // local_cache_dir when the repository AND the cache are in iCloud
bool api_key_available();                         // $TNG_API_KEY, or a readable key file
std::vector<std::string> tng_simulations();       // every TNG run the launcher knows, -Dark twin first
std::optional<int64_t> dm_particles(const std::string& sim);
const std::vector<std::pair<int64_t, double>>& snapshot_ladder();   // config.py's SNAPSHOT_TO_REDSHIFT
struct SnapshotState {
    int64_t chunks = 0, gc_chunks = 0;
    bool merged = false, gc_merged = false;
};
struct SimState {
    int64_t tree_chunks = 0;
    bool tree_merged = false, ics_raw = false, ics_converted = false;
};
SnapshotState snapshot_state(const std::string& sim_path, int64_t n);
SimState sim_state(const std::string& sim_path);
std::vector<int64_t> data_snapshots(const std::string& sim_path);   // the ladder + every snapshot on disk

class DataSpec {
public:
    DataSpec();
    static DataSpec from_dict(const json::object& d);
    json::object to_dict() const;
    std::string sim_path() const { return sim_dir(sim, data_root); }
    bool downloads() const;
    struct Todo {
        std::vector<int64_t> snaps, gcs;
        bool trees = false, ics = false;
        std::vector<std::pair<int64_t, SnapshotState>> states;
        SimState whole;
    };
    Todo todo() const;
    std::vector<Step> steps() const;
    std::vector<std::string> stale_partials() const;
    std::pair<int64_t, int64_t> download_bytes() const;   // (raw download, merged output) estimates
    Problems problems() const;
    std::string summary() const;

    std::string data_root, sim;
    std::vector<int64_t> snapshots;
    bool download_snapshots = true, download_groupcats = false, download_trees = false, download_ics = false;
    bool merge_snapshots = true, merge_groupcats = false, merge_trees = false, convert_ics = false;
    bool delete_chunks = false;
};

// ---- the Plots job: the figure scripts in python/plot (and analyze.py), one step per script call. The figure sets
// (their options, labels and defaults, the void scripts' own defaults) are data: src/analysis/figure_sets.json
struct FigureOpt {
    std::string key, label, kind;     // kind: bool | int | float | choice | text | plane | multi
    json::value dflt;
    std::vector<std::string> choices;
    std::string help;
    std::vector<double> limits;       // a float's (min, max, decimals)
    std::string row;
};
struct FigureSet {
    std::string key, title, script, per, about, output;   // per: snapshot | series | sim
    bool common = true;
    std::vector<FigureOpt> opts;
    bool has_opt(const std::string& k) const;
};
// a figure set's program: python/<script>, or ./lamina for a script 'lamina <command>' (the void catalogue build)
bool is_lamina(const FigureSet& fs);
std::string script_file(const FigureSet& fs);
struct FigureTable {
    std::vector<FigureSet> sets;
    std::vector<FigureOpt> void_halo_opts;
    json::object constants;
    std::string error;                // why the table could not be read ('' = read)
    const FigureSet* find(const std::string& key) const;
    const json::value& constant(const std::string& name) const;
};
std::string figure_table_path();
const FigureTable& figure_table();
bool has_outputs(const std::string& snapdir, const std::string& prefix, const std::string& estimator);
bool has_grids(const std::string& snapdir, const std::string& method, const std::string& prefix);
std::vector<std::string> plane_sidecars(const std::string& sim_path);

// ---- what is on disk for the run tabs (jobs_find.cc)
std::vector<std::string> simulations(const std::string& root);    // with merged snapshots under the data root
struct SnapInfo {
    int64_t n = 0;
    std::optional<double> z;
    bool done = false;
};
// a simulation's merged snapshots: number, redshift (header), and whether done(snapdir) (else: has_outputs)
std::vector<SnapInfo> snapshots(const std::string& sim_path, const std::function<bool(const std::string&)>& done = {},
                                const std::string& prefix = "ps_output", const std::string& estimator = "ps");
std::vector<std::string> planes(const std::string& sim_path);      // --sample-points files ('*plane*.bin')
bool sim_less(const std::string& a, const std::string& b);         // natural order: TNG50 < TNG100 < TNG300
// the analysis caches' folder (config.CACHE_DIR): LAMINA_ANALYSIS_CACHE, else the one line of ~/.config/lamina/cache_dir (old ~/.config/dtfe/cache_dir still read)
// ($XDG_CONFIG_HOME's), else python/cache
std::string analysis_cache_dir();
// where the app keeps void catalogues: lamina's own (cache_root()/voids), the folder `lamina voids` writes to when the
// grids' folder is not writable and reads when it is, so one catalogue serves the app and the command line
std::string void_cache_dir();
// lamina's cache root (LAMINA_CACHE_DIR, else the platform's): the critical points go in its 'critical' folder
std::string lamina_cache_dir();
// figure files (.png .pdf .jpg .jpeg .svg, any case) under the roots, newest first, resolved, with their mtime;
// since: only those modified at/after it (runspec.figures)
std::vector<std::pair<std::string, double>> figures(const std::vector<std::string>& roots,
                                                    std::optional<double> since = std::nullopt, size_t limit = 2000);

class PlotSpec {
public:
    PlotSpec();
    static PlotSpec from_dict(const json::object& d);
    json::object to_dict() const;
    std::string sim_path() const { return sim_dir(sim, data_root); }
    json::value opt(const std::string& set_key, const std::string& key) const;
    std::vector<Step> steps() const;
    Problems problems() const;
    std::string summary() const;

    std::string data_root, sim;
    std::vector<int64_t> snapshots;
    std::vector<std::string> sets = {"fields"};
    std::string method = "auto", prefix;
    double smooth = 0.0;
    json::value options = json::object();
    std::string figures_root_;

private:
    std::vector<std::string> common_args() const;
    std::string snap_estimator(int64_t n) const;
    std::string pts_prefix(int64_t n) const;
    std::vector<std::string> void_args(const std::string& key) const;
    std::vector<std::string> halo_args(const std::string& key) const;
    std::vector<std::string> set_args(const std::string& key) const;     // a halo analysis set's own options
    std::vector<std::string> script_args(const std::string& key) const;
    // the clean void figures (voidbasins, voidpairs, antihalos): their arguments, an option's text without the spaces
    // around it, and whether the set only draws a table again
    std::vector<std::string> clean_args(const std::string& key, const std::vector<std::string>& snap_words) const;
    std::string text(const std::string& set_key, const std::string& key) const;
    bool redraws(const std::string& key) const;
    std::pair<std::optional<std::vector<double>>, std::optional<std::vector<double>>> fixed_r_smoothings() const;
    Step fixed_r_step(const std::vector<std::string>& base, const Env& env) const;
};

}  // namespace lamina::jobs
