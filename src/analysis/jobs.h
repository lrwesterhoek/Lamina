// The launcher's run jobs: what a Grids job (and, through the same base, the Pipeline and Custom jobs) asks for, the
// checks before it runs, and the commands it runs (run_ps_dtfe.sh / run_dtfe.sh or 'lamina stack' with the driver
// knobs pinned). The Qt app's run tabs build on these. The launcher's Python (tests/reference/gui/runspec.py) does the same
// until the Qt app replaces it; tests/py_lamina_jobs_test.py holds the two to the same answers.
#pragma once
#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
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
// once, after set_places: the analysis Python is looked for in a thread (find_analysis_python); analysis_python() waits for it
void find_python_in_background();
std::string python_place(bool wait);       // places().python, or the one found so ('' while not, without 'wait')

// ---- tables (runspec.py's constants)
inline const char* const kQualities[] = {"exact", "smooth", "fast"};
inline constexpr const char* kQualityDefault = "exact";
inline const char* const kOutputs[] = {"grids", "stack"};
inline const char* const kRunModes[] = {"gentle", "balanced", "performance"};
inline const char* const kAdvancedKeys[] = {"nsub", "smooth_sites", "face_gradient", "partition", "max_concurrent", "mem_budget_gb",
                                            "parallel_triangulation", "ordered_merge", "precision"};
inline constexpr const char* kAutomatic = "automatic";
extern const std::vector<std::string> kDefaultFields;          // both drivers' FIELDS default
extern const std::vector<std::string> kDtfeAllowedFields;      // what the standard binary computes
extern const std::vector<std::string> kStackDefaultFields;
struct StackField {
    const char* name;
    const char* label;
    int bytes;
};
extern const std::vector<StackField> kStackFields;
std::string quality_name(const std::string& q);    // 'Exact' / 'Smooth' / 'Sampled'
std::string advanced_row(const std::string& key);  // the Advanced group's row titles
std::string advanced_name(const std::string& key); // ... and their names in a one-line list

// ---- builds and machine facts
std::string binary_name(const std::string& estimator, const std::string& precision = "single", int dim = 3);
bool binary_built(const std::string& estimator, const std::string& precision = "single", int dim = 3);
bool tbb_built(const std::string& precision = "single", int dim = 3);
double machine_ram_gb();
std::string sim_dir(const std::string& sim, const std::string& data_root);   // runspec.sim_dir, as str(Path)
bool root_ok(const std::string& data_root);

// ---- a job's quality and overrides
struct QualityMode {
    std::string deposit;              // 'exact' | 'sampled'
    int64_t nsub = 1;
    bool face_gradient = true, vertex_mass = true, parallel_triangulation = false, ordered_merge = true;
};
QualityMode quality_mode(const std::string& quality);

// (level, message); level: error, later (an error that a job queued before this one can solve), hint (a choice still to be
// made), warning, info or ok
using Problem = std::pair<std::string, std::string>;
inline bool stops(const Problem& p) { return p.first == "error" || p.first == "later" || p.first == "hint"; }  // the job cannot run yet
inline bool stops_queue(const Problem& p) { return stops(p) && p.first != "later"; }                           // ... nor be queued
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
    bool splits_log() const;        // the program itself writes the log of 'tee': all of it there, its short form on the screen
    std::string line() const;
    json::object to_json() const;
};

// What holds of an option beside its key and its member in a job class's 'each_option', the one list from which a job is read
// and saved (job_options.h), the queue's filter and the memory key come (tests/py_job_options_test.py finds a member without a row)
enum OptionIs : unsigned {
    kWhenSet = 1,       // saved only where it is not its default: a job without it saves as before there was such an option
    kNotMemory = 2      // it changes no run's memory: no part of the memory key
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
    virtual std::optional<bool> extra_names_route() const { return std::nullopt; }      // nullopt: the job has none
    virtual std::optional<bool> extra_names_merge() const { return std::nullopt; }
    virtual bool is_custom() const { return false; }
    virtual std::vector<std::string> advanced_keys() const;        // the override keys the job takes
    virtual QualityMode mode() const;
    virtual json::object to_dict() const = 0;
    virtual std::string memory_key() const = 0;
    std::vector<std::string> run_fields() const;     // the '--field' words of its runs, with those the scripts add

    bool smooth() const { return estimator() == "ps" && quality == "smooth"; }     // the smooth sheet ('--ps-elements smooth')

    std::string quality = kQualityDefault, run_mode = "balanced";
    std::vector<std::string> fields;
    bool caustics = true, caustic_cusps = false, start_over = false;
    std::string tess_cache;  // the runs' own '--tessellation-cache' folder; '' none
    std::string tess_folder; // where a kept tessellation goes and a slice stack's partitions; '' beside the data
    bool keep_tess = false;  // each snapshot's tessellation kept for Explore's zooms (KEEP_TESSELLATION)
    bool brick_grids = true; // fast-read copies of the density and velocity for Explore (BRICK_GRIDS)
    bool mean_field_grids = true;   // the mean-field derivatives of 'fields' the run leaves out (MEAN_FIELD_GRIDS)
    // the optional mean-field fields written after each snapshot, space-separated lamina meanfield --extra options
    // (MEAN_FIELD_EXTRA; none by default)
    std::string mean_field_extra;
    // TNG's own fields written after each snapshot, space-separated lamina tng-fields names (TNG_FIELDS; none by default)
    std::string tng_fields;
    // the tables Explore's presets read, made after each snapshot and the void fates after the last, space-separated 'lamina
    // explore tables' words (EXPLORE_TABLES; none by default)
    std::string tables;
    // the face gradient's stream-average twins, space-separated PS_STREAM_TWINS words (divergence gradient shear
    // vorticity; none by default)
    std::string stream_twins;
    // PS-DTFE's density-weighted velocity and its derivatives (Hahn, Angulo & Abel 2015), space-separated
    // PS_DENSITY_WEIGHTED words (velocity divergence shear vorticity; none by default)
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
bool one_run_stack(const JobSpec& s);   // a slice stack one run makes
QualityMode apply_advanced(QualityMode mode, const JobSpec& s);
std::string job_precision(const JobSpec& s);
double job_smooth_sites(const JobSpec& s);        // '--ps-smooth-sites' (0: the program's own)
void prefix_of_quality(std::string& prefix, const JobSpec& s);     // the default prefix is the quality's: 'ps_output' or 'ps_smooth'
int64_t job_partition(const JobSpec& s);
int64_t job_concurrency(const JobSpec& s);
double job_memory_budget(const JobSpec& s);
std::vector<std::pair<std::string, std::string>> advanced_refused(const JobSpec& s);
std::string advanced_value_text(const std::string& key, const json::value& v);
std::vector<std::pair<json::value, std::string>> advanced_choices(const JobSpec& s, const std::string& key);
std::vector<std::string> advanced_rows(const JobSpec& s);
std::string advanced_text(const JobSpec& s);
std::string automatic_text(const JobSpec& s, const std::string& key, const json::object* checks = nullptr);
Problems advanced_problems(const JobSpec& s);
void keep_run_count(JobSpec& s, const runlog::RunRecord& rec);

bool face_gradient_applies(const JobSpec& s);
std::string face_gradient_env(const JobSpec& s);
Problems quality_problems(const JobSpec& s, bool derivatives = true);
Problems ps_option_problems(const JobSpec& s);
Problems smooth_problems(const JobSpec& s, bool slice);     // what Smooth does not go with; 'slice': the job samples a hi-res slice
Env smooth_env(const JobSpec& s);                 // ... and the drivers' knobs for it
Problems run_option_problems(const JobSpec& s);
// Snapshots without the columns of a TNG field that is ticked; 'several': the simulation is named too
Problems tng_problems(const JobSpec& s, const std::string& sim_path, const std::vector<int64_t>& snapshots, bool several = false);
// The void fates of a run with one snapshot, or with so many that they take long
Problems fates_problems(const JobSpec& s, const std::string& sim_path, const std::vector<int64_t>& snapshots, const std::string& prefix, bool several = false);
Env after_run_env(const JobSpec& s);              // the knobs of the steps after a run
Env run_option_env(const JobSpec& s);
Env ps_run_env(const JobSpec& s);
Env ps_exact_env(bool exact);
Problems root_problems(const std::string& data_root);
Problem no_sim_problem(const std::string& sim);                    // a simulation that is not in the data folder
Problems sim_problems(const std::string& data_root, const std::string& sim);     // the first that keeps a job from its data, if any
// The programs running beside a run that needs 'need_gb' GB and does not fit in 'room_gb' with them (0: only that they
// run, and what is free). A warning names one that is in its way; Explore's tessellation is only told of where the run would
// not fit without it either.
Problems busy_problems(double need_gb = 0, double room_gb = 0);
Problems scratch_problems(const std::string& scratch_dir);
Problems precision_problems(const std::string& estimator, const std::string& precision, int dim = 3);
std::vector<std::string> dtfe_fields(const std::vector<std::string>& fields);
// A stack of exact cell averages by window runs ('lamina stack' and its line in the app): the slices of nu x nv pixels one
// PS-DTFE run takes, as many as fit in kStackMemoryShare of the memory, in kStackAvailableShare of what the other programs
// leave free, and in the memory budget (GB; 0: none set), at most kStackMaxSlicesPerRun
inline constexpr double kStackMemoryShare = 0.45, kStackAvailableShare = 0.75;
inline constexpr int64_t kStackMaxSlicesPerRun = 128;
int64_t stack_cell_bytes(const std::vector<std::string>& fields);       // the program's peak memory per window cell
int64_t stack_slices_per_run(const std::vector<std::string>& fields, int64_t nu, int64_t nv, double budget_gb);
// The memory the sweep that makes a whole stack in one run may take: the budget (GB; 0: none set), else this share of the
// memory (the program is also given at most kSweepAvailableShare of what is free when it starts); and whether the least it
// needs fits there: its particles, and 32 planes of the slices' pixels (src/dtfe/ps_stack_run.cc)
inline constexpr double kSweepMemoryShare = 0.7, kSweepAvailableShare = 0.85;
inline constexpr double kSweepParticleBytes = 76;    // PS-DTFE's particle and its place in the bins
double stack_window_room(double budget_gb);    // ... and the memory a run of a few slices may take
double stack_sweep_room(double budget_gb);
bool stack_sweep_fits(double particles, double pixels, double budget_gb);
std::string num(double v);                        // runspec._num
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
std::string slower_text(const json::object& rec);     // what of the job's settings keeps the run off the fast engine; '' nothing
std::string strip_ansi(const std::string& s);

// ---- slice stacks
struct StackState {
    bool readable = true;
    std::string method;
    std::vector<std::string> fields;
    int64_t slices = 0, nu = 0, nv = 0, written = 0;
};
std::optional<StackState> stack_state(const std::string& path);
std::vector<std::pair<int64_t, std::string>> stack_writers(double max_age = 2.0);
bool writes_stack(const std::string& args, const std::string& sim, int64_t snap, int64_t grid, const std::string& folder,
                  const std::string& method = "exact");
bool stack_process(const std::string& args);       // _STACK_PROCESS

// The snapshots of a job that a run would compute (the others are up to date), out of how many. 'unsure': those of 'todo'
// that may be up to date, as the driver has not said so (yet: 'asking')
struct ToCompute {
    std::vector<int64_t> todo;
    int64_t total = 0;
    std::set<int64_t> unsure;
    bool asking = false;
};
// The driver is asked in a dry run, seconds on a slow disk: with 'told' in a thread of its own, which calls 'told' after
// each answer; without, at once
void count_in_background(std::function<void()> told);
// The snapshots of 'c' whose grids the run would write over, by their numbers and the grids' cells a side
// ('named': the simulation too)
Problems overwrite_problems(const std::string& sim, const std::string& data_root, const std::string& root_name, const ToCompute& c,
                            bool named = false);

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
    std::pair<std::vector<std::string>, Env> command() const;
    std::string shell_line() const;
    Step check_step() const;
    std::vector<Step> steps() const;
    ToCompute to_compute() const;                    // of its snapshots (grids, not a stack)
    std::string stack_dir(int64_t snap) const;
    int64_t stack_bytes() const;
    bool stack_sweeps() const;                       // one PS-DTFE run makes the whole stack ('lamina stack' run_sweep)
    int64_t stack_slices_per_run() const;
    double stack_room() const;                    // the memory (bytes) its runs may take with no budget set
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
    std::optional<times::Expected> stack_time(const std::vector<StackRow>& plan) const;   // all it has left to write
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
    bool plan_only = false;                          // the driver's dry run: what it would do, and nothing done

    // every option once, in the order the JSON has them
    template <class F>
    static void each_option(F&& f) {
        f("data_root", &RunSpec::data_root);
        f("sim", &RunSpec::sim);
        f("snapshots", &RunSpec::snapshots, kNotMemory);
        f("estimator", &RunSpec::estimator_);
        f("quality", &RunSpec::quality);
        f("grid", &RunSpec::grid);
        f("fields", &RunSpec::fields);
        f("run_mode", &RunSpec::run_mode);
        f("caustics", &RunSpec::caustics);
        f("caustic_cusps", &RunSpec::caustic_cusps);
        f("slice_plane", &RunSpec::slice_plane);
        f("slice_vel_grad", &RunSpec::slice_vel_grad);
        f("scratch_dir", &RunSpec::scratch_dir);
        f("output_prefix", &RunSpec::output_prefix);
        f("tess_cache", &RunSpec::tess_cache, kNotMemory);
        f("tess_folder", &RunSpec::tess_folder, kWhenSet | kNotMemory);
        f("keep_tess", &RunSpec::keep_tess);
        f("brick_grids", &RunSpec::brick_grids, kWhenSet | kNotMemory);
        f("mean_field_grids", &RunSpec::mean_field_grids, kWhenSet | kNotMemory);
        f("mean_field_extra", &RunSpec::mean_field_extra, kWhenSet | kNotMemory);
        f("tng_fields", &RunSpec::tng_fields, kWhenSet | kNotMemory);
        f("tables", &RunSpec::tables, kWhenSet | kNotMemory);
        f("stream_twins", &RunSpec::stream_twins, kWhenSet);
        f("density_weighted", &RunSpec::density_weighted, kWhenSet);
        f("start_over", &RunSpec::start_over, kNotMemory);
        f("plan_only", &RunSpec::plan_only, kWhenSet | kNotMemory);
        f("output", &RunSpec::output_);
        f("stack_fields", &RunSpec::stack_fields);
        f("stack_columns", &RunSpec::stack_columns);
        f("stack_method", &RunSpec::stack_method);
    }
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
inline const char* const kPipelineOnlyKeys[] = {"SIMS",       "SNAPS",       "NU",           "AXIS",
                                                "CENTER",     "PLANES",      "THICKNESS",    "SUPERSAMPLE",
                                                "PLANE_WINDOW", "GRID_SIZE", "FORCE",        "DRY_RUN", "PYTHON"};
std::string figures_root();                        // dtfelib.cli.FIGURES_ROOT: $LAMINA_FIGURES_ROOT, else python/figures
std::string analysis_python();                     // the Python the commands name (python_place, else python3)
std::vector<std::string> words(const std::string& text);   // a typed list: commas and spaces alike
Env plot_env(const std::string& data_root, const std::string& sim);
// [u0, u1, v0, v1] from a 'u0 u1 v0 v1' window (Mpc); nullopt when blank; std::invalid_argument (Python's message)
// when malformed
std::string slice_axes(const std::string& axis);       // the axes of a slice's picture, the horizontal one first: "xy", "yz", "zx"
std::optional<std::vector<double>> window_values(const std::string& text, const std::string& axis = "z");
// does an image plane's sidecar ('lamina plane''s .json) describe this geometry (dtfelib.io.plane_geometry_matches)
bool plane_geometry_matches(const json::value& side, std::optional<double> center, int64_t planes, double thickness,
                            int64_t supersample, const std::optional<std::vector<double>>& window);
int64_t plane_points(const std::string& path);    // points in a raw float64 x3 --sample-points file (0: unreadable)
// the outputs of a simulation whose point values were made at the slice 'bin', by their run logs: snapshot, output root
std::vector<std::pair<int64_t, std::string>> values_of_slice(const std::string& sim_path, const std::string& bin);
// such a file's shape from the .json beside it: "1024² pixels", "1024 × 512 pixels, 16 planes, 2 × 2 sub-samples"; one
// without it: "262,144 pixels"
std::string plane_shape(const std::string& path);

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
    bool planned() const;                 // adaptive, with a plan made for these settings
    std::optional<std::vector<double>> window() const { return window_values(window_, axis); }
    int64_t plane_points(int64_t nu = 0) const;
    std::optional<bool> plane_matches(const std::string& sim, int64_t nu = 0) const;   // nullopt: malformed
    Step check_step(const std::string& sim, const std::vector<int64_t>& snaps, int64_t nu) const;
    // of all the merged snapshots, for planes of nu pixels; 0: of each snapshot's own size
    ToCompute to_compute(const std::string& sim, int64_t nu = 0) const;
    RunSpec grids_of(const std::string& sim) const;  // the job's grids of one simulation, as a Grids job without a slice
    std::pair<std::vector<int64_t>, int64_t> stale(const std::string& sim, int64_t nu = 0) const;    // (todo, total)
    bool counting() const;                // an answer is awaited (count_in_background)
    Problems problems() const;
    std::pair<std::vector<std::string>, Env> command() const;
    std::vector<std::pair<int64_t, std::vector<int64_t>>> adaptive_groups(const std::string& sim) const;
    std::vector<Step> steps() const;
    std::string summary() const;

    std::string data_root;
    std::vector<std::string> sims;
    std::vector<int64_t> snapshots;       // of each simulation, those of them that it has; empty: all it has
    bool own_snapshots = false;           // chosen so: each simulation's own missing ones ('snapshots' is empty)
    bool slice = true;                    // false: the grids alone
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
    json::value maps;                     // the options of the Plots tab's hi-res slice maps, in place of the render_ ones; null: those
    std::string figures_root_;
    bool adaptive = false;
    json::value plan = json::object();    // {sim: {"NNN": nu}} from the memory check
    std::string plan_key;
    int64_t plan_nu = 0;                  // the size the plan was made for (0: a plan saved without it)

    // every option once, in the order the JSON has them
    template <class F>
    static void each_option(F&& f) {
        f("data_root", &PipelineSpec::data_root);
        f("sims", &PipelineSpec::sims, kNotMemory);
        f("snapshots", &PipelineSpec::snapshots, kWhenSet | kNotMemory);
        f("own_snapshots", &PipelineSpec::own_snapshots, kWhenSet | kNotMemory);
        f("slice", &PipelineSpec::slice, kWhenSet);
        f("nu", &PipelineSpec::nu, kNotMemory);
        f("axis", &PipelineSpec::axis);
        f("center", &PipelineSpec::center, kNotMemory);
        f("planes", &PipelineSpec::planes);
        f("thickness", &PipelineSpec::thickness, kNotMemory);
        f("supersample", &PipelineSpec::supersample);
        f("window", &PipelineSpec::window_);
        f("vel_grad", &PipelineSpec::vel_grad);
        f("grid", &PipelineSpec::grid);
        f("fields", &PipelineSpec::fields);
        f("quality", &PipelineSpec::quality);
        f("run_mode", &PipelineSpec::run_mode);
        f("caustics", &PipelineSpec::caustics);
        f("caustic_cusps", &PipelineSpec::caustic_cusps);
        f("tess_cache", &PipelineSpec::tess_cache);
        f("tess_folder", &PipelineSpec::tess_folder, kWhenSet | kNotMemory);
        f("keep_tess", &PipelineSpec::keep_tess);
        f("brick_grids", &PipelineSpec::brick_grids, kWhenSet | kNotMemory);
        f("mean_field_grids", &PipelineSpec::mean_field_grids, kWhenSet | kNotMemory);
        f("mean_field_extra", &PipelineSpec::mean_field_extra, kWhenSet | kNotMemory);
        f("tng_fields", &PipelineSpec::tng_fields, kWhenSet | kNotMemory);
        f("tables", &PipelineSpec::tables, kWhenSet | kNotMemory);
        f("stream_twins", &PipelineSpec::stream_twins, kWhenSet);
        f("density_weighted", &PipelineSpec::density_weighted, kWhenSet);
        f("start_over", &PipelineSpec::start_over, kNotMemory);
        f("output_prefix", &PipelineSpec::output_prefix);
        f("scratch_dir", &PipelineSpec::scratch_dir);
        f("force", &PipelineSpec::force, kNotMemory);
        f("plan_only", &PipelineSpec::plan_only, kNotMemory);
        f("render", &PipelineSpec::render, kNotMemory);
        f("render_fields", &PipelineSpec::render_fields, kNotMemory);
        f("render_project", &PipelineSpec::render_project, kNotMemory);
        f("render_smooth", &PipelineSpec::render_smooth, kNotMemory);
        f("render_smooth_derivatives", &PipelineSpec::render_smooth_derivatives, kNotMemory);
        f("render_fixed_range", &PipelineSpec::render_fixed_range, kNotMemory);
        f("render_force", &PipelineSpec::render_force, kNotMemory);
        f("maps", &PipelineSpec::maps, kWhenSet | kNotMemory);
        f("figures_root", &PipelineSpec::figures_root_, kNotMemory);
        f("adaptive", &PipelineSpec::adaptive, kNotMemory);
        f("plan", &PipelineSpec::plan, kNotMemory);
        f("plan_key", &PipelineSpec::plan_key, kNotMemory);
        f("plan_nu", &PipelineSpec::plan_nu, kWhenSet | kNotMemory);
    }

private:
    Problems slice_problems() const;
    json::object map_options() const;
    std::vector<int64_t> snaps_of(const std::string& sim) const;       // 'snapshots', those that the simulation has
    Step render_step(const std::string& sim, int64_t nu, const std::vector<int64_t>* snaps) const;
};

// ---- the Custom job: the program itself on the user's own snapshot file (Gadget HDF5 / binary or text), every
// assumption the TNG scripts make (layout, units, the initial-conditions file) spelled out as options
inline constexpr double kStandardPadding = 15.0;       // dtfelib.estimator.STANDARD_PADDING
inline const int64_t kInputTypes[] = {105, 101, 111, 112};
// the results of one's own files: '<data folder>/Own files', without a data folder 'Own files' in runs::home_folder(); a
// folder of the older names ('Custom' and '~/DTFE-output') stays in use where only that one is there
std::vector<std::string> own_files_places(const std::string& data_root);   // the new and the old name, then those in the home folder
std::string own_files_folder(const std::string& data_root);
std::string custom_out_default();                      // own_files_folder without a data folder
std::optional<int> snapshot_dim(const std::string& path, int64_t input_type = 105);   // 2 or 3; nullopt: cannot tell
std::optional<double> hdf5_boxsize(const std::string& path);
std::optional<double> hdf5_redshift(const std::string& path);
double particles_in(const std::string& snapshot);      // Gadget HDF5 or binary; 0: cannot tell
// What the earlier runs of the job's settings on a simulation are looked for as ('points': of the slice)
runlog::EstimateQuery earlier_runs_query(const JobSpec& s, const std::string& sim, int64_t grid, double points);
// How long the job's runs of these snapshots of a simulation take in all: the grid runs ('points': of the slice), the
// steps after them and the tessellations kept for Explore; rough where one of those has no time yet
std::optional<times::Expected> snapshots_time(const JobSpec& s, const std::vector<runlog::RunRecord>& runs,
                                              const std::string& sim, const std::string& data_root,
                                              const std::vector<int64_t>& snapshots, int64_t grid, double points);
std::optional<bool> hdf5_has(const std::string& path, const std::string& dataset);    // nullopt: cannot tell
// The programs' options for the copies that they make with their grids (../grid_copies.h): the coarse ones, and the fast-read ones as
// BRICK_GRIDS has them ("0", "1", "all"), not where they would leave less than kKeepFreeBytes of their disk free
std::vector<std::string> copies_args(bool coarse, const std::string& bricks);
std::vector<std::string> extra_options(const std::string& text);   // shlex.split, [] when the quotes do not close
// What a snapshot file says of itself; an empty value: it does not say
struct FileTells {
    std::optional<int64_t> input_type;             // of kInputTypes
    std::optional<int> dim;
    std::optional<double> box;                     // in the file's length unit
    std::optional<bool> initial_positions;
    bool unread = false;                           // it is there, but cannot be read now
    bool operator==(const FileTells&) const = default;
};
FileTells file_tells(const std::string& path);
inline constexpr double kSmallBoxMpc = 1, kLargeBoxMpc = 8000;     // a box outside these is most likely in another unit
std::string mpc_text(double v);                    // "51.7 Mpc"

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
    std::optional<bool> extra_names_route() const override;
    std::optional<bool> extra_names_merge() const override;
    bool is_custom() const override { return true; }
    json::object to_dict() const override;
    std::string memory_key() const override;

    std::string name() const;
    std::string output_root() const;
    double box_mpc() const;                            // the box's side with the length unit set; 0: not known
    std::string after_driver() const;                  // 'ps' or 'dtfe': 'lamina run after' it; '' no step after the run
    std::vector<std::string> after_fields() const;     // of the mean-field derivatives, those the step after the run makes
    bool whole_box() const;                            // a periodic 3D box, no grid window: mean-field grids can be made
    std::vector<std::string> ticked_fields() const;    // 'fields', for standard DTFE those that it has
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
    int64_t grid = 512;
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
    std::string sheet_folder() const;      // where a Smooth run keeps its sheet for Explore ('': nowhere)
    std::string cells() const { return estimator_ != "ps" ? "delaunay" : smooth() ? "smooth" : elements; }     // (Smooth: whatever 'elements')
    bool lattice() const { return cells() != "delaunay"; }
    std::string extra_args;
    bool after_steps = true;               // the steps after a run that a simulation's grids get too
    int64_t demo_n = 0;
    std::string demo_file;

    // every option once, in the order the JSON has them
    template <class F>
    static void each_option(F&& f) {
        f("input_file", &CustomSpec::input_file);
        f("input_type", &CustomSpec::input_type);
        f("dim", &CustomSpec::dim_);
        f("mpc_unit", &CustomSpec::mpc_unit);
        f("periodic", &CustomSpec::periodic);
        f("box", &CustomSpec::box);
        f("estimator", &CustomSpec::estimator_);
        f("lagrangian", &CustomSpec::lagrangian);
        f("lagrangian_file", &CustomSpec::lagrangian_file);
        f("grid", &CustomSpec::grid);
        f("quality", &CustomSpec::quality);
        f("fields", &CustomSpec::fields);
        f("run_mode", &CustomSpec::run_mode);
        f("vertex_mass", &CustomSpec::vertex_mass);
        f("caustics", &CustomSpec::caustics);
        f("caustic_cusps", &CustomSpec::caustic_cusps);
        f("precision", &CustomSpec::precision);
        f("alpha_shape", &CustomSpec::alpha_shape);
        f("scalar_dataset", &CustomSpec::scalar_dataset);
        f("output_dir", &CustomSpec::output_dir, kNotMemory);
        f("output_name", &CustomSpec::output_name, kNotMemory);
        f("scratch_dir", &CustomSpec::scratch_dir);
        f("tess_cache", &CustomSpec::tess_cache, kNotMemory);
        f("sample_points", &CustomSpec::sample_points);
        f("pts_vel_grad", &CustomSpec::pts_vel_grad);
        f("window", &CustomSpec::window);
        f("halo_release", &CustomSpec::halo_release_);
        f("per_stream", &CustomSpec::per_stream);
        f("per_stream_ids", &CustomSpec::per_stream_ids);
        f("elements", &CustomSpec::elements, kWhenSet);
        f("lattice_sites", &CustomSpec::lattice_sites, kWhenSet);
        f("subdivide", &CustomSpec::subdivide, kWhenSet);
        f("cell_streams", &CustomSpec::cell_streams, kWhenSet);
        f("flat_tets", &CustomSpec::flat_tets, kWhenSet);
        f("tess_folder", &CustomSpec::tess_folder, kWhenSet | kNotMemory);
        f("keep_tess", &CustomSpec::keep_tess, kWhenSet);
        f("brick_grids", &CustomSpec::brick_grids, kWhenSet | kNotMemory);
        f("mean_field_extra", &CustomSpec::mean_field_extra, kWhenSet);
        f("tables", &CustomSpec::tables, kWhenSet | kNotMemory);
        f("stream_twins", &CustomSpec::stream_twins, kWhenSet);
        f("density_weighted", &CustomSpec::density_weighted, kWhenSet);
        f("start_over", &CustomSpec::start_over, kWhenSet | kNotMemory);
        f("after_steps", &CustomSpec::after_steps, kNotMemory);
        f("extra_args", &CustomSpec::extra_args);
        f("demo_n", &CustomSpec::demo_n, kNotMemory);
        f("demo_file", &CustomSpec::demo_file, kNotMemory);
    }
};
inline constexpr const char* kElements[] = {"delaunay", "quadratic", "lattice-linear"};
inline constexpr const char* kLatticeSites[] = {"positions", "ids", "ids_auto"};
inline constexpr int64_t kCellStreamsDefault = 16;      // the run panel's cap when per-stream values are ticked
// the first-run demo: a synthetic 32^3 crossed-wave snapshot (streams 1/3/9/27) and a quick PS-DTFE run on it at the
// default quality, Exact, with no download (output_dir '' = custom_out_default()/demo)
CustomSpec demo_spec(const std::string& output_dir = "");

// ---- the Data job: download_snapshots.sh (snapshots, TNG's own fields, group catalogues, merger trees, initial conditions), then
// 'lamina merge' (h-free combined files); only what is not merged yet
inline constexpr int64_t kRawBytesPerParticle = 64, kMergedBytesPerParticle = 52;
inline constexpr int64_t kIcsBytesPerParticle = 32;     // the initial conditions, and their converted copy again as much
// the columns behind TNG's own fields, at most: of a gas cell (as many as dark matter particles), and what a full snapshot adds
inline constexpr int64_t kGasColumnBytes = 48, kMagneticColumnBytes = 12, kDmColumnBytes = 8;
std::string api_key_file();                       // ~/.tng_api_key

// ---- the first-run setup (setup_wizard.py; jobs_setup.cc)
struct Status {
    bool ok = false;
    std::string text;      // one line
    bool old = false;      // built, but from older files than the source here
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
    int64_t of = 0, gc_of = 0;                     // how many the first one says there are (0: it does not say)
    bool merged = false, gc_merged = false;
    bool whole = false, gc_whole = false;          // every chunk is there
    bool operator==(const SnapshotState&) const = default;
};
struct SimState {
    int64_t tree_chunks = 0;                       // (these do not say how many there are)
    bool tree_merged = false, ics_raw = false, ics_converted = false;
    bool ics_whole = false;
    bool operator==(const SimState&) const = default;
};
SnapshotState snapshot_state(const std::string& sim_path, int64_t n);
SimState sim_state(const std::string& sim_path);
// TNG's own fields ('lamina tng-fields') whose columns a snapshot has on the disk; raw_gas: the gas in its own chunks counts;
// glance: by the first chunk of a folder
std::set<std::string> tng_fields_there(const std::string& sim_path, int64_t n, bool raw_gas = true, bool glance = false);
std::vector<std::string> tng_columns_beside(const std::string& snapdir);      // the fields whose columns are there, at a glance
bool all_tng_fields_there(const std::string& sim_path, const std::string& sim, int64_t n);   // ... all it can have (false: none)
std::vector<int64_t> data_snapshots(const std::string& sim_path);   // the ladder + every snapshot on disk

class DataSpec {
public:
    DataSpec();
    static DataSpec from_dict(const json::object& d);
    json::object to_dict() const;
    std::string sim_path() const { return sim_dir(sim, data_root); }
    struct Todo {
        std::vector<int64_t> snaps, gcs;           // not merged yet
        bool trees = false, ics = false;
        std::vector<int64_t> fetch_snaps, fetch_gcs;       // to be downloaded first: chunks are missing
        std::vector<int64_t> fetch_fields;                 // columns of TNG's own fields are missing
        bool fetch_trees = false, fetch_ics = false;
        bool fetches() const { return !fetch_snaps.empty() || !fetch_gcs.empty() || !fetch_fields.empty() || fetch_trees || fetch_ics; }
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
    bool tng_fields = false;                              // the columns of TNG's own fields: downloaded, not merged

    // every option once, in the order the JSON has them
    template <class F>
    static void each_option(F&& f) {
        f("data_root", &DataSpec::data_root);
        f("sim", &DataSpec::sim);
        f("snapshots", &DataSpec::snapshots);
        f("download_snapshots", &DataSpec::download_snapshots);
        f("download_groupcats", &DataSpec::download_groupcats);
        f("download_trees", &DataSpec::download_trees);
        f("download_ics", &DataSpec::download_ics);
        f("merge_snapshots", &DataSpec::merge_snapshots);
        f("merge_groupcats", &DataSpec::merge_groupcats);
        f("merge_trees", &DataSpec::merge_trees);
        f("convert_ics", &DataSpec::convert_ics);
        f("delete_chunks", &DataSpec::delete_chunks);
        f("tng_fields", &DataSpec::tng_fields);
    }
};

// ---- the Plots job: the figure scripts in python/plot (and analyze.py), one step per script call. The figure sets
// (their options, labels and defaults, the void scripts' own defaults) are data: src/analysis/figure_sets.json
// something that holds while options of the same set have certain values (key: one of the values, or "+": anything but 0,
// off and blank, or "-": one of those; "a|b": either key)
using FigureWhen = std::vector<std::pair<std::string, json::value>>;
struct FigureOpt {
    // kind: bool | int | float | choice | text | plane | multi | snapshot | snapshots (of the simulation "other") |
    //       simulation (its name) | sims (names) |
    //       run, box_set (its folder) | file
    std::string key, label, kind;
    json::value dflt;
    std::vector<std::string> choices;             // the script's values
    std::map<std::string, std::string> names;     // a choice's name in the app, where it is not the value itself
    std::map<std::string, std::string> tips;      // ... and its one-line explanation (a bool with names is a choice of two)
    std::string help;
    std::string zero;                 // the word its box shows for 0
    bool outputs = false;             // a text: one of the output prefixes there are
    std::vector<double> limits;       // a float's (min, max, decimals), an int's (min, max)
    std::string row;
    bool more = false;                // under More
    bool old = false;                 // no row: a value of an older job still counts
    FigureWhen when;                  // has an effect only then
};
struct FigureUse {
    std::string what;
    FigureWhen when;
};
struct FigureSet {
    std::string key, group, title, script, per, about, output;   // per: snapshot | series | sim
    bool common = true, old = false;  // old: not in the list, an older job still runs it
    std::vector<FigureOpt> opts;
    std::vector<FigureUse> needs;     // on disk: grids | ps | hires | caustics | halos | groups | particles | trees | ics
    std::vector<FigureUse> uses;      // of the tab's own rows: snapshots | estimator | prefix | smoothing | bootstrap | least | seed | redraw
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
// the arguments plot_pointeval.py gets of the options of its figure set ('pointeval'), the slice itself left out
std::vector<std::string> slice_map_args(const json::object& options);
bool has_outputs(const std::string& snapdir, const std::string& prefix, const std::string& estimator);
bool has_grids(const std::string& snapdir, const std::string& method, const std::string& prefix);
// the output of a kind that a snapshot's folder holds (jobs_up_to_date.cc)
struct OnDisk {
    bool there = false;               // (a slice stack: with every slice)
    int64_t side = 0;                 // its cells per side, the largest where there are several; 0: cannot be told
    bool old = false;                 // the snapshot file has changed since
    std::string text;                 // "512³", "512³, out of date", "512³ stack", "40 of 512 slices"; '' for none
    bool operator==(const OnDisk&) const = default;
};
OnDisk grids_on_disk(const std::string& snapdir, const std::string& prefix, const std::string& estimator);
OnDisk plot_grids_on_disk(const std::string& snapdir, const std::string& method, const std::string& prefix);    // has_grids
OnDisk stack_on_disk(const std::string& snapdir, const std::string& method, int64_t grid);     // (that size's first)
std::vector<std::string> plane_sidecars(const std::string& sim_path);
// a list option of which nothing is ticked ('' is all of it, as in every job saved before)
inline constexpr const char* kNoneTicked = "none";
// the output prefixes a simulation's PS-DTFE grids have besides the usual one
std::vector<std::string> output_prefixes(const std::string& sim_path);
// what a job that runs or waits will put on the disk
struct Coming {
    std::string sim_path;
    std::vector<int64_t> snapshots;   // empty: any
    std::set<std::string> what;       // (FigureSet::needs' words)
    std::string method, prefix;       // of grids, sample points and caustics: ps | dtfe, and their output prefix
    bool has(int64_t snap) const { return snapshots.empty() || std::count(snapshots.begin(), snapshots.end(), snap) > 0; }
};

// ---- what is on disk for the run tabs (jobs_find.cc)
std::vector<std::string> simulations(const std::string& root);    // with merged snapshots under the data root
struct SnapInfo {
    int64_t n = 0;
    std::optional<double> z;
    bool done = false;
    bool operator==(const SnapInfo&) const = default;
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
    // an option's value: the set's own, else the tab's (smoothing, statistics), else the table's
    json::value opt(const std::string& set_key, const std::string& key) const;
    bool holds(const std::string& set_key, const FigureWhen& when) const;
    bool uses(const std::string& what) const;                            // a ticked set does (none ticked: yes)
    bool smooths(bool maps) const;                                       // ... of maps, or of voids, by the shared length
    // what a figure set needs that no snapshot of the simulation has, in at most eight words ('' nothing)
    std::string cannot(const FigureSet& fs, const std::set<std::string>& there) const;
    // a list option the job takes into account with nothing ticked
    bool none_ticked(const std::string& set_key, const FigureOpt& o) const;
    std::string about(const FigureSet& fs) const;                        // the set's sentence, with the values it names
    std::set<std::string> on_disk() const;                               // (FigureSet::needs' words)
    bool grids_coming() const;                                           // for a ticked snapshot, by a job of 'coming'
    std::set<std::string> map_fields() const;                            // the fields the ticked snapshots' grids hold, as 'Field maps' names them
    // an older job in the terms of the Plots tab: its cells of smoothing as Mpc (cell: of the grids on disk, cell_512: of
    // the 512 cells its void figures meant; 0: not known), a set's own smoothing and statistics as the tab's, its
    // sets and options that are now others
    void renew(double cell, double cell_512);
    // the maps of the hi-res slice of these snapshots, as the sets 'pointeval' and 'panels' are set here
    std::vector<Step> hires_map_steps(const std::string& set_key, const std::string& of_sim, const std::vector<int64_t>& snaps,
                                      const std::string& plane) const;
    std::string figures_folder() const;                                  // where every step's figures go
    std::vector<Step> steps() const;
    Problems problems() const;
    std::string summary() const;

    std::string data_root, sim;
    std::vector<int64_t> snapshots;
    std::vector<std::string> sets = {"fields"};
    std::string method = "auto", prefix;
    double smooth = 0.0;              // an older job's, in cells
    double smooth_mpc = 0.0;          // the voids'; 0: automatic (10 cells of a 512^3 grid)
    double smooth_maps_mpc = 0.0;     // the maps' (0: none); a job saved without it: smooth_mpc
    int64_t n_boot = 200, min_count = 0, seed = 0;      // min_count 0: each set's own
    bool redraw = false;              // maps that are up to date too
    json::value options = json::object();
    std::string figures_root_;
    std::vector<Coming> coming;       // (not saved: no warning for what these will have made)

    // every option once, in the order the JSON has them
    template <class F>
    static void each_option(F&& f) {
        f("data_root", &PlotSpec::data_root);
        f("sim", &PlotSpec::sim);
        f("snapshots", &PlotSpec::snapshots);
        f("sets", &PlotSpec::sets);
        f("method", &PlotSpec::method);
        f("prefix", &PlotSpec::prefix);
        f("smooth", &PlotSpec::smooth);
        f("smooth_mpc", &PlotSpec::smooth_mpc);
        f("smooth_maps_mpc", &PlotSpec::smooth_maps_mpc);
        f("n_boot", &PlotSpec::n_boot);
        f("min_count", &PlotSpec::min_count);
        f("seed", &PlotSpec::seed);
        f("redraw", &PlotSpec::redraw);
        f("options", &PlotSpec::options);
        f("figures_root", &PlotSpec::figures_root_);
    }

private:
    bool own(const std::string& set_key, const std::string& key) const;   // the job has a value of its own for the option
    bool met(const std::string& need, std::optional<int64_t> snap) const;
    bool will(const std::string& need, std::optional<int64_t> snap) const;      // met, or 'coming'
    Env figure_env(const std::string& of_sim) const;
    void needs_problems(Problems& out) const;
    void choice_problems(Problems& out) const;
    std::vector<std::string> common_args(const std::string& key) const;
    std::string snap_estimator(int64_t n) const;
    std::string pts_prefix(int64_t n, const std::string& of_sim = "") const;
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
