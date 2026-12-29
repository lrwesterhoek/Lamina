// The job tabs: the tab bar, the data panel every tab shares (data folder, simulation, snapshots), and the Data, Grids
// and Plots tabs with their option groups; each tab's job (jobs.h) kept in step with its widgets, and the run panel's
// checks, commands and estimate for the active tab. The Grids tab runs either a simulation's snapshots or a snapshot
// file of one's own: a switch at the top of the data panel picks the input, and with it the page shown below (the pages
// GRIDS and OWN; the tab bar has one Grids tab for both). On a simulation its job is a Grids job (scripts/run_ps_dtfe.sh,
// run_dtfe.sh, lamina stack) or, with a new hi-res slice or more simulations, a Pipeline job (scripts/run_ps_pipeline.sh).
#pragma once
#include <functional>
#include <map>
#include <optional>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include <QStringList>
#include <QWidget>

#include "../analysis/jobs/jobqueue.h"
#include "../analysis/jobs/jobs.h"
#include "../analysis/runs/runlog.h"
#include "job_lists.h"
#include "looks.h"
#include "shown_job.h"
#include "shown_slice.h"

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QFormLayout;
class QGroupBox;
class QLabel;
class QLayout;
class QLineEdit;
class QListWidget;
class QProcess;
class QPushButton;
class QRadioButton;
class QSettings;
class QSpinBox;
class QStackedWidget;
class QTabBar;
class QTabWidget;
class QTableWidget;
class QTimer;
class QToolButton;

namespace lamina::app {

class AutoRow;
class ChoiceRadios;
class Collapsible;
class ElidedLabel;
class PageStack;
class RunPanel;
class WrapRow;

namespace json = boost::json;

extern const char* const kTabNames[5];

inline constexpr const char* kNewSlice = "new";            // the Slice menu's value of a new one
inline constexpr const char* kSliceMaps = "pointeval";     // the figure set of hi-res slice maps
bool machine_row(const jobs::JobSpec& s, const std::string& key);      // do the job's runs read More's number row 'key'
std::string precision_of(const jobs::JobSpec& s);                      // "single" or "double", as chosen

// A run tab's Fields group: its ticks.
struct FieldsBox {
    QGroupBox* box = nullptr;
    std::map<std::string, QCheckBox*> checks;
};

// The widgets that the two run pages ("grids", "custom") share; null where the page has none.
struct RunTabWidgets {
    ChoiceRadios* quality = nullptr;
    QLineEdit* grid = nullptr;
    QComboBox* run_mode = nullptr;
    QLabel* grid_cells = nullptr;
    ChoiceRadios* caustics = nullptr;          // "none", "folds", "cusps"
    QCheckBox *start_over = nullptr, *keep_tess = nullptr, *brick_grids = nullptr;
    QComboBox* precision = nullptr;
    QGroupBox* ps_group = nullptr;
    FieldsBox fields;
    QLineEdit* prefix = nullptr;
    QLayout* grid_row = nullptr;
    QFormLayout* quality_form = nullptr;
    Collapsible* more = nullptr;
    QWidget *extra_box = nullptr, *tng_box = nullptr, *tables_box = nullptr, *twins_box = nullptr, *rho_box = nullptr;      // the rows of the five lists of ticks below
    std::vector<std::pair<std::string, AutoRow*>> machine;      // More's number rows, per key of jobs::kAdvancedKeys
    std::vector<std::pair<std::string, QCheckBox*>> mf_extra;   // the extra mean-field grids (MEAN_FIELD_EXTRA)
    std::vector<std::pair<std::string, QCheckBox*>> tng;        // TNG's own fields (TNG_FIELDS)
    std::vector<std::pair<std::string, QCheckBox*>> tables;     // the tables of Explore's presets (EXPLORE_TABLES)
    std::vector<std::pair<std::string, QCheckBox*>> twins;      // the stream-averaged derivatives (PS_STREAM_TWINS)
    std::vector<std::pair<std::string, QCheckBox*>> rho;        // the density-weighted fields (PS_DENSITY_WEIGHTED)
};

// While one lives, the list of an editable combo box is filled anew: what is being typed there stays, other than 'chosen'
class KeepTyped {
public:
    KeepTyped(QComboBox* box, const QString& chosen);
    ~KeepTyped();

private:
    QComboBox* box_;                           // (null: nothing is being typed)
    QString text_;
    int from_ = 0, marked_ = 0;                // the cursor, and the characters marked from there (< 0: before it)
    bool modified_ = false;
};

class JobTabs : public QWidget {
public:
    // settings: where the open sections, presets and the jobs are kept (null: nothing remembered)
    JobTabs(RunPanel* panel, QSettings* settings, QWidget* parent = nullptr);
    ~JobTabs() override;

    void load_into_widgets();          // the jobs into the widgets (then read_widgets: the shared data in every job)
    void read_widgets();               // the widgets into the jobs
    void refresh();                    // what the active job allows; its checks, commands and estimate follow from a thread
    void start();                      // the first fill: the jobs into the widgets, the tab, a refresh
    int current_tab() const;           // the page (Tab): GRIDS or OWN for the Grids tab, by its input
    int shown_job() const;             // ... or PIPELINE, for the Grids page's Pipeline job
    ShownJob shown();                  // a copy of it, to be looked at in a thread
    // ... as it stands at a click, with a field that is still being written: what a button that acts on it takes
    // (dry: a Grids job that only says what it would do)
    ShownJob take(bool dry = false);
    void as_of_now(ShownJob& j);       // what is no setting of it: the runs, the plans, what runs and waits
    // 'then' once what the window has asked of the disk is known (Looks)
    void when_known(std::function<void()> then) {
        looks_.ask("", [then = std::move(then)] { return then; });
    }
    Looks& looks() { return looks_; }
    bool settled() const { return looks_.idle() && run_looks_.idle(); }      // nothing is being asked
    bool can_dry_run(bool queue) const { return dry_ready_[queue]; }     // the shown job, now or in the queue
    bool load_pipeline(const json::object& d);             // its saved settings; true for those of a version that had a Pipeline tab
    void job_taken(const ShownJob& j);       // it is to run or to wait: its page's tick for one run only is taken off
    void job_left(const ShownJob& j);        // ... it did not start: ticked again, where the page still says that job
    void set_current_tab(int tab);
    static int bar_of_page(int page);  // the tab bar's index of a page

    std::string sim;                   // the simulation of the Data, Grids and Plots tabs: that of their jobs
    jobs::RunSpec spec;
    jobs::PipelineSpec pipe;
    jobs::PlotSpec plots;
    jobs::DataSpec data;
    jobs::CustomSpec custom;
    json::object user_presets;
    std::string grids_quality;         // Quality of the Grids tab's grid files, also while Output is a slice stack
    json::object mem_results;          // memory checks: {memory key: {...}}
    std::vector<std::string> custom_dirs;
    bool remember = false;

    std::function<void(const std::string&)> status_message;
    std::function<void()> on_save;                     // the jobs changed: keep them
    std::function<void(int, const std::string&)> open_settings;    // the Settings window at a page, at a folder's row ('' none)
    std::function<void()> run_twin;                    // the Data tab's New simulation... (twin_dialog.cc)
    void use_twin_snapshot(const std::string& snapshot, const std::string& output_dir);   // ... its snapshots here
    void show_figure_set(const std::string& key);      // that set's options on the Plots tab
    // ... a zoom's last snapshot, around its cluster (zoom_dialog.cc); done: whether it has one
    void use_zoom(const std::string& folder, const std::function<void(bool)>& done = {});
    std::function<void()> run_zoom;                    // the Data tab's Zoom in on a cluster... (zoom_dialog.cc)
    std::function<void()> open_zoom;                   // Explore's Zoom page
    std::function<void()> run_quijote;                 // the Data tab's Quijote box... (quijote_dialog.cc)
    void use_simulation(const std::string& sim);       // the Grids page on a simulation of the data folder, its last snapshot
    void use_box_set(const std::string& folder);       // the Plots tab on the voids of a set of boxes
    std::function<std::vector<std::string>()> custom_output_dirs;
    std::function<void()> on_refreshed;                // after each refresh (the Run menu follows the buttons)
    std::function<ShownSlice()> explore_slice;         // what the Explore tab's map shows (From Explore)
    std::function<bool(const QString& title, const QString& text, const QString& yes)> ask;       // a question before a preset goes

    // the Runs tab's Load settings (job_tabs_advanced.cc): a TNG run's options into the Grids tab, a custom run's sidecar into
    // its own-file page
    void load_run_settings(const runlog::RunRecord& rec);
    std::optional<jobqueue::Built> run_again(const runlog::RunRecord& rec, const std::vector<std::string>& more, std::string& why) const;
    // a failure banner's button: job_kind is the kind of the job that failed
    void banner_action(const std::string& job_kind, const std::string& action);
    // a check line's link (check_list.h): the place it leads to, with the row or the tick the line is about; nothing starts
    void open_place(const std::string& to, const std::string& line);
    // that simulation and those of its snapshots, ticked on the Grids tab
    void use_snapshots(const std::string& name, const std::vector<int64_t>& snaps);
    // the data folder chosen in Settings
    void set_data_root(const std::string& root);
    std::string data_root_text() const;
    // the first-run demo: the own-file page set to demo_spec
    void load_demo(const jobs::CustomSpec& demo);
    // a job ended: a merged simulation appears everywhere (Data), new outputs, slices and planes
    void after_job(const std::string& job_kind);
    // presets: the page's settings under a name (asked for where one is there), the chosen one deleted (asked for)
    void save_preset_as(const std::string& target, const std::string& name);
    void delete_preset(const std::string& target);
    void choose_preset(const std::string& target, const std::string& name);
    // the memory check (job_tabs_check.cc); the run panel's Stop ends it
    void check_memory();
    bool checking() const;
    void cancel_check();
    QProcess* check_process() const;
    bool planning() const;             // the memory and disk of the shown job are being worked out (job_tabs_plan.cc)
    bool plan_by_itself = true;        // (false: a dump of the page without them)
    void free_memory_changed();        // the free memory was read again: the memory line follows (job_tabs_plan.cc)

    // the Explore tab's controls, in place of its placeholder (before start())
    void set_explore(QWidget* controls);
    std::function<void(int)> on_tab_view;              // a tab is shown: the window's right pane and keys follow
    std::function<void()> on_root_changed;             // the data folder changed (Explore follows a listed one)

    QTabBar* tab_bar() const { return tab_bar_; }
    QTabWidget* tabs() const { return tabs_; }
    QWidget* data_panel() const { return data_box_; }

private:
    // side: the settings file beside the run's log, nullopt: none, or not of this run
    void load_run_settings(const runlog::RunRecord& rec, const std::optional<json::object>& side);
    std::optional<std::pair<std::string, json::object>> settings_of_run(const runlog::RunRecord& rec, const std::optional<json::object>& side,
                                                                        const jobs::RunSpec& on, std::string& why) const;
    void use_twin_snapshot(const std::string& snapshot, const std::string& output_dir, const std::string& ics, double unit);
    // ---- building (job_tabs_build.cc)
    QWidget* build_data_panel();
    QWidget* build_data_tab();
    QWidget* build_grids_tab();
    QWidget* build_own_tab();
    QWidget* build_plots_tab();        // plots_tab.cc
    QWidget* figure_page(const jobs::FigureSet& fs);
    QWidget* figure_control(const jobs::FigureSet& fs, const jobs::FigureOpt& o);
    QGroupBox* preset_group(const std::string& target);
    QGroupBox* quality_group(const std::string& tab, const QString& title, const QString& first_label = QString(),
                             QLayout* first_row = nullptr);
    QGroupBox* ps_options_group(const std::string& tab, const QString& label = QString(), QLayout* row = nullptr);
    FieldsBox fields_group();
    QGroupBox* stack_group();
    QGroupBox* slice_group();
    QGroupBox* more_sims_group();
    Collapsible* more_group(const std::string& tab, QLineEdit* extra = nullptr);
    std::string more_summary(const std::string& tab) const;
    // ---- reactions (job_tabs.cc)
    void changed();
    // settings that come from the disk: nothing to run by, and nothing to copy, until they are in the widgets
    void fetch(Looks::Look look);
    QCheckBox* once_only(int job) const;     // the tick of that job's page for one run only (null: none)
    void counted();                    // the driver has said which snapshots are up to date
    // ---- the lists: filled from what the disk last said, while a thread asks it again
    void look(bool again);             // ask for what a list lacks; again: for all that the tab shows
    void taken(const DiskAnswers::Answers& a);
    void list_again();                 // all of them: something else is on the disk now
    std::optional<lists::Data> data_known();
    std::vector<std::string> slice_files() const;
    void fill_sims();
    void fill_more_sims();             // the other simulations of the data folder, those of 'pipe' ticked
    void fill_slices();                // the hi-res slices to choose from
    void fill_sim_dependent();
    void fill_snaps();
    void fill_data_table();
    void select_snaps(const std::string& mode);
    void select_data(const std::string& mode);
    void add_data_snapshots();
    void root_changed();
    void choose_sim(const std::string& name);
    void share_sim();                  // the simulation into the three jobs; ticks made for another one go
    void show_sim();                   // ... and into both lists
    void tick_ics();
    void ics_ticked(bool on);          // ... by hand: kept for this simulation
    void tab_changed(int i);
    void tab_view(int tab);
    int page_of_bar(int bar) const;
    void own_file_changed();
    void detect_tng_file();            // a file of one's own that is a TNG snapshot of the data folder: say so
    void run_as_tng();                 // ... and its button: that simulation and snapshot on the Grids page
    bool pipelined() const;            // the Grids page's job is 'pipe', not 'spec'
    void sync_grids_page();            // the rows that the page's settings use
    void sync_own_page();
    void sync_more(const std::string& tab);
    std::pair<bool, bool> tng_has(const std::string& tab) const;      // of the page's simulations: is one TNG's, and has one of these gas
    void fill_presets(const std::string& target);
    void show_preset(const std::string& target);
    void apply_preset(const std::string& target);
    void leave_preset(const std::string& target);      // a setting differs from the chosen one's: none is chosen
    json::object preset_dict(const std::string& target) const;
    void take_preset_dict(const std::string& target, json::object d);
    void save_preset(const std::string& target);
    void browse_dir(QLineEdit* edit, const QString& title);
    void browse_file(QLineEdit* edit, const QString& title);
    void settings_at(int page, const std::string& row = "");
    void show_root_row();
    void follow_page(int page);                      // (its scroll bar comes and goes)
    void line_up_top();
    struct Marked {
        std::string question;          // the words that tell it from others (DiskAnswers)
        std::function<jobs::OnDisk(const std::string&)> of;       // what of its output a snapshot has, by its folder
        std::string button;            // the button that ticks by it
    };
    Marked marks() const;
    bool each_its_own() const;         // the simulations of the shown job run what each one lacks, not the ticked snapshots
    void sync_from_explore();
    void from_explore();               // the new hi-res slice: that of Explore's map (job_tabs_advanced.cc)
    void show_row(QWidget* row);       // a row of a run page, in view and with the focus
    std::string marks_key() const;
    RunRecords runs();                 // the run logs as last read; a thread reads them again when that was half a minute ago
    void ask_checks(bool by_poll);     // the shown job looked at in a thread (ShownJob::check), then show_checks
    void show_checks();                // checked_, in the run panel
    static std::vector<std::string> levels(const jobs::Problems& lines);
    void checks_wait(bool wait);       // the checks are being worked out for longer than the eye takes them for these
    jobs::JobSpec& tab_spec(const std::string& tab);
    const jobs::JobSpec& tab_spec(const std::string& tab) const;
    const jobs::JobSpec& job_spec(int job) const;      // GRIDS's, OWN's or PIPELINE's
    void load_shared(const std::string& tab);          // the two run pages' common rows
    void read_shared(const std::string& tab);
    // ---- what the shown job will take, planned after each change (job_tabs_plan.cc)
    struct Planner;
    struct PlannerDelete {
        void operator()(Planner* p) const;
    };
    std::unique_ptr<Planner, PlannerDelete> planner_;
    std::shared_ptr<const ShownJob::Plans> plans_made() const;
    void plan_soon(std::vector<ShownJob::Planned> plans, double room);
    void plan_next();
    void plan_step();
    void sync_sizes(const std::string& tab);
    // ---- the memory check (job_tabs_check.cc)
    struct MemCheck;
    struct MemCheckDelete {
        void operator()(MemCheck* m) const;
    };
    using MemCheckPtr = std::unique_ptr<MemCheck, MemCheckDelete>;
    MemCheckPtr mcheck_;
    // (of: a Pipeline job's simulations and the snapshots each will compute)
    void check_memory_of(const ShownJob& job, const std::vector<std::pair<std::string, std::vector<int64_t>>>& of);
    void next_check();
    void check_pass_done(QProcess* proc, int code);
    void finish_check();
    // ---- the jobs <-> widgets (job_tabs_specs.cc)
    // ---- the Plots tab (plots_tab.cc)
    void load_plots();
    void read_plots();
    void fill_plot_choices();
    void fill_other_snaps();
    lists::Cells plot_cells();
    int usual_snapshot(const QComboBox* c, const jobs::FigureOpt& o) const;
    std::string figure_summary(const std::string& set_key) const;
    void sync_plots();
    void choose_figure_set(const std::string& key);    // its options, its group left as it is
    void open_figure_group(const std::string& group, bool open, bool keep);    // keep: in the settings
    void fold_figure_sets();
    std::vector<jobs::Coming> coming() const;          // what the running and waiting jobs will put on the disk
    void set_opt(const jobs::FigureOpt& o, QWidget* w, const json::value& v);
    json::value get_opt(const jobs::FigureOpt& o, QWidget* w) const;

    RunPanel* panel_;
    QSettings* settings_;
    bool loading_ = false;
    bool dry_ready_[2] = {false, false};               // (now, in the queue)
    int panel_tab_ = GRIDS;
    std::string own_last_file_, own_asked_;            // the file that the own-file page's rows are of, and the one being looked at
    int fetching_ = 0;                                 // the answers that fetch() waits for
    bool dry_run_ = false;                             // read_widgets: a Grids job only says what it would do
    Looks looks_{this}, run_looks_{this};              // the lists and the checks; the run logs
    DiskAnswers disk_;
    ShownJob::Checked checked_;                        // the last answer about the shown job
    std::vector<std::string> memory_levels_;           // of the memory's lines shown
    std::string own_told_;                             // the file of one's own that it tells of
    QTimer* wait_timer_;

    QTabBar* tab_bar_;
    QTabWidget* tabs_;
    // data panel
    QWidget *data_box_, *data_room_;                     // (with the margins around it)
    QFormLayout* data_form_;
    ChoiceRadios* source_;             // the Grids tab's input: "tng" (the GRIDS page) or "file" (OWN)
    QLayout *root_row_, *snap_buttons_, *file_row_;
    QWidget* own_tng_;                 // detect_tng_file's note and button
    QLabel* own_tng_note_;
    std::optional<std::pair<std::string, int64_t>> own_tng_snap_;      // (simulation, snapshot) of that note
    bool own_page_ = false;            // the Grids tab shows the OWN page
    std::string root_;                 // the data folder
    std::optional<lists::Sims> sims_;  // ... its simulations (nullopt: not known yet)
    bool no_sims_ = false;             // ... it has none
    std::optional<lists::Slices> slices_;      // the chosen simulation's hi-res slices
    bool follow_root_ = false, ics_due_ = false, first_tab_ = false;     // to be decided once the disk has said what is there: the
                                       // simulation in another data folder, the tick for the initial conditions, the first tab
    std::map<std::string, std::vector<int64_t>> kept_ticks_[3];      // the snapshots ticked for the other simulations: Grids, Plots, Data
    ElidedLabel* root_name_;
    QPushButton *all_btn_, *none_btn_, *mark_btn_;
    QComboBox *sim_combo_, *d_sim_;    // the simulation: those of the data folder, on the Data tab every one that can be had
    QListWidget* snap_list_;
    int snaps_page_ = GRIDS;           // whose ticks it shows: GRIDS or PLOTS
    bool listed_ = false;              // ... and whether the simulation's folder was there for it
    bool marked_ = false;              // ... and whether its rows say what each snapshot has
    // Data tab
    QLabel* d_target_;
    QTableWidget* d_table_;
    QLineEdit* d_other_;
    QCheckBox *d_snap_, *d_fields_, *d_gc_, *d_tree_, *d_ics_, *d_delete_;   // what to get, and
    QStringList no_ics_;               // the simulations their tick was taken off for by hand
    QLabel *d_snap_state_, *d_fields_state_, *d_gc_state_, *d_tree_state_, *d_ics_state_;   // ... what there is of it
    // the run tabs' shared widgets
    std::map<std::string, RunTabWidgets> shared_;
    // presets: (combo, delete, about) per target
    struct PresetWidgets {
        QComboBox* combo;
        QPushButton* del;
        QLabel* about;
        json::object before, by;             // what a built-in preset switched on that the others do not name: as it was, as it set it
    };
    std::map<std::string, PresetWidgets> presets_;
    // Grids tab
    QRadioButton *ps_radio_, *dtfe_radio_;
    ChoiceRadios *output_pair_, *stack_method_;
    QGroupBox *slice_group_, *stack_box_, *more_sims_group_;
    std::map<std::string, QCheckBox*> stack_checks_;
    QCheckBox *stack_cols_, *vg_check_;
    QComboBox* plane_combo_;           // none, a new one (kNewSlice) or one of the simulation's
    // ... its new hi-res slice, and the other simulations
    QListWidget* p_sims_;
    ChoiceRadios* p_run_;              // "ticked" snapshots of each simulation, or each one's "own" missing ones
    QFormLayout* p_run_form_;
    QPushButton *from_explore_, *map_options_;
    QComboBox *p_nu_, *p_axis_;
    QSpinBox *p_super_, *p_planes_;
    QLabel* p_super_note_;
    QCheckBox *p_adaptive_, *p_render_;
    QLineEdit *p_center_, *p_window_;
    QDoubleSpinBox* p_thick_;
    // the Grids tab on a file of one's own (page OWN)
    QLineEdit *o_file_, *o_box_, *o_lag_path_, *o_scalar_, *o_points_, *o_window_, *o_outdir_, *o_name_, *o_extra_;
    QComboBox *o_type_, *o_dim_;
    QLabel* o_box_size_;
    QDoubleSpinBox *o_unit_, *o_alpha_, *o_halo_;
    QCheckBox *o_periodic_, *o_pvg_, *o_pstream_, *o_pids_;
    QFormLayout *o_snap_form_, *o_points_form_;
    ChoiceRadios* o_init_pos_;
    QRadioButton *o_ps_, *o_dtfe_, *o_lag_file_, *o_lag_sep_;
    QWidget* o_lag_box_;
    QGroupBox* o_points_box_;
    // ... its cells and per-stream values (new_method_rows; new_methods_ui.h)
    QComboBox *o_cells_ = nullptr, *o_sites_ = nullptr;
    QSpinBox *o_subdiv_ = nullptr, *o_cstreams_cap_ = nullptr;
    QCheckBox *o_cstreams_ = nullptr, *o_flat_ = nullptr;
    void new_method_rows(QFormLayout* f);
    // Plots tab
    QListWidget* fig_list_;
    PageStack* fig_stack_;
    QComboBox* pl_method_;
    QComboBox* pl_prefix_;             // one there is, or one typed in
    QGroupBox* pl_box_;                // the rows the sets share
    struct SmoothBox {
        QLabel* label;
        QDoubleSpinBox* box;           // Mpc
        QLabel* cells;                 // ... in cells of the grids
    };
    SmoothBox pl_smooth_maps_, pl_smooth_;             // of the maps, of the voids
    QLabel *pl_boot_label_, *pl_least_label_, *pl_seed_label_;
    QSpinBox *pl_boot_, *pl_least_, *pl_seed_;
    QCheckBox* pl_redraw_;
    WrapRow *pl_smooth_row_, *pl_stats_row_;
    struct OptWidget {
        std::string set_key;
        jobs::FigureOpt opt;
        QWidget* w;
        QFormLayout* form;             // its row there: its own (field), or one it shares (line)
        QWidget* field;
        QLayout* line;
        std::vector<QWidget*> parts;   // the control and its label on a shared row
        bool shown = true, hides = true;    // (without an effect: hidden, or grey where what rules it out stands below)
        bool waits = false;            // its choices are not known yet: the job's own value stays
        QString tip, why;
    };
    std::vector<OptWidget> opt_widgets_;
    std::vector<std::pair<QLabel*, const jobs::FigureSet*>> fig_abouts_;      // a set's first line (its folder: the tooltip)
    std::map<std::string, bool> fig_open_;             // the groups of the list: unfolded
    std::vector<Collapsible*> fig_more_;
    std::string choices_root_, other_sim_ = "\x1f";
    std::string cells_of_;             // the simulation and output of the cells below
    lists::Cells cells_;
};

}  // namespace lamina::app
