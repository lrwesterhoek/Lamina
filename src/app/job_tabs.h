// The job tabs: the tab bar, the data panel every tab shares (data root, simulation, snapshots), and the Data, Grids,
// Pipeline and Plots tabs with their option groups; each tab's job (jobs.h) kept in step with its widgets, and the run
// panel's checks, commands and estimate for the active tab. The Grids tab runs either a TNG simulation's snapshots or
// a snapshot file of one's own: a switch at the top of the data panel picks the input, and with it the page shown
// below (the pages GRIDS and OWN; the tab bar has one Grids tab for both). The Qt port of tests/reference/gui/app.py's
// left pane: app_tabs.py (TabsMixin), app_specs.py (SpecsMixin) and the window's refresh.
#pragma once
#include <functional>
#include <map>
#include <optional>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include <QWidget>

#include "../analysis/jobs.h"
#include "../analysis/runlog.h"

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
class QToolButton;

namespace lamina::app {

class AutoRow;
class ChoiceRadios;
class Collapsible;
class FormNote;
class PageStack;
class RunPanel;

namespace json = boost::json;

// the pages (OWN: the Grids tab on a snapshot file of one's own, the same tab on the bar as GRIDS)
enum Tab { DATA = 0, GRIDS, OWN, PIPELINE, PLOTS, EXPLORE };
extern const char* const kTabNames[6];

// A run tab's Fields group: its ticks.
struct FieldsBox {
    QGroupBox* box = nullptr;
    std::map<std::string, QCheckBox*> checks;
};

// The widgets the three run tabs share (app_tabs.SHARED_WIDGETS), per tab; null where the tab has none.
struct RunTabWidgets {
    ChoiceRadios *quality = nullptr, *favor = nullptr;
    FormNote *quality_note = nullptr, *runs_on = nullptr;
    QComboBox *grid = nullptr, *run_mode = nullptr;
    QLabel* grid_cells = nullptr;
    QCheckBox *caustics = nullptr, *cusps = nullptr, *start_over = nullptr, *keep_tess = nullptr;
    QCheckBox* brick_grids = nullptr;
    QCheckBox* mean_field_grids = nullptr;
    QGroupBox* ps_group = nullptr;
    FieldsBox fields;
    QLineEdit *prefix = nullptr, *scratch = nullptr, *tess = nullptr;
    Collapsible* more = nullptr;
    std::vector<std::pair<std::string, QCheckBox*>> mf_extra;   // the optional mean-field fields (MEAN_FIELD_EXTRA)
    std::vector<std::pair<std::string, QCheckBox*>> twins;      // the face gradient's stream-average twins (PS_STREAM_TWINS)
    std::vector<std::pair<std::string, QCheckBox*>> rho;        // the density-weighted fields (PS_DENSITY_WEIGHTED)
};

class JobTabs : public QWidget {
public:
    // settings: where the open sections, presets and the jobs are kept (null: nothing remembered)
    JobTabs(RunPanel* panel, QSettings* settings, QWidget* parent = nullptr);
    ~JobTabs() override;

    void load_into_widgets();          // the jobs into the widgets (then read_widgets: the shared data in every job)
    void read_widgets();               // the widgets into the jobs
    void refresh();                    // what the active job allows, and its checks, commands and estimate
    void start();                      // the first fill: the jobs into the widgets, the tab, a refresh
    int current_tab() const;           // the page (Tab): GRIDS or OWN for the Grids tab, by its input
    void set_current_tab(int tab);
    static int bar_of_page(int page);  // the tab bar's index of a page

    jobs::RunSpec spec;
    jobs::PipelineSpec pipe;
    jobs::PlotSpec plots;
    jobs::DataSpec data;
    jobs::CustomSpec custom;
    json::object user_presets;
    json::object mem_results;          // memory checks: {memory key: {...}} (runs_on_text)
    std::vector<std::string> custom_dirs;
    bool remember = false;

    std::function<void(const std::string&)> status_message;
    std::function<void()> on_save;                     // the jobs changed: keep them
    std::function<void()> run_setup;                   // Setup...
    std::function<void(int)> run_setup_page;           // Setup at a page (a banner's Build the programs: page 1)
    std::function<void()> run_twin;                    // New simulation..., on the Data tab and beside the Cells row (twin_dialog.cc)
    void use_twin_snapshot(const std::string& snapshot, const std::string& output_dir);   // ... its snapshots here
    bool use_zoom(const std::string& folder);          // ... a zoom's last snapshot, around its cluster (zoom_dialog.cc)
    std::function<void()> run_quijote;                 // the Data tab's Quijote box... (quijote_dialog.cc)
    void use_simulation(const std::string& sim);       // the Grids page on a simulation of the data root, its last snapshot
    void use_box_set(const std::string& folder);       // the Plots tab on the voids of a set of boxes
    std::function<std::vector<std::string>()> custom_output_dirs;
    std::function<void(bool)> on_advanced_switched;    // the Advanced switch changed (the menu item follows)
    std::function<void()> on_refreshed;                // after each refresh (the Run menu follows the buttons)
    // Export's note: earlier CPU runs of the Grids job's settings, (median seconds per snapshot, runs); nothing on
    // another tab
    std::optional<std::pair<double, int>> cpu_time_estimate();

    // the opt-in Advanced settings (job_tabs_advanced.cc): set the switch before start() (remembered state); the
    // user's switch is advanced_toggled
    bool advanced_on() const { return advanced_on_; }
    void set_advanced_start(bool on) { advanced_on_ = on; }
    void advanced_toggled(bool on);
    // the Runs tab's Load settings: a TNG run's options into the Grids tab, a custom run's sidecar into the Custom tab
    void load_run_settings(const runlog::RunRecord& rec);
    // a failure banner's button (app_run._banner_action): job_kind is the kind of the job that failed
    void banner_action(const std::string& job_kind, const std::string& action);
    // Setup's data folder: into the data panel, as if typed there
    void set_data_root(const std::string& root);
    std::string data_root_text() const;
    // the first-run demo (app_menus.start_demo): the Custom tab set to demo_spec; true when it may start now
    void load_demo(const jobs::CustomSpec& demo);
    // a job ended: a merged simulation appears everywhere (Data), new outputs, slices and planes
    void after_job(const std::string& job_kind);
    // the memory check (job_tabs_check.cc): Check memory / Cancel check
    void check_memory();
    bool checking() const;
    void cancel_check();
    QProcess* check_process() const;

    // the Explore tab's controls, in place of its placeholder (before start())
    void set_explore(QWidget* controls);
    std::function<void(int)> on_tab_view;              // a tab is shown: the window's right pane and keys follow
    std::function<void()> on_root_changed;             // the data root changed (Explore follows a listed root)

    QTabBar* tab_bar() const { return tab_bar_; }
    QTabWidget* tabs() const { return tabs_; }
    QWidget* data_panel() const { return data_box_; }

private:
    // ---- building (job_tabs_build.cc)
    QWidget* build_data_panel();
    QWidget* build_data_tab();
    QWidget* build_grids_tab();
    QWidget* build_own_tab();
    QWidget* build_pipeline_tab();
    QWidget* build_plots_tab();
    QWidget* figure_page(const jobs::FigureSet& fs);
    QGroupBox* preset_group(const std::string& target);
    QGroupBox* quality_group(const std::string& tab, const QString& title, const QString& first_label = QString(),
                             QLayout* first_row = nullptr);
    QGroupBox* ps_options_group(const std::string& tab, const QString& label = QString(), QLayout* row = nullptr);
    FieldsBox fields_group();
    QGroupBox* stack_group();
    Collapsible* more_group(const std::string& tab, QLineEdit* extra = nullptr);
    std::string more_summary(const std::string& tab) const;
    // ---- reactions (job_tabs.cc)
    void changed();
    void fill_sims();
    void fill_sim_dependent();
    void fill_snaps();
    void fill_data_table();
    std::string sim_path() const;      // '' when no simulation
    void select_snaps(const std::string& mode);
    void select_data(const std::string& mode);
    void add_data_snapshots();
    void data_sim_changed();
    void root_changed();
    void sim_changed();
    void tab_changed(int i);
    void tab_view(int tab);
    int page_of_bar(int bar) const;
    void own_file_changed();
    void detect_tng_file();            // a file of one's own that is a TNG snapshot of the data root: say so
    void run_as_tng();                 // ... and its button: that simulation and snapshot on the Grids page
    void sync_quality(const std::string& tab);
    void sync_output();
    void update_summaries();
    void fill_presets(const std::string& target);
    void apply_preset(const std::string& target);
    void save_preset(const std::string& target);
    void delete_preset(const std::string& target);
    void browse_root();
    void browse_dir(QLineEdit* edit, const QString& title);
    void browse_file(QLineEdit* edit, const QString& title);
    void browse_scratch(QLineEdit* edit);
    std::tuple<std::function<bool(const std::string&)>, std::string, std::string> marks() const;
    std::string marks_key() const;
    std::string estimate(int tab, const std::vector<jobs::Step>& steps);
    std::vector<std::pair<std::string, std::string>> memory_lines(int tab) const;
    const std::vector<runlog::RunRecord>& runs();
    jobs::JobSpec& tab_spec(const std::string& tab);
    RunTabWidgets& shared(const std::string& tab);
    // ---- the Advanced groups (job_tabs_advanced.cc)
    QWidget* tab_page(const std::string& tab) const;
    void set_advanced(bool on, bool open_now = false);
    void load_advanced();
    void read_advanced();
    void build_advanced_tab(const std::string& tab);
    void drop_advanced_tab(const std::string& tab);
    void advanced_focus(QWidget* g);
    std::string advanced_summary(const std::string& tab);
    void sync_advanced();
    void sync_advanced_tab(const std::string& tab);
    // ---- the memory check (job_tabs_check.cc)
    struct MemCheck;
    struct MemCheckDelete {
        void operator()(MemCheck* m) const;
    };
    using MemCheckPtr = std::unique_ptr<MemCheck, MemCheckDelete>;
    MemCheckPtr mcheck_;
    void next_check();
    void check_pass_done(QProcess* proc, int code);
    void finish_check();
    bool custom_checkable() const;
    // ---- the jobs <-> widgets (job_tabs_specs.cc)
    void set_opt(const jobs::FigureOpt& o, QWidget* w, const json::value& v);
    json::value get_opt(const jobs::FigureOpt& o, QWidget* w) const;

    RunPanel* panel_;
    bool advanced_on_ = false;
    int64_t advanced_loaded_ = 0;
    std::map<std::string, Collapsible*> adv_boxes_;
    std::map<std::string, std::vector<std::pair<std::string, AutoRow*>>> adv_rows_;
    std::map<std::string, FormNote*> adv_lines_;
    QSettings* settings_;
    bool loading_ = false;
    int panel_tab_ = GRIDS;
    std::string own_last_file_;
    std::vector<runlog::RunRecord> runs_cache_;
    double runs_scanned_ = -1e9;

    QTabBar* tab_bar_;
    QTabWidget* tabs_;
    // data panel
    QWidget* data_box_;
    QFormLayout* data_form_;
    ChoiceRadios* source_;             // the Grids tab's input: "tng" (the GRIDS page) or "file" (OWN)
    QLayout *root_row_, *snap_buttons_, *file_row_;
    QWidget* own_tng_;                 // detect_tng_file's note and button
    QLabel* own_tng_note_;
    std::optional<std::pair<std::string, int64_t>> own_tng_snap_;      // (simulation, snapshot) of that note
    bool own_page_ = false;            // the Grids tab shows the OWN page
    std::string own_tng_key_ = "\x1e";    // (the file and data root detect_tng_file looked at)
    QLineEdit* root_edit_;
    QPushButton *setup_btn_, *all_btn_, *none_btn_, *mark_btn_;
    QComboBox* sim_combo_;
    QListWidget* snap_list_;
    // Data tab
    QComboBox* d_sim_;
    QLabel *d_target_, *d_whole_;
    QTableWidget* d_table_;
    QLineEdit* d_other_;
    QCheckBox *d_dl_snap_, *d_dl_gc_, *d_dl_tree_, *d_dl_ics_, *d_mg_snap_, *d_mg_gc_, *d_mg_tree_, *d_mg_ics_, *d_delete_;
    // the run tabs' shared widgets
    std::map<std::string, RunTabWidgets> shared_;
    // presets: (combo, delete, about) per target
    struct PresetWidgets {
        QComboBox* combo;
        QPushButton* del;
        QLabel* about;
    };
    std::map<std::string, PresetWidgets> presets_;
    // Grids tab
    QRadioButton *ps_radio_, *dtfe_radio_;
    ChoiceRadios *output_pair_, *stack_method_;
    FormNote* output_note_;
    QFormLayout* grids_form_;
    QLabel* fields_note_;
    QGroupBox *slice_group_, *stack_box_;
    std::map<std::string, QCheckBox*> stack_checks_;
    QCheckBox *stack_cols_, *vg_check_;
    QComboBox* plane_combo_;
    // the Grids tab on a file of one's own (page OWN)
    QLineEdit *o_file_, *o_box_, *o_lag_path_, *o_scalar_, *o_points_, *o_window_, *o_outdir_, *o_name_, *o_extra_;
    QComboBox *o_type_, *o_dim_, *o_prec_;
    QDoubleSpinBox *o_unit_, *o_alpha_, *o_halo_;
    QCheckBox *o_periodic_, *o_pvg_, *o_pstream_, *o_pids_;
    QFormLayout* o_snap_form_;
    ChoiceRadios* o_init_pos_;
    QRadioButton *o_ps_, *o_dtfe_, *o_lag_file_, *o_lag_sep_;
    QWidget* o_lag_box_;
    QGroupBox* o_points_box_;
    // ... its cells and per-stream values (new_method_rows; new_methods_ui.h)
    QComboBox *o_cells_ = nullptr, *o_sites_ = nullptr;
    QSpinBox *o_subdiv_ = nullptr, *o_cstreams_cap_ = nullptr;
    QCheckBox *o_cstreams_ = nullptr, *o_flat_ = nullptr;
    QPushButton* o_twin_ = nullptr;
    void new_method_rows(QFormLayout* f);
    // Pipeline tab
    QListWidget* p_sims_;
    QComboBox *p_nu_, *p_axis_, *p_rproject_;
    QSpinBox *p_super_, *p_planes_;
    QLabel* p_super_note_;
    QCheckBox *p_adaptive_, *p_vg_, *p_force_, *p_plan_, *p_render_, *p_rfixed_, *p_rforce_;
    QLineEdit *p_center_, *p_window_, *p_rfields_, *p_froot_;
    QDoubleSpinBox *p_thick_, *p_rsmooth_, *p_rsmoothd_;
    QWidget* p_render_box_;
    // Plots tab
    QListWidget* fig_list_;
    PageStack* fig_stack_;
    QComboBox* pl_method_;
    QLineEdit *pl_prefix_, *pl_froot_;
    QDoubleSpinBox* pl_smooth_;
    struct OptWidget {
        std::string set_key;
        jobs::FigureOpt opt;
        QWidget* w;
    };
    std::vector<OptWidget> opt_widgets_;
};

}  // namespace lamina::app
