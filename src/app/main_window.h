// The window: the jobs' tabs on the left, the run panel or the map of Explore on the right, the menu bar and the status bar;
// it hands the jobs of the tabs to the run panel and what they made to the other tabs, and keeps the settings.
#pragma once
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <QMainWindow>

#include "../analysis/runs/run_times.h"
#include "looks.h"
#include "run_panel.h"
#include "shown_job.h"

class QAction;
class QLabel;
class QSettings;
class QShortcut;
class QStackedWidget;
class QTabWidget;

namespace lamina::app {

class ExploreControls;
class ExploreView;
class ExportDialog;
class FiguresTab;
class HelpWindow;
class JobStrip;
class JobTabs;
class LastFolder;
class QuijoteDialog;
class RunningTab;
class RunsTab;
class RunsWindow;
class SetupDialog;
class SimWindow;
class TwinDialog;
class ZoomDialog;

std::string version_text();              // the program, its git revision and build time

// what the command line says of the window
struct WindowOptions {
    std::string root;
    bool root_given = false;
    std::vector<std::string> dirs;
    std::string settings;
};

class MainWindow : public QMainWindow {
public:
    // test: nothing is read from or written to the app's settings (the tests' windows, as the launcher's remember=False)
    MainWindow(const WindowOptions& o, bool test);
    // the window at first: nearly as tall as the screen, and as wide as the left panel and a square map of that height
    // take (the map's title, axes and colour bar: 224 px of the height, its axis and margins 87 px of the width)
    static QSize first_size();
    // (the focus moves while the children go: the Explore keys must not follow it then)
    ~MainWindow() override;

    void show_job();

    // a job starts: Explore lets go of its caches and keeps them small while the job runs (the run's
    // auto-tuner budgets from the memory free at its start). A download (data) needs no memory: nothing goes then. A
    // grids, own-snapshot, pipeline or void-catalogue job is heavy: Explore's catalogue search stops too
    void job_memory(bool start);
    int64_t job_memory(bool start, const std::string& kind);      // the bytes let go
    // the computer runs short of memory (macOS's memory-pressure event, elsewhere watch_memory): Explore lets go of what the
    // map shown does not need (all its caches when critical); said in the status bar when that is much
    int64_t memory_short(bool critical);
    // looked at again and again: Explore's caches together keep their limit, and where the system says nothing of itself (all but
    // macOS) whether the memory is short: when it gets so, and while it stays so whenever the caches have grown by much since.
    // Not while a run starts: it waits for what was let go of, and plans by the memory free then
    void watch_memory();
    // the window shown; what it lists is looked for once it is on the screen
    void start_up();
    // nothing that the tabs show is being looked up (tests)
    bool settled() const;
    RunsTab* runs() const { return runs_; }
    RunPanel* panel() const { return panel_; }
    RunningTab* running() const { return running_; }
    JobTabs* job_tabs() const { return tabs_; }
    QSettings* kept_settings() const { return settings_; }
    ExploreControls* explore() const { return explore_; }
    ExploreView* explore_view() const { return explore_view_; }
    FiguresTab* figures() const { return figures_; }
    QLabel* mem_strip() const { return mem_strip_; }
    JobStrip* job_strip() const { return job_strip_; }

    // asked when the window closes during a job (tests answer themselves)
    std::function<bool()> stop_and_quit;

private:
    // the menu bar; an item that repeats a button does what the button does, offered while that button is
    void build_menus();
    void build_run_menu();
    void build_explore_menu();

public:
    // the table of the runs in a window over the map, on the output shown there
    RunsWindow* open_runs();
    // the steps of the first start (setup_dialog.h)
    void run_setup();
    // the Settings window, at a page and a folder's row
    void open_settings(int page = 0, const std::string& row = "");
    void apply_settings(const SetupDialog& dlg);
    // the simulation windows (sim_window.h), opened from the Simulations menu, the Data tab and the Cells row. Each is made
    // once and keeps what was filled in; its job goes to the run panel, now or through the queue
    void run_twin(const std::string& what = "");
    void run_zoom(const std::string& twin = "");
    void run_quijote();

private:
    void connect_window(SimWindow* w);
    void open_window(SimWindow* w);
    // the main window in front, on the tab that 'go' chooses
    void show_tab(const std::function<void()>& go);
    void show_run_panel();            // (the Explore tab has its map in the run panel's place)
    // where monofonIC and Gadget-4 are, for the next time
    void keep_programs(const jobqueue::Built& b);
    std::vector<SimWindow*> windows() const;
    void refresh_windows();
    // where the running job, or the last one, writes figures beside the figures folder
    std::vector<std::string> figure_folders() const;
    using OfferStep = std::pair<QString, std::function<void()>>;
    struct Offer;
    struct Now {                           // the data folder, and what the Grids tab has chosen in it
        std::string root, sim;
        std::vector<int64_t> snapshots;
    };
    // new grids or new data: on to Explore, or to the Grids tab with the snapshots ticked
    Offer offer_grids(const json::object& spec, const std::string& kind, const Now& now);
    // a job is done: what to do with it, under the run panel's buttons (what it has made is looked up in a thread)
    void offer_next(const json::object& spec, const std::string& kind);
    Offer offer_of(const json::object& spec, const std::string& kind, const Now& now);

public:
    // File > Export commands…: its window for a job
    std::unique_ptr<ExportDialog> export_dialog(QSettings* settings, const ShownJob& job, const JobNeeds& needs,
                                                             const std::optional<times::Expected>& cpu);
    // the first launch: the setup, unless this is a working installation (jobs remembered, data folder there, the
    // programs built), which it would only interrupt
    bool first_run() const;
    // the demo (jobs::demo_spec): generate, run, then Explore opens it
    void start_demo();
    void start_demo(const jobs::CustomSpec& demo);

    // The active tab's job as it stands at a click: its settings are those of that moment, whatever is typed or shown while
    // the disk is asked. 'look' runs in the thread, once the answers that were asked for before are in, and gets the job and its
    // settings as a run or the queue takes them; 'none' gets why there is none to look at (on the window's thread)
    using Shown = ShownJob;
    using ShownPtr = std::shared_ptr<const Shown>;
    using LookAt = std::function<Looks::Then(const ShownPtr&, const jobqueue::Built&)>;
    using None = std::function<void(const Shown&, const std::string& why)>;
    void look_at(const ShownPtr& taken, const LookAt& look, const None& none);

    // Copy commands: the active job's commands as a script's lines
    void copy_commands();

    // Export commands...: the active job as a bash script, or a SLURM batch job (e.g. for Hábrók)
    void export_job();

private:
    void say(const std::string& text);
    void export_job(const Shown& job, const jobqueue::Built& b, const std::vector<jobs::Step>& steps,
                    const JobNeeds& needs, const std::optional<times::Expected>& cpu);

    void build_view_menu();
    // the Explore tab: its controls in the tab, its map in place of the run panel, and its
    // arrow keys: left / right step through the slices (shift: 10 at a time), up / down through the fields (the Explore
    // menu), wherever the focus is but in a number field or a table (those keep up / down; a text field takes left / right itself)
    void build_explore(bool test);
    void explore_tab_view(int tab);
    void explore_keys(int tab);
    // that output on the Explore tab
    void explore_output(const std::string& root);
    RunsTab* make_runs();

    std::string root() const;
    // the custom-snapshot output folders, there or not: --dir, the remembered ones and the Custom tab's
    std::vector<std::string> dirs() const;
    // a custom-snapshot job starts (or, final, has finished): remember its folder, and keep its settings beside the
    // outputs ('<name>.gui.json'): Explore reads the snapshot from them, Load settings the job
    void register_custom_output(bool final);
    // the five jobs as the last session left them (remembered), else fresh; --root sets the data root of each
    void restore_jobs();
    void save_jobs();
    // Run / Add to queue: the active tab's job, as its settings stand at the click. What it would do is worked out once
    // more, in a thread; then 'said' gets why it did not start, else ''. dry: it only says what it would do
    using Said = std::function<void(const std::string&)>;
    void run_current(bool queue, bool dry = false, Said said = {});
    // a job that no tab's settings make: Explore's column copy, the files a run lacks
    void queue_job(const std::string& kind, const json::object& spec);
    // the run behind an output again, with more fields: Explore's "Missing…". It replaces that output's grids, so it asks
    bool run_again(const std::string& at, const std::vector<std::string>& more);
    // the queue as the last session left it (a job running then is 'stopped')
    void restore_queue();

protected:
    void paintEvent(QPaintEvent* e) override;
    // a running job is stopped first, after a yes; then Explore's state for the next session, when
    // Explore was shown in this one
    void closeEvent(QCloseEvent* e) override;

private:
    static constexpr const char* kPlotsVersion = "plots_version";
    bool explore_seen_ = false;
    WindowOptions opts_;
    std::function<void()> when_drawn_;               // to be done once the window has been drawn for the first time
    QSettings* settings_;
    TwinDialog* twin_window_ = nullptr;
    ZoomDialog* zoom_window_ = nullptr;
    QuijoteDialog* quijote_window_ = nullptr;
    RunPanel* panel_;
    JobTabs* tabs_;
    ExploreView* explore_view_ = nullptr;
    ExploreControls* explore_ = nullptr;
    QStackedWidget* right_ = nullptr;
    std::function<void()> after_job_;
    std::unique_ptr<LastFolder> script_folder_;      // of Export commands
    QMetaObject::Connection focus_conn_;
    std::vector<QShortcut*> far_keys_;
    std::vector<QAction*> slice_keys_, field_keys_;
    QAction *export_action_ = nullptr, *copy_action_ = nullptr, *find_action_ = nullptr, *copy_log_action_ = nullptr, *dry_actions_[2] = {nullptr, nullptr};
    QTabWidget* results_;
    RunsTab* runs_;
    RunsWindow* runs_window_ = nullptr;
    RunningTab* running_;
    QLabel* mem_strip_;
    JobStrip* job_strip_;
    FiguresTab* figures_ = nullptr;
    HelpWindow *help_ = nullptr, *credits_ = nullptr;
    double job_start_ = 0;
    bool was_running_ = false;
    bool starting_ = false;               // Run was clicked, and what it will do is being looked up
    bool capped_ = false;                 // Explore's caches capped for the job running (job_memory)
    static constexpr int64_t kMuch = int64_t(1) << 28;
#ifdef __APPLE__
    dispatch_source_t pressure_ = nullptr;   // macOS's memory-pressure events (memory_short), on the main queue
#else
    memory_now::Pressure memory_level_ = memory_now::Pressure::normal;       // what watch_memory last found
    int64_t kept_then_ = 0;                  // the caches' bytes after they last let go
#endif
};

}  // namespace lamina::app
