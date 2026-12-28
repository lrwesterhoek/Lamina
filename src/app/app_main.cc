// Lamina's desktop app (Qt 6, C++): the launcher's screens, ported one by one from the PySide6 launcher
// (tests/reference/gui). It holds no analysis of its own: each screen draws what lamina's library reads or computes.
//   lamina-app [--root DIR] [--dir DIR]...         the window
//   lamina-app --dump-runs [--root DIR] [--dir DIR]  the Runs table's rows and details as text (tests), no window
//   lamina-app --dump-running [--root DIR] [--dir DIR]  the Running now table, its note and the memory strip (tests)
//   lamina-app --screenshot FILE [...]               the window drawn into FILE (PNG) once the runs are read
//   lamina-app --run-steps FILE.json                 run a job's steps in the run panel, then print its texts (tests)
//   lamina-app --run-queue FILE.json                 run a saved queue in the run panel, then print its texts (tests)
//   lamina-app --dump-tabs FILE.json                 load jobs into the job tabs, then print every tab's widgets (tests)
//   lamina-app --explore-steps FILE.json             drive the Explore tab step by step, print its state (tests)
//   lamina-app --dump-twin FILE.json                 fill the New simulation (or Zoom) window, print its widgets and job (tests)
//   lamina-app --dump-quijote FILE.json              the same of the Quijote box window (tests)
#include <cerrno>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <optional>
#include <tuple>
#include <vector>

#include <filesystem>
#include <fstream>
#include <iterator>

#include <QAction>
#include <QUrl>
#include <QSpinBox>
#include <QFormLayout>
#include <QFileInfo>
#include <QFile>
#include <QDir>
#include <QDialogButtonBox>
#include <QDialog>
#include <QGridLayout>
#include <QGroupBox>
#include <QDesktopServices>
#include <QDateTime>
#include <QComboBox>
#include <QCheckBox>
#include <QApplication>
#include <QClipboard>
#include <QIcon>
#include <QPixmap>
#include <QCloseEvent>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QThread>
#include <algorithm>
#include <QSplitter>
#include <QResizeEvent>
#include <QScrollArea>
#include <QStackedWidget>
#include <QFileDialog>
#include <QHBoxLayout>
#include <QLabel>
#include <QLocale>
#include <QLineEdit>
#include <QListWidget>
#include <QNativeGestureEvent>
#include <QPointingDevice>
#include <QWheelEvent>
#include <QKeyEvent>
#include <QMouseEvent>
#include <QKeySequence>
#include <QShortcut>
#include <QAbstractSlider>
#include <QAbstractButton>
#include <QDoubleSpinBox>
#include <QAbstractSpinBox>
#include <QAbstractItemView>
#include <QMainWindow>
#include <QMenu>
#include <QMenuBar>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QProgressBar>
#include <QPushButton>
#include <QScreen>
#include <QSettings>
#include <QStatusBar>
#include <QTabWidget>
#include <QTableWidget>
#include <QTimer>
#include <QVBoxLayout>

#include "figure_draw.h"
#include "gpu_sums.h"
#include "volume_rhi.h"
#include "app_icon.h"
#include "../analysis/jobs.h"
#include "../analysis/launcher_text.h"
#include "../analysis/proc.h"
#include "../analysis/run_layout.h"
#include "../analysis/run_plan.h"
#include "../analysis/spectral.h"
#include "../analysis/util.h"
#include "../gb_units.h"
#include "figures_tab.h"
#include "folders.h"
#include "help.h"
#include "job_strip.h"
#include "job_tabs.h"
#include "widgets.h"
#include "quiet_work.h"
#include "run_panel.h"
#include "widget_dump.h"
#include "running_tab.h"
#include "setup_dialog.h"
#include "stroke_fill.h"
#include "quijote_dialog.h"
#include "twin_dialog.h"
#include "zoom_dialog.h"
#include "runs_tab.h"
#include "explore_canvas.h"
#include "explore_tab.h"
#include "export_dialog.h"
#include "explore_3d_ui.h"
#include "view3d_ui.h"
#include "explore_zoom_ui.h"
#include "explore_server_ui.h"
#include "explore_voids_ui.h"
#include "../analysis/explore_slice.h"
#include "../posix_compat.h"
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

// the build's git revision and time (build_info.cc)
char const* dtfeBuildRevision();
char const* dtfeBuildTime();

namespace {

std::string version_text() { return std::string("Lamina ") + dtfeBuildRevision() + " (built " + dtfeBuildTime() + ")"; }

using lamina::app::FiguresTab;
using lamina::app::JobTabs;
using lamina::app::RunPanel;
using lamina::app::RunningTab;
namespace json = boost::json;
using lamina::app::RunsTab;
using lamina::app::SetupDialog;
using lamina::app::TwinDialog;
using lamina::app::JobToRun;
using lamina::app::ZoomDialog;

struct Options {
    std::string root;
    bool root_given = false;
    std::vector<std::string> dirs;
    bool dump_runs = false, dump_voids = false;
    bool dump_running = false;
    std::string screenshot;
    std::string settings;
    std::string run_steps, run_queue, dump_tabs, dump_setup, dump_twin, dump_quijote, explore_steps, volume_check, gpu_check;
    std::string stroke_check;
    std::string make_icon, iconset;
    std::string draw_figure, draw_figure_out;
    bool setup = false;
};

const char* kUsage =
    "usage: lamina-app [--root DIR] [--dir DIR]... [--setup] [--screenshot FILE]\n\n"
    "--root DIR         the data folder (else the one chosen in the app, else $LAMINA_DATA_ROOT)\n"
    "--dir DIR          one more folder with runs\n"
    "--setup            the steps of the first start again\n"
    "--screenshot FILE  draw the window into a PNG file and quit\n"
    "--version          the version and build\n"
    "--help-tests       the options of the tests";

const char* kTestUsage =
    "The options of the tests. Each prints what it reads, or runs one part of the app, and quits.\n\n"
    "--settings FILE.ini         the app's settings kept there, also by the options below, which else keep none\n"
    "--dump-runs                 the Runs table and each run's details\n"
    "--dump-voids                ... with each run's void catalogue state\n"
    "--dump-running              the Running now table (each row after its output path), its note and the memory strip\n"
    "--dump-tabs FILE.json       the job tabs, the data panel and the run panel's checks as JSON, for the jobs in FILE:\n"
    "                            {jobs: {spec, pipeline, plots, data, custom}, tabs: [0..3], folders: {scratch,\n"
    "                            tessellation, figures}}\n"
    "--dump-setup FILE.json      the steps of the first start; {first: false}: the Settings window\n"
    "--dump-twin FILE.json       the New simulation window and its jobs: {data_root, make: twin | gpc | set, sim, boxes,\n"
    "                            keep, grid, code, particles, redshifts, folder, check, monofonic, gadget, ics_only,\n"
    "                            later: [{...}, ...] (more of these in turn, and look, ended, data_root, files, click, wait),\n"
    "                            type: {field: keys}, busy, going, queue, run, use, custom, grab: FILE.png};\n"
    "                            with zoom ({data_root, twin, find, row, refine, redshifts, folder, estimate, queue, run, use,\n"
    "                            grab}) the Zoom window\n"
    "--dump-quijote FILE.json    the Quijote box window: {data_root, set, run_no, into, snapdir_00X, delete_source, queue,\n"
    "                            run, use, grab}\n"
    "--run-steps FILE.json       run a job in the run panel: {steps: [{label, argv, env, tee, after}], grids_sim, total_snaps,\n"
    "                            total_known, stop_when}\n"
    "--run-queue FILE.json       run a saved queue: {queue: [entries], stop_on_fail, wait, start, do: [steps]}\n"
    "--explore-steps FILE.json   steps in the Explore tab, each after the map is there: {steps: [{set: {widget: value}} |\n"
    "                            {select: root} | {runs_explore: root} | {key: 'Right'} | {focus: widget} | {hover: [x, y]} |\n"
    "                            {click: [x, y]} | {press: button} | {refresh: true} | {tab: n} | {grab: FILE.png} |\n"
    "                            {results: a tab of the run panel, row, button, dialog: FILE.png} | {dump: true}]}\n"
    "--volume-check FILE.json    level cubes drawn on the GPU and with the CPU's reference ray-march: how far apart\n"
    "--gpu-check FILE.json       mean-field gradient planes on the CPU and the GPU: how far apart, and their times:\n"
    "                            {output, planes: [[axis, index]], kept_gb}\n"
    "--stroke-check N            N pictures of random lines, Qt's and Lamina's own filler: how far apart\n"
    "--draw-figure FOLDER OUT    a saved figure's folder (LAMINA_KEEP_FIGURE_DATA=1) drawn into OUT: {status, text, note,\n"
    "                            seconds}\n"
    "--make-icon OUT.png [--iconset DIR]\n"
    "                            the app's icon, 1024 px; DIR: the sizes of a macOS .iconset (scripts/install_gui_app.sh)";

bool parse(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto value = [&](std::string& out) {
            if (i + 1 >= argc) return false;
            out = argv[++i];
            return true;
        };
        if (a == "--root") {
            if (!value(o.root)) return false;
            o.root_given = true;
        } else if (a == "--dir") {
            std::string d;
            if (!value(d)) return false;
            o.dirs.push_back(d);
        } else if (a == "--dump-runs") {
            o.dump_runs = true;
        } else if (a == "--dump-voids") {
            o.dump_runs = o.dump_voids = true;
        } else if (a == "--dump-running") {
            o.dump_running = true;
        } else if (a == "--settings") {
            if (!value(o.settings)) return false;
        } else if (a == "--screenshot") {
            if (!value(o.screenshot)) return false;
        } else if (a == "--run-steps") {
            if (!value(o.run_steps)) return false;
        } else if (a == "--dump-tabs") {
            if (!value(o.dump_tabs)) return false;
        } else if (a == "--setup") {
            o.setup = true;
        } else if (a == "--dump-setup") {
            if (!value(o.dump_setup)) return false;
        } else if (a == "--dump-quijote") {
            if (!value(o.dump_quijote)) return false;
        } else if (a == "--dump-twin") {
            if (!value(o.dump_twin)) return false;
        } else if (a == "--explore-steps") {
            if (!value(o.explore_steps)) return false;
        } else if (a == "--run-queue") {
            if (!value(o.run_queue)) return false;
        } else if (a == "--volume-check") {
            if (!value(o.volume_check)) return false;
        } else if (a == "--gpu-check") {
            if (!value(o.gpu_check)) return false;
        } else if (a == "--stroke-check") {
            if (!value(o.stroke_check)) return false;
        } else if (a == "--make-icon") {
            if (!value(o.make_icon)) return false;
        } else if (a == "--iconset") {
            if (!value(o.iconset)) return false;
        } else if (a == "--draw-figure") {
            if (!value(o.draw_figure) || !value(o.draw_figure_out)) return false;
        } else if (a == "-h" || a == "--help") {
            std::cout << kUsage << std::endl;
            std::exit(0);
        } else if (a == "--help-tests") {
            std::cout << kTestUsage << std::endl;
            std::exit(0);
        } else if (a == "--version") {
            std::cout << version_text() << std::endl;
            std::exit(0);
        } else {
            return false;
        }
    }
    return true;
}

// The left panel (the tabs' controls) and the view beside it. The panel has one width, whichever tab is shown: narrow at
// first (the maps get the rest of the window), then where a drag of its edge leaves it. Only a page that needs more than
// that, or a window too narrow for it, moves the edge, and it comes back after.
class PanelSplitter : public QSplitter {
public:
    static constexpr int kLeft = 460;                // the panel at first: every tab's rows whole, the longest on two lines
    std::function<void(int)> on_dragged;             // the width a drag gave it
    PanelSplitter() {
        setChildrenCollapsible(false);               // (a drag stops at the narrowest width that cuts nothing off)
        connect(this, &QSplitter::splitterMoved, this, [this](int, int) {
            left_ = sizes().value(0);
            if (on_dragged) on_dragged(left_);
        });
    }
    void set_left(int width) {
        left_ = width;
        place();
    }
    void drag_to(int x) { moveSplitter(x, 1); }      // (tests: as the mouse does)

protected:
    // Qt's splitter moves no handle when a side's minimum grows after it is shown (the Explore controls, filled in, need
    // more than they had), and a resize shares the room out anew: the panel is put back each time
    bool event(QEvent* e) override {
        const bool r = QSplitter::event(e);
        if (e->type() == QEvent::LayoutRequest) place();
        return r;
    }
    void resizeEvent(QResizeEvent* e) override {
        QSplitter::resizeEvent(e);
        place();
    }

private:
    void place() {
        const QList<int> now = sizes();
        const int total = now.value(0) + now.value(1);
        if (count() != 2 || total <= 0) return;
        auto least = [this](int i) { return std::max(widget(i)->minimumWidth(), widget(i)->minimumSizeHint().width()); };
        const int left = std::max(least(0), std::min(left_, total - least(1)));
        if (left != now[0]) setSizes({left, total - left});
    }
    int left_ = kLeft;
};

class MainWindow : public QMainWindow {
public:
    // test: nothing is read from or written to the app's settings (the tests' windows, as the launcher's remember=False)
    MainWindow(const Options& o, bool test) : opts_(o), test_(test) {
        setWindowTitle("Lamina");
        setLocale(QLocale::c());
        settings_ = !o.settings.empty() ? new QSettings(QString::fromStdString(o.settings), QSettings::IniFormat, this)
                    : test              ? nullptr
                                        : new QSettings(this);
        script_folder_ = std::make_unique<lamina::app::LastFolder>(settings_, "folders/export_commands");
        panel_ = new RunPanel;
        tabs_ = new JobTabs(panel_, settings_);
        restore_jobs();
        lamina::app::set_folders(lamina::app::kept_folders(settings_), settings_);
        results_ = panel_->results();
        figures_ = new FiguresTab(settings_);
        results_->addTab(figures_, "Figures");
        runs_ = make_runs();
        results_->addTab(runs_, "Runs");
        running_ = new RunningTab;
        running_->on_message = runs_->on_message;
        results_->addTab(running_, "Running now");
        results_->setTabToolTip(results_->indexOf(running_), "Also runs started outside the app");
        lamina::app::size_by_current_page(results_);
        mem_strip_ = new QLabel;
        mem_strip_->setStyleSheet("color: gray");
        job_strip_ = new lamina::app::JobStrip([this] { panel_->stop(); });
        statusBar()->addPermanentWidget(job_strip_);
        statusBar()->addPermanentWidget(mem_strip_);
        running_->on_memory = [this](const lamina::app::MachineReading& r) {
            using P = memory_now::Pressure;
            mem_strip_->setText(QString::fromStdString(r.memory_text()));
            mem_strip_->setStyleSheet(r.mem.pressure == P::critical ? "color: #c62828" : r.mem.pressure == P::high
                                      ? "color: #b26a00" : "color: gray");
            if (tabs_) tabs_->free_memory_changed();
        };
        build_explore(test);
        right_ = new QStackedWidget;
        right_->addWidget(panel_);
        right_->addWidget(explore_view_);
        auto* splitter = new PanelSplitter;
        splitter->addWidget(tabs_);
        splitter->addWidget(right_);
        splitter->setStretchFactor(0, 0);
        splitter->setStretchFactor(1, 1);
        if (settings_) {
            if (const int w = settings_->value("left_panel_width").toInt(); w > 0) splitter->set_left(w);
            splitter->on_dragged = [this](int w) { settings_->setValue("left_panel_width", w); };
        }
        setCentralWidget(splitter);
        tabs_->status_message = panel_->on_message = runs_->on_message;
        tabs_->custom_output_dirs = [this] { return dirs(); };
        tabs_->on_save = [this] { save_jobs(); };
        panel_->on_run = [this] { run_current(false); };
        panel_->on_enqueue = [this] { run_current(true); };
        panel_->on_state = [this] {
            // a job's start: the time the Figures tab lists what it wrote since
            if (panel_->running() && !was_running_) {
                job_start_ = double(QDateTime::currentMSecsSinceEpoch()) / 1000.0;
                figures_->follow_run(job_start_, figure_folders());
                if (panel_->last_job().kind == "custom") register_custom_output(false);
                job_memory(true);
            } else if (!panel_->running() && was_running_) {
                job_memory(false);
            }
            was_running_ = panel_->running();
            show_job();
            tabs_->refresh();
            refresh_windows();
        };
        panel_->on_progress = [this] { show_job(); };
        panel_->on_finished = [this](const lamina::jobrun::Finish& f) {
            const auto& job = panel_->last_job();
            tabs_->after_job(job.kind);
            for (auto* t : {runs_, runs_window_ ? runs_window_->table() : nullptr})
                if (t && t->isVisible()) t->reload();
            if (job.kind == "custom" && f.ok == f.steps) register_custom_output(true);
            figures_->show_run(job_start_, figure_folders(), [this](int count) {
                results_->setTabText(results_->indexOf(figures_), count ? QString("Figures (%1 new)").arg(count) : QString("Figures"));
            });
            auto after = std::move(after_job_);         // e.g. the demo: open Explore when it finishes
            after_job_ = nullptr;
            const bool well = f.ok == f.steps && !f.stopped;
            if (job.kind != "plots") explore_->list_outputs(job_start_);
            if (after && well) after();
            else if (well) offer_next(job.spec, job.kind);
        };
        panel_->on_check_memory = [this] { tabs_->check_memory(); };
        panel_->on_stop_check = [this] {
            const bool on = tabs_->checking();
            if (on) tabs_->cancel_check();
            return on;
        };
        panel_->on_copy_commands = [this] { copy_commands(); };
        panel_->on_export = [this] { export_job(); };
        panel_->on_banner_action = [this](const std::string& kind, const std::string& a) { tabs_->banner_action(kind, a); };
        panel_->checks()->on_link = [this](const std::string& to, const std::string& line) { tabs_->open_place(to, line); };
        tabs_->open_zoom = [this] {
            tabs_->set_current_tab(lamina::app::EXPLORE);
            QWidget* page = explore_->findChild<QWidget*>("zoom");
            for (auto* pages : explore_->findChildren<QTabWidget*>())
                if (const int i = pages->indexOf(page); i >= 0) pages->setCurrentIndex(i);
        };
        tabs_->open_settings = [this](int page, const std::string& row) { open_settings(page, row); };
        tabs_->run_twin = [this] { run_twin(); };
        tabs_->run_zoom = [this] { run_zoom(); };
        tabs_->run_quijote = [this] { run_quijote(); };
        build_menus();
        tabs_->start();
        if (settings_) {
            restore_queue();
            panel_->on_save_queue = [this](const json::array& q, const json::object& opts) {
                settings_->setValue("queue", QString::fromStdString(lamina::py_json_dumps(q)));
                settings_->setValue("queue_options", QString::fromStdString(lamina::py_json_dumps(opts)));
                if (tabs_->current_tab() == lamina::app::PLOTS) tabs_->refresh();      // (what waits: PlotSpec::coming)
            };
        }
        resize(test ? QSize(1400, 900) : first_size());
        if (settings_) restoreGeometry(settings_->value("window").toByteArray());       // (none yet: does nothing)
#ifdef __APPLE__
        pressure_ = dispatch_source_create(DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
                                           DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL,
                                           dispatch_get_main_queue());
        if (pressure_) {
            dispatch_set_context(pressure_, this);
            dispatch_source_set_event_handler_f(pressure_, [](void* ctx) {
                auto* self = static_cast<MainWindow*>(ctx);
                const unsigned long level = dispatch_source_get_data(self->pressure_);
                self->memory_short((level & DISPATCH_MEMORYPRESSURE_CRITICAL) != 0);
            });
            dispatch_resume(pressure_);
        }
#endif
    }
    // the window at first: nearly as tall as the screen, and as wide as the left panel and a square map of that height
    // take (the map's title, axes and colour bar: 224 px of the height, its axis and margins 87 px of the width)
    static QSize first_size() {
        const QScreen* s = QGuiApplication::primaryScreen();
        const QSize room = s ? s->availableSize() - QSize(0, 32) : QSize(1400, 900);       // (32: the title bar)
        const int h = std::clamp(room.height() * 95 / 100, std::min(900, room.height()), 1200);
        return QSize(std::min(std::max(1400, PanelSplitter::kLeft + h - 224 + 87), room.width()), h);
    }
    // (the focus moves while the children go: the Explore keys must not follow it then)
    ~MainWindow() override {
        disconnect(focus_conn_);
        for (auto* w : windows()) delete w;          // (they ask the run panel and Explore, which would go before them)
#ifdef __APPLE__
        if (pressure_) {
            dispatch_source_cancel(pressure_);
            dispatch_release(pressure_);
        }
#endif
    }

    void show_job() {
        if (!panel_->running()) return job_strip_->hide();
        job_strip_->show_job(QString::fromStdString(panel_->job_title()), *panel_->bar(),
                             panel_->stopping() ? QString::fromUtf8("Stopping\u2026") : QString::fromStdString(panel_->time_left()),
                             !panel_->stopping());
    }

    // a job starts: Explore lets go of its caches and keeps them small while the job runs (grids.cap_cubes; the run's
    // auto-tuner budgets from the memory free at its start). A download (data) needs no memory: nothing goes then. A
    // grids, own-snapshot, pipeline or void-catalogue job is heavy: Explore's catalogue search stops too
    void job_memory(bool start) { job_memory(start, panel_->last_job().kind); }
    int64_t job_memory(bool start, const std::string& kind) {      // the bytes let go
        if (start && kind != "data") figures_->let_go();
        if (!explore_) return 0;
        if (!start) {
            if (capped_) explore_->job_ended();
            capped_ = false;
            return 0;
        }
        if (kind == "data") return 0;
        capped_ = true;
        const bool heavy = kind == "grids" || kind == "custom" || kind == "pipeline" || kind == "voids" || kind == "tables" ||
                           kind == "meanfield" || kind == "twin" || kind == "zoom";          // (~17 GB at 1024^3: no void or critical-point search beside it)
        return explore_->job_started(heavy);
    }
    // the computer runs short of memory (macOS's memory-pressure event): Explore lets go of what the map shown does not
    // need (all its caches when critical); said in the status bar when that is much
    int64_t memory_short(bool critical) {
        figures_->let_go();
        if (!explore_) return 0;
        const int64_t freed = explore_->memory_pressure(critical);
        const int64_t mapped = critical ? lamina::explore::last_closed_mapped() : 0;
        if (freed >= (int64_t(1) << 28) || mapped >= (int64_t(1) << 30))
            statusBar()->showMessage("Memory is short: close other programs, or expect slower maps", 8000);
        return freed;
    }
    // the window shown; what it lists is looked for once it is on the screen
    void start_up() {
        when_drawn_ = [this] {
            if (tabs_->current_tab() == lamina::app::EXPLORE) explore_tab_view(lamina::app::EXPLORE);
            runs_->reload();
            running_->poll();
        };
        show();
    }
    // nothing that the tabs show is being looked up (tests)
    bool settled() const { return tabs_->settled() && panel_->settled() && figures_->settled() && runs_->settled(); }
    RunsTab* runs() const { return runs_; }
    RunPanel* panel() const { return panel_; }
    RunningTab* running() const { return running_; }
    JobTabs* job_tabs() const { return tabs_; }
    QSettings* kept_settings() const { return settings_; }
    lamina::app::ExploreControls* explore() const { return explore_; }
    lamina::app::ExploreView* explore_view() const { return explore_view_; }
    FiguresTab* figures() const { return figures_; }
    QLabel* mem_strip() const { return mem_strip_; }
    lamina::app::JobStrip* job_strip() const { return job_strip_; }

    // asked when the window closes during a job (tests answer themselves)
    std::function<bool()> stop_and_quit = [this] {
        QMessageBox box(QMessageBox::Question, "Lamina", "A job is running. Stop it and quit?", QMessageBox::Cancel, this);
        const auto* yes = box.addButton("Stop and quit", QMessageBox::AcceptRole);
        box.setDefaultButton(QMessageBox::Cancel);
        box.exec();
        return box.clickedButton() == yes;
    };

    // View > Show commands (the run panel's command box)

private:
    // the menu bar; an item that repeats a button does what the button does, offered while that button is
    void build_menus() {
        const auto item = [this](QMenu* menu, const char* text, const char* keys, std::function<void()> act) {
            QAction* a = menu->addAction(QString::fromUtf8(text));
            a->setMenuRole(QAction::NoRole);        // (macOS would move 'Settings…' and the like into the app menu)
            if (*keys) a->setShortcut(QKeySequence(keys));
            QObject::connect(a, &QAction::triggered, this, std::move(act));
            return a;
        };
        const auto explore = [this](std::function<void()> act) {
            return [this, act = std::move(act)] {
                tabs_->set_current_tab(lamina::app::EXPLORE);
                act();
            };
        };
        QMenu* file = menuBar()->addMenu("File");
        item(file, "Open grid file\u2026", "Ctrl+O", explore([this] { explore_->open_dialog(false); }));
        item(file, "Open folder\u2026", "", explore([this] { explore_->open_dialog(true); }));
        item(file, "Open in Explore\u2026", "", explore([this] { open_runs(); }));
        file->addSeparator();
        export_action_ = item(file, "Export commands\u2026", "Ctrl+E", [this] { export_job(); });
        file->addSeparator();
        item(file, "Settings\u2026", "Ctrl+,", [this] { open_settings(); });
        file->addSeparator();
        item(file, "Quit", "Ctrl+Q", [this] {
            if (close()) QApplication::quit();
        })->setMenuRole(QAction::QuitRole);

        QMenu* edit = menuBar()->addMenu("Edit");
        copy_action_ = item(edit, "Copy commands", "", [this] { copy_commands(); });
        edit->addSeparator();
        find_action_ = item(edit, "Find in the log", "", [this] {
            panel_->show_log();
            panel_->log_find()->setFocus();
            panel_->log_find()->selectAll();
        });
        find_action_->setShortcut(QKeySequence::Find);
        copy_log_action_ = item(edit, "Copy log", "", [this] { panel_->copy_log(); });

        build_view_menu();

        // the simulations made here (sim_window.h)
        QMenu* sims = menuBar()->addMenu("Simulations");
        item(sims, "New simulation\u2026", "", [this] { run_twin(); });
        item(sims, "Zoom in on a cluster\u2026", "", [this] { run_zoom(); });
        item(sims, "Quijote box\u2026", "", [this] { run_quijote(); });

        build_run_menu();
        build_explore_menu();

        QMenu* help = menuBar()->addMenu("Help");
        item(help, "Lamina help", "", [this] {
            if (!help_) help_ = new lamina::app::HelpWindow(this);
            help_->show();
            help_->raise();
            help_->activateWindow();
        })->setShortcut(QKeySequence::HelpContents);
        item(help, "About Lamina", "", [this] {
            tabs_->looks().ask("about", [this] {
                return [this, programs = lamina::app::AboutDialog::programs()] { lamina::app::AboutDialog(version_text(), programs, this).exec(); };
            });
        })->setMenuRole(QAction::AboutRole);
    }

    void build_run_menu() {
        QMenu* run = menuBar()->addMenu("Run");
        std::vector<std::pair<QAction*, QPushButton*>> items;
        for (const auto& [text, keys, button] : std::vector<std::tuple<const char*, const char*, QPushButton*>>{
                 {"Run", "Ctrl+R", panel_->run_button()}, {"Add to queue", "Ctrl+Shift+R", panel_->queue_button()},
                 {"Stop", "Ctrl+.", panel_->stop_button()}, {"Check memory", "Ctrl+Shift+M", panel_->memory_button()}}) {
            if (button == panel_->memory_button()) run->addSeparator();
            QAction* a = run->addAction(text);
            a->setShortcut(QKeySequence(keys));
            a->setEnabled(false);
            QObject::connect(a, &QAction::triggered, this, [this, b = button] {
                if (b == panel_->stop_button()) panel_->stop_shown();
                else if (b->isEnabled() && b->isVisible()) b->click();
            });
            items.emplace_back(a, button);
            if (button != panel_->queue_button()) continue;
            for (const bool queue : {false, true}) {
                QAction* d = run->addAction(queue ? "Add dry run to queue" : "Dry run");
                d->setEnabled(false);
                QObject::connect(d, &QAction::triggered, this, [this, queue] { run_current(queue, true); });
                dry_actions_[queue] = d;
            }
        }
        // after each refresh as the buttons below the checks are (Explore has no job of its own to run, and no log)
        tabs_->on_refreshed = [this, items] {
            const bool job = tabs_->current_tab() != lamina::app::EXPLORE;
            for (const auto& [a, b] : items) a->setEnabled(b->isEnabled() && !b->isHidden() && (job || b == panel_->stop_button()));
            for (const bool queue : {false, true}) dry_actions_[queue]->setEnabled(tabs_->can_dry_run(queue));
            items.back().first->setText(panel_->memory_button()->text());
            for (QAction* a : {export_action_, copy_action_}) a->setEnabled(job && panel_->export_button()->isEnabled());
            for (QAction* a : {find_action_, copy_log_action_}) a->setEnabled(job);
        };
    }

    void build_explore_menu() {
        QMenu* xm = menuBar()->addMenu("Explore");
        auto usable = [this](const std::string& w) {
            const bool on = tabs_->current_tab() == lamina::app::EXPLORE && explore_->has_outputs();
            return w == "runs" || w == "refresh" || (w == "save" && on && explore_->can_save()) ||
                   (w == "options" && on) || (w == "in" && on && explore_->can_magnify()) ||
                   (w == "out" && on && explore_->can_zoom_out()) || (w == "whole" && on && explore_->zoomed_in()) ||
                   (w == "slice-1" && on && explore_->can_step_slice(-1)) || (w == "slice1" && on && explore_->can_step_slice(1)) ||
                   (w == "field-1" && on && explore_->can_step_field(-1)) || (w == "field1" && on && explore_->can_step_field(1)) ||
                   (w == "zoom-1" && on && explore_->can_step_zoom(-1)) || (w == "zoom1" && on && explore_->can_step_zoom(1)) ||
                   (w.rfind("view", 0) == 0 && on && explore_->picture_why(lamina::app::Picture(w.back() - '0')).empty());
        };
        std::vector<std::pair<QAction*, std::string>> items;
        const auto add = [this, xm, usable, &items](const char* text, const char* keys, const std::string& w, std::function<void()> act) {
            QAction* a = xm->addAction(QString::fromUtf8(text));
            if (*keys) a->setShortcut(QKeySequence(keys));
            QObject::connect(a, &QAction::triggered, this, [w, usable, act = std::move(act)] {
                if (usable(w)) act();
            });
            items.emplace_back(a, w);
            return a;
        };
        // the four views, the one shown marked
        std::vector<QAction*> views;
        const auto mark = [this](const std::vector<QAction*>& all) {
            for (size_t k = 0; k < all.size(); k++) all[k]->setChecked(lamina::app::Picture(k) == explore_->picture());
        };
        for (size_t k = 0; k < lamina::app::kPictureNames.size(); k++) {
            const std::string keys = "Ctrl+" + std::to_string(k + 1);
            views.push_back(add(lamina::app::kPictureNames[k], keys.c_str(), "view" + std::to_string(k),
                                [this, k] { explore_->show_picture(lamina::app::Picture(k)); }));
            views.back()->setCheckable(true);
        }
        for (QAction* a : views) QObject::connect(a, &QAction::triggered, this, [views, mark] { mark(views); });
        xm->addSeparator();
        for (const auto& [text, keys, delta] : std::vector<std::tuple<const char*, const char*, int>>{{"Previous slice", "Left", -1}, {"Next slice", "Right", 1}})
            slice_keys_.push_back(add(text, keys, "slice" + std::to_string(delta), [this, d = delta] { explore_->step_slice(d); }));
        for (const auto& [text, keys, delta] : std::vector<std::tuple<const char*, const char*, int>>{{"Previous field", "Up", -1}, {"Next field", "Down", 1}})
            field_keys_.push_back(add(text, keys, "field" + std::to_string(delta), [this, d = delta] { explore_->step_field(d); }));
        xm->addSeparator();
        add("Zoom in", "Ctrl+=", "in", [this] { explore_view_->canvas->zoom_by(1.5); });
        add("Zoom out", "Ctrl+-", "out", [this] { explore_view_->canvas->zoom_by(1 / 1.5); });
        add("Whole slice", "Ctrl+Shift+O", "whole", [this] { explore_->whole_slice(); });
        add("Zoom back", "Ctrl+[", "zoom-1", [this] { explore_->step_zoom(-1); });
        add("Zoom forward", "Ctrl+]", "zoom1", [this] { explore_->step_zoom(1); });
        xm->addSeparator();
        add("Save image\u2026", "Ctrl+S", "save", [this] { explore_->save_image(); });
        add("Save options\u2026", "", "options", [this] { explore_->open_save_options(); });
        xm->addSeparator();
        add("Refresh", "", "refresh", [this] {
            tabs_->set_current_tab(lamina::app::EXPLORE);
            explore_->refresh_outputs();
        });
        add("All runs\u2026", "Ctrl+Shift+L", "runs", [this] {
            tabs_->set_current_tab(lamina::app::EXPLORE);
            open_runs();
        });
        // greyed while the menu is open only: a disabled item's keys do nothing
        QObject::connect(xm, &QMenu::aboutToShow, this, [items, usable, views, mark] {
            mark(views);
            for (const auto& [a, w] : items) a->setEnabled(usable(w));
        });
        QObject::connect(xm, &QMenu::aboutToHide, this, [this, items] {
            for (const auto& [a, w] : items) a->setEnabled(true);
            explore_keys(-1);
        });
        explore_keys(-1);
        auto* grid = new QShortcut(QKeySequence("Ctrl+G"), this);       // the figure grid, and the map again
        connect(grid, &QShortcut::activated, this, [this] {
            if (!explore_->has_outputs()) return;
            tabs_->set_current_tab(lamina::app::EXPLORE);
            using lamina::app::Picture;
            explore_->show_picture(explore_->picture() == Picture::grid ? Picture::map : Picture::grid);
        });
    }
    // Copy commands: the active job's commands as a script's lines
public:
    // the table of the runs in a window over the map, on the output shown there
    lamina::app::RunsWindow* open_runs() {
        if (!runs_window_) {
            runs_window_ = new lamina::app::RunsWindow(make_runs(), this);
            runs_window_->table()->show_rows_of(*runs_);
        }
        auto* t = runs_window_->table();
        runs_window_->show();
        runs_window_->raise();
        runs_window_->activateWindow();
        if (t->chosen().empty()) t->select({explore_->shown_root()});
        return runs_window_;
    }
    // the steps of the first start (setup_dialog.h)
    void run_setup() {
        SetupDialog dlg(this, tabs_->data_root_text(), true);
        const bool ok = dlg.exec() == QDialog::Accepted;
        if (settings_) settings_->setValue("setup_done", 1);
        if (ok) apply_settings(dlg);
    }
    // the Settings window, at a page and a folder's row
    void open_settings(int page = 0, const std::string& row = "") {
        lamina::app::AppSettings now{lamina::app::folders(), "", panel_->notify_on()};
        if (settings_) now.monofonic = settings_->value("monofonic").toString().toStdString();
        SetupDialog dlg(this, tabs_->data_root_text(), false, now);
        dlg.show_page(page);
        if (!row.empty()) dlg.focus_row(row);
        if (dlg.exec() == QDialog::Accepted) apply_settings(dlg);
    }
    void apply_settings(const SetupDialog& dlg) {
        if (dlg.tabs()) {
            const auto now = dlg.settings();
            lamina::app::set_folders(now.folders, settings_);
            panel_->set_notify(now.notify);
            if (settings_) settings_->setValue("monofonic", QString::fromStdString(now.monofonic));
            if (twin_window_) twin_window_->set_programs(now.monofonic.empty() ? "monofonIC" : now.monofonic, "");
        }
        if (dlg.data_root() != tabs_->data_root_text()) tabs_->set_data_root(dlg.data_root());
        tabs_->refresh();                 // (a program built, a key saved)
        if (dlg.run_demo) start_demo();
    }
    // the simulation windows (sim_window.h), opened from the Simulations menu, the Data tab and the Cells row. Each is made
    // once and keeps what was filled in; its job goes to the run panel, now or through the queue
    void run_twin(const std::string& what = "") {
        if (!twin_window_) {
            auto* w = twin_window_ = new TwinDialog(this, tabs_->data_root_text());
            connect_window(w);
            w->use_snapshot = [this](const std::string& snap, const std::string& out) { show_tab([&] { tabs_->use_twin_snapshot(snap, out); }); };
            w->open_zoom = [this](const std::string& twin) { run_zoom(twin); };
            w->open_plots = [this](const std::string& set) { show_tab([&] { tabs_->use_box_set(set); }); };
            if (settings_) w->set_programs(settings_->value("monofonic").toString().toStdString(), settings_->value("gadget4").toString().toStdString());
        }
        if (!what.empty()) twin_window_->choose(what);
        open_window(twin_window_);
    }
    void run_zoom(const std::string& twin = "") {
        if (!zoom_window_) {
            auto* w = zoom_window_ = new ZoomDialog(this, tabs_->data_root_text(), twin);
            connect_window(w);
            w->use_zoom = [this](const std::string& folder) { show_tab([&] { tabs_->use_zoom(folder); }); };
            w->searching = [this](bool on) {
                if (!panel_->running()) job_memory(on, "zoom");
            };
        }
        zoom_window_->choose_twin(twin);
        open_window(zoom_window_);
    }
    void run_quijote() {
        if (!quijote_window_) {
            auto* w = quijote_window_ = new lamina::app::QuijoteDialog(this, tabs_->data_root_text());
            connect_window(w);
            w->use_simulation = [this](const std::string& sim) { show_tab([&] { tabs_->use_simulation(sim); }); };
        }
        open_window(quijote_window_);
    }

private:
    void connect_window(lamina::app::SimWindow* w) {
        w->start_job = [this](const lamina::jobqueue::Built& b) {
            keep_programs(b);
            if (panel_->running()) return false;
            show_run_panel();
            return panel_->start(RunPanel::job_to_run(b));
        };
        w->queue_job = [this](const lamina::jobqueue::Built& b) {
            keep_programs(b);
            show_run_panel();
            panel_->enqueue(b);
        };
        w->busy = [this] { return panel_->running(); };
        w->going = [this](const std::string& folder) { return panel_->going(folder); };
    }
    void open_window(lamina::app::SimWindow* w) {
        w->set_data_root(tabs_->data_root_text());
        w->show();
        w->raise();
        w->activateWindow();
    }
    // the main window in front, on the tab that 'go' chooses
    void show_tab(const std::function<void()>& go) {
        go();
        raise();
        activateWindow();
    }
    void show_run_panel() {            // (the Explore tab has its map in the run panel's place)
        if (tabs_->current_tab() == lamina::app::EXPLORE) tabs_->set_current_tab(lamina::app::DATA);
    }
    // where monofonIC and Gadget-4 are, for the next time
    void keep_programs(const lamina::jobqueue::Built& b) {
        if (!settings_ || b.kind() != "twin") return;
        const auto t = lamina::simjobs::TwinSettings::from_dict(b.to_dict());
        settings_->setValue("monofonic", QString::fromStdString(t.monofonic));
        settings_->setValue("gadget4", QString::fromStdString(t.gadget));
    }
    std::vector<lamina::app::SimWindow*> windows() const {
        std::vector<lamina::app::SimWindow*> out;
        for (lamina::app::SimWindow* w : std::initializer_list<lamina::app::SimWindow*>{twin_window_, zoom_window_, quijote_window_})
            if (w) out.push_back(w);
        return out;
    }
    void refresh_windows() {
        for (auto* w : windows())
            if (w->isVisible()) w->runs_changed();
    }
    // where the running job, or the last one, writes figures beside the figures folder
    std::vector<std::string> figure_folders() const {
        std::vector<std::string> out = {tabs_->plots.figures_root_, tabs_->pipe.figures_root_};
        const json::object& spec = panel_->last_job().spec;
        if (const json::value* r = spec.if_contains("figures_root"); r && r->is_string() && !r->as_string().empty()) out.emplace_back(r->as_string());
        return out;
    }
    using OfferStep = std::pair<QString, std::function<void()>>;
    struct Offer {
        QString text;
        RunPanel::Buttons steps;
    };
    struct Now {                           // the data folder, and what the Grids tab has chosen in it
        std::string root, sim;
        std::vector<int64_t> snapshots;
    };
    // new grids or new data: on to Explore, or to the Grids tab with the snapshots ticked
    Offer offer_grids(const json::object& spec, const std::string& kind, const Now& now) {
        namespace jb = lamina::jobs;
        const auto here = [&now](const std::string& root) { return lamina::runlog::expand_user(root) == lamina::runlog::expand_user(now.root); };
        const auto say = [](const std::string& what, const OfferStep& step) {
            return Offer{"<b>" + QString::fromStdString(what).toHtmlEscaped() + "</b>", {step}};
        };
        // the last of these snapshots that has the output
        const auto shown = [](const std::string& sim, const std::string& root, std::vector<int64_t> snaps, const std::string& prefix, const std::string& estimator) {
            std::sort(snaps.rbegin(), snaps.rend());
            for (const int64_t n : snaps) {
                const std::string dir = jb::sim_dir(sim, root) + "/snapdir_" + jb::detail::snap3(n);
                if (jb::has_outputs(dir, prefix, estimator)) return dir + "/" + prefix;
            }
            return std::string();
        };
        if (kind == "data") {
            const auto d = jb::DataSpec::from_dict(spec);
            std::string what, done = " merged";
            if (d.merge_snapshots) what = " " + jb::snaps_text(d.snapshots);
            else if (d.merge_groupcats) what = " " + jb::snaps_text(d.snapshots) + ": group catalogues";
            else if (d.convert_ics || d.merge_trees) what = d.convert_ics ? ": initial conditions" : ": merger trees";
            else what = " " + jb::snaps_text(d.snapshots) + ": TNG's own fields", done = " downloaded";
            if (!here(d.data_root)) return {};
            const auto snaps = d.merge_snapshots ? d.snapshots : d.sim == now.sim ? now.snapshots : std::vector<int64_t>{};
            return say(d.sim + what + done, {"Use on the Grids tab", [this, sim = d.sim, snaps] { tabs_->use_snapshots(sim, snaps); }});
        }
        std::string root, what;
        if (kind == "custom") {
            const auto s = jb::CustomSpec::from_dict(spec);
            root = s.output_root(), what = "Grids of " + s.name() + " are done";
        } else if (kind == "grids") {
            const auto s = jb::RunSpec::from_dict(spec);
            if (s.plan_only || !here(s.data_root)) return {};
            root = shown(s.sim, s.data_root, s.snapshots, s.estimator() == "ps" ? s.output_prefix : "output", s.estimator());
            what = (s.is_stack() ? "Slice stacks of " : "Grids of ") + s.sim + " " + jb::snaps_text(s.snapshots) + " are done";
        } else if (kind == "pipeline") {
            const auto s = jb::PipelineSpec::from_dict(spec);
            if (s.plan_only || !here(s.data_root)) return {};
            for (const auto& sim : s.sims) {
                std::vector<int64_t> snaps = s.snapshots;
                if (snaps.empty())
                    for (const auto& of : jb::snapshots(jb::sim_dir(sim, s.data_root), {}, "", "ps")) snaps.push_back(of.n);
                if (root.empty()) root = shown(sim, s.data_root, snaps, s.output_prefix, "ps");
                what += (what.empty() ? "Grids of " : ", ") + sim;
            }
            what += (s.snapshots.empty() ? "" : " " + jb::snaps_text(s.snapshots)) + " are done";
        }
        std::error_code ec;
        if (root.empty() || (kind == "custom" && !std::filesystem::is_regular_file(root + ".a_den", ec) && !std::filesystem::is_regular_file(root + ".den", ec))) return {};
        return say(what, {"Open in Explore", [this, root] { explore_output(root); }});
    }
    // a job is done: what to do with it, under the run panel's buttons (what it has made is looked up in a thread)
    void offer_next(const json::object& spec, const std::string& kind) {
        const Now now{tabs_->data_root_text(), tabs_->spec.sim, tabs_->spec.snapshots};
        tabs_->looks().ask("offer", [this, spec, kind, now] {
            return [this, offer = offer_of(spec, kind, now)] {
                if (!offer.text.isEmpty() && !panel_->running()) panel_->show_next(offer.text, offer.steps);
            };
        });
    }
    Offer offer_of(const json::object& spec, const std::string& kind, const Now& now) {
        namespace sj = lamina::simjobs;
        if (!sj::sim_kind(kind)) return offer_grids(spec, kind, now);
        using Steps = RunPanel::Buttons;
        const auto job = sj::from_dict(kind, spec);
        const std::string folder = job->run_folder();
        const QString name = QString::fromStdString(std::filesystem::path(folder).filename().generic_string()).toHtmlEscaped();
        if (kind == "quijote") {
            const auto& q = static_cast<const sj::QuijoteSettings&>(*job);
            if (lamina::runlog::expand_user(q.data_root) != lamina::runlog::expand_user(now.root))      // (the Grids tab has only this one's)
                return Offer{"<b>" + name + " is set up</b> in " + QString::fromStdString(q.data_root).toHtmlEscaped() + ", which is no longer the data folder", Steps{}};
            return Offer{"<b>" + name + " is set up</b>", Steps{{"Use on the Grids tab", [this, sim = q.sim()] { tabs_->use_simulation(sim); }}}};
        }
        const auto* twin = kind == "twin" ? static_cast<const sj::TwinSettings*>(job.get()) : nullptr;
        if (twin && twin->set())
            return Offer{"<b>" + name + " is done</b>",
                                     Steps{{"Open on the Plots tab", [this, set = twin->figures_folder()] { tabs_->use_box_set(set); }}}};
        const auto snaps = sj::run_snapshots(folder);
        if (snaps.empty() || (twin && twin->ics_only)) return {};
        Steps steps;
        if (twin) {
            const std::string last = snaps.back();
            steps = {{"Use on the Grids tab", [this, last] { tabs_->use_twin_snapshot(last, lamina::runs::grids_folder_of(last)); }},
                     {"Zoom in on a cluster…", [this, folder] { run_zoom(folder); }}};
        } else {
            steps = {{"Use on the Grids tab", [this, folder] { tabs_->use_zoom(folder); }}};
        }
        return {"<b>" + name + " is done</b>: " + QString::number(snaps.size()) + (snaps.size() == 1 ? " snapshot" : " snapshots") +
                              (twin ? "" : ", its figures in the Figures tab"),
                steps};
    }

public:
    // File > Export commands…: its window for a job
    std::unique_ptr<lamina::app::ExportDialog> export_dialog(QSettings* settings, const lamina::app::ShownJob& job, const lamina::app::JobNeeds& needs,
                                                             const std::optional<lamina::times::Expected>& cpu) {
        std::string note = "Set the paths in the script";
        if (cpu) note += ". Earlier runs on the CPU: " + lamina::times::about(*cpu, "\u2248 ") + " per snapshot";
        return std::make_unique<lamina::app::ExportDialog>(job.script_kind(), job.script_name(), needs, QString::fromStdString(note),
                                                           settings, this);
    }
    // the first launch: the setup, unless this is a working installation (jobs remembered, data folder there, the
    // programs built), which it would only interrupt
    bool first_run() const {
        if (!settings_ || settings_->value("setup_done").isValid()) return false;
        const bool working = settings_->contains("spec") && lamina::jobs::root_ok(tabs_->data_root_text()) &&
                             lamina::jobs::binary_built("ps");
        return !working;
    }
    // the demo (jobs::demo_spec): generate, run, then Explore opens it
    void start_demo() {
        tabs_->looks().ask("demo", [this, root = tabs_->data_root_text()] {
            return [this, demo = lamina::jobs::demo_spec(lamina::jobs::own_files_folder(root) + "/demo")] { start_demo(demo); };
        });
    }
    void start_demo(const lamina::jobs::CustomSpec& demo) {
        tabs_->load_demo(demo);
        if (panel_->running() || starting_) return say("Demo set up: run it after this job");
        const std::string root = demo.output_root();
        after_job_ = [this, root] { explore_output(root); };
        run_current(false, false, [this](const std::string& why) {
            if (why.empty()) return;
            after_job_ = nullptr;
            panel_->show_failure("<b>The demo did not start:</b> " + QString::fromStdString(why).toHtmlEscaped());
        });
    }

    // The active tab's job as it stands at a click: its settings are those of that moment, whatever is typed or shown while
    // the disk is asked. 'look' runs in the thread, once the answers that were asked for before are in, and gets the job and its
    // settings as a run or the queue takes them; 'none' gets why there is none to look at (on the window's thread)
    using Shown = lamina::app::ShownJob;
    using ShownPtr = std::shared_ptr<const Shown>;
    using LookAt = std::function<lamina::app::Looks::Then(const ShownPtr&, const lamina::jobqueue::Built&)>;
    using None = std::function<void(const Shown&, const std::string& why)>;
    void look_at(const ShownPtr& taken, const LookAt& look, const None& none) {
        tabs_->when_known([this, taken, look, none] {
            const auto known = std::make_shared<Shown>(*taken);
            tabs_->as_of_now(*known);
            tabs_->looks().ask("", [known, look, none]() -> lamina::app::Looks::Then {
                const auto job = std::make_shared<Shown>(*known);      // (it keeps what it counts)
                std::string why = "cannot read the disk";
                try {
                    if (!job->take_own_file()) why = "cannot read " + job->custom.input_file;
                    else if (const auto b = job->built()) return look(job, *b);
                    else why = "cannot use these settings";
                } catch (const std::exception&) {
                }
                return [none, job, why] { none(*job, why); };
            });
        });
    }

    void copy_commands() {
        if (tabs_->current_tab() == lamina::app::EXPLORE) return;
        look_at(std::make_shared<const Shown>(tabs_->take()), [this](const ShownPtr&, const lamina::jobqueue::Built& b) {
            return [this, steps = b.steps()] {
                if (steps.empty()) return say("Not copied: nothing to run");
                QApplication::clipboard()->setText(QString::fromStdString(lamina::jobs::script_text(steps)));
                say("Copied " + std::to_string(steps.size()) + " command" + (steps.size() != 1 ? "s" : ""));
            };
        }, [this](const Shown&, const std::string& why) { say("Not copied: " + why); });
    }

    // Export commands...: the active job as a bash script, or a SLURM batch job (e.g. for Hábrók)
    void export_job() {
        if (tabs_->current_tab() == lamina::app::EXPLORE) return;
        look_at(std::make_shared<const Shown>(tabs_->take()), [this](const ShownPtr& job, const lamina::jobqueue::Built& b) {
            return [this, job, b, steps = b.steps(), needs = job->needs(), cpu = job->cpu_time()] {
                if (steps.empty()) return say("Not exported: nothing to run");
                export_job(*job, b, steps, needs, cpu);
            };
        }, [this](const Shown&, const std::string& why) { say("Not exported: " + why); });
    }

private:
    void say(const std::string& text) { statusBar()->showMessage(QString::fromStdString(text), 8000); }
    void export_job(const Shown& job, const lamina::jobqueue::Built& b, const std::vector<lamina::jobs::Step>& steps,
                    const lamina::app::JobNeeds& needs, const std::optional<lamina::times::Expected>& cpu) {
        auto dlg = export_dialog(settings_, job, needs, cpu);
        if (dlg->exec() != QDialog::Accepted) return;
        const auto slurm = dlg->slurm();
        const QString dflt = QDir(script_folder_->get()).filePath(slurm ? "lamina-job.slurm" : "lamina-job.sh");
        const QString path = QFileDialog::getSaveFileName(this, "Save the script", dflt);
        if (path.isEmpty()) return;
        script_folder_->set(QFileInfo(path).path());
        const std::string now = QDateTime::currentDateTime().toString("yyyy-MM-dd HH:mm").toStdString();
        const std::string text = lamina::jobs::export_script(steps, b.summary(), slurm ? &*slurm : nullptr, now);
        QFile out(path);
        if (!out.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
            statusBar()->showMessage("Cannot write " + path, 8000);
            return;
        }
        out.write(QByteArray::fromStdString(text));
        out.close();
        out.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner |
                           QFileDevice::ReadGroup | QFileDevice::ExeGroup | QFileDevice::ReadOther |
                           QFileDevice::ExeOther);
        statusBar()->showMessage("Saved " + path, 8000);
    }

    void build_view_menu() {
        QMenu* view = menuBar()->addMenu("View");
        auto* cmds = view->addAction("Show commands");
        cmds->setCheckable(true);
        cmds->setShortcut(QKeySequence("Ctrl+Shift+C"));
        const bool shown = settings_ && settings_->value("show_commands").toString() == "true";
        cmds->setChecked(shown);
        panel_->command_box()->setVisible(shown);
        QObject::connect(cmds, &QAction::toggled, this, [this](bool on) {
            panel_->command_box()->setVisible(on);
            if (settings_) settings_->setValue("show_commands", on ? "true" : "false");
            tabs_->refresh();
        });
        panel_->on_show_commands = [cmds](bool on) { cmds->setChecked(on); };
    }
    // the Explore tab (app.py _build_explore): its controls in the tab, its map in place of the run panel, and its
    // arrow keys: left / right step through the slices (shift: 10 at a time), up / down through the fields (the Explore
    // menu), wherever the focus is but in a number field or a table (those keep up / down; a text field takes left / right itself)
    void build_explore(bool test) {
        explore_view_ = new lamina::app::ExploreView;
        explore_ = new lamina::app::ExploreControls(explore_view_, [this] { return root(); }, [this] { return dirs(); },
                                                    test ? nullptr : settings_);
        explore_->status = runs_->on_message;
        explore_->on_all_runs = [this] { open_runs(); };
        explore_->queue_job = [this](const std::string& kind, const json::object& spec) { queue_job(kind, spec); };
        explore_->run_again = [this](const std::string& at, const std::vector<std::string>& more) { return run_again(at, more); };
        tabs_->explore_slice = [this] { return explore_->shown_slice(); };
        tabs_->set_explore(explore_);
        tabs_->on_tab_view = [this](int tab) { explore_tab_view(tab); };
        tabs_->on_root_changed = [this] {
            if (explore_->has_outputs() || explore_->listing()) explore_->refresh_outputs();      // (it lists this root's outputs)
            runs_->root_changed();
            if (figures_->isVisible()) figures_->reload();
            if (runs_window_) runs_window_->table()->root_changed();
            for (auto* w : windows()) w->set_data_root(tabs_->data_root_text());
        };
        for (const auto& [keys, delta] : {std::pair<const char*, int>{"Shift+Left", -10}, {"Shift+Right", 10}}) {
            auto* sc = new QShortcut(QKeySequence(keys), this);
            sc->setEnabled(false);
            connect(sc, &QShortcut::activated, this, [this, d = delta] { explore_->step_slice(d); });
            far_keys_.push_back(sc);
        }
        focus_conn_ = connect(qApp, &QApplication::focusChanged, this, [this] { explore_keys(-1); });
    }
    void explore_tab_view(int tab) {
        if (!right_) return;
        right_->setCurrentWidget(tab == lamina::app::EXPLORE ? static_cast<QWidget*>(explore_view_) : panel_);
        explore_keys(tab);
        if (tab == lamina::app::EXPLORE && !explore_->has_outputs() && !explore_->listing()) {
            if (when_drawn_) return;                  // (start_up lists them)
            // the first time: the output, field, slice and range of last time (app.py _explore_saved)
            json::object saved;
            if (settings_ && !explore_seen_) {
                try {
                    const json::value v = lamina::parse_json(settings_->value("explore", "{}").toString().toStdString());
                    if (v.is_object()) saved = v.as_object();
                } catch (const std::exception&) {
                }
            }
            explore_seen_ = true;
            explore_->open_state(saved);
        }
    }
    void explore_keys(int tab) {
        if (!tabs_) return;
        const bool on = (tab < 0 ? tabs_->current_tab() : tab) == lamina::app::EXPLORE;
        for (auto* sc : far_keys_) sc->setEnabled(on);
        for (auto* a : slice_keys_) a->setEnabled(on);
        QWidget* f = QApplication::focusWidget();
        const bool own = f && (qobject_cast<QAbstractSpinBox*>(f) || qobject_cast<QAbstractItemView*>(f) ||
                               (f->parentWidget() && qobject_cast<QAbstractSpinBox*>(f->parentWidget())));
        for (auto* a : field_keys_) a->setEnabled(on && !own);
    }
    // that output on the Explore tab
    void explore_output(const std::string& root) {
        tabs_->set_current_tab(lamina::app::EXPLORE);
        explore_->open_output(root);
    }
    RunsTab* make_runs() {
        auto* t = new RunsTab([this] { return root(); }, [this] { return dirs(); },
                              [this] { return explore_ ? explore_->opened() : std::vector<std::string>{}; });
        t->on_message = [this](const std::string& m) { statusBar()->showMessage(QString::fromStdString(m), 8000); };
        t->on_load_settings = [this](const lamina::runlog::RunRecord& r) { tabs_->load_run_settings(r); };
        t->queue_job = [this](const std::string& kind, const json::object& spec) { queue_job(kind, spec); };
        t->on_explore = [this](const std::string& root) { explore_output(root); };
        // (Explore drops the outputs whose grids have left the disk, e.g. of a trashed run)
        t->on_rescanned = [this] {
            if (explore_) explore_->refresh_if_vanished();
        };
        return t;
    }

    std::string root() const { return tabs_->spec.data_root; }
    // the custom-snapshot output folders, there or not: --dir, the remembered ones and the Custom tab's
    std::vector<std::string> dirs() const {
        std::vector<std::string> d = opts_.dirs;
        std::vector<std::string> mine = tabs_->custom_dirs;
        const std::string& od = tabs_->custom.output_dir;
        const std::string cur = od.empty() ? "" : lamina::py_path(lamina::runlog::expand_user(od));
        if (!cur.empty() && std::find(mine.begin(), mine.end(), cur) == mine.end()) mine.push_back(cur);
        const std::string top = lamina::py_path(lamina::runlog::expand_user(root()));
        // (what was written there without a data folder)
        for (const std::string& home : {lamina::runs::home_folder(), std::string("~/DTFE-output")})
            if (const std::string all = lamina::py_path(lamina::runlog::expand_user(home));
                all != top && std::find(mine.begin(), mine.end(), all) == mine.end())
                mine.push_back(all);
        for (const auto& c : mine)
            if (std::find(d.begin(), d.end(), c) == d.end()) d.push_back(c);
        return d;
    }
    // a custom-snapshot job starts (or, final, has finished): remember its folder, and keep its settings beside the
    // outputs ('<name>.gui.json'): Explore reads the snapshot from them, Load settings the job
    void register_custom_output(bool final) {
        lamina::jobs::CustomSpec spec;
        try {
            spec = lamina::jobs::CustomSpec::from_dict(panel_->last_job().spec);
        } catch (const std::exception&) {
            return;
        }
        namespace fs = std::filesystem;
        const std::string root = spec.output_root();
        const std::string dir = fs::path(root).parent_path().generic_string();
        auto& cd = tabs_->custom_dirs;
        const std::string top = lamina::py_path(lamina::runlog::expand_user(this->root()));     // (searched as it is)
        if (std::find(cd.begin(), cd.end(), dir) == cd.end() && (top.empty() || dir.rfind(lamina_in(top, ""), 0) != 0)) {
            cd.push_back(dir);
            save_jobs();
        }
        const std::string side = root + ".gui.json";
        std::error_code ec;
        if (!final && (fs::is_regular_file(side, ec) || fs::is_regular_file(root + ".a_den", ec) ||
                       fs::is_regular_file(root + ".den", ec)))
            return;                                 // grids already there: the finish describes them
        const std::string tmp = side + ".tmp";
        std::string why;
        fs::create_directories(dir, ec);
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            out << lamina::py_json_dumps(spec.settings_sidecar(), 1);
            if (!out) why = std::strerror(errno);
        }
        if (why.empty()) {
            fs::rename(tmp, side, ec);              // never a truncated sidecar
            if (ec) why = ec.message();
        }
        if (!why.empty())
            panel_->log()->appendPlainText(QString::fromStdString("!! cannot write " + side + ": " + why));
    }
    // the five jobs as the last session left them (remembered), else fresh; --root sets the data root of each
    void restore_jobs() {
        auto get = [&](const char* k) -> std::optional<json::object> {
            if (!settings_) return std::nullopt;
            try {
                const json::value v = lamina::parse_json(settings_->value(k, "").toString().toStdString());
                if (v.is_object()) return v.as_object();
            } catch (const std::exception&) {
            }
            return std::nullopt;
        };
        namespace jb = lamina::jobs;
        if (settings_) tabs_->sim = settings_->value("sim").toString().toStdString();    // (an older version's: that of its jobs)
        if (auto d = get("spec")) tabs_->spec = jb::RunSpec::from_dict(*d);
        if (auto d = get("pipeline"))
            if (tabs_->load_pipeline(*d)) tabs_->spec.keep_tess = false;       // (it was on unless switched off)
        if (auto d = get("plots")) {
            // (older versions' box stopped at 1,000,000 shape particles and saved that for the default)
            if (!settings_->contains(kPlotsVersion))
                if (json::value* opts = d->if_contains("options"); opts && opts->is_object())
                    if (json::value* h = opts->as_object().if_contains("halotrack"); h && h->is_object())
                        if (const json::value* n = h->as_object().if_contains("max_particles"); n && *n == 1000000)
                            h->as_object().erase("max_particles");
            tabs_->plots = jb::PlotSpec::from_dict(*d);
        }
        if (auto d = get("data")) tabs_->data = jb::DataSpec::from_dict(*d);
        if (auto d = get("custom")) tabs_->custom = jb::CustomSpec::from_dict(*d);
        for (jb::JobSpec* s : std::initializer_list<jb::JobSpec*>{&tabs_->spec, &tabs_->custom}) s->start_over = false;    // (for one run only)
        tabs_->spec.plan_only = tabs_->plots.redraw = false;
        if (auto d = get("presets")) tabs_->user_presets = *d;
        if (settings_) tabs_->grids_quality = settings_->value("grids_quality").toString().toStdString();
        if (settings_) {
            try {
                const json::value v = lamina::parse_json(settings_->value("custom_dirs", "[]").toString().toStdString());
                if (v.is_array())
                    for (const auto& x : v.as_array())
                        if (x.is_string()) tabs_->custom_dirs.emplace_back(x.as_string());
            } catch (const std::exception&) {
            }
        }
        std::string root = opts_.root_given ? opts_.root : "";
        if (root.empty() && settings_ && !get("spec")) root = settings_->value("data_root").toString().toStdString();
        if (!root.empty()) {
            tabs_->spec.data_root = tabs_->pipe.data_root = tabs_->plots.data_root = tabs_->data.data_root = root;
        }
    }
    void save_jobs() {
        if (!settings_) return;
        namespace jb = lamina::jobs;
        auto put = [&](const char* k, const json::object& d) {
            settings_->setValue(k, QString::fromStdString(lamina::py_json_dumps(d)));
        };
        settings_->setValue("sim", QString::fromStdString(tabs_->sim));
        // (what is for one run only is not remembered)
        jb::RunSpec spec = tabs_->spec;
        jb::PipelineSpec pipe = tabs_->pipe;
        jb::CustomSpec custom = tabs_->custom;
        jb::PlotSpec plots = tabs_->plots;
        plots.redraw = false;
        spec.start_over = spec.plan_only = pipe.start_over = pipe.plan_only = custom.start_over = false;
        put("spec", spec.to_dict());
        put("pipeline", pipe.to_dict());
        put("plots", plots.to_dict());
        settings_->setValue(kPlotsVersion, 2);
        put("data", tabs_->data.to_dict());
        put("custom", custom.to_dict());
        put("presets", tabs_->user_presets);
        settings_->setValue("grids_quality", QString::fromStdString(tabs_->grids_quality));
        json::array cd;
        for (const auto& d : tabs_->custom_dirs) cd.emplace_back(d);
        settings_->setValue("custom_dirs", QString::fromStdString(lamina::py_json_dumps(cd)));
        settings_->setValue("tab_name", lamina::app::kTabNames[tabs_->current_tab()]);
    }
    // Run / Add to queue: the active tab's job, as its settings stand at the click. What it would do is worked out once
    // more, in a thread; then 'said' gets why it did not start, else ''. dry: it only says what it would do
    using Said = std::function<void(const std::string&)>;
    void run_current(bool queue, bool dry = false, Said said = {}) {
        if (!said) said = [this, queue](const std::string& why) {
            if (!why.empty()) say((queue ? "Not added to the queue: " : "Not started: ") + why);
        };
        if (tabs_->current_tab() == lamina::app::EXPLORE || (dry && !tabs_->can_dry_run(queue)) || (!queue && starting_)) return;
        if (!queue && panel_->running()) return said("a job is running");
        const auto taken = std::make_shared<const Shown>(tabs_->take(dry));
        if (!dry) tabs_->job_taken(*taken);
        starting_ = starting_ || !queue;
        const auto done = [this, queue, dry, said](const Shown& job, const std::string& why) {
            if (!queue) starting_ = false;
            if (!why.empty() && !dry) tabs_->job_left(job);
            tabs_->refresh();
            said(why);
        };
        look_at(taken, [this, queue, done](const ShownPtr& job, const lamina::jobqueue::Built& b) -> lamina::app::Looks::Then {
            for (const auto& p : job->steps().second)
                if (queue ? lamina::jobs::stops_queue(p) : lamina::jobs::stops(p)) return [done, job, why = p.second] { done(*job, why); };
            const auto ready = std::make_shared<const JobToRun>(queue ? JobToRun{} : RunPanel::job_to_run(b));
            return [this, queue, done, job, b, ready] {
                if (queue) panel_->enqueue(b);
                else if (panel_->running()) return done(*job, "a job is running");
                else if (!panel_->start(*ready)) return done(*job, "nothing to run");
                done(*job, "");
            };
        }, done);
        if (!lamina::app::Looks::at_once) tabs_->refresh();      // (the buttons go grey until the disk has answered: no second click)
    }
    // a job that no tab's settings make: Explore's column copy, the files a run lacks
    void queue_job(const std::string& kind, const json::object& spec) {
        try {
            const auto b = lamina::jobqueue::Built::of(kind, spec);
            panel_->enqueue(b);
            runs_->on_message((panel_->queue_paused() ? "Added to the queue, which is paused: " : "Added to the queue: ") + b.summary());
        } catch (const std::exception& e) {
            runs_->on_message(std::string("Could not queue it: ") + e.what());
        }
    }
    // the run behind an output again, with more fields: Explore's "Missing…". It replaces that output's grids, so it asks
    bool run_again(const std::string& at, const std::vector<std::string>& more) {
        std::string why = "no log of its run";
        const std::filesystem::path dir = std::filesystem::path(at).parent_path();
        const bool snapdir = dir.filename().string().rfind("snapdir_", 0) == 0;
        for (const auto& rec : lamina::runlog::scan_runs("", {(snapdir ? dir.parent_path() : dir).generic_string()})) {       // (in the data folder or not)
            if (lamina::runlog::output_root(rec) != at) continue;
            try {
                const auto b = tabs_->run_again(rec, more, why);
                if (!b) break;
                double bytes = 0;
                std::error_code ec;
                for (const std::string& f : rec.outputs)
                    if (const auto n = std::filesystem::file_size(f, ec); !ec) bytes += double(n);
                const std::string side = std::to_string(rec.grid().value_or(0));
                if (!tabs_->ask("Run again", QString::fromStdString("Replace the " + side + "³ grids of " + (rec.sim.empty() ? "" : rec.sim + " ") +
                                                                    (rec.snap ? "snapshot " + std::to_string(*rec.snap) + " " : "") + "(" + rec.prefix + ", " + gb::disk(bytes) + ")?\n\n" +
                                                                    "They stay until the new ones are done." +
                                                                    (rec.wall_seconds && !rec.shortened ? " The last run took " + lamina::times::duration(*rec.wall_seconds) + "." : "")),
                                "Replace"))
                    return false;
                queue_job(b->kind(), b->to_dict());
                return true;
            } catch (const std::exception& e) {
                why = e.what();
            }
            break;
        }
        runs_->on_message("Could not queue the run again: " + why);
        return false;
    }
    // the queue as the last session left it (a job running then is 'stopped')
    void restore_queue() {
        json::value q, opts;
        try {
            q = lamina::parse_json(settings_->value("queue", "[]").toString().toStdString());
            opts = lamina::parse_json(settings_->value("queue_options", "{}").toString().toStdString());
        } catch (const std::exception&) {
            return;
        }
        auto flag = [&](const char* k) {
            const json::value* v = opts.is_object() ? opts.as_object().if_contains(k) : nullptr;
            return v && v->is_bool() ? v->as_bool() : true;
        };
        panel_->set_queue(lamina::jobqueue::restore(q), flag("stop_on_fail"), flag("wait"), flag("notify"));
    }

protected:
    void paintEvent(QPaintEvent* e) override {
        QMainWindow::paintEvent(e);
        if (when_drawn_) QTimer::singleShot(0, this, [this] {
            if (const auto then = std::exchange(when_drawn_, {})) then();
        });
    }
    // a running job is stopped first, after a yes; then Explore's state for the next session (app.py closeEvent), when
    // Explore was shown in this one
    void closeEvent(QCloseEvent* e) override {
        if (panel_->running() && !stop_and_quit()) return e->ignore();
        panel_->stop_now();
        if (settings_) settings_->setValue("window", saveGeometry());
        if (settings_ && explore_ && explore_seen_)
            settings_->setValue("explore", QString::fromStdString(lamina::py_json_dumps(explore_->state())));
        QMainWindow::closeEvent(e);
    }

private:
    static constexpr const char* kPlotsVersion = "plots_version";
    bool explore_seen_ = false;
    Options opts_;
    bool test_;
    std::function<void()> when_drawn_;               // to be done once the window has been drawn for the first time
    QSettings* settings_;
    TwinDialog* twin_window_ = nullptr;
    ZoomDialog* zoom_window_ = nullptr;
    lamina::app::QuijoteDialog* quijote_window_ = nullptr;
    RunPanel* panel_;
    JobTabs* tabs_;
    lamina::app::ExploreView* explore_view_ = nullptr;
    lamina::app::ExploreControls* explore_ = nullptr;
    QStackedWidget* right_ = nullptr;
    std::function<void()> after_job_;
    std::unique_ptr<lamina::app::LastFolder> script_folder_;      // of Export commands
    QMetaObject::Connection focus_conn_;
    std::vector<QShortcut*> far_keys_;
    std::vector<QAction*> slice_keys_, field_keys_;
    QAction *export_action_ = nullptr, *copy_action_ = nullptr, *find_action_ = nullptr, *copy_log_action_ = nullptr, *dry_actions_[2] = {nullptr, nullptr};
    QTabWidget* results_;
    RunsTab* runs_;
    lamina::app::RunsWindow* runs_window_ = nullptr;
    RunningTab* running_;
    QLabel* mem_strip_;
    lamina::app::JobStrip* job_strip_;
    FiguresTab* figures_ = nullptr;
    lamina::app::HelpWindow* help_ = nullptr;
    double job_start_ = 0;
    bool was_running_ = false;
    bool starting_ = false;               // Run was clicked, and what it will do is being looked up
    bool capped_ = false;                 // Explore's caches capped for the job running (job_memory)
#ifdef __APPLE__
    dispatch_source_t pressure_ = nullptr;   // macOS's memory-pressure events (memory_short), on the main queue
#endif
};

int dump_runs(MainWindow& w, bool voids) {
    RunsTab* t = w.runs();
    t->void_status = false;
    t->reload_now();
    if (voids) {
        // each void candidate's catalogue state (lamina voids --status), then the Voids cells
        t->void_status_now();
        for (const auto& [path, st] : t->void_states())
            std::cout << "voids\t" << path << "\t" << st.first << "\t" << st.second << "\n";
    }
    QTableWidget* tab = t->table();
    for (int r = 0; r < tab->rowCount(); r++) {
        std::string line;
        bool first = true;
        for (int c = 0; c < tab->columnCount(); c++) {
            if (c == lamina::app::C_VOIDS && !voids) continue;     // (the launcher's own cache: not compared)
            line += (first ? "" : "\t") + (tab->item(r, c) ? tab->item(r, c)->text().toStdString() : "");
            first = false;
        }
        std::cout << "row\t" << line << "\n";
        tab->selectRow(r);
        std::cout << "detail\t" << t->detail()->toPlainText().toStdString() << "\n\x1e\n";
    }
    std::cout.flush();
    return 0;
}

int dump_running(MainWindow& w) {
    RunningTab* t = w.running();
    t->poll_now();
    QTableWidget* tab = t->table();
    for (int r = 0; r < tab->rowCount(); r++) {
        std::string line = t->entries()[size_t(r)].output;
        for (int c = 0; c < tab->columnCount(); c++)
            line += "\t" + (tab->item(r, c) ? tab->item(r, c)->text().toStdString() : "");
        std::cout << "row\t" << line << "\n";
    }
    std::cout << "note\t" << t->note()->text().toStdString() << "\n";
    std::cout << "memory\t" << w.mem_strip()->text().toStdString() << std::endl;
    return 0;
}

json::object panel_texts(RunPanel* p);

std::string str_of(const json::object& o, const char* k) {
    const json::value* v = o.if_contains(k);
    return v && v->is_string() ? std::string(v->as_string()) : std::string();
}

// the action of the menu bar with this shortcut, as its keys find it: only while it is enabled
QAction* action_of(MainWindow& w, const QKeySequence& keys) {
    for (QAction* m : w.menuBar()->actions())
        for (QAction* a : m->menu()->actions())
            if (!a->isSeparator() && a->shortcut() == keys && a->isEnabled()) return a;
    return nullptr;
}

// those keys pressed in the main window; false when nothing takes them
bool press_keys(MainWindow& w, const QKeySequence& keys) {
    for (QShortcut* sc : w.findChildren<QShortcut*>())
        if (sc->key() == keys && sc->isEnabled()) {
            emit sc->activated();
            return true;
        }
    QAction* a = action_of(w, keys);
    if (a) a->trigger();
    return a != nullptr;
}

json::object strip_texts(MainWindow& w) {
    const auto* s = w.job_strip();
    return {{"shown", s->isVisible()}, {"name", s->name()->full_text().toStdString()}, {"time", s->time()->text().toStdString()},
            {"bar", json::array{s->bar()->minimum(), s->bar()->maximum(), s->bar()->value()}}, {"stop", s->stop_button()->isEnabled()}};
}

// --run-steps: one job through the run panel, its texts printed when it ends (tests/py_lamina_jobrun_test.py). More of
// the file: "tab", the tab shown while it runs; "stop_by", the Stop pressed at "stop_when": "strip" (the status bar's),
// "menu" (its keys) or "close": the window closed, the question answered no, then yes; "grab": FILE.png, a
// picture then (or at the end); "problems", so many presses of the log's '!'; "demo", the demo asked for first
int run_steps(MainWindow& w, const std::string& path) {
    std::ifstream in(path);
    const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    json::object spec;
    try {
        spec = lamina::parse_json(text).as_object();
    } catch (const std::exception& e) {
        std::cerr << "lamina-app: " << path << ": " << e.what() << std::endl;
        return 2;
    }
    lamina::app::JobToRun job;
    for (const auto& sv : spec["steps"].as_array()) {
        const json::object& so = sv.as_object();
        lamina::jobs::Step st;
        st.label = str_of(so, "label");
        for (const auto& a : so.at("argv").as_array()) st.argv.emplace_back(a.as_string());
        if (const auto* e = so.if_contains("env"))
            for (const auto& kv : e->as_object()) st.env.set(std::string(kv.key()), std::string(kv.value().as_string()));
        st.tee = str_of(so, "tee");
        st.after = str_of(so, "after");
        job.steps.push_back(std::move(st));
    }
    job.grids_sim = str_of(spec, "grids_sim");
    if (const auto* v = spec.if_contains("total_snaps")) job.total_snaps = v->to_number<int64_t>();
    if (const auto* v = spec.if_contains("total_known")) job.total_known = v->as_bool();
    const QString stop_when = QString::fromStdString(str_of(spec, "stop_when"));
    job.title = str_of(spec, "title");
    const std::string stop_by = str_of(spec, "stop_by");
    json::object more;
    RunPanel* p = w.panel();
    if (const auto* v = spec.if_contains("tab")) {
        w.show();
        w.job_tabs()->set_current_tab(v->to_number<int>());
    }
    if (spec.contains("demo")) {
        w.start_demo();
        more["demo"] = json::object{{"running", p->running()}, {"banner", p->failure_text().toStdString()}};
    }
    p->on_finished = [end = p->on_finished, all = spec.contains("demo")](const lamina::jobrun::Finish& f) {
        if (all) end(f);
        QTimer::singleShot(0, [] { QApplication::exit(0); });
    };
    // "figures": a filter; the Figures list each time it changes while the job runs, its row 1 chosen once there are three
    QTimer watch;
    json::array drawn;
    if (spec.contains("figures")) {
        FiguresTab* f = w.figures();
        f->look_every(150);
        p->results()->setCurrentWidget(f);
        QObject::connect(&watch, &QTimer::timeout, [&, f] {
            if (p->results()->currentWidget() != f) return p->results()->setCurrentWidget(f);
            json::array names, chosen;
            for (int i = 0; i < f->list()->count(); i++) names.push_back(json::value(f->list()->item(i)->text().toStdString()));
            for (const auto* it : f->list()->selectedItems()) chosen.push_back(json::value(it->text().toStdString()));
            const auto* top = f->list()->itemAt(1, 1);
            json::object now{{"names", names}, {"chosen", chosen}, {"top", top ? top->text().toStdString() : ""}, {"running", p->running()}};
            if (drawn.empty() || drawn.back() != json::value(now)) drawn.push_back(now);
            if (names.size() == 3 && f->list()->currentRow() != 1) {
                f->list()->setCurrentRow(1);
                f->list()->item(2)->setSelected(true);
                f->list()->setFixedHeight(40);                  // (so that it scrolls)
                QApplication::processEvents();
                f->list()->scrollToItem(f->list()->item(2), QAbstractItemView::PositionAtTop);
            }
        });
        watch.start(40);
    }
    QTimer poll;
    json::value then;                                    // (the texts while it still ran)
    if (!stop_when.isEmpty()) {
        QObject::connect(&poll, &QTimer::timeout, [&] {
            if (p->log()->toPlainText().contains(stop_when)) {
                poll.stop();
                if (const auto* v = spec.if_contains("then"); v && v->as_bool()) then = panel_texts(p);
                if (const std::string png = str_of(spec, "grab"); !png.empty()) w.grab().save(QString::fromStdString(png));
                if (stop_by.empty()) return p->stop();
                more["strip"] = strip_texts(w);
                if (stop_by == "strip") {
                    w.job_strip()->stop_button()->click();
                } else if (stop_by == "menu") {
                    if (QAction* a = action_of(w, QKeySequence("Ctrl+."))) a->trigger();
                    else QApplication::exit(3);
                } else {
                    json::array closed;
                    for (const bool yes : {false, true}) {
                        w.stop_and_quit = [yes] { return yes; };
                        w.close();
                        closed.push_back(json::array{!w.isVisible(), p->running()});
                    }
                    more["closed"] = closed;
                }
            }
        });
        poll.start(50);
    }
    if (!p->start(std::move(job))) return 2;
    QApplication::exec();
    watch.stop();
    if (!drawn.empty()) more["figures"] = drawn;
    json::object out = panel_texts(p);
    if (!then.is_null()) out["then"] = then;
    if (const auto* v = spec.if_contains("problems")) {
        json::array seen;
        emit p->status()->linkActivated("problem");
        for (int i = 0; i < v->to_number<int>(); i++) {
            seen.push_back(json::value(p->log()->textCursor().selectedText().toStdString()));
            p->next_problem();
        }
        more["problems"] = seen;
        more["link"] = p->status()->text() != p->status_text();
    }
    if (spec.contains("tab") || spec.contains("demo")) {
        more["after"] = strip_texts(w);
        more["tab"] = w.job_tabs()->current_tab();
    }
    if (const std::string png = str_of(spec, "grab"); !png.empty() && stop_when.isEmpty()) w.grab().save(QString::fromStdString(png));
    for (const auto& kv : more) out[kv.key()] = kv.value();
    std::cout << lamina::py_json_dumps(out) << std::endl;
    return 0;
}

json::object panel_texts(RunPanel* p) {
    QProgressBar* b = p->bar();
    return {{"log", p->log()->toPlainText().toStdString()},
            {"status", p->status_text().toStdString()},
            {"snap_label", p->snap_label()->text().toStdString()},
            {"bar", json::array{b->minimum(), b->maximum(), b->value(), json::value(b->format().toStdString()),
                                json::value(b->text().toStdString())}},
            {"banner", p->failure_text().toStdString()},
            {"last_log_path", p->last_log_path()},
            {"clock", p->clock()->text().toStdString()}};
}

// the Queue tab as shown: each row's text, tooltip and details, the tab's title, the Pause button
json::object queue_texts(RunPanel* p) {
    QListWidget* l = p->queue_list();
    json::array rows;
    const int keep = l->currentRow();
    for (int r = 0; r < l->count(); r++) {
        l->setCurrentRow(r);
        rows.push_back(json::object{{"state", size_t(r) < p->queue().size() ? p->queue()[r]->state : ""},
                                    {"text", l->item(r)->text().toStdString()},
                                    {"tip", l->item(r)->toolTip().toStdString()},
                                    {"color", l->item(r)->foreground().color().name().toStdString()},
                                    {"detail", p->queue_detail()->toPlainText().toStdString()}});
    }
    l->setCurrentRow(keep);
    return {{"rows", rows},
            {"tab", p->results()->tabText(p->results()->indexOf(p->queue_tab())).toStdString()},
            {"button", p->queue_pause_button()->text().toStdString()}};
}

int run_queue(MainWindow& w, const std::string& path) {
    std::ifstream in(path);
    const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    json::object spec;
    try {
        spec = lamina::parse_json(text).as_object();
    } catch (const std::exception& e) {
        std::cerr << "lamina-app: " << path << ": " << e.what() << std::endl;
        return 2;
    }
    auto flag = [&](const char* k, bool dflt) {
        const json::value* v = spec.if_contains(k);
        return v && v->is_bool() ? v->as_bool() : dflt;
    };
    RunPanel* p = w.panel();
    p->on_save_queue = nullptr;           // a test's queue is not the user's
    p->wait_poll_ms = 200;
    p->set_queue(lamina::jobqueue::restore(spec["queue"]), flag("stop_on_fail", true), flag("wait", false),
                 flag("notify", true));
    json::object out{{"before", queue_texts(p)}};
    auto until_idle = [&] {
        QTimer poll;
        int idle = 0;
        QObject::connect(&poll, &QTimer::timeout, [&] {
            idle = (!p->queue_running() && !p->running()) ? idle + 1 : 0;
            if (idle >= 4) QApplication::exit(0);
        });
        poll.start(50);
        QApplication::exec();
    };
    if (flag("start", true)) {
        p->resume_queue();
        until_idle();
    }
    // "do": what a user does, one after the other: {"add": entry}, {"run": entry} (Run), {"press": a button's text}, {"row": n},
    // {"stop": true}, {"idle": true} (until nothing runs); the state, the tab's title and the status after each
    if (const json::value* v = spec.if_contains("do")) {
        json::array done;
        for (const auto& x : v->as_array()) {
            const json::object& a = x.as_object();
            if (const json::value* e = a.if_contains("add")) p->enqueue(lamina::jobqueue::QueuedJob::from_dict(e->as_object()).build());
            if (const json::value* e = a.if_contains("run")) p->start(RunPanel::job_to_run(lamina::jobqueue::QueuedJob::from_dict(e->as_object()).build()));
            if (const json::value* n = a.if_contains("row")) p->queue_list()->setCurrentRow(n->to_number<int>());
            if (const std::string text = str_of(a, "press"); !text.empty())
                for (auto* b : p->findChildren<QPushButton*>())        // (on the Queue tab, or in the red box)
                    if (b->text().toStdString() == text && !b->isHidden()) b->click();
            if (a.contains("stop")) p->stop();
            if (a.contains("idle")) until_idle();
            json::array states;
            for (const auto& j : p->queue()) states.emplace_back(j->state);
            done.push_back(json::object{{"states", states}, {"running", p->running()}, {"status", p->status_text().toStdString()},
                                        {"red", p->failure_text().toStdString()}, {"tab", p->results()->tabText(p->results()->indexOf(p->queue_tab())).toStdString()}});
        }
        out["done"] = done;
    }
    out["after"] = queue_texts(p);
    out["panel"] = panel_texts(p);
    std::cout << lamina::py_json_dumps(out) << std::endl;
    return 0;
}

// --dump-setup: the Setup dialog's widgets on each page asked for ({data_root, pages: [0..3], key: typed on page 2,
// double, two_d}), the build commands and the demo job, as JSON (tests/py_lamina_setup_test.py)
int dump_setup(const std::string& path) {
    std::ifstream in(path);
    const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    json::object req;
    try {
        req = lamina::parse_json(text).as_object();
    } catch (const std::exception& e) {
        std::cerr << "lamina-app: " << path << ": " << e.what() << std::endl;
        return 2;
    }
    auto str = [&](const char* k) {
        const json::value* v = req.if_contains(k);
        return v && v->is_string() ? std::string(v->as_string()) : std::string();
    };
    if (const json::value* v = req.if_contains("first"); v && !v->as_bool()) {
        // the Settings window: {settings: {scratch, tessellation, figures, monofonic, notify}, pages: [0..2], set: {field: text
        // or tick}, press: a button once those are set, grab: PREFIX}
        lamina::app::AppSettings now;
        if (const json::value* s = req.if_contains("settings")) {
            const auto at = [&](const char* k) {
                const json::value* t = s->as_object().if_contains(k);
                return t ? std::string(t->as_string()) : std::string();
            };
            now.folders = {at("scratch"), at("tessellation"), at("figures")};
            now.monofonic = at("monofonic");
            if (const json::value* n = s->as_object().if_contains("notify")) now.notify = n->as_bool();
        }
        SetupDialog dlg(nullptr, str("data_root"), false, now);
        dlg.show();
        if (const json::value* f = req.if_contains("set"))
            for (const auto& [name, value] : f->as_object()) {
                QWidget* w = dlg.findChild<QWidget*>(QString::fromStdString(std::string(name)));
                if (auto* e = qobject_cast<QLineEdit*>(w)) e->setText(QString::fromStdString(std::string(value.as_string())));
                else if (auto* c = qobject_cast<QCheckBox*>(w)) c->setChecked(value.as_bool());
                else return 3;
            }
        json::array pages;
        for (const auto& p : req.contains("pages") ? req["pages"].as_array() : json::array{}) {
            const int page = int(p.to_number<int64_t>());
            dlg.show_page(page);
            if (page == SetupDialog::PROGRAMS) dlg.programs_now();
            while (dlg.counting()) QApplication::processEvents(QEventLoop::AllEvents, 20), QThread::msleep(5);
            QApplication::processEvents();
            pages.push_back(lamina::app::dump_widget(&dlg));
            if (const std::string png = str("grab"); !png.empty())
                dlg.grab().save(QString::fromStdString(png + "-" + std::to_string(page) + ".png"));
        }
        if (const std::string name = str("press"); !name.empty()) {
            dlg.findChild<QPushButton*>(QString::fromStdString(name))->click();
            QElapsedTimer clock;
            clock.start();
            while (dlg.isVisible() && !dlg.findChild<QPushButton*>("next")->isEnabled() && clock.elapsed() < 20000) {
                QApplication::processEvents();
                QThread::msleep(5);
            }
        }
        const auto is = dlg.settings();
        std::cout << lamina::py_json_dumps(json::object{
                         {"pages", pages}, {"open", dlg.isVisible()}, {"ok", dlg.result() == QDialog::Accepted}, {"demo", dlg.run_demo},
                         {"page", dlg.tabs()->currentIndex()}, {"said", dlg.said().toStdString()}, {"data_root", dlg.data_root()},
                         {"settings", {{"scratch", is.folders.scratch}, {"tessellation", is.folders.tessellation}, {"figures", is.folders.figures},
                                       {"monofonic", is.monofonic}, {"notify", is.notify}}}})
                  << std::endl;
        return 0;
    }
    SetupDialog dlg(nullptr, str("data_root"));
    json::array pages;
    if (const json::value* pv = req.if_contains("pages"); pv && pv->is_array()) {
        for (const auto& p : pv->as_array()) {
            const int page = int(p.to_number<int64_t>());
            dlg.go(page - dlg.pages()->currentIndex());
            if (page == 1) dlg.programs_now();
            if (page == 2 && req.contains("key")) {
                for (QLineEdit* e : dlg.pages()->widget(2)->findChildren<QLineEdit*>()) e->setText(QString::fromStdString(str("key")));
                req.erase("key");
            }
            pages.push_back(lamina::app::dump_widget(&dlg));
        }
    }
    // "press": [page, button (its object name), until]: that button pressed once 'until' is in the page's texts after the one before; what the
    // last page then has (Finish, Skip, the words beside them) and whether the window closes; the last one is going on when
    // the dialog goes
    json::array pressed;
    if (const json::value* v = req.if_contains("press")) {
        dlg.show();
        for (const auto& x : v->as_array()) {
            const json::array& a = x.as_array();
            QWidget* page = dlg.pages()->widget(a[0].to_number<int>());
            dlg.go(a[0].to_number<int>() - dlg.pages()->currentIndex());
            if (a[0] == 1) dlg.programs_now();
            if (auto* b = page->findChild<QPushButton*>(QString::fromStdString(std::string(a[1].as_string())))) b->click();
            else return 3;
            auto said = [page, until = QString::fromStdString(std::string(a[2].as_string()))] {
                for (const auto* t : page->findChildren<QPlainTextEdit*>()) if (t->toPlainText().contains(until)) return true;
                for (const auto* t : page->findChildren<QLabel*>()) if (t->text().contains(until)) return true;
                return false;
            };
            QElapsedTimer clock;
            clock.start();
            while (!said() && clock.elapsed() < 20000) {
                QApplication::processEvents();
                QThread::msleep(5);
            }
            dlg.go(3 - dlg.pages()->currentIndex());
            const auto *finish = dlg.findChild<QPushButton*>("next"), *skip = dlg.findChild<QPushButton*>("skip");
            json::array state{finish->isEnabled(), skip->isEnabled()};
            for (const auto* t : dlg.findChildren<QLabel*>(QString(), Qt::FindDirectChildrenOnly)) state.push_back(json::value(t->text().toStdString()));
            dlg.close();
            state.push_back(dlg.isVisible());
            pressed.push_back(state);
            dlg.show();
            if (const std::string png = str("grab"); !png.empty()) dlg.grab().save(QString::fromStdString(png));
        }
    }
    namespace jb = lamina::jobs;
    json::array build;
    for (const auto& [dbl, dim] : std::vector<std::pair<bool, int>>{{false, 3}, {true, 3}, {false, 2}}) {
        json::array c;
        for (const auto& w : jb::build_command(dbl, dim)) c.emplace_back(w);
        build.push_back(c);
    }
    json::array move;
    for (const auto& w : jb::cache_move_command("~/caches")) move.emplace_back(w);
    const auto offer = jb::icloud_cache_offer();
    json::object out{{"pages", pages},
                     {"build", build},
                     {"cache_move", move},
                     {"demo", jb::demo_spec().to_dict()},
                     {"python", jb::analysis_python()},
                     {"offer", offer ? json::value(*offer) : json::value(nullptr)},
                     {"data_root", dlg.data_root()},
                     {"pressed", pressed}};
    std::cout << lamina::py_json_dumps(out) << std::endl;
    return 0;
}

// what a simulation window has: its line, its buttons by name, and the job it hands the run panel or the queue (tests)
json::object window_state(const lamina::app::SimWindow& w) {
    json::object buttons;
    for (const QPushButton* b : w.findChildren<QPushButton*>())
        buttons[b->objectName().toStdString()] = json::object{{"text", b->text().toStdString()}, {"enabled", b->isEnabled()}, {"hidden", b->isHidden()}};
    const auto* line = w.findChild<QLabel*>("line");
    const auto* needs = w.findChild<QLabel*>("needs");
    return {{"title", w.windowTitle().toStdString()}, {"line", line->text().toStdString()}, {"needs", needs->text().toStdString()}, {"buttons", buttons}};
}
json::object job_state(const lamina::jobqueue::Built& b) {
    json::array steps, problems;
    for (const auto& st : b.steps()) steps.push_back(st.to_json());
    for (const auto& [level, text] : b.problems()) problems.push_back(json::array{level, text});
    return {{"kind", b.kind()}, {"steps", steps}, {"spec", b.to_dict()}, {"summary", b.summary()}, {"problems", problems}};
}
// a row of the window set by its object's name, as a user would
void fill(lamina::app::SimWindow& w, const std::string& name, const json::value& v) {
    auto* f = w.findChild<QWidget*>(QString::fromStdString(name));
    const QString text = v.is_string() ? QString::fromStdString(std::string(v.as_string())) : QString();
    if (auto* sb = qobject_cast<QSpinBox*>(f)) sb->setValue(v.to_number<int>());
    else if (auto* c = qobject_cast<QComboBox*>(f)) c->setCurrentIndex(v.is_string() ? c->findData(text) : c->findData(v.to_number<int>()));
    else if (auto* cb = qobject_cast<QCheckBox*>(f)) cb->setChecked(v.as_bool());
    else if (auto* t = qobject_cast<QTableWidget*>(f)) t->selectRow(v.to_number<int>());
    else if (auto* e = qobject_cast<QLineEdit*>(f)) e->setText(text), emit e->textEdited(text);           // (as typed: kept on later changes)
}
// What happens after that, in turn ("later" of the request): rows by their names; "look": the user comes back to the window;
// "ended": a job of the run panel has; "data_root": another data folder; "files": {path: text, or null to remove it}; "click":
// a button; "wait": until lamina has answered. The line after each step goes into 'out'
void later(lamina::app::SimWindow& w, const json::object& req, json::object& out) {
    const json::value* steps = req.if_contains("later");
    json::array lines;
    for (const auto& step : steps ? steps->as_array() : json::array{}) {
        for (const auto& [key, v] : step.as_object()) {
            const std::string k(key);
            if (k == "look") {
                QEvent back(QEvent::WindowActivate);
                QApplication::sendEvent(&w, &back);
            } else if (k == "ended") {
                w.runs_changed();
            } else if (k == "data_root") {
                w.set_data_root(std::string(v.as_string()));
            } else if (k == "files") {
                for (const auto& [path, text] : v.as_object()) {
                    const std::filesystem::path p = std::string(path);
                    if (text.is_null()) std::filesystem::remove_all(p);
                    else std::filesystem::create_directories(p.parent_path()), std::ofstream(p) << std::string(text.as_string());
                }
            } else if (k == "click") {
                if (QPushButton* b = w.button(std::string(v.as_string()).c_str()); b && b->isEnabled() && !b->isHidden()) b->click();
            } else if (k == "wait") {
                w.wait();
            } else if (auto* t = dynamic_cast<TwinDialog*>(&w); t && k == "make") {
                t->choose(std::string(v.as_string()));
            } else {
                fill(w, k, v);
            }
        }
        lines.push_back(json::value(w.findChild<QLabel*>("line")->text().toStdString()));
    }
    if (steps) out["lines"] = lines;
}
// 'busy' and 'going' of the request stand for the run panel's; its Run and Add to queue buttons are pressed with "run" and
// "queue", and the job each one hands over is kept in 'out'
void drive_window(lamina::app::SimWindow& w, const json::object& req, json::object& out) {
    auto flag = [&](const char* k) {
        const json::value* v = req.if_contains(k);
        return v && v->is_bool() && v->as_bool();
    };
    auto press = [&](const char* name) {
        if (QPushButton* b = w.button(name); b && b->isEnabled() && !b->isHidden()) b->click();
    };
    if (const json::value* v = req.if_contains("type"); v && v->is_object())             // typed key by key: {field: text}, \n for Return
        for (const auto& kv : v->as_object()) {
            auto* f = w.findChild<QWidget*>(QString::fromStdString(std::string(kv.key())));
            if (auto* sb = qobject_cast<QAbstractSpinBox*>(f)) sb->selectAll();
            if (auto* e = qobject_cast<QLineEdit*>(f)) e->selectAll();
            for (const QChar c : QString::fromStdString(std::string(kv.value().as_string()))) {
                const int key = c == '\n' ? int(Qt::Key_Return) : int(c.toUpper().unicode());
                for (const auto t : {QEvent::KeyPress, QEvent::KeyRelease}) {
                    QKeyEvent ev(t, key, Qt::NoModifier, c == '\n' ? QString("\r") : QString(c));
                    QApplication::sendEvent(f, &ev);
                }
            }
        }
    w.wait();
    w.refresh();
    if (const json::value* v = req.if_contains("grab"); v && v->is_string()) {
        w.show();
        QApplication::processEvents();
        w.wait();
        QApplication::processEvents();
        json::array cut;                             // the texts and fields that the window is too small for
        for (const QWidget* f : w.findChildren<QWidget*>())
            if (f->isVisible() && !f->objectName().isEmpty() && (qobject_cast<const QLineEdit*>(f) || qobject_cast<const QAbstractSpinBox*>(f) || qobject_cast<const QComboBox*>(f)) &&
                f->height() < f->minimumSizeHint().height() && !f->objectName().startsWith("qt_"))
                cut.push_back(json::value(f->objectName().toStdString()));
        for (const QLabel* l : w.findChildren<QLabel*>())
            if (l->isVisible() && l->wordWrap() && l->height() < l->heightForWidth(l->width())) cut.push_back(json::value(l->objectName().toStdString() + ": " + l->text().toStdString()));
        out["cut"] = cut;
        if (!w.grab().save(QString::fromStdString(std::string(v->as_string())), "PNG")) std::cerr << "lamina-app: cannot write " << v->as_string() << std::endl;
    }
    out["window"] = window_state(w);
    if (flag("run")) press("run");                   // (first: a job that waits in the queue is not run beside it)
    if (flag("queue")) press("queue");
    if (const json::value* v = req.if_contains("press"); v && v->is_string()) press(std::string(v->as_string()).c_str());     // (another button)
    if (flag("queue") || flag("run")) out["after"] = window_state(w);
}
void stand_in_panel(lamina::app::SimWindow& w, const json::object& req, json::object& out) {
    const json::value *busy = req.if_contains("busy"), *going = req.if_contains("going");
    w.busy = [on = busy && busy->is_bool() && busy->as_bool()] { return on; };
    const auto folder = std::make_shared<std::string>();         // (of the job that was queued)
    w.going = [s = going && going->is_string() ? std::string(going->as_string()) : std::string(), folder](const std::string& f) {
        return s.empty() && !f.empty() && f == *folder ? std::string("waiting") : s;
    };
    w.start_job = [&out](const lamina::jobqueue::Built& b) {
        out["job"] = job_state(b);
        return true;
    };
    w.queue_job = [&out, folder](const lamina::jobqueue::Built& b) { out["queued"] = job_state(b), *folder = b.sim()->run_folder(); };
}

std::optional<json::object> read_request(const std::string& path) {
    std::ifstream in(path);
    const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    try {
        return lamina::parse_json(text).as_object();
    } catch (const std::exception& e) {
        std::cerr << "lamina-app: " << path << ": " << e.what() << std::endl;
        return std::nullopt;
    }
}

// --dump-twin with "zoom": the Zoom window (zoom_dialog.cc) filled the same way, its clusters found, what a zoom needs, its
// job and the Grids tab after its Use button (tests/py_lamina_new_methods_app_test.py)
int dump_zoom(MainWindow& w, const json::object& req) {
    auto str = [&](const char* k) {
        const json::value* v = req.if_contains(k);
        return v && v->is_string() ? std::string(v->as_string()) : std::string();
    };
    auto flag = [&](const char* k) {
        const json::value* v = req.if_contains(k);
        return v && v->is_bool() && v->as_bool();
    };
    ZoomDialog dlg(&w, str("data_root"), str("twin"));
    json::object out;
    stand_in_panel(dlg, req, out);
    bool used = false;
    dlg.use_zoom = [&](const std::string& folder) { w.job_tabs()->use_zoom(folder, [&](bool ok) { used = ok; }); };
    int searches = 0, searched = 0;
    dlg.searching = [&](bool on) { searches += on ? 1 : -1, searched += on; };
    dlg.wait();                                      // (the clusters of an earlier search come by themselves)
    if (flag("find")) {
        dlg.find_clusters();
        dlg.wait();
    }
    if (const json::value* v = req.if_contains("row")) fill(dlg, "clusters", *v);
    for (const char* k : {"refine", "redshifts", "folder"})
        if (const json::value* v = req.if_contains(k)) fill(dlg, k, *v);
    if (flag("estimate")) dlg.estimate();
    later(dlg, req, out);
    out["dialog"] = lamina::app::dump_widget(&dlg);
    drive_window(dlg, req, out);
    out["searches"] = searches, out["searched"] = searched;
    json::array rows, twins, heads;
    auto* t = dlg.findChild<QTableWidget*>("clusters");
    for (int k = 0; k < t->columnCount(); ++k) heads.push_back(json::value(t->horizontalHeaderItem(k)->text().toStdString()));
    for (int i = 0; i < t->rowCount(); ++i) {
        json::array row;
        for (int k = 0; k < t->columnCount(); ++k) row.push_back(json::value(t->item(i, k)->text().toStdString()));
        rows.push_back(row);
    }
    auto* tw = dlg.findChild<QComboBox*>("twin");
    for (int i = 0; i < tw->count(); ++i) twins.push_back(json::array{tw->itemText(i).toStdString(), tw->itemData(i).toString().toStdString()});
    out["heads"] = heads, out["clusters"] = rows, out["twins"] = twins;
    out["folder"] = dlg.settings().folder;
    out["note"] = dlg.findChild<QLabel*>("found_clusters")->text().toStdString();
    if (QPushButton* use = dlg.button("use"); flag("use") && use->isEnabled() && !use->isHidden()) {
        use->click();
        JobTabs* tabs = w.job_tabs();
        tabs->read_widgets();
        json::array cmd, problems;
        for (const auto& a : tabs->custom.command()) cmd.emplace_back(a);
        for (const auto& [level, text] : tabs->custom.problems()) problems.push_back(json::array{level, text});
        out["use"] = json::object{{"used", used}, {"custom", tabs->custom.to_dict()}, {"command", cmd}, {"problems", problems}};
    }
    std::cout << lamina::py_json_dumps(out) << std::endl;
    return 0;
}

// --dump-twin: the New simulation window filled from a JSON file, its widgets, the job its Run button hands the run panel
// (not run) and, with "use", the Grids tab's own-file job after its Use button (tests/py_lamina_new_methods_app_test.py)
int dump_twin(MainWindow& w, const std::string& path) {
    const auto request = read_request(path);
    if (!request) return 2;
    const json::object& req = *request;
    if (const json::value* z = req.if_contains("zoom"); z && z->is_object()) return dump_zoom(w, z->as_object());
    auto str = [&](const char* k, std::string& out) {
        const json::value* v = req.if_contains(k);
        if (v && v->is_string()) out = std::string(v->as_string());
        return v && v->is_string();
    };
    auto flag = [&](const char* k) {
        const json::value* v = req.if_contains(k);
        return v && v->is_bool() && v->as_bool();
    };
    std::string data_root, s;
    str("data_root", data_root);
    TwinDialog dlg(&w, data_root);
    json::object out;
    stand_in_panel(dlg, req, out);
    dlg.use_snapshot = [&](const std::string& snap, const std::string& to) { w.job_tabs()->use_twin_snapshot(snap, to); };
    dlg.open_zoom = [](const std::string&) {};
    dlg.open_plots = [&](const std::string& set) { out["plots"] = set; };
    if (const json::value* c = req.if_contains("custom"); c && c->is_object())      // (the own-file job before Use)
        w.job_tabs()->custom = lamina::jobs::CustomSpec::from_dict(c->as_object());
    if (str("make", s)) dlg.choose(s);
    const json::value* many = req.if_contains("boxes");
    if (many) dlg.choose(many->to_number<int64_t>() > 1 ? "set" : "twin");
    if (str("sim", s)) dlg.choose(s);
    for (const char* k : {"boxes", "code", "keep", "grid", "particles", "redshifts", "folder", "check", "monofonic", "gadget", "ics_only", "no_dark_energy"})
        if (const json::value* v = req.if_contains(k); v && !(v == many && many->to_number<int64_t>() < 2)) fill(dlg, k, *v);
    later(dlg, req, out);
    drive_window(dlg, req, out);
    out["dialog"] = lamina::app::dump_widget(&dlg);
    json::array argv;
    for (const auto& a : dlg.settings().argv("lamina")) argv.emplace_back(a);
    out["argv"] = argv;
    const auto job = dlg.job();
    out["would"] = job_state(lamina::jobqueue::Built::of(job->kind(), job->to_dict()));      // (on a machine without monofonIC too)
    if (QPushButton* use = dlg.button("use"); flag("use") && use->isEnabled() && !use->isHidden()) {
        use->click();
        JobTabs* t = w.job_tabs();
        t->read_widgets();
        json::array cmd;
        for (const auto& a : t->custom.command()) cmd.emplace_back(a);
        out["use"] = json::object{{"custom", t->custom.to_dict()}, {"tab", t->tabs()->currentIndex()},
                                  {"command", cmd}, {"page", lamina::app::dump_widget(t->tabs()->currentWidget())}};
    }
    std::cout << lamina::py_json_dumps(out) << std::endl;
    return 0;
}

// --dump-quijote: the Quijote box window filled from a JSON file, its widgets, the download it asks for, the job its Run button
// hands the run panel (not run) and, with "use", the Grids tab's job after its other button (tests/py_lamina_quijote_test.py)
int dump_quijote(MainWindow& w, const std::string& path) {
    const auto request = read_request(path);
    if (!request) return 2;
    const json::object& req = *request;
    auto str = [&](const char* k) {
        const json::value* v = req.if_contains(k);
        return v && v->is_string() ? std::optional<std::string>(std::string(v->as_string())) : std::nullopt;
    };
    lamina::app::QuijoteDialog dlg(&w, str("data_root").value_or(""));
    json::object out;
    stand_in_panel(dlg, req, out);
    bool used = false;
    dlg.use_simulation = [&](const std::string& sim) { w.job_tabs()->use_simulation(sim), used = true; };
    if (str("grab")) dlg.show();                     // (as for a user: the choices come after)
    if (const auto s = str("set")) {
        auto* c = dlg.findChild<QComboBox*>("set");
        c->setCurrentIndex(c->findData(QString::fromStdString(*s)));
    }
    for (const char* k : {"run_no", "into"})
        if (const auto s = str(k)) dlg.findChild<QLineEdit*>(k)->setText(QString::fromStdString(*s));
    for (const char* k : {"snapdir_000", "snapdir_001", "snapdir_002", "snapdir_003", "snapdir_004", "delete_source"})
        if (const json::value* v = req.if_contains(k); v && v->is_bool()) dlg.findChild<QCheckBox*>(k)->setChecked(v->as_bool());
    QApplication::processEvents();
    dlg.wait();                                      // (the memory a box needs)
    out["dialog"] = lamina::app::dump_widget(&dlg);
    out["found"] = dlg.findChild<QLabel*>("found")->text().toStdString();
    const auto d = dlg.settings().download();
    out["download"] = json::object{{"url", d.url}, {"into", d.into}, {"gb", d.gb}};
    drive_window(dlg, req, out);
    if (const json::value* v = req.if_contains("use"); v && v->is_bool() && v->as_bool())
        if (QPushButton* use = dlg.button("use"); use->isEnabled() && !use->isHidden()) use->click();
    if (used) {
        JobTabs* t = w.job_tabs();
        t->read_widgets();
        out["use"] = json::object{{"spec", t->spec.to_dict()}, {"tab", t->tabs()->currentIndex()}};
    }
    std::cout << lamina::py_json_dumps(out) << std::endl;
    return 0;
}

// a key pressed in a widget
void press_key(QWidget* w, int key) {
    for (const auto t : {QEvent::KeyPress, QEvent::KeyRelease}) {
        QKeyEvent e(t, key, Qt::NoModifier);
        QApplication::sendEvent(w, &e);
    }
}

// [{object name: value}, ...]: rows filled in as a user would; a list takes the data of its ticked items, the name of a
// heading to click or {"keys": [Qt's keys]}, a menu an item's data or its text (typed, where one can and it is none of them)
void set_rows(QWidget& in, const json::array& steps) {
    for (const auto& step : steps)
        for (const auto& [name, to] : step.as_object()) {
            auto* f = in.findChild<QWidget*>(QString::fromStdString(std::string(name)));
            const QString text = to.is_string() ? QString::fromStdString(std::string(to.as_string())) : QString();
            if (auto* list = qobject_cast<QListWidget*>(f); list && to.is_string()) {
                for (int i = 0; i < list->count(); i++) {
                    if (list->item(i)->data(Qt::UserRole + 1).toString() != text) continue;
                    const QPoint at = list->visualItemRect(list->item(i)).center();
                    for (const auto kind : {QEvent::MouseButtonPress, QEvent::MouseButtonRelease}) {
                        QMouseEvent click(kind, QPointF(at), QPointF(list->viewport()->mapToGlobal(at)), Qt::LeftButton,
                                          kind == QEvent::MouseButtonPress ? Qt::LeftButton : Qt::NoButton, Qt::NoModifier);
                        QApplication::sendEvent(list->viewport(), &click);
                    }
                    break;
                }
            } else if (list && to.is_object()) {
                for (const auto& k : to.as_object().at("keys").as_array()) press_key(list, int(k.to_number<int64_t>()));
            } else if (list) {
                std::set<std::string> on;
                for (const auto& x : to.as_array()) on.emplace(x.as_string());
                for (int i = 0; i < list->count(); i++)
                    if (list->item(i)->flags() & Qt::ItemIsUserCheckable)
                        list->item(i)->setCheckState(on.count(list->item(i)->data(Qt::UserRole).toString().toStdString()) ? Qt::Checked : Qt::Unchecked);
            } else if (auto* c = qobject_cast<QComboBox*>(f); c && c->isEditable()) {
                if (const int i = text.isEmpty() ? 0 : c->findText(text); i >= 0) c->setCurrentIndex(i), emit c->activated(i);
                else c->setEditText(text), emit c->lineEdit()->editingFinished();
            } else if (c) c->setCurrentIndex(!to.is_string() ? c->findData(to.to_number<qlonglong>()) : c->findData(text) >= 0 ? c->findData(text) : c->findText(text));
            else if (auto* r = dynamic_cast<lamina::app::ChoiceRadios*>(f)) r->set_value(to.is_bool() ? (to.as_bool() ? "true" : "false") : text.toStdString());
            else if (auto* b = qobject_cast<QCheckBox*>(f)) b->setChecked(to.as_bool());
            else if (auto* n = qobject_cast<QSpinBox*>(f)) n->setValue(to.to_number<int>());
            else if (auto* d = qobject_cast<QDoubleSpinBox*>(f)) d->setValue(to.to_number<double>());
            else if (auto* e = qobject_cast<QLineEdit*>(f)) e->setText(text), emit e->editingFinished();
            else if (auto* p = qobject_cast<QPushButton*>(f)) p->click();
            QApplication::processEvents();
        }
}

// "do": [{"tab": page | "click": a button's object name | "set": [rows, set_rows] | "menu": an item of the menu bar | "check": true
// (Check memory, not waited for) | "stop": true | "wait": true (for the job or the check) | "header": a folding group's title, its
// line clicked | "tick": a snapshot, its tick clicked, "typing": {a box: what is being typed in it until then} (the window shown) |
// "preset": ["save" | "delete" | "choose", "grids" | "custom", its name], "answer": to the question that it asks |
// "rename": [a folder, its new name], as a disk that goes or comes back},
// ...]: one after the other; what is there after each
json::array do_steps(MainWindow& w, const json::array& steps) {
    JobTabs* t = w.job_tabs();
    RunPanel* p = w.panel();
    json::array out;
    for (const auto& x : steps) {
        const json::object& s = x.as_object();
        json::object now;
        json::array asked;
        t->ask = [&](const QString& title, const QString& text, const QString& yes) {
            asked.push_back(json::array{json::value(title.toStdString()), json::value(text.toStdString()), json::value(yes.toStdString())});
            const json::value* v = s.if_contains("answer");
            return v && v->is_bool() && v->as_bool();
        };
        if (const json::value* v = s.if_contains("rename"); v && v->is_array())
            QFile::rename(QString::fromStdString(std::string(v->as_array().at(0).as_string())), QString::fromStdString(std::string(v->as_array().at(1).as_string())));
        if (const json::value* v = s.if_contains("tab")) t->set_current_tab(int(v->to_number<int64_t>()));
        if (const std::string name = str_of(s, "click"); !name.empty())
            for (QPushButton* b : t->findChildren<QPushButton*>(QString::fromStdString(name))) {
                now["button"] = json::object{{"enabled", b->isEnabled()}, {"tip", b->toolTip().toStdString()}};
                b->click();
            }
        if (const json::value* v = s.if_contains("set"); v && v->is_array()) set_rows(*t, v->as_array());
        if (const std::string text = str_of(s, "menu"); !text.empty())
            for (QAction* m : w.menuBar()->actions())
                for (QAction* a : m->menu() ? m->menu()->actions() : QList<QAction*>())
                    if (a->text().toStdString() == text) now["enabled"] = a->isEnabled(), a->trigger();
        auto* list = t->findChild<QListWidget*>("snapshots");
        if (const std::string n = str_of(s, "tick"); !n.empty()) {
            if (const json::value* v = s.if_contains("typing"))
                for (const auto& [name, text] : v->as_object()) {
                    auto* e = t->findChild<QLineEdit*>(QString::fromStdString(std::string(name)));
                    e->setFocus();
                    QApplication::processEvents();
                    e->setText(QString::fromStdString(std::string(text.as_string())));
                    QApplication::processEvents();
                }
            const auto rows = list->findItems(QString::fromStdString(n), Qt::MatchStartsWith);
            if (!rows.isEmpty()) list->scrollToItem(rows[0]);
            const QRect row = rows.isEmpty() ? QRect() : list->visualItemRect(rows[0]);
            const QPointF at(row.left() + 10, row.center().y());
            list->setFocus(Qt::MouseFocusReason);
            for (const auto kind : {QEvent::MouseButtonPress, QEvent::MouseButtonRelease}) {
                QMouseEvent click(kind, at, list->viewport()->mapToGlobal(at), Qt::LeftButton,
                                  kind == QEvent::MouseButtonPress ? Qt::LeftButton : Qt::NoButton, Qt::NoModifier);
                QApplication::sendEvent(list->viewport(), &click);
            }
        }
        if (s.contains("check")) t->check_memory();
        if (s.contains("stop")) p->stop_button()->click();
        if (s.contains("wait")) {
            QElapsedTimer clock;
            clock.start();
            while ((p->running() || t->checking()) && clock.elapsed() < 120000) QApplication::processEvents(QEventLoop::AllEvents, 20), QThread::msleep(5);
        }
        if (const std::string title = str_of(s, "header"); !title.empty())
            for (auto* g : t->tabs()->currentWidget()->findChildren<QGroupBox*>())
                if (auto* c = dynamic_cast<lamina::app::Collapsible*>(g); c && c->arrow()->text().toStdString() == title) {
                    const QPointF at(c->width() - 3, c->arrow()->geometry().center().y());
                    QWidget* hit = c->childAt(at.toPoint());
                    QMouseEvent press(QEvent::MouseButtonPress, hit ? hit->mapFrom(c, at) : at, c->mapToGlobal(at), Qt::LeftButton, Qt::LeftButton, Qt::NoModifier);
                    QApplication::sendEvent(hit ? hit : c, &press);
                    now["open"] = c->is_open();
                }
        if (const json::value* v = s.if_contains("preset"); v && v->is_array()) {
            const auto word = [&](size_t i) { return i < v->as_array().size() ? std::string(v->as_array()[i].as_string()) : std::string(); };
            if (word(0) == "save") t->save_preset_as(word(1), word(2));
            else if (word(0) == "delete") t->delete_preset(word(1));
            else t->choose_preset(word(1), word(2));
        }
        QApplication::processEvents();
        const auto button = [](const QPushButton* b) {
            return json::object{{"text", b->text().toStdString()}, {"enabled", b->isEnabled()}, {"tip", b->toolTip().toStdString()}};
        };
        json::array snaps;
        for (int i = 0; i < list->count(); i++)
            snaps.push_back(json::array{json::value(list->item(i)->text().simplified().toStdString()),
                                        json::value(list->item(i)->foreground().style() == Qt::NoBrush ? "" : list->item(i)->foreground().color().name().toStdString()),
                                        json::value(list->item(i)->checkState() == Qt::Checked)});
        json::array queue;
        for (const auto& q : p->queue()) queue.push_back(json::value(q->title));
        t->read_widgets();
        now["asked"] = asked, now["snapshots"] = snaps, now["queue"] = queue, now["tab"] = t->current_tab();
        now["memory"] = button(p->memory_button()), now["stop"] = button(p->stop_button()), now["run"] = button(p->run_button());
        now["checking"] = t->checking(), now["running"] = p->running(), now["status"] = p->status_text().toStdString();
        now["presets"] = t->user_presets;
        now["log"] = p->log()->toPlainText().toStdString();
        now["clipboard"] = QApplication::clipboard()->text().toStdString();
        now["jobs"] = json::object{{"spec", t->spec.to_dict()}, {"pipeline", t->pipe.to_dict()}, {"plots", t->plots.to_dict()},
                                   {"data", t->data.to_dict()}, {"custom", t->custom.to_dict()}};
        out.push_back(now);
        t->ask = [](const QString&, const QString&, const QString&) { return false; };
    }
    return out;
}

// a page of the job tabs and the run panel beside it, as they stand
json::object page_state(MainWindow& w, int page) {
    JobTabs* t = w.job_tabs();
    RunPanel* p = w.panel();
    json::array checks;
    for (int r = 0; r < p->checks()->count(); r++)
        checks.push_back(json::array{json::value(p->checks()->item(r)->text().toStdString()),
                                     json::value(p->checks()->item(r)->foreground().color().name().toStdString())});
    auto button = [](QPushButton* b) {
        return json::object{{"text", b->text().toStdString()}, {"enabled", b->isEnabled()}, {"hidden", b->isHidden()}};
    };
    json::object panel{{"checks", checks},
                       {"estimate", p->estimate()->text().toStdString()},
                       {"command_title", p->command_title()->text().toStdString()},
                       {"commands", p->command_view()->toPlainText().toStdString()},
                       {"export", p->export_button()->isEnabled()},
                       {"run", button(p->run_button())},
                       {"queue", button(p->queue_button())},
                       {"memory", button(p->memory_button())},
                       {"stop", button(p->stop_button())}};
    return {{"tab", page},
            {"bar", lamina::app::dump_widget(t->tab_bar())},
            {"data_panel", lamina::app::dump_widget(t->data_panel())},
            {"page", lamina::app::dump_widget(t->tabs()->widget(page))},
            {"panel", panel}};
}

// --dump-tabs: jobs loaded into the job tabs, then each tab's widgets as JSON (tests/py_lamina_tabs_test.py)
int dump_tabs(MainWindow& w, const std::string& path) {
    std::ifstream in(path);
    const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    json::object req;
    try {
        req = lamina::parse_json(text).as_object();
    } catch (const std::exception& e) {
        std::cerr << "lamina-app: " << path << ": " << e.what() << std::endl;
        return 2;
    }
    namespace jb = lamina::jobs;
    JobTabs* t = w.job_tabs();
    // {"counting": true}: the Grids page before the driver has said what is up to date; without, each count is waited for
    const json::value* cv = req.if_contains("counting");
    const bool in_background = cv && !cv->is_null() && !(cv->is_bool() && !cv->as_bool());
    if (!in_background) jb::count_in_background(nullptr);
    t->plan_by_itself = req.contains("plan");
    const int first_tab = t->current_tab();
    json::array opened;                     // the Settings window asked for: its page, and the row
    t->open_settings = [&opened](int page, const std::string& row) { opened.push_back(json::array{page, json::value(row)}); };
    if (const json::value* v = req.if_contains("folders"); v && v->is_object()) {
        const auto at = [&](const char* k) { return str_of(v->as_object(), k); };
        lamina::app::set_folders({at("scratch"), at("tessellation"), at("figures")}, w.kept_settings());
    }
    if (const json::value* jv = req.if_contains("jobs"); jv && jv->is_object()) {
        const json::object& j = jv->as_object();
        auto obj = [&](const char* k) -> const json::object* {
            const json::value* v = j.if_contains(k);
            return v && v->is_object() ? &v->as_object() : nullptr;
        };
        if (auto* d = obj("spec")) t->spec = jb::RunSpec::from_dict(*d), t->pipe.sims.clear();
        if (auto* d = obj("pipeline")) t->load_pipeline(*d);
        if (auto* d = obj("plots")) t->plots = jb::PlotSpec::from_dict(*d);
        if (auto* d = obj("data")) t->data = jb::DataSpec::from_dict(*d);
        if (auto* d = obj("custom")) t->custom = jb::CustomSpec::from_dict(*d);
        if (auto* d = obj("mem_results")) t->mem_results = *d;
        t->sim = "";                         // (that of the jobs)
        t->load_into_widgets();
        t->read_widgets();
        t->refresh();
    }
    if (const json::value* v = req.if_contains("click"); v && v->is_object()) {
        // {"tab": page, "button": its object name}: that page shown, then the button (on the job tabs) clicked
        t->set_current_tab(int(v->as_object().at("tab").to_number<int64_t>()));
        QApplication::processEvents();
        for (QPushButton* b : t->findChildren<QPushButton*>(QString::fromStdString(std::string(v->as_object().at("button").as_string())))) b->click();
        QApplication::processEvents();
    }
    if (const json::value* v = req.if_contains("act"); v && v->is_array())        // [kind, action] of the run panel's banner
        t->banner_action(std::string(v->as_array().at(0).as_string()), std::string(v->as_array().at(1).as_string()));
    if (const json::value* v = req.if_contains("enqueue"); v && v->is_array())    // [page, ...]: Add to queue there
        for (const auto& page : v->as_array()) {
            t->set_current_tab(int(page.to_number<int64_t>()));
            w.panel()->on_enqueue();
        }
    std::string loaded;                     // what the status line said
    if (const json::value* v = req.if_contains("type"); v && v->is_object()) {
        // {"tab": page, "field": the object name of a text field or a choice, "text"}: typed there, then Return
        t->set_current_tab(int(v->as_object().at("tab").to_number<int64_t>()));
        auto keep = t->status_message;
        t->status_message = [&loaded](const std::string& m) { loaded = m; };
        const QString field = QString::fromStdString(std::string(v->as_object().at("field").as_string()));
        const QString text = QString::fromStdString(std::string(v->as_object().at("text").as_string()));
        for (QLineEdit* e : t->findChildren<QLineEdit*>(field)) {
            e->setText(text);
            emit e->editingFinished();
        }
        for (QComboBox* c : t->findChildren<QComboBox*>(field)) c->setCurrentText(text);
        t->status_message = keep;
    }
    if (const std::string root = str_of(req, "data_root"); !root.empty()) t->set_data_root(root);      // chosen in Settings
    // "set": [{object name: value}, ...]: rows of the first tab asked for, as a user would; a list takes the data of its ticked items
    if (const json::value* v = req.if_contains("set"); v && v->is_array() && !v->as_array().empty()) {
        t->set_current_tab(int(req.at("tabs").as_array().at(0).to_number<int64_t>()));
        QApplication::processEvents();
        set_rows(*t, v->as_array());
    }
    if (const json::value* v = req.if_contains("tick"); v && v->is_object()) {
        // {"tab": page, "snapshots": [n, ...]}: those, and no others, ticked in its list
        t->set_current_tab(int(v->as_object().at("tab").to_number<int64_t>()));
        std::set<int64_t> on;
        for (const auto& n : v->as_object().at("snapshots").as_array()) on.insert(n.to_number<int64_t>());
        auto* list = t->findChild<QListWidget*>("snapshots");
        for (int i = 0; i < list->count(); i++)
            list->item(i)->setCheckState(on.count(list->item(i)->data(Qt::UserRole).toLongLong()) ? Qt::Checked : Qt::Unchecked);
    }
    json::array did;
    if (const json::value* v = req.if_contains("do"); v && v->is_array()) did = do_steps(w, v->as_array());
    json::array links;
    if (const json::value* v = req.if_contains("follow"); v && v->is_object()) {
        // {"tab": page, "link": words, "grab": FILE}: that page's check lines as [text, the link's words, where it leads], then
        // the link of these words clicked
        t->set_current_tab(int(v->as_object().at("tab").to_number<int64_t>()));
        w.show();
        QElapsedTimer settle;
        settle.start();
        while (settle.elapsed() < 150 || t->planning()) QApplication::processEvents(QEventLoop::AllEvents, 20);
        auto* list = w.panel()->checks();
        if (const std::string to = str_of(v->as_object(), "grab"); !to.empty()) w.grab().save(QString::fromStdString(to), "PNG");
        const std::string want = str_of(v->as_object(), "link");
        std::optional<QPoint> at;
        for (int r = 0; r < list->count(); r++) {
            auto* it = list->item(r);
            const std::string words = list->words_of(it).toStdString();
            links.push_back(json::array{json::value(it->text().toStdString()), json::value(words), json::value(list->link_of(it))});
            if (want.empty() || at || words.find(want) == std::string::npos) continue;
            list->scrollToItem(it);
            const QRect box = list->visualItemRect(it);
            for (int y = box.top() + 2; y < box.bottom() && !at; y += 4)
                for (int px = box.left(); px < box.right() && !at; px += 4)
                    if (list->link_at({px, y}) == it) at = QPoint(px, y);
        }
        if (at)
            for (const auto type : {QEvent::MouseButtonPress, QEvent::MouseButtonRelease}) {
                QMouseEvent e(type, QPointF(*at), QPointF(list->viewport()->mapToGlobal(*at)), Qt::LeftButton,
                              type == QEvent::MouseButtonPress ? Qt::LeftButton : Qt::NoButton, Qt::NoModifier);
                QApplication::sendEvent(list->viewport(), &e);
            }
        QApplication::processEvents();
        links.push_back(json::object{{"clicked", at.has_value()}, {"tab", t->current_tab()}, {"focus", QApplication::focusWidget() ? QApplication::focusWidget()->metaObject()->className() : ""},
                                     {"running", w.panel()->running()}});
    }
    json::array menus;
    std::string copied;
    if (const json::value* v = req.if_contains("menus"); v && v->is_bool() && v->as_bool()) {
        // the menu bar: each menu's items (text, shortcut, checkable; '-' a separator)
        for (QAction* m : w.menuBar()->actions()) {
            json::array items;
            for (QAction* a : m->menu()->actions())
                items.push_back(a->isSeparator() ? json::value("-")
                                                 : json::value(json::array{json::value(a->text().toStdString()),
                                                                           json::value(a->shortcut().toString().toStdString()),
                                                                           json::value(a->isCheckable())}));
            menus.push_back(json::array{json::value(m->text().toStdString()), items});
        }
        // and the Grids tab's commands copied from there
        t->set_current_tab(lamina::app::GRIDS);
        QApplication::processEvents();
        for (QAction* a : w.findChildren<QAction*>())
            if (a->text() == "Copy commands") a->trigger();
        copied = QApplication::clipboard()->text().toStdString();
    }
    json::object figs;
    if (const json::value* v = req.if_contains("figures"); v && v->is_object()) {
        // the Figures tab after a run: {since, roots, filter, mode}: its list (text, path), the preview and the path line
        const json::object& fq = v->as_object();
        std::vector<std::string> roots;
        for (const auto& r : fq.at("roots").as_array()) roots.emplace_back(r.as_string());
        FiguresTab* f = w.figures();
        int count = 0;
        f->show_run(fq.at("since").to_number<double>(), roots, [&count](int n) { count = n; });
        if (const json::value* fl = fq.if_contains("filter")) f->findChild<QLineEdit*>()->setText(QString::fromStdString(std::string(fl->as_string())));
        if (const json::value* m = fq.if_contains("mode")) f->mode()->setCurrentIndex(int(m->to_number<int64_t>()));
        json::array items;
        for (int i = 0; i < f->list()->count(); i++)
            items.push_back(json::array{json::value(f->list()->item(i)->text().toStdString()),
                                        json::value(f->list()->item(i)->data(Qt::UserRole).toString().toStdString())});
        figs = json::object{{"count", count}, {"items", items}, {"open", f->open_button()->isEnabled()}, {"preview", f->preview()->text().toStdString()}};
        // {"export": [{to, format, all | rows, file, replace}, ...]}: the export buttons' work without their dialogs
        if (const json::value* ev = fq.if_contains("export"); ev && ev->is_array()) {
            json::array said;
            for (const auto& x : ev->as_array()) {
                const json::object& e = x.as_object();
                auto on = [&](const char* k) { const json::value* b = e.if_contains(k); return b && b->is_bool() && b->as_bool(); };
                f->export_format()->setCurrentText(QString::fromStdString(std::string(e.at("format").as_string())));
                f->list()->clearSelection();
                if (const json::value* r = e.if_contains("rows"); r && r->is_array())
                    for (const auto& i : r->as_array()) f->list()->item(int(i.as_int64()))->setSelected(true);
                const std::string label = f->export_button()->text().toStdString();
                said.push_back(json::array{json::value(label), json::value(f->export_to(f->chosen(on("all")), std::string(e.at("to").as_string()), on("file"), on("replace")))});
            }
            figs["export"] = said;
        }
    }
    if (const json::value* v = req.if_contains("load_run"); v && v->is_object()) {
        // the Runs tab's Load settings on one run: {root, dirs, path} (the record found by its log's path)
        const json::object& lr = v->as_object();
        std::vector<std::string> dirs;
        if (const json::value* dv = lr.if_contains("dirs"); dv && dv->is_array())
            for (const auto& x : dv->as_array()) dirs.emplace_back(x.as_string());
        const std::string want(lr.at("path").as_string());
        auto keep = t->status_message;
        t->status_message = [&loaded](const std::string& m) { loaded = m; };
        for (const auto& rec : lamina::runlog::scan_runs(std::string(lr.at("root").as_string()), dirs))
            if (rec.path == want) t->load_run_settings(rec);
        t->status_message = keep;
    }
    json::object check;
    if (const json::value* v = req.if_contains("check"); v && v->is_int64()) {
        // Check memory on that tab, then wait for every pass (two minutes at most)
        t->set_current_tab(int(v->as_int64()));
        QApplication::processEvents();
        t->check_memory();
        QElapsedTimer clock;
        clock.start();
        while (t->checking() && clock.elapsed() < 120000) {
            QApplication::processEvents(QEventLoop::AllEvents, 50);
            QThread::msleep(5);
        }
        RunPanel* p = w.panel();
        check = json::object{{"status", p->status()->text().toStdString()},
                             {"results", t->mem_results},
                             {"log", p->log()->toPlainText().toStdString()},
                             {"plan", t->pipe.plan},
                             {"plan_key", t->pipe.plan_key},
                             {"running", t->checking()}};
    }
    json::array counting;                   // {"counting": ...}: the run panel at once, and after the driver's answer
    if (in_background) {
        t->set_current_tab(lamina::app::GRIDS);
        auto say = [&counting, p = w.panel()] {
            json::array checks;
            for (int r = 0; r < p->checks()->count(); r++) checks.emplace_back(p->checks()->item(r)->text().toStdString());
            counting.push_back(json::object{{"estimate", p->estimate()->text().toStdString()}, {"checks", checks},
                                            {"run", p->run_button()->isEnabled()}});
        };
        say();
        QElapsedTimer clock;
        clock.start();
        while ((t->shown_job() == lamina::app::PIPELINE ? t->pipe.counting() : t->spec.to_compute().asking) && clock.elapsed() < 60000) {
            QApplication::processEvents();
            QThread::msleep(5);
        }
        QApplication::processEvents();
        say();
    }
    json::array tabs;
    std::vector<int> which = {0, 1, 2, 3};
    if (const json::value* v = req.if_contains("tabs"); v && v->is_array()) {
        which.clear();
        for (const auto& x : v->as_array()) which.push_back(int(x.to_number<int64_t>()));
    }
    // {"grab": "PREFIX"}: each tab's window drawn into PREFIX-<tab>.png too (a look at a layout change)
    const json::value* grab = req.if_contains("grab");
    if (grab && grab->is_string()) {
        w.resize(1400, 900);
        if (const json::value* v = req.if_contains("tall")) {   // {"tall": height}: every folding group open too
            w.resize(1400, int(v->to_number<int64_t>()));
            for (auto* g : w.findChildren<QGroupBox*>())
                if (auto* c = dynamic_cast<lamina::app::Collapsible*>(g)) c->set_open(true);
        }
        w.show();
    }
    for (int i : which) {
        t->set_current_tab(i);
        QApplication::processEvents();
        if (grab && grab->is_string()) {        // (laid out for the page first: the layouts' requests are posted)
            QElapsedTimer settle;
            settle.start();
            while (settle.elapsed() < 150) QApplication::processEvents(QEventLoop::AllEvents, 20);
        }
        if (req.contains("plan")) {              // {"plan": true}: with the job's memory and disk worked out
            QElapsedTimer clock;
            clock.start();
            while (t->planning() && clock.elapsed() < 120000) QApplication::processEvents(QEventLoop::AllEvents, 20);
        }
        if (grab && grab->is_string())
            w.grab().save(QString::fromStdString(std::string(grab->as_string()) + "-" + std::to_string(i) + ".png"), "PNG");
        tabs.push_back(page_state(w, i));
    }
    // {"new_root": folder}: the Runs tab's logs, those once that is the data folder while the tab is hidden and still scans the
    // one before, and those when it is shown again
    json::array runs;
    if (const std::string root = str_of(req, "new_root"); !root.empty()) {
        RunsTab* r = w.runs();
        w.show();
        w.panel()->results()->setCurrentWidget(r);
        r->reload_now();
        auto list = [&runs, r] {
            json::array a;
            for (const auto& row : r->rows()) a.emplace_back(row.log_path());
            runs.push_back(a);
        };
        list();
        w.panel()->show_log();
        r->reload();
        t->set_data_root(root);
        QElapsedTimer clock;
        clock.start();
        while (clock.elapsed() < 500) QApplication::processEvents(QEventLoop::AllEvents, 20);     // (the old folder's scan ends)
        list();
        w.panel()->results()->setCurrentWidget(r);
        while (clock.elapsed() < 10000 && (r->rows().empty() || r->rows()[0].root.rfind(root, 0) != 0)) {
            QApplication::processEvents();
            QThread::msleep(10);
        }
        list();
    }
    json::value cpu_time;                 // {"cpu_time": true}: Export's estimate for the Grids job, [seconds, runs] or null
    if (const json::value* v = req.if_contains("cpu_time"); v && v->is_bool() && v->as_bool()) {
        t->set_current_tab(lamina::app::GRIDS);
        if (const auto e = t->shown().cpu_time()) cpu_time = json::array{e->seconds, e->runs};
    }
    json::value exported;
    if (const json::value* v = req.if_contains("export"); v && v->is_object()) {
        // {"tab": page, "settings": FILE.ini, "set": {field: text}, "grab"}: Export commands… of that page's job, filled in
        // and saved: what it started with, export_script's options and the script's name
        const json::object& e = v->as_object();
        t->set_current_tab(int(e.at("tab").to_number<int64_t>()));
        QApplication::processEvents();
        QSettings kept(QString::fromStdString(str_of(e, "settings")), QSettings::IniFormat);
        const lamina::app::ShownJob job = w.job_tabs()->shown();
        const auto dlg = w.export_dialog(&kept, job, job.needs(), job.cpu_time());
        json::object start;
        for (const QLineEdit* f : dlg->findChildren<QLineEdit*>())
            if (!f->objectName().startsWith("qt_")) start[f->objectName().toStdString()] = f->text().toStdString();
        start["as"] = dlg->findChild<QComboBox*>("as")->currentText().toStdString();
        start["cpus"] = dlg->findChild<QSpinBox*>("cpus")->value();
        dlg->show();
        QApplication::processEvents();
        if (const json::value* s = e.if_contains("set"); s && s->is_object())
            for (const auto& kv : s->as_object()) {
                const QString text = QString::fromStdString(std::string(kv.value().as_string()));
                auto* f = dlg->findChild<QWidget*>(QString::fromStdString(std::string(kv.key())));
                if (auto* c = qobject_cast<QComboBox*>(f)) c->setCurrentText(text);
                else if (auto* n = qobject_cast<QSpinBox*>(f)) n->setValue(text.toInt());
                else if (auto* l = qobject_cast<QLineEdit*>(f)) l->setText(text);
            }
        if (const std::string to = str_of(e, "grab"); !to.empty()) {
            QApplication::processEvents();
            dlg->grab().save(QString::fromStdString(to), "PNG");
        }
        dlg->accept();
        const auto slurm = dlg->slurm();
        exported = json::object{{"start", start}, {"slurm", slurm ? json::value(*slurm) : json::value()}, {"window", lamina::app::dump_widget(dlg.get())},
                                {"spare", dlg->height() - dlg->sizeHint().height()}};
    }
    t->read_widgets();
    const auto& at = lamina::app::folders();
    const json::object dirs{{"scratch", at.scratch}, {"tessellation", at.tessellation}, {"figures", at.figures}};
    json::object jobs{{"spec", t->spec.to_dict()},
                      {"pipeline", t->pipe.to_dict()},
                      {"plots", t->plots.to_dict()},
                      {"data", t->data.to_dict()},
                      {"custom", t->custom.to_dict()}};
    json::array windows;                    // the other windows open now
    for (const QWidget* x : QApplication::topLevelWidgets())
        if (x != &w && x->isVisible() && x->isWindow()) windows.push_back(json::value(x->windowTitle().toStdString()));
    json::object all{{"tabs", tabs}, {"jobs", jobs}, {"folders", dirs}, {"first_tab", first_tab}, {"settings_opened", opened}, {"windows", windows}, {"check", check}, {"loaded", loaded}, {"menus", menus}, {"figures", figs}, {"runs", runs}, {"counting", counting}, {"cpu_time", cpu_time}, {"export", exported}, {"did", did}};
    if (!links.empty()) all["links"] = links;
    if (!copied.empty()) all["copied"] = copied;
    std::cout << lamina::py_json_dumps(all) << std::endl;
    return 0;
}

}  // namespace

// --explore-steps: the Explore tab driven step by step (tests/py_lamina_explore_tab_test.py). Each step waits for
// the map it asks for; 'dump' appends the controls and the map (ExploreControls::dump) to the printed list. A 'key'
// step fires the window's shortcut for those keys when it is on (the focus rules of explore_keys), and says so.
int explore_steps(MainWindow& w, const std::string& path) {
    std::ifstream in(path);
    const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    json::object req;
    try {
        req = lamina::parse_json(text).as_object();
    } catch (const std::exception& e) {
        std::cerr << "lamina-app: " << path << ": " << e.what() << std::endl;
        return 2;
    }
    w.resize(1400, 900);
    w.show();
    lamina::app::ExploreControls* x = w.explore();
    json::array out;
    std::string asked_long;                 // a void search's question (answered yes: the tests never wait on a dialog)
    x->voids_panel()->confirm = [&asked_long](const std::string& t) {
        asked_long = t;
        return true;
    };
    std::string asked_heavy;                // heavy_ok's question beside a DTFE run, noted on the step (answered yes, or
    bool heavy_answer = true;               // as the last {"heavy": .., "open": ms} step says, the question open that long)
    int64_t heavy_open = 0;
    lamina::app::heavy_ok_test_answer = [&asked_heavy, &heavy_answer, &heavy_open](const std::string& title, const std::string& t) {
        asked_heavy += (asked_heavy.empty() ? "" : "\n") + title + ": " + t;
        QElapsedTimer open;
        open.start();
        while (open.elapsed() < heavy_open) QApplication::processEvents(QEventLoop::AllEvents, 20), QThread::msleep(5);
        return heavy_answer;
    };
    auto settle = [&] {                     // (what the tabs ask of the disk, in threads: 2 min)
        QApplication::processEvents();
        QElapsedTimer t;
        for (t.start(); !w.settled() && t.elapsed() < 120000; QThread::msleep(2)) QApplication::processEvents(QEventLoop::AllEvents, 20);
    };
    auto wait = [&] {
        settle();
        return x->wait_drawn(120000);
    };
    // what loads the tessellation or asks it (a click, a region of point values): its answer waited for (5 min)
    auto wait_server = [&] {
        QElapsedTimer t;
        t.start();
        while ((x->server_panel()->looking() || x->server_panel()->phase() == "starting" || x->answering() || x->zoom_panel()->running()) && t.elapsed() < 300000) {
            QApplication::processEvents(QEventLoop::AllEvents, 50);
            QThread::msleep(5);
        }
        QApplication::processEvents();
    };
    const json::value* sv = req.if_contains("steps");
    if (!sv || !sv->is_array()) {
        std::cerr << "lamina-app: " << path << ": no steps" << std::endl;
        return 2;
    }
    const bool step_times = std::getenv("LAMINA_STEP_TIMES") != nullptr;    // each step's wall time in its note
    // how long the window stood still: a thread asks the event loop for a sign of life every 2 ms, the longest wait counts
    struct Pulse : std::enable_shared_from_this<Pulse> {
        std::atomic<bool> stop{false}, away{true};
        std::atomic<int64_t> asked{0}, longest{0};
        std::thread thread;
        static int64_t now() { return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
        void start() {
            thread = std::thread([this] {
                while (!stop) {
                    if (away.exchange(false)) {
                        asked = now();
                        QMetaObject::invokeMethod(qApp, [me = shared_from_this()] { me->seen(), me->away = true; }, Qt::QueuedConnection);
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
            });
        }
        void seen() {
            const int64_t t = asked.exchange(0);
            if (t) longest = std::max(longest.load(), now() - t);
        }
        void restart() { asked = asked.load() ? now() : 0, longest = 0; }
    };
    const auto pulse = std::make_shared<Pulse>();
    if (step_times) pulse->start();
    const auto disk_mb = []() -> double {             // read from the disks so far, background loads and all (Linux)
        std::ifstream io("/proc/self/io");
        for (std::string k; io >> k;)
            if (double v = 0; k == "read_bytes:" && io >> v) return v / 1e6;
        return 0;
    };
    const struct PulseEnd {
        std::shared_ptr<Pulse> p;
        ~PulseEnd() {
            p->stop = true;
            if (p->thread.joinable()) p->thread.join();
        }
    } pulse_end{pulse};
    json::object zoom_look;                  // the coarse look that the last zoom showed while it ran ({}: none)
    const auto zoom_ended = [&] {           // the zoom started, waited for (5 min)
        QElapsedTimer t;
        t.start();
        zoom_look.clear();
        while ((x->zoom_panel()->running() || x->server_panel()->phase() == "starting") && t.elapsed() < 300000) {
            QApplication::processEvents(QEventLoop::AllEvents, 50);
            if (json::object s = x->scroll_state(); s.at("previewing").as_bool()) zoom_look = std::move(s);
            QThread::msleep(5);
        }
        QApplication::processEvents();
    };
    const auto zoom_planned = [&](const json::object& st) {     // "no_wait": an exact zoom's plan alone is waited for ("plan": nor that)
        const json::value* w = st.if_contains("no_wait");
        while (!(w && w->is_string()) && !x->zoom_planned()) QApplication::processEvents(QEventLoop::AllEvents, 20);
    };
    settle();                               // (the job tabs know what is there before the first step)
    for (const json::value& stv : sv->as_array()) {
        const json::object& st = stv.as_object();
        json::object note;
        QElapsedTimer step_clock;
        step_clock.start();
        const auto step_start = std::chrono::steady_clock::now();
        x->mark_first_look();
        pulse->restart();
        const double read_before = step_times ? disk_mb() : 0;
        static const bool step_log = std::getenv("LAMINA_STEP_LOG") != nullptr;    // (each step said as it starts)
        if (step_log) std::cerr << "step " << &stv - sv->as_array().data() << ": " << json::serialize(stv) << std::endl;
        const json::value* nw = st.if_contains("no_wait");   // (tests: what shows while a search still runs)
        const bool no_wait = nw && nw->is_bool() && nw->as_bool();
        if (const json::value* v = st.if_contains("tab")) {
            // (a number past the last page: Explore)
            w.job_tabs()->set_current_tab(int(std::min<int64_t>(v->to_number<int64_t>(), lamina::app::EXPLORE)));
        } else if (const json::value* v = st.if_contains("window")) {     // the window's size [w, h]
            const auto& a = v->as_array();
            w.resize(int(a.at(0).to_number<int64_t>()), int(a.at(1).to_number<int64_t>()));
            QApplication::processEvents();
        } else if (const json::value* v = st.if_contains("heavy")) {      // the answer to heavy_ok's questions from here on
            heavy_answer = v->as_bool();
            heavy_open = st.contains("open") ? st.at("open").to_number<int64_t>() : 0;
        } else if (const json::value* v = st.if_contains("refresh")) {
            (void)v;
            x->refresh_outputs();
            if (!no_wait) wait();
        } else if (const json::value* v = st.if_contains("select")) {
            note["selected"] = x->select_root(std::string(v->as_string()));
        } else if (const json::value* v = st.if_contains("explore")) {        // Open in Explore; "maps": drawn until it is there
            const int64_t maps = x->drawn_count();
            x->open_output(std::string(v->as_string()));
            wait();
            note["maps"] = x->drawn_count() - maps;
        } else if (const json::value* v = st.if_contains("remove")) {
            // tests: files to take away mid-run (a run trashed from outside); only under the temporary folder
            int n = 0;
            const std::string tmp = QDir::tempPath().toStdString() + "/";
            for (const auto& e : v->as_array()) {
                const std::string path(e.as_string());
                std::error_code ec;
                if (path.rfind(tmp, 0) == 0 && std::filesystem::remove(path, ec)) n++;
            }
            note["removed"] = n;
        } else if (const json::value* v = st.if_contains("copy")) {
            // tests: [from, to] pairs, a run's files written again mid-run; only under the temporary folder
            // (compared by their real paths: macOS's temporary folder is a link)
            const auto real = [](const std::filesystem::path& p) { return std::filesystem::weakly_canonical(p).generic_string() + "/"; };
            const std::string tmp = real(QDir::tempPath().toStdString());
            for (const auto& e : v->as_array()) {
                const std::string from(e.as_array().at(0).as_string()), to(e.as_array().at(1).as_string());
                if (real(std::filesystem::path(to).parent_path()).rfind(tmp, 0) == 0) std::filesystem::copy_file(from, to, std::filesystem::copy_options::overwrite_existing);
            }
        } else if (const json::value* v = st.if_contains("rescan")) {
            // the Runs tab's Refresh (its rescan, then Explore's check); "voids": and what 'lamina voids --status' says of each run
            w.runs()->reload_now();
            if (v->is_string() && v->as_string() == "voids") w.runs()->void_status_now();
            note["rescanned"] = true;
        } else if (const json::value* v = st.if_contains("runs_explore")) {
            if (w.runs()->on_explore) w.runs()->on_explore(std::string(v->as_string()));
        } else if (const json::value* v = st.if_contains("set")) {
            for (const auto& [k, val] : v->as_object()) {
                using lamina::app::Picture;
                if (k == "view") {               // the button over the picture: map, nested, grid, 3d
                    for (size_t i = 0; i < lamina::app::kPictureKeys.size(); i++)
                        if (val.as_string() == lamina::app::kPictureKeys[i]) x->show_picture(Picture(i));
                    continue;
                }
                if (k == "grid_toggle" || k == "view3d_toggle") {      // (that view, or the map again)
                    const Picture p = k == "grid_toggle" ? Picture::grid : Picture::d3;
                    if (val.as_bool() || x->picture() == p) x->show_picture(val.as_bool() ? p : Picture::map);
                    continue;
                }
                QWidget* wd = x->widget(std::string(k));
                if (!wd) {
                    std::cerr << "lamina-app: no Explore widget '" << std::string(k) << "'" << std::endl;
                    return 2;
                }
                if (auto* c = qobject_cast<QComboBox*>(wd)) {
                    if (val.is_string()) {
                        int i = c->findData(QString::fromStdString(std::string(val.as_string())));
                        if (i < 0) i = c->findText(QString::fromStdString(std::string(val.as_string())));
                        if (i < 0) {
                            std::cerr << "lamina-app: '" << std::string(k) << "' has no " << val << std::endl;
                            return 2;
                        }
                        c->setCurrentIndex(i);
                    } else if (val.is_object()) {          // {"data": n}: the item whose data is the number n
                        const int i = c->findData(QVariant(qlonglong(val.as_object().at("data").to_number<int64_t>())));
                        if (i < 0) {
                            std::cerr << "lamina-app: '" << std::string(k) << "' has no " << val << std::endl;
                            return 2;
                        }
                        c->setCurrentIndex(i);
                    } else {
                        c->setCurrentIndex(int(val.to_number<int64_t>()));
                    }
                    emit c->activated(c->currentIndex());      // as the user's pick (the 3D view's void menu)
                } else if (auto* b = qobject_cast<QAbstractButton*>(wd); b && b->isCheckable()) {
                    b->setChecked(val.as_bool());
                } else if (auto* sp = qobject_cast<QSpinBox*>(wd)) {
                    sp->setValue(int(val.to_number<int64_t>()));
                } else if (auto* dsp = qobject_cast<QDoubleSpinBox*>(wd)) {
                    dsp->setValue(val.to_number<double>());
                } else if (auto* sl = qobject_cast<QAbstractSlider*>(wd)) {
                    sl->setValue(int(val.to_number<int64_t>()));
                } else if (auto* le = qobject_cast<QLineEdit*>(wd)) {
                    le->setText(QString::fromStdString(std::string(val.as_string())));
                    emit le->editingFinished();
                } else {
                    std::cerr << "lamina-app: can't set '" << std::string(k) << "'" << std::endl;
                    return 2;
                }
            }
        } else if (const json::value* v = st.if_contains("step")) {      // {"step": {number box: n}}: its arrows pressed
            for (const auto& [k, n] : v->as_object())
                if (auto* box = qobject_cast<QAbstractSpinBox*>(x->widget(std::string(k)))) box->stepBy(int(n.to_number<int64_t>()));
        } else if (const json::value* v = st.if_contains("scroll")) {
            // {"widget": name, "to": [values], "every": ms}: a slider, spin box or menu stepped as a user scrolls, events
            // served meanwhile (no waiting for the maps); each change of the picture on screen noted with its time
            const json::object& d = v->as_object();
            QWidget* wd = x->widget(std::string(d.at("widget").as_string()));
            const int every = d.contains("every") ? int(d.at("every").to_number<int64_t>()) : 50;
            json::array seen;
            json::object last;
            QElapsedTimer t;
            t.start();
            auto look = [&] {
                json::object s = x->scroll_state();
                if (s != last) {
                    last = s;
                    json::object e = s;
                    e["ms"] = t.elapsed();
                    seen.push_back(e);
                }
            };
            auto idle = [&](int ms) {
                QElapsedTimer i;
                i.start();
                while (i.elapsed() < ms) {
                    QApplication::processEvents(QEventLoop::AllEvents, 5);
                    look();
                    QThread::msleep(2);
                }
            };
            for (const json::value& to : d.at("to").as_array()) {
                if (auto* sp = qobject_cast<QSpinBox*>(wd)) sp->setValue(int(to.to_number<int64_t>()));
                else if (auto* sl = qobject_cast<QAbstractSlider*>(wd)) sl->setValue(int(to.to_number<int64_t>()));
                else if (auto* cb = qobject_cast<QComboBox*>(wd)) cb->setCurrentIndex(int(to.to_number<int64_t>()));
                idle(every);
            }
            while (!x->wait_drawn(0) || x->scroll_state().at("previewing").as_bool()) {
                if (t.elapsed() > 120000) break;
                idle(20);
            }
            look();
            note["scroll"] = seen;
            note["scroll_ms"] = t.elapsed();
        } else if (const json::value* v = st.if_contains("focus")) {
            if (QWidget* wd = x->widget(std::string(v->as_string()))) wd->setFocus();
            else w.explore_view()->setFocus();
            QApplication::processEvents();
        } else if (const json::value* v = st.if_contains("hold")) {
            // {"keys": "Right", "count": n, "every_ms": t}: a held key, its shortcut fired every t ms without waiting for
            // the maps; then how many maps were drawn on the way and how many had their contour lines ({"zoom": f} in
            // place of the keys: a turned mouse wheel, the view zoomed by f each time)
            const json::object& sc = v->as_object();
            const double wheel = sc.contains("zoom") ? sc.at("zoom").to_number<double>() : 0.0;
            const QKeySequence seq(wheel > 0 ? QString() : QString::fromStdString(std::string(sc.at("keys").as_string())));
            const int count = int(sc.at("count").to_number<int64_t>()), every = int(sc.at("every_ms").to_number<int64_t>());
            wait();
            const int64_t d0 = x->drawn_count(), l0 = x->lines_count();
            QElapsedTimer t;
            t.start();
            for (int k = 0; k < count; k++) {
                if (wheel > 0) w.explore_view()->canvas->zoom_by(wheel);
                if (wheel <= 0) press_keys(w, seq);
                QElapsedTimer step;
                step.start();
                while (step.elapsed() < every) {
                    QApplication::processEvents(QEventLoop::AllEvents, 5);
                    QThread::msleep(1);
                }
            }
            const int64_t during = x->drawn_count() - d0, lines_during = x->lines_count() - l0;
            const double ms = double(t.elapsed());
            QElapsedTimer settle;              // the last map and its lines (by the worker, not finish_lines)
            settle.start();
            while (settle.elapsed() < 30000 && (x->drawn_serial() < x->serial() || x->lines_pending())) {
                QApplication::processEvents(QEventLoop::AllEvents, 5);
                QThread::msleep(1);
            }
            note["hold"] = json::object{{"asked", count}, {"drawn", during}, {"lines", lines_during},
                                          {"ms", ms}, {"settle_ms", double(settle.elapsed())}};
        } else if (const json::value* v = st.if_contains("memory")) {
            // {"memory": "job:<kind>" | "job_end" | "warn" | "critical"}: a job's start or end as the run panel says
            // it, or macOS's memory-pressure event; the bytes let go and the cube cache's budget then
            const std::string m(v->as_string());
            int64_t freed = 0;
            if (m.rfind("job:", 0) == 0) freed = w.job_memory(true, m.substr(4));
            else if (m == "job_end") w.job_memory(false, "");
            else freed = w.memory_short(m == "critical");
            note["freed"] = freed;
            note["closed_mapped"] = lamina::explore::last_closed_mapped();
            note["cube_budget"] = lamina::explore::cube_budget();
            note["cube_room"] = lamina::explore::cube_room();
        } else if (const json::value* v = st.if_contains("sleep")) {
            // {"sleep": ms}: the app left alone that long (its background loads go on), events served; "until": no longer than
            // till the map's title holds this text
            const json::value* un = st.if_contains("until");
            const QString until = un ? QString::fromStdString(std::string(un->as_string())) : QString();
            QElapsedTimer t;
            t.start();
            while (t.elapsed() < v->to_number<int64_t>() && !(un && w.explore_view()->title->text().contains(until))) {
                QApplication::processEvents(QEventLoop::AllEvents, 20);
                QThread::msleep(5);
            }
            if (const json::value* pk = st.if_contains("peek")) {   // labels read then, without waiting
                json::object seen;
                for (const auto& nm : pk->as_array()) {
                    const std::string k(nm.as_string());
                    const auto* lb = qobject_cast<const QLabel*>(x->widget(k));
                    seen[k] = lb ? json::value(lb->text().toStdString()) : json::value(nullptr);
                }
                note["peek"] = seen;
            }
        } else if (const json::value* v = st.if_contains("zoom_view")) {
            // {"zoom_view": factor}: the mouse wheel's view zoom about the map's centre (> 1 in, < 1 out), painted; "at_once":
            // FILE.png, the window then, before its lines and marks are made for that view
            if (!st.contains("no_wait")) wait();
            w.explore_view()->canvas->zoom_by(v->to_number<double>());
            w.explore_view()->canvas->repaint();
            if (const json::value* g = st.if_contains("at_once")) w.grab().save(QString::fromStdString(std::string(g->as_string())), "PNG");
        } else if (st.if_contains("double_click")) {       // on the map's middle
            wait();
            auto* c = w.explore_view()->canvas;
            QMouseEvent e(QEvent::MouseButtonDblClick, QPointF(c->rect().center()), c->mapToGlobal(QPointF(c->rect().center())),
                          Qt::LeftButton, Qt::LeftButton, Qt::NoModifier);
            QApplication::sendEvent(c, &e);
        } else if (st.if_contains("menu")) {               // the Explore menu opened: its items that are on, those marked
            json::array on, marked;
            for (QAction* m : w.menuBar()->actions())
                if (m->menu() && m->text().remove('&') == "Explore") {
                    emit m->menu()->aboutToShow();
                    for (QAction* a : m->menu()->actions()) {
                        if (a->isEnabled() && !a->isSeparator()) on.push_back(json::value(a->text().toStdString()));
                        if (a->isChecked()) marked.push_back(json::value(a->text().toStdString()));
                    }
                    emit m->menu()->aboutToHide();
                }
            note["menu"] = on, note["marked"] = marked;
        } else if (const json::value* v = st.if_contains("key")) {
            note["fired"] = press_keys(w, QKeySequence(QString::fromStdString(std::string(v->as_string()))));
        } else if (st.if_contains("snapshot") || st.if_contains("ics")) {     // a file chosen by hand (Snapshot…, ICs…)
            if (const json::value* f = st.if_contains("snapshot")) x->server_panel()->set_snapshot(std::string(f->as_string()));
            if (const json::value* f = st.if_contains("ics")) x->server_panel()->set_ics(std::string(f->as_string()));
        } else if (const json::value* v = st.if_contains("folders")) {               // the Settings window's
            const auto one = [&](const char* k) {
                const json::value* p = v->as_object().if_contains(k);
                return p ? std::string(p->as_string()) : std::string();
            };
            lamina::app::set_folders({one("scratch"), one("tessellation"), one("figures")}, nullptr);
        } else if (const json::value* v = st.if_contains("hover")) {
            const json::array& p = v->as_array();
            wait();
            if (auto& h = w.explore_view()->canvas->on_hover) h(int(p[0].to_number<int64_t>()), int(p[1].to_number<int64_t>()));
        } else if (const json::value* v = st.if_contains("click")) {
            const json::array& p = v->as_array();
            wait();
            if (auto& c = w.explore_view()->canvas->on_click_at) c(p[0].to_number<double>(), p[1].to_number<double>());
            wait_server();
        } else if (st.if_contains("wait_server")) {
            wait_server();
        } else if (const json::value* v = st.if_contains("subtab")) {
            // {"subtab": "Compare"}: the Explore controls' own page of that object name shown (a look at its layout)
            const QString name = QString::fromStdString(std::string(v->as_string())).toLower();
            for (QTabWidget* tw : x->findChildren<QTabWidget*>())
                for (int i = 0; i < tw->count(); i++)
                    if (tw->widget(i)->objectName() == name) tw->setCurrentIndex(i);
            QApplication::processEvents();
        } else if (const json::value* v = st.if_contains("drag")) {
            // [x0, y0, x1, y1] image pixels: a rectangle dragged on the map; an exact zoom waited for (5 min)
            const json::array& p = v->as_array();
            wait();
            if (auto& r = w.explore_view()->canvas->on_rect)
                r(p[0].to_number<double>(), p[1].to_number<double>(), p[2].to_number<double>(), p[3].to_number<double>());
            if (!st.contains("no_wait")) zoom_ended(), note["look"] = zoom_look;
            else QApplication::processEvents(), zoom_planned(st);          // (tests: what shows meanwhile)
            note["drawn"] = wait();
        } else if (const json::value* v = st.if_contains("wait3d")) {
            // the 3D view's request served and its picture settled (the volume's full picture, or the planes)
            QElapsedTimer t;
            t.start();
            note["settled"] = x->view3d_panel()->wait_settled(int(v->is_number() ? v->to_number<int64_t>() : 120000));
            note["waited_ms"] = int64_t(t.elapsed());
        } else if (const json::value* v = st.if_contains("turn3d")) {
            // [dx, dy] as a mouse drag of that many pixels (the view turns), then settled again
            const json::array& p = v->as_array();
            lamina::app::View3D* v3 = x->view3d_panel()->view();
            v3->cam.turn(p[0].to_number<double>(), p[1].to_number<double>());
            v3->update();
            note["settled"] = x->view3d_panel()->wait_settled(120000);
        } else if (const json::value* v = st.if_contains("gesture")) {
            // {"on": "map" | "3d", "scroll": [dx, dy] a trackpad's two fingers | "wheel": notches | "pinch": the change,
            // "ctrl": bool, "at": [x, y]} | "mouse": [["press" | "move" | "release" | "double", x, y], ..]: the events
            // themselves, sent to the picture
            const json::object& g = v->as_object();
            const bool on3d = g.at("on").as_string() == "3d";
            QWidget* to = on3d ? static_cast<QWidget*>(x->view3d_panel()->view()) : w.explore_view()->canvas;
            const auto two = [&](const char* k) {
                const json::array& a = g.at(k).as_array();
                return QPointF(a.at(0).to_number<double>(), a.at(1).to_number<double>());
            };
            const QPointF at = g.contains("at") ? two("at") : QRectF(to->rect()).center(), there = to->mapToGlobal(at);
            if (const json::value* m = g.if_contains("mouse")) {
                for (const json::value& ev : m->as_array()) {
                    const json::array& a = ev.as_array();
                    const auto& what = a.at(0).as_string();
                    const QPointF p(a.at(1).to_number<double>(), a.at(2).to_number<double>());
                    const bool move = what == "move", up = what == "release";
                    QMouseEvent e(move ? QEvent::MouseMove : up ? QEvent::MouseButtonRelease : what == "double" ? QEvent::MouseButtonDblClick
                                  : QEvent::MouseButtonPress, p, to->mapToGlobal(p), move ? Qt::NoButton : Qt::LeftButton,
                                  up ? Qt::NoButton : Qt::LeftButton, Qt::NoModifier);
                    QApplication::sendEvent(to, &e);
                }
            } else if (const json::value* p = g.if_contains("pinch")) {
                QNativeGestureEvent e(Qt::ZoomNativeGesture, QPointingDevice::primaryPointingDevice(), 2, at, at, there,
                                      p->to_number<double>(), QPointF());
                QApplication::sendEvent(to, &e);
            } else {
                const bool fingers = g.contains("scroll");
                const int turned = fingers ? 0 : int(std::lround(120 * g.at("wheel").to_number<double>()));
                const QPoint px = fingers ? two("scroll").toPoint() : QPoint(0, turned / 60);        // (a wheel has pixels on macOS)
                const QPoint angle = fingers ? 8 * px : QPoint(0, turned);
                QWheelEvent e(at, there, px, angle, Qt::NoButton, g.contains("ctrl") ? Qt::ControlModifier : Qt::NoModifier,
                              fingers ? Qt::ScrollUpdate : Qt::NoScrollPhase, false);
                QApplication::sendEvent(to, &e);
            }
            if (on3d) note["settled"] = x->view3d_panel()->wait_settled(120000);
        } else if (const json::value* v = st.if_contains("save3d")) {
            // {"path", "side"}: the 3D view's PNG (title, picture, colour bar)
            const json::object& sv = v->as_object();
            x->view3d_panel()->wait_settled(120000);
            const std::string path(sv.at("path").as_string());
            const json::value* side = sv.if_contains("side");
            x->view3d_panel()->save_png(path, side ? int(side->to_number<int64_t>()) : 0);
            note["saved"] = std::filesystem::exists(path);
        } else if (const json::value* v = st.if_contains("press")) {
            auto* b = qobject_cast<QAbstractButton*>(x->widget(std::string(v->as_string())));
            auto* menu = qobject_cast<QComboBox*>(x->widget(std::string(v->as_string())));     // (the entry shown, chosen again)
            note["pressed"] = menu || (b && b->isEnabled());
            if (b && b->isEnabled()) b->click();
            if (menu) emit menu->activated(menu->currentIndex());
            while ((x->server_panel()->looking() || x->server_panel()->checking()) && !st.contains("no_wait")) QApplication::processEvents(QEventLoop::AllEvents, 20);     // (its question)
            if (v->as_string() == "zoom_run") st.contains("no_wait") ? zoom_planned(st) : zoom_ended();
        } else if (const json::value* v = st.if_contains("save")) {
            // {"path", "how": ''|'screen'|'voids', "options": {...}}: the save, waited for ("no_wait" in the step: not)
            const json::object& sv = v->as_object();
            if (!st.contains("no_wait")) wait();
            if (const json::value* o = sv.if_contains("options")) x->set_save_options(o->as_object(), false);
            struct Answer {
                bool finished = false, ok = false;
                std::string msg;
            };
            const auto said = std::make_shared<Answer>();
            const json::value* how = sv.if_contains("how");
            x->save_to(std::string(sv.at("path").as_string()), how ? std::string(how->as_string()) : "",
                       [said](bool k, const std::string& m) { *said = {true, k, m}; });
            QElapsedTimer t;
            t.start();
            while (!st.contains("no_wait") && !said->finished && t.elapsed() < 300000) {
                QApplication::processEvents(QEventLoop::AllEvents, 50);
                QThread::msleep(5);
            }
            if (said->finished) {
                note["saved"] = said->ok;
                note["message"] = said->msg;
            }
        } else if (const json::value* v = st.if_contains("save_bundle")) {
            const json::object& sv = v->as_object();
            wait();
            try {
                x->finish_lines();
                x->write_bundle(std::string(sv.at("dir").as_string()),
                                lamina::app::save::options(sv.contains("options") ? sv.at("options") : json::object()));
                note["bundle"] = true;
            } catch (const std::exception& e) {
                note["bundle"] = false;
                note["error"] = e.what();
            }
        } else if (const json::value* v = st.if_contains("save_image")) {
            // {"to": a path, "filter": words}: Save image…, its file dialog answered so ("to" a name: in the folder it opens on)
            const json::object& sv = v->as_object();
            wait();
            const QString to = QString::fromStdString(std::string(sv.at("to").as_string()));
            x->on_file_dialog = [&](const QString& start, const QString& filters, QString* chosen) {
                note["start"] = start.toStdString();
                json::array f;
                for (const QString& t : filters.split(";;")) f.emplace_back(t.toStdString());
                note["filters"] = f;
                if (chosen && sv.contains("filter"))
                    *chosen = QString::fromStdString(std::string(sv.at("filter").as_string()));
                return to.isEmpty() ? QString() : QDir(QFileInfo(start).absolutePath()).filePath(to);
            };
            const auto say = x->status;
            x->status = [&](const std::string& m) { note["message"] = m; };
            x->save_image();
            wait();
            x->status = say;
            x->on_file_dialog = nullptr;
        } else if (const json::value* v = st.if_contains("save_dialog")) {
            // {"options": {...} (the options it opens with), "set": {widget: value}, "accept": bool}: the dialog's
            // options, preset, note and which widgets are enabled
            const json::object& sv = v->as_object();
            wait();
            if (const json::value* o = sv.if_contains("options")) x->set_save_options(o->as_object(), false);
            const bool accept = !sv.contains("accept") || sv.at("accept").as_bool();
            json::object seen;
            x->on_options_dialog = [&](lamina::app::save::OptionsDialog& d) {
                if (const json::value* set = sv.if_contains("set"))
                    for (const auto& [k, val] : set->as_object()) {
                        QWidget* wd = d.widget(std::string(k));
                        if (auto* c = qobject_cast<QComboBox*>(wd)) {
                            int i = c->findData(QString::fromStdString(std::string(val.as_string())));
                            c->setCurrentIndex(i < 0 ? c->findText(QString::fromStdString(std::string(val.as_string()))) : i);
                        } else if (auto* b = qobject_cast<QAbstractButton*>(wd)) {
                            b->setChecked(val.as_bool());
                        } else if (auto* sp = qobject_cast<QSpinBox*>(wd)) {
                            sp->setValue(int(val.to_number<int64_t>()));
                        } else if (auto* dsp = qobject_cast<QDoubleSpinBox*>(wd)) {
                            dsp->setValue(val.to_number<double>());
                        } else if (auto* le = qobject_cast<QLineEdit*>(wd)) {
                            le->setText(QString::fromStdString(std::string(val.as_string())));
                        }
                    }
                seen["options"] = d.options();
                const auto* pre = qobject_cast<QComboBox*>(d.widget("preset"));
                seen["preset"] = pre->currentData().toString().toStdString();
                json::array presets, margins;
                for (int i = 0; i < pre->count(); i++) presets.emplace_back(pre->itemData(i).toString().toStdString());
                const auto* mar = qobject_cast<QComboBox*>(d.widget("margins"));
                for (int i = 0; i < mar->count(); i++) margins.emplace_back(mar->itemData(i).toString().toStdString());
                seen["presets"] = presets, seen["margins"] = margins;
                seen["note"] = d.note_text();
                json::object en;
                for (const char* n : {"dpi", "match", "width", "pad", "title", "title_edit", "units", "colorbar", "colorbar_label",
                                      "panel_titles", "arrows", "voids", "critical", "unit", "save"})
                    en[n] = d.widget(n)->isEnabled();
                seen["enabled"] = en;
                if (const json::value* g = sv.if_contains("grab"))
                    d.grab().save(QString::fromStdString(std::string(g->as_string())), "PNG");
                return accept ? int(QDialog::Accepted) : int(QDialog::Rejected);
            };
            note["accepted"] = x->open_save_options();
            x->on_options_dialog = nullptr;
            note["dialog"] = seen;
            note["save_options"] = x->save_options();
        } else if (const json::value* v = st.if_contains("queued")) {
            if (v->is_string()) w.panel()->pause_queue();        // "paused": the jobs of the later steps stay in it
            json::array q;                                       // the jobs in the run queue, as kept
            for (const auto& j : w.panel()->queue()) q.push_back(j->to_dict());
            note["queue"] = q;
        } else if (const json::value* v = st.if_contains("state")) {
            (void)v;                // what a closing window remembers of Explore
            if (!no_wait) wait();
            note["state"] = x->state();
        } else if (const json::value* v = st.if_contains("restore")) {
            // as the first show of Explore in a new session: its output as it was ("maps": drawn for that); where outputs
            // are listed already, that output selected, then the rest
            const json::object& d = v->as_object();
            const json::value* r = d.if_contains("root");
            const std::string root = r && r->is_string() ? std::string(r->as_string()) : std::string();
            const int64_t maps = x->drawn_count();
            if (!x->has_outputs()) {
                x->open_state(d);
                if (st.contains("no_wait")) continue;
                wait();
                note["restored"] = !root.empty() && x->shown_root() == root;
            } else {
                x->remember_opened(d);
                x->refresh_outputs(root);
                wait();
                note["restored"] = x->restore_state(d);
            }
            wait();
            note["maps"] = x->drawn_count() - maps;
            note["output"] = x->has_outputs() ? json::value(x->shown_root()) : json::value(nullptr);
        } else if (const json::value* v = st.if_contains("runs")) {
            // All runs…: {"filter": words, "sort": column, "descending": bool, "select": root, "show": bool, "enter": bool (down
            // from the filter into the table, then Enter), "grab": file}
            const json::object& d = v->as_object();
            auto* window = w.open_runs();
            RunsTab* t = window->table();
            t->void_status = false;
            t->reload_now();
            QTableWidget* tab = t->table();
            if (const json::value* f = d.if_contains("filter")) t->filter()->setText(QString::fromStdString(std::string(f->as_string())));
            if (const json::value* c = d.if_contains("sort"))
                tab->sortByColumn(int(c->to_number<int64_t>()),
                                  d.if_contains("descending") && d.at("descending").as_bool() ? Qt::DescendingOrder : Qt::AscendingOrder);
            if (const json::value* s = d.if_contains("select")) t->select({std::string(s->as_string())});
            json::array rows;
            for (int r = 0; r < tab->rowCount(); r++) {
                json::array cells;
                for (int c = 0; c < tab->columnCount(); c++) cells.emplace_back(tab->item(r, c)->text().toStdString());
                rows.push_back(cells);
            }
            note["rows"] = rows;
            note["selected"] = t->selected() ? t->selected()->root : "";
            note["detail"] = t->detail()->toPlainText().toStdString();
            note["summary"] = t->summary()->text().toStdString();
            QApplication::processEvents();
            if (const json::value* g = d.if_contains("grab")) window->grab().save(QString::fromStdString(std::string(g->as_string())), "PNG");
            if (d.if_contains("show") || d.if_contains("enter")) {
                if (d.if_contains("show")) t->button("explore")->click();
                else press_key(t->filter(), Qt::Key_Down), press_key(tab, Qt::Key_Return);
                wait();
                note["output"] = x->dump().at("output");
            }
            window->close();
        } else if (const json::value* v = st.if_contains("open")) {
            // Open Output…: a grid file, a sidecar or a folder (the dialog's choice); a list: one right after the other.
            // "meanwhile": an output chosen while they are looked for
            bool opened = false;
            int left = 0;
            const auto open = [&](const json::value& path) {
                left++;
                x->open_path(std::string(path.as_string()), [&](bool ok) { opened = ok, left--; });
            };
            if (v->is_string()) open(*v);
            else for (const auto& path : v->as_array()) open(path);
            if (const json::value* s = st.if_contains("meanwhile")) x->select_root(std::string(s->as_string()));
            while (left > 0) QApplication::processEvents(QEventLoop::AllEvents | QEventLoop::WaitForMoreEvents);
            note["opened"] = opened;
            wait();
            note["output"] = x->dump().at("output");
        } else if (const json::value* v = st.if_contains("save_info")) {
            (void)v;
            wait();
            note["stem"] = x->save_stem();
            const auto c = x->save_context();
            note["context"] = json::object{{"grid", c.grid},         {"arrows", c.arrows}, {"voids", c.voids},
                                           {"critical", c.critical}, {"box", c.box},
                                           {"hubble", c.hubble ? json::value(*c.hubble) : json::value(nullptr)},
                                           {"auto_title", c.auto_title},
                                           {"pixels", c.pixels ? json::value(json::array{c.pixels->first, c.pixels->second})
                                                               : json::value(nullptr)}};
            note["describe"] = lamina::app::save::describe(x->save_options());
        } else if (st.if_contains("overflow")) {
            // the layout check: every visible page scroll area's widths, and each widget that reaches past its viewport
            wait();
            QApplication::processEvents();
            json::array areas;
            for (QScrollArea* sa : w.findChildren<QScrollArea*>()) {
                if (!sa->isVisible() || !sa->widget()) continue;
                QWidget* in = sa->widget();
                const int vp = sa->viewport()->width();
                json::array past;
                for (QWidget* c : in->findChildren<QWidget*>()) {
                    if (!c->isVisible() || c->width() <= 0) continue;
                    const int right = c->mapTo(in, QPoint(c->width(), 0)).x();
                    if (right <= vp + 1) continue;
                    QString text;
                    if (auto* b = qobject_cast<QAbstractButton*>(c)) text = b->text();
                    else if (auto* l = qobject_cast<QLabel*>(c)) text = l->text().left(40);
                    else if (auto* cb = qobject_cast<QComboBox*>(c)) text = cb->currentText().left(40);
                    past.push_back(json::object{{"class", c->metaObject()->className()}, {"text", text.toStdString()},
                                                {"right", right}, {"width", c->width()},
                                                {"min_hint", c->minimumSizeHint().width()},
                                                {"hint", c->sizeHint().width()},
                                                {"parent", std::string(c->parentWidget() ? c->parentWidget()->metaObject()->className() : "")}});
                }
                std::vector<std::pair<int, QWidget*>> wide;        // the widest minimums: what holds the page wide
                for (QWidget* c : in->findChildren<QWidget*>())
                    if (!c->isWindow()) wide.emplace_back(c->minimumSizeHint().width(), c);
                std::sort(wide.begin(), wide.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                json::array widest;
                for (size_t k = 0; k < wide.size() && k < 25; k++) {
                    QWidget* c = wide[k].second;
                    QString text;
                    if (auto* b = qobject_cast<QAbstractButton*>(c)) text = b->text();
                    else if (auto* l = qobject_cast<QLabel*>(c)) text = l->text().left(40);
                    else if (auto* cb = qobject_cast<QComboBox*>(c)) text = cb->currentText().left(40);
                    else if (auto* g = qobject_cast<QGroupBox*>(c)) text = g->title();
                    QString chain;          // its parents' classes up to the page (where it sits)
                    for (QWidget* p = c; p && p != in; p = p->parentWidget()) {
                        if (auto* g = qobject_cast<QGroupBox*>(p); g && p != c) chain += g->title() + "/";
                        if (auto* tw = p->parentWidget() ? qobject_cast<QTabWidget*>(p->parentWidget()->parentWidget())
                                                         : nullptr;
                            tw && tw->indexOf(p) >= 0)
                            chain += "[" + tw->tabText(tw->indexOf(p)) + "]/";
                    }
                    widest.push_back(json::object{{"class", c->metaObject()->className()}, {"min_hint", wide[k].first},
                                                  {"in", chain.toStdString()}, {"visible", c->isVisible()},
                                                  {"name", c->objectName().toStdString()}, {"text", text.toStdString()}});
                }
                json::array rows;               // the widest rows (box layouts) and what they hold
                for (QBoxLayout* L : in->findChildren<QBoxLayout*>()) {
                    if (L->minimumSize().width() < 330 || L->direction() > QBoxLayout::RightToLeft) continue;
                    QString what;
                    for (int k = 0; k < L->count(); k++)
                        if (QWidget* c = L->itemAt(k)->widget()) {
                            QString t = c->metaObject()->className();
                            if (auto* b = qobject_cast<QAbstractButton*>(c)) t += ":" + b->text().left(20);
                            else if (auto* l = qobject_cast<QLabel*>(c)) t += ":" + l->text().left(20);
                            what += t + QString("(%1) ").arg(c->minimumSizeHint().width());
                        }
                    rows.push_back(json::object{{"min", L->minimumSize().width()}, {"what", what.toStdString()}});
                }
                areas.push_back(json::object{{"rows", rows}, {"widest", widest}, {"scroll_width", sa->width()}, {"scroll_min_hint", sa->minimumSizeHint().width()},
                                             {"viewport", vp}, {"page_width", in->width()},
                                             {"page_min_hint", in->minimumSizeHint().width()}, {"past", past}});
            }
            json::array cut;                         // the left panel's controls and texts given less height than they need
            for (QWidget* c : w.job_tabs()->findChildren<QWidget*>()) {
                if (!c->isVisible() || qobject_cast<QComboBox*>(c->parentWidget()) || qobject_cast<QAbstractSpinBox*>(c->parentWidget())) continue;
                QString text;
                if (auto* b = qobject_cast<QAbstractButton*>(c)) text = b->text();
                else if (auto* l = qobject_cast<QLabel*>(c)) text = l->text().left(40);
                else if (auto* cb = qobject_cast<QComboBox*>(c)) text = cb->currentText().left(40);
                else if (!qobject_cast<QLineEdit*>(c) && !qobject_cast<QAbstractSpinBox*>(c)) continue;
                const int need = c->hasHeightForWidth() ? c->heightForWidth(c->width()) : c->minimumSizeHint().height();
                if (c->height() < need)
                    cut.push_back(json::array{c->metaObject()->className(), text.toStdString(), c->height(), need});
            }
            note["cut"] = cut;
            note["window"] = json::array{w.width(), w.minimumSizeHint().width()};
            if (auto* sp = qobject_cast<QSplitter*>(w.centralWidget())) {
                json::array sz;
                for (int v2 : sp->sizes()) sz.emplace_back(v2);
                note["split"] = sz;
                note["split_min"] = json::array{sp->widget(0)->minimumSizeHint().width(),
                                                sp->widget(1)->minimumSizeHint().width()};
                json::array right;          // the right side's widest minimums (its layouts' and widgets')
                std::vector<std::pair<int, QString>> rw;
                for (QWidget* c : sp->widget(1)->findChildren<QWidget*>())
                    if (c->isVisible()) {
                        QString t = c->metaObject()->className();
                        if (auto* b = qobject_cast<QAbstractButton*>(c)) t += ":" + b->text().left(20);
                        else if (auto* l = qobject_cast<QLabel*>(c)) t += ":" + l->text().left(30);
                        rw.emplace_back(std::max(c->minimumSizeHint().width(), c->minimumWidth()), t);
                    }
                for (QLayout* L : sp->widget(1)->findChildren<QLayout*>()) {
                    QString what;
                    for (int k = 0; k < L->count() && k < 8; k++)
                        if (QWidget* c = L->itemAt(k)->widget()) what += QString(c->metaObject()->className()) + QString("(%1) ").arg(c->minimumSizeHint().width());
                    rw.emplace_back(L->minimumSize().width(), "layout " + what);
                }
                std::sort(rw.begin(), rw.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                for (size_t k = 0; k < rw.size() && k < 14; k++)
                    right.push_back(json::array{json::value(rw[k].first), json::value(rw[k].second.toStdString())});
                note["right_widest"] = right;
            }
            note["overflow"] = areas;
        } else if (const json::value* v = st.if_contains("fields")) {
            set_rows(w, v->as_array());        // the rows of any tab
        } else if (const json::value* v = st.if_contains("job_tabs")) {
            note["job_tabs"] = do_steps(w, v->as_array());
        } else if (st.if_contains("widgets")) {
            // Explore's controls, its map's side and the run panel with its tabs, as widget dumps
            wait();
            note["controls"] = lamina::app::dump_widget(x);
            note["view"] = lamina::app::dump_widget(w.explore_view());
            note["panel"] = lamina::app::dump_widget(w.panel());
        } else if (const json::value* v = st.if_contains("results")) {
            // {"results": "Runs", "row": n, "enter": true, "button": its text, "dialog": FILE.png}: that tab of the run panel, a
            // row of its table ("rows": several), Enter there, its button; "dialog": the window the button opens, drawn and dumped, then
            // cancelled, or accepted with the ticks of these texts, "tick": [texts] (the queue is paused before)
            QTabWidget* r = w.panel()->results();
            for (int i = 0; i < r->count(); i++)
                if (r->tabText(i).startsWith(QString::fromStdString(std::string(v->as_string())))) r->setCurrentIndex(i);
            auto* table = r->currentWidget()->findChild<QTableWidget*>();
            if (const json::value* k = st.if_contains("row"); k && table) table->selectRow(int(k->to_number<int64_t>()));
            if (const json::value* k = st.if_contains("rows"); k && table) {
                table->clearSelection();
                for (const auto& n : k->as_array())
                    table->selectionModel()->select(table->model()->index(int(n.to_number<int64_t>()), 0), QItemSelectionModel::Select | QItemSelectionModel::Rows);
            }
            wait();                                 // (which buttons these rows have)
            if (r->currentWidget() == w.runs()) {
                json::array status;
                for (int i = 0; i < table->rowCount(); i++)
                    if (const auto* it = table->item(i, lamina::app::C_STATUS))
                        status.push_back(json::array{json::value(it->text().toStdString()), json::value(it->toolTip().toStdString())});
                note["status"] = status;
            }
            if (st.contains("enter") && table) {
                press_key(table, Qt::Key_Return);
                wait();
                note["tab"] = w.job_tabs()->current_tab();
                note["output"] = x->dump().at("output");
            }
            std::vector<std::string> ticks;
            if (const json::value* k = st.if_contains("tick")) {
                for (const auto& t : k->as_array()) ticks.emplace_back(t.as_string());
                w.panel()->pause_queue();
            }
            const std::string to = str_of(st, "dialog"), button = str_of(st, "button");
            auto dialog = std::make_shared<json::value>();
            QTimer answer;
            answer.setInterval(200);
            if (!to.empty()) {
                QObject::connect(&answer, &QTimer::timeout, &w, [dialog, to, ticks, &answer] {
                    auto* d = qobject_cast<QDialog*>(QApplication::activeModalWidget());
                    if (!d) return;
                    answer.stop();
                    for (auto* b : d->findChildren<QCheckBox*>())
                        if (std::find(ticks.begin(), ticks.end(), b->text().toStdString()) != ticks.end()) b->setChecked(true);
                    *dialog = lamina::app::dump_widget(d);
                    d->grab().save(QString::fromStdString(to), "PNG");
                    if (ticks.empty()) d->close();
                    else d->accept();
                });
                answer.start();
            }
            for (auto* b : r->currentWidget()->findChildren<QPushButton*>())
                if (!button.empty() && b->text().toStdString() == button) b->click();
            wait();                                 // (what the window says is looked up first)
            if (!dialog->is_null()) note["dialog"] = *dialog;
            if (!ticks.empty()) {
                json::array jobs;
                for (const auto& j : w.panel()->queue()) jobs.emplace_back(j->title);
                note["queue"] = jobs;
            }
            QApplication::processEvents();
        } else if (const json::value* v = st.if_contains("add_preset")) {
            // {"add_preset": {"menu", "id", "name", "needs": [keys]}}: a preset that is grey while its output lacks one of them
            const auto& d = v->as_object();
            lamina::app::ViewPreset p;
            p.id = str_of(d, "id"), p.name = str_of(d, "name"), p.menu = str_of(d, "menu");
            for (const auto& k : d.at("needs").as_array()) p.needs.emplace_back(k.as_string());
            p.why = [x, needs = p.needs] {
                const auto s = x->missing_shown();
                std::vector<std::string> keys;
                std::copy_if(needs.begin(), needs.end(), std::back_inserter(keys), [&](const std::string& k) { return !s.out->has(k); });
                const auto lacks = lamina::explore::needs::missing(s.out, keys, s.all, s.at);
                return lacks.empty() ? std::string() : "needs: " + lacks.front().label;
            };
            x->add_preset(std::move(p));
        } else if (const json::value* v = st.if_contains("missing")) {
            // {"missing": the menu, "dialog": FILE.png, "tick": [texts], "make": true, "answer": to the question before grids are
            // replaced}: the window of the button "Missing…" beside it
            auto* b = dynamic_cast<lamina::app::MissingPresets*>(x->widget("missing_" + std::string(v->as_string())));
            w.panel()->pause_queue();
            b->click();
            if (QDialog* d = b->window()) {
                if (const json::value* t = st.if_contains("tick"))
                    for (const auto& name : t->as_array())
                        for (auto* c : d->findChildren<QCheckBox*>())
                            if (c->text().toStdString() == name.as_string() && !c->isChecked()) c->click();
                QApplication::processEvents();
                note["dialog"] = lamina::app::dump_widget(d);
                if (const std::string to = str_of(st, "dialog"); !to.empty()) d->grab().save(QString::fromStdString(to), "PNG");
                w.job_tabs()->ask = [&](const QString& title, const QString& text, const QString& yes) {
                    note["asked"] = json::array{json::value(title.toStdString()), json::value(text.toStdString()), json::value(yes.toStdString())};
                    const json::value* a = st.if_contains("answer");
                    return a && a->is_bool() && a->as_bool();
                };
                if (st.contains("make")) d->accept();
                else d->reject();
                w.job_tabs()->ask = [](const QString&, const QString&, const QString&) { return false; };
                QApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
            }
            json::array jobs;
            for (const auto& j : w.panel()->queue()) jobs.push_back(json::object{{"title", j->title}, {"kind", j->kind}, {"spec", j->spec}});
            note["queue"] = jobs;
        } else if (st.contains("void_tables")) {
            // {"void_tables": 1}: the tree, the voids inside voids and the fates of the output shown, asked for as the presets do; nothing waits for them
            namespace tables = lamina::explore::tables;
            const auto s = x->missing_shown();
            const double box = s.out && s.out->box ? s.out->length()[0] : 0;
            json::array a;
            for (const auto& got : {x->void_tables()->tree(s.out, tables::tree_smoothing(box)), x->void_tables()->tree(s.out, tables::inside_smoothing(box), tables::kCells),
                                    x->void_tables()->fates(lamina::explore::needs::run_of(s.out, s.all), tables::fates_smoothing(box), tables::kCells)})
                a.push_back(json::object{{"file", got.file}, {"ready", got.ready()}, {"why", got.why}});
            note["void_tables"] = a;
            x->void_tables()->stop();
        } else if (const json::value* v = st.if_contains("job")) {
            // {"job": {"kind", "spec"}, "next": a button of the green box}: run to its end, Explore's menus filled again
            RunPanel* p = w.panel();
            const auto wait_for = [](const std::function<bool()>& busy) {
                while (busy()) QApplication::processEvents(QEventLoop::AllEvents, 20), QThread::msleep(5);
            };
            if (v->is_object()) {
                p->start(RunPanel::job_to_run(lamina::jobqueue::Built::of(str_of(v->as_object(), "kind"), v->as_object().at("spec").as_object())));
                note["red_while_running"] = p->failure_text().toStdString();
                wait_for([&] { return p->running() || x->listing() || !w.settled(); });
            }
            note["red"] = p->failure_text().toStdString();
            note["green"] = p->next_text().toStdString();
            json::array listed;
            const auto* snaps = qobject_cast<QComboBox*>(x->widget("snap"));
            for (int i = 0; snaps && i < snaps->count(); i++) listed.push_back(json::value(snaps->itemText(i).toStdString()));
            note["listed"] = listed;
            if (const std::string g = str_of(st, "grab"); !g.empty()) w.grab().save(QString::fromStdString(g), "PNG");
            const std::string next = str_of(st, "next");
            for (auto* b : p->findChildren<QPushButton*>())
                if (!next.empty() && b->isVisibleTo(p) && b->text().toStdString() == next) {
                    b->click();
                    break;
                }
            note["job_tab"] = w.job_tabs()->current_tab();
            note["job_snapshots"] = json::value_from(w.job_tabs()->spec.snapshots);
        } else if (const json::value* v = st.if_contains("job_pages")) {
            // {"job_pages": [page, ...]}: these pages of the job tabs once all is there that they ask for, as --dump-tabs has them
            json::array pages;
            for (const auto& i : v->as_array()) {
                w.job_tabs()->set_current_tab(int(i.to_number<int64_t>()));
                do wait();
                while (w.job_tabs()->planning() && (QThread::msleep(5), true));
                pages.push_back(page_state(w, int(i.to_number<int64_t>())));
            }
            note["job_pages"] = pages;
        } else if (const json::value* v = st.if_contains("runs_tab")) {
            // {"runs_tab": filter}: the Runs tab after a scan: its rows, and how many of them it had already (tests)
            RunsTab* t = w.runs();
            t->void_status = false;
            w.panel()->results()->setCurrentWidget(t);
            t->filter()->setText(QString::fromStdString(std::string(v->as_string())));
            std::set<const QTableWidgetItem*> had;
            for (int r = 0; r < t->table()->rowCount(); r++) had.insert(t->table()->item(r, 0));
            t->reload();
            wait();
            json::array rows;
            int64_t kept = 0;
            for (int r = 0; r < t->table()->rowCount(); r++) {
                json::array cells;
                for (int c = 0; c < t->table()->columnCount(); c++) cells.emplace_back(t->table()->item(r, c)->text().toStdString());
                rows.push_back(cells);
                kept += int64_t(had.count(t->table()->item(r, 0)));
            }
            note["rows"] = rows, note["kept"] = kept;
        } else if (const json::value* v = st.if_contains("figures_tab")) {
            // {"figures_tab": filter, "roots": [folder, ...], "row": n}: the Figures tab with all figures of these folders:
            // its list, and the figure in that row with the size of its picture
            FiguresTab* f = w.figures();
            w.panel()->results()->setCurrentWidget(f);
            if (st.contains("roots")) {
                f->show_run(0, json::value_to<std::vector<std::string>>(st.at("roots")));
                wait();
            }
            f->findChild<QLineEdit*>()->setText(QString::fromStdString(std::string(v->as_string())));
            if (const json::value* r = st.if_contains("row")) f->list()->setCurrentRow(int(r->to_number<int64_t>()));
            wait();
            json::array names;
            for (int i = 0; i < f->list()->count(); i++) names.emplace_back(f->list()->item(i)->text().toStdString());
            const QPixmap shown = f->preview()->pixmap();
            note["figures"] = names;
            note["preview"] = shown.isNull() ? json::value(f->preview()->text().toStdString()) : json::array{shown.width(), shown.height()};
        } else if (const json::value* v = st.if_contains("export_to")) {
            // {"export_to": folder, "what": "figures" | "all figures" | "commands" | "asked", what an earlier step asked for}: the file
            // dialog's folder, then this one chosen
            const QString to = QString::fromStdString(std::string(v->as_string()));
            const std::string what = str_of(st, "what");
            auto starts = std::make_shared<json::array>();
            auto* answer = new QTimer(&w);
            QObject::connect(answer, &QTimer::timeout, &w, [starts, to] {
                auto* d = qobject_cast<QDialog*>(QApplication::activeModalWidget());
                if (auto* f = qobject_cast<QFileDialog*>(d)) {
                    starts->push_back(json::value(f->directory().absolutePath().toStdString()));
                    const QString name = QFileInfo(f->selectedFiles().value(0)).fileName();
                    f->setDirectory(to);
                    if (f->fileMode() != QFileDialog::Directory) f->selectFile(to + "/" + name);
                }
                if (d) QTimer::singleShot(0, d, [d] {       // (a question that it asks in turn: at the next tick)
                    auto* box = qobject_cast<QMessageBox*>(d);
                    if (box && box->button(QMessageBox::Yes)) box->button(QMessageBox::Yes)->click();
                    else d->accept();
                });
            });
            answer->start(300);
            if (what == "commands") w.export_job();
            else if (what != "asked") w.figures()->export_figures(what == "all figures");
            wait();                                 // (the commands are worked out before they are asked about)
            delete answer;
            note["starts"] = *starts;
        } else if (const json::value* v = st.if_contains("quiet")) {
            // {"quiet": milliseconds at most}: until nothing is left to make ahead (quiet_work.h); what was made so far
            auto& quiet = lamina::app::QuietWork::app();
            QElapsedTimer clock;
            for (clock.start(); clock.elapsed() < v->to_number<int64_t>() && !quiet.idle();)
                QApplication::processEvents(QEventLoop::AllEvents, 20), QThread::msleep(2);
            note["quiet_idle"] = quiet.idle();
            note["quiet_made"] = json::value_from(quiet.made());
        } else if (const json::value* v = st.if_contains("drag_left")) {
            // the left panel's edge dragged to that place, as the mouse does
            if (auto* sp = dynamic_cast<PanelSplitter*>(w.centralWidget())) sp->drag_to(int(v->to_number<int64_t>()));
        } else if (const json::value* v = st.if_contains("open_groups")) {
            // every folding group of the tabs opened or folded
            for (auto* g : w.findChildren<QGroupBox*>())
                if (auto* c = dynamic_cast<lamina::app::Collapsible*>(g)) c->set_open(v->as_bool());
            QApplication::processEvents();
        } else if (const json::value* v = st.if_contains("figure_set")) {
            w.job_tabs()->show_figure_set(std::string(v->as_string()));
            QApplication::processEvents();
        } else if (const json::value* v = st.if_contains("popup")) {
            // a menu's open list as an image: {"popup": the widget, "to": file}; "items": its lines as the Mac's own menus ask
            // for them (Qt::EditRole)
            auto* c = qobject_cast<QComboBox*>(x->widget(std::string(v->as_string())));
            json::array items;
            for (int i = 0; i < c->count(); i++) items.emplace_back(c->itemData(i, Qt::EditRole).toString().toStdString());
            note["items"] = items;
            if (const json::value* to = st.if_contains("to")) {
                c->showPopup();
                QApplication::processEvents();
                c->view()->window()->grab().save(QString::fromStdString(std::string(to->as_string())), "PNG");
                c->hidePopup();
            }
        } else if (const json::value* v = st.if_contains("grab")) {
            if (!no_wait) wait();
            QApplication::processEvents();
            w.explore_view()->canvas->finish_strokes();     // (the canvas may have another size since the wait)
            const QString path = QString::fromStdString(std::string(v->as_string()));
            note["grabbed"] = w.grab().save(path, "PNG");
            int k = 0;              // the dialogs open over it (the critical points' distributions): beside it
            for (QWidget* t : QApplication::topLevelWidgets())
                if (t != &w && t->isVisible() && qobject_cast<QDialog*>(t))
                    t->grab().save(QString(path).replace(".png", QString("-%1.png").arg(++k)), "PNG");
        }
        if (!no_wait && !wait()) {
            std::cerr << "lamina-app: a map was not drawn within 2 minutes" << std::endl;
            return 1;
        }
        if (step_times) {                   // the map and its bar painted too: what the eye waits for
            pulse->seen();
            note["stall_ms"] = double(pulse->longest) / 1000;
            note["read_mb"] = disk_mb() - read_before;
            w.explore_view()->canvas->finish_strokes();
            w.explore_view()->canvas->repaint();
            w.explore_view()->colorbar->repaint();
            note["ms"] = double(step_clock.elapsed());
            if (const auto f = x->first_look())   // first drawn in colours or with lines for now: when that showed
                note["first_ms"] = double(std::chrono::duration_cast<std::chrono::milliseconds>(*f - step_start).count());
        }
        if (!asked_long.empty()) note["asked"] = asked_long;
        asked_long.clear();
        if (!asked_heavy.empty()) note["asked_heavy"] = asked_heavy;      // (any step: a search, a load, a zoom)
        asked_heavy.clear();
        if (const json::value* v = st.if_contains("dump"); v && v->as_bool()) {
            json::object d = x->dump();
            d["tab"] = w.job_tabs()->current_tab();
            d["right"] = w.explore_view()->isVisible() ? "explore" : "panel";
            d["status_bar"] = w.statusBar()->currentMessage().toStdString();
            for (auto& [k, val] : note) d[k] = val;
            out.push_back(d);
        } else if (!note.empty()) {
            out.push_back(note);
        }
    }
    std::cout << lamina::py_json_dumps(out) << std::endl;
    return 0;
}

// The checkout the app works in when LAMINA_REPO is not set: the executable's folder (./lamina-app), or for an app
// bundle (<bundle>/Contents/MacOS/lamina-app) the path in its Resources/repo-path: absolute for the bundle
// scripts/install_gui_app.sh makes, relative to Resources for the installer's self-contained one (scripts/package)
std::string repo_of_exe(const std::string& self) {
    if (self.empty()) return ".";
    const std::string dir = self.substr(0, self.rfind('/'));
    const std::string mac = "/Contents/MacOS";
    if (dir.size() > mac.size() && dir.compare(dir.size() - mac.size(), mac.size(), mac) == 0) {
        const std::string res = dir.substr(0, dir.size() - mac.size()) + "/Contents/Resources";
        std::ifstream in(res + "/repo-path");
        std::string line;
        if (in && std::getline(in, line) && !line.empty()) return lamina_is_abs(line) ? line : res + "/" + line;
    }
    return dir;
}

// A packaged app (scripts/package) carries <repo>/package.env: KEY=VALUE lines that set what a checkout finds in
// itself but a read-only install cannot hold (the figure root, the analysis cache, the bundled Python). Each applies
// only where the variable is unset or empty, so the user's own settings win; KEY+=VALUE instead puts VALUE in front
// of a search path (PATH: the bundled wget). '~/' is the home folder and @REPO@ the repo. Set before anything reads
// them, and inherited by every job the app starts.
void apply_package_env(const std::string& repo) {
    std::ifstream in(repo + "/package.env");
    std::string line;
    const char* home = std::getenv("HOME");
    while (in && std::getline(in, line)) {
        const auto eq = line.find('=');
        if (line.empty() || line[0] == '#' || eq == std::string::npos || eq == 0) continue;
        const bool prepend = line[eq - 1] == '+';
        const std::string key = line.substr(0, prepend ? eq - 1 : eq);
        std::string val = line.substr(eq + 1);
        if (val.rfind("~/", 0) == 0 && home && *home) val = std::string(home) + val.substr(1);
        for (size_t at; (at = val.find("@REPO@")) != std::string::npos;) val.replace(at, 6, repo);
        const char* have = std::getenv(key.c_str());
        if (prepend) {
#ifdef _WIN32
            if (have && *have) val += std::string(";") + have;     // (Windows' search-path separator)
#else
            if (have && *have) val += std::string(":") + have;
#endif
        } else if (have && *have) {
            continue;
        }
        setenv(key.c_str(), val.c_str(), 1);
    }
#ifdef __APPLE__
    // an app opened from the Finder has the system's folders only: Homebrew's mpirun and wget, after everything else
    if (in.is_open()) {
        const char* path = std::getenv("PATH");
        setenv("PATH", (std::string(path && *path ? path : "/usr/bin:/bin:/usr/sbin:/sbin") + ":/opt/homebrew/bin:/usr/local/bin").c_str(), 1);
    }
#endif
}

// --draw-figure: a kept figure folder drawn with the app's own drawer (figure_draw.h), the answer as one JSON line
static int draw_figure(const std::string& folder, const std::string& out) {
    namespace sv = lamina::app::save;
    QElapsedTimer t;
    t.start();
    sv::prepare_native_fonts();
    const sv::NativeResult r = sv::draw_native(folder, out);
    static const char* names[] = {"written", "failed", "too_large", "unsupported"};
    const json::object o{{"status", names[int(r.status)]}, {"text", r.text}, {"note", r.note},
                         {"seconds", double(t.nsecsElapsed()) * 1e-9}};
    std::cout << json::serialize(o) << std::endl;
    return r.status == sv::NativeResult::Status::written ? 0 : 1;
}

static int run_app(int argc, char** argv) {
    lamina::ignore_sigpipe();               // (a write to a program that has gone fails, and is said)
    Options o;
    if (!parse(argc, argv, o)) {
        std::cerr << kUsage << std::endl;
        return 2;
    }
    lamina::fftw_shared();
    // spin boxes read and show '2.00', as every label does (not the system's '2,00'): before any widget exists
    QLocale::setDefault(QLocale::c());
    if ((!o.make_icon.empty() || !o.draw_figure.empty()) && !std::getenv("QT_QPA_PLATFORM"))
        setenv("QT_QPA_PLATFORM", "offscreen", 1);
    QApplication app(argc, argv);
    std::setlocale(LC_NUMERIC, "C");        // (Qt takes the user's: "0.5" is no number in one with a decimal comma)
    QCoreApplication::setOrganizationName("Lamina");
    QCoreApplication::setOrganizationDomain("lamina.local");
    QCoreApplication::setApplicationName("Lamina");
    if (!o.make_icon.empty()) return lamina::app::make_icon(o.make_icon, o.iconset);
    if (!o.volume_check.empty()) return lamina::app::volume_check(o.volume_check);
    if (!o.gpu_check.empty()) return lamina::app::gpu_sums_check(o.gpu_check);
    if (!o.stroke_check.empty()) return lamina::app::stroke_check(std::atoi(o.stroke_check.c_str()));
    lamina::app::start_gpu_sums();          // Explore's mean-field passes on the GPU where there is one
    // (its thread ended, and the 3D view's graphics objects freed, after the main window and before the application,
    // whichever way main returns: freed after it, as statics are, OpenGL's crash)
    struct StopGpu {
        ~StopGpu() {
            lamina::app::stop_gpu_sums();
            lamina::app::VolumeGpu::shut();
        }
    } stop_gpu_at_end;
    // ... and stopped as soon as the application quits, before the window is torn down: a GPU pass under way then
    // ends within a few slabs instead of holding the window's background work (and the quit) until it is done
    QObject::connect(&app, &QCoreApplication::aboutToQuit, [] { lamina::app::stop_gpu_sums(); });
    QApplication::setWindowIcon(QIcon(QPixmap::fromImage(lamina::app::draw_icon(256))));
    {
        lamina::jobs::Places places;
        if (const char* r = std::getenv("LAMINA_REPO"); r && *r) places.repo = r;
        else places.repo = repo_of_exe(lamina::self_exe_path());
        apply_package_env(places.repo);
        // the analysis Python the commands name: $PYTHON, else the python3 on PATH or the GUI venv that has the
        // packages (runspec.analysis_python)
        lamina::jobs::set_places(places);
        lamina::jobs::find_python_in_background();
    }
    if (!o.draw_figure.empty()) return draw_figure(o.draw_figure, o.draw_figure_out);
    const bool test = !o.run_steps.empty() || !o.run_queue.empty() || !o.dump_tabs.empty() || o.dump_runs ||
                      o.dump_running || !o.screenshot.empty() || !o.dump_setup.empty() || !o.dump_twin.empty() || !o.dump_quijote.empty() ||
                      !o.explore_steps.empty();
    // (these windows read what they ask for before they go on)
    lamina::app::Looks::at_once = test && o.explore_steps.empty();
    MainWindow w(o, test);
    if (!o.explore_steps.empty()) return explore_steps(w, o.explore_steps);
    if (!o.dump_tabs.empty()) return dump_tabs(w, o.dump_tabs);
    if (!o.dump_setup.empty()) return dump_setup(o.dump_setup);
    if (!o.dump_twin.empty()) return dump_twin(w, o.dump_twin);
    if (!o.dump_quijote.empty()) return dump_quijote(w, o.dump_quijote);
    if (!o.run_steps.empty()) return run_steps(w, o.run_steps);
    if (!o.run_queue.empty()) return run_queue(w, o.run_queue);
    if (o.dump_runs) return dump_runs(w, o.dump_voids);
    if (o.dump_running) return dump_running(w);
    if (!o.screenshot.empty()) {
        w.runs()->reload_now();
        w.running()->poll_now();
        w.show();
        QTimer::singleShot(300, &w, [&] {
            const bool ok = w.grab().save(QString::fromStdString(o.screenshot), "PNG");
            QApplication::exit(ok ? 0 : 1);
        });
        return app.exec();
    }
    lamina::machine::processes_polled(6);                // (the Running now tab reads them every 5 s: the others take what it read)
    w.start_up();
    if (o.setup || w.first_run()) QTimer::singleShot(300, &w, [&w] { w.run_setup(); });
    return app.exec();
}

// (left without destroying what is static: a search of the disk, in a thread of its own, may be under way and uses it)
int main(int argc, char** argv) {
    const int rc = run_app(argc, argv);
    std::cout.flush();
    std::fflush(nullptr);
    std::_Exit(rc);
}
