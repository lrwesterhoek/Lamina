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
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <optional>
#include <tuple>
#include <vector>

#include <filesystem>
#include <fstream>
#include <iterator>

#include <QAction>
#include <QActionGroup>
#include <QWhatsThis>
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
#include <QKeyEvent>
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
#include "../analysis/proc.h"
#include "../analysis/run_layout.h"
#include "../analysis/util.h"
#include "figures_tab.h"
#include "job_tabs.h"
#include "mean_field_extras.h"
#include "widgets.h"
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
#include "explore_runs.h"
#include "explore_tab.h"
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

namespace {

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
    std::string run_steps, run_queue, dump_tabs, dump_setup, dump_twin, dump_quijote, explore_steps, volume_check, gpu_check;
    std::string stroke_check;
    std::string make_icon, iconset;
    std::string draw_figure, draw_figure_out;
    bool setup = false;
};

const char* kUsage =
    "usage: lamina-app [--root DIR] [--dir DIR]... [--dump-runs | --dump-voids | --dump-running | --screenshot FILE |\n"
    "                  --run-steps FILE.json | --run-queue FILE.json | --dump-tabs FILE.json]\n\n"
    "Lamina's desktop app. --root is the data root (default: the one chosen in the app, else $LAMINA_DATA_ROOT);\n"
    "each --dir adds a custom-snapshot output folder to the Runs and Running now tabs. --dump-runs prints the Runs\n"
    "table and each run's details instead of opening the window (--dump-voids: with each run's void catalogue state\n"
    "first, and the Voids column), --dump-running the Running now table (each row\n"
    "after its output path), its note and the memory strip; --screenshot draws the window into a PNG file and quits;\n"
    "--run-steps runs the job a JSON file describes ({steps: [{label, argv, env, tee, after}], grids_sim,\n"
    "total_snaps, total_known, stop_when}) in the run panel and prints the panel's texts when it ends;\n"
    "--run-queue runs a saved queue ({queue: [entries], stop_on_fail, wait, start}) the same way; --dump-tabs loads\n"
    "jobs into the job tabs ({jobs: {spec, pipeline, plots, data, custom}, tabs: [0..4]}) and prints each tab's\n"
    "widgets, the data panel's and the run panel's checks as JSON. --explore-steps opens the Explore tab and runs the\n"
    "steps a JSON file lists ({steps: [{set: {widget: value}} | {select: root} | {runs_explore: root} | {key: 'Right'}\n"
    "| {focus: widget} | {hover: [x, y]} | {click: [x, y]} | {press: button} | {refresh: true} | {tab: n} |\n"
    "{grab: FILE.png} | {dump: true}]}), waiting\n"
    "for each map, and prints the dumps as JSON. --volume-check draws the level cubes a JSON file lists on the GPU and\n"
    "with the CPU's reference ray-march and prints how far apart they are (tests). --gpu-check FILE.json makes the\n"
    "mean-field gradient planes it lists ({output, planes: [[axis, index]], kept_gb}) on the CPU and the GPU and prints\n"
    "how far apart they are and their times (tests). --stroke-check N draws N pictures of random lines with Qt and with\n"
    "Lamina's own filler and prints how far apart they are (tests).\n--dump-twin FILE.json fills the New simulation window ({data_root,\n"
    "make: twin | gpc | set, sim, boxes, keep, code, particles, redshifts, folder, check, monofonic, gadget, ics_only,\n"
    "later: [{...}, ...] (more of these in turn, and look, ended, data_root, files, click, wait),\n"
    "type: {field: keys}, write, busy, going, queue, run, use, grab: FILE.png}) and prints its widgets, the jobs its Run\n"
    "and Add to queue buttons hand over and, with use, the Grids tab's own-file job after its Use button (tests); with\n"
    "zoom ({data_root, twin, find, row, refine, redshifts, folder, estimate, queue, run, use, grab}) the same of the Zoom\n"
    "window instead. --dump-quijote FILE.json does so for the Quijote box window ({data_root, set, run_no, into,\n"
    "snapdir_00X, ics, delete_source, queue, run, use, grab}).\n"
    "--make-icon OUT.png [--iconset DIR]\n"
    "draws the app's icon (1024 px; DIR: the sizes of a macOS .iconset) and quits (scripts/install_gui_app.sh).\n"
    "--draw-figure FOLDER OUT draws a saved figure's folder (kept with LAMINA_KEEP_FIGURE_DATA=1) into OUT with the\n"
    "app's own drawer and prints {status, text, note, seconds} (tests, timing).";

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
    MainWindow(const Options& o, bool test) : opts_(o) {
        setWindowTitle("Lamina");
        setLocale(QLocale::c());
        settings_ = test ? nullptr : new QSettings(this);
        panel_ = new RunPanel;
        tabs_ = new JobTabs(panel_, settings_);
        restore_jobs();
        results_ = panel_->results();
        figures_ = new FiguresTab;
        results_->addTab(figures_, "Figures");
        runs_ = new RunsTab([this] { return root(); }, [this] { return dirs(); });
        runs_->on_message = [this](const std::string& m) { statusBar()->showMessage(QString::fromStdString(m), 8000); };
        results_->addTab(runs_, "Runs");
        results_->setTabToolTip(results_->indexOf(runs_),
                                "Every run on disk: settings, time, memory, size, and outputs to look at before use");
        running_ = new RunningTab([this] { return root(); }, [this] { return dirs(); });
        running_->on_message = runs_->on_message;
        results_->addTab(running_, "Running now");
        results_->setTabToolTip(results_->indexOf(running_),
                                "Every DTFE / PS-DTFE run on this machine, wherever it was started (a terminal, nohup, "
                                "this app): progress, ETA, memory");
        lamina::app::size_by_current_page(results_);
        mem_strip_ = new QLabel;
        mem_strip_->setStyleSheet("color: gray");
        mem_strip_->setToolTip("Free memory (what the other programs leave), swap in use, and the DTFE / PS-DTFE "
                               "programs running on this machine with their resident memory");
        statusBar()->addPermanentWidget(mem_strip_);
        running_->on_memory = [this](const std::string& t) { mem_strip_->setText(QString::fromStdString(t)); };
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
        tabs_->status_message = runs_->on_message;
        runs_->on_load_settings = [this](const lamina::runlog::RunRecord& r) { tabs_->load_run_settings(r); };
        runs_->on_build_voids = [this](const lamina::runlog::RunRecord& r) { queue_void_build(r); };
        runs_->on_build_meanfield = [this](const lamina::runlog::RunRecord& r) { queue_meanfield_build(r); };
        runs_->on_build_copies = [this](const lamina::runlog::RunRecord& r) { queue_copies_build(r); };
        tabs_->custom_output_dirs = [this] { return dirs(); };
        tabs_->on_save = [this] { save_jobs(); };
        panel_->on_run = [this] { run_current(false); };
        panel_->on_enqueue = [this] { run_current(true); };
        panel_->on_state = [this] {
            // a job's start: the time the Figures tab lists what it wrote since
            if (panel_->running() && !was_running_) {
                job_start_ = double(QDateTime::currentMSecsSinceEpoch()) / 1000.0;
                if (panel_->last_job().kind == "custom") register_custom_output(false);
                job_memory(true);
            } else if (!panel_->running() && was_running_) {
                job_memory(false);
            }
            was_running_ = panel_->running();
            tabs_->refresh();
            refresh_windows();
        };
        panel_->on_finished = [this](const lamina::jobrun::Finish& f) {
            const auto& job = panel_->last_job();
            tabs_->after_job(job.kind);
            if (results_->currentWidget() == runs_) runs_->reload();
            if (job.kind == "custom" && f.ok == f.steps) register_custom_output(true);
            std::vector<std::string> roots = {tabs_->plots.figures_root_, tabs_->pipe.figures_root_};
            if (const json::value* r = job.spec.if_contains("figures_root"); r && r->is_string() && !r->as_string().empty())
                roots.emplace_back(r->as_string());
            const int count = figures_->show_run(job_start_, roots);
            const int i = results_->indexOf(figures_);
            results_->setTabText(i, count ? QString("Figures (%1 new)").arg(count) : QString("Figures"));
            auto after = std::move(after_job_);         // e.g. the demo: open Explore when it finishes
            after_job_ = nullptr;
            if (after && f.ok == f.steps && !f.stopped) after();
            if (lamina::simjobs::sim_kind(job.kind) && f.ok == f.steps && !f.stopped) offer_next(job.spec, job.kind);
        };
        panel_->on_check_memory = [this] { tabs_->check_memory(); };
        panel_->on_copy_commands = [this] { copy_commands(); };
        panel_->on_export = [this] { export_job(); };
        panel_->on_banner_action = [this](const std::string& a) { tabs_->banner_action(panel_->job_kind(), a); };
        runs_->on_explore = [this](const std::string& root) { explore_output(root); };
        // after a rescan Explore drops outputs whose grids left the disk (a trashed run: no menu offers it, no slice
        // read fails; app_menus._runs_changed)
        runs_->on_rescanned = [this] {
            if (explore_) explore_->refresh_if_vanished();
        };
        tabs_->run_setup = [this] { run_setup(); };
        tabs_->run_setup_page = [this](int page) { run_setup(page); };
        tabs_->run_twin = [this] { run_twin(); };
        tabs_->run_quijote = [this] { run_quijote(); };
        build_menus();
        if (settings_) tabs_->set_advanced_start(settings_->value("advanced_settings").toString() == "true");
        tabs_->start();
        if (!test) {
            restore_queue();
            panel_->on_save_queue = [this](const json::array& q, const json::object& opts) {
                settings_->setValue("queue", QString::fromStdString(lamina::py_json_dumps(q)));
                settings_->setValue("queue_options", QString::fromStdString(lamina::py_json_dumps(opts)));
            };
        }
        resize(test ? QSize(1400, 900) : first_size());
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

    // a job starts: Explore lets go of its caches and keeps them small while the job runs (grids.cap_cubes; the run's
    // auto-tuner budgets from the memory free at its start). A download (data) needs no memory: nothing goes then. A
    // grids, own-snapshot, pipeline or void-catalogue job is heavy: Explore's catalogue search stops too
    void job_memory(bool start) { job_memory(start, panel_->last_job().kind); }
    int64_t job_memory(bool start, const std::string& kind) {      // the bytes let go
        if (!explore_) return 0;
        if (!start) {
            if (capped_) explore_->job_ended();
            capped_ = false;
            return 0;
        }
        if (kind == "data") return 0;
        capped_ = true;
        const bool heavy = kind == "grids" || kind == "custom" || kind == "pipeline" || kind == "voids" ||
                           kind == "meanfield" || kind == "twin" || kind == "zoom";          // (~17 GB at 1024^3: no void or critical-point search beside it)
        const int64_t freed = explore_->job_started(heavy), mapped = lamina::explore::last_closed_mapped();
        if (freed >= (int64_t(1) << 28) || mapped >= (int64_t(1) << 30))
            statusBar()->showMessage(let_go_text("Explore let go of %1 GB of cached grids for the job", freed, mapped), 8000);
        return freed;
    }
    // the machine runs short of memory (macOS's memory-pressure event): Explore lets go of what the map shown does not
    // need (all its caches when critical); said in the status bar
    int64_t memory_short(bool critical) {
        if (!explore_) return 0;
        const int64_t freed = explore_->memory_pressure(critical);
        const int64_t mapped = critical ? lamina::explore::last_closed_mapped() : 0;
        if (freed >= (int64_t(1) << 28) || mapped >= (int64_t(1) << 30))
            statusBar()->showMessage(let_go_text("Memory is short: Explore let go of %1 GB of cached grids", freed, mapped),
                                     8000);
        return freed;
    }
    // the status line: the app's own bytes let go, and the grid files it had mapped (their pages the file cache's)
    static QString let_go_text(const char* own, int64_t freed, int64_t mapped) {
        QString t = QString(own).arg(double(freed) / 1e9, 0, 'f', 1);
        if (mapped >= (int64_t(1) << 30))
            t += QString(" and closed %1 GB of grid files it read from (file cache, which macOS takes back as needed)")
                     .arg(double(mapped) / 1e9, 0, 'f', 1);
        return t;
    }
    RunsTab* runs() const { return runs_; }
    RunPanel* panel() const { return panel_; }
    RunningTab* running() const { return running_; }
    JobTabs* job_tabs() const { return tabs_; }
    lamina::app::ExploreControls* explore() const { return explore_; }
    lamina::app::ExploreView* explore_view() const { return explore_view_; }
    FiguresTab* figures() const { return figures_; }
    QLabel* mem_strip() const { return mem_strip_; }

    // View > Show Commands (the run panel's command box), Advanced Settings (job_tabs_advanced.cc)
    void set_advanced(bool on) { advanced_action_->setChecked(on); }

private:
    // the menu bar (app_menus.py): File, Edit, View, Run, Queue, Runs, Help, and the app's own Simulations (Explore's and
    // the figure browser's come with those tabs); each item does what its button does, offered while that button is
    void build_menus() {
        QMenuBar* bar = menuBar();
        QMenu* file = bar->addMenu("File");
        QAction* setup = file->addAction("Setup\u2026");
        setup->setShortcut(QKeySequence("Ctrl+,"));
        setup->setMenuRole(QAction::NoRole);        // macOS would move 'Setup' into the app menu
        QObject::connect(setup, &QAction::triggered, this, [this] {
            if (tabs_->run_setup) tabs_->run_setup();
        });
        file->addSeparator();
        QAction* exp = file->addAction("Export Commands\u2026");
        exp->setShortcut(QKeySequence("Ctrl+E"));
        QObject::connect(exp, &QAction::triggered, this, [this] { export_job(); });

        QMenu* edit = bar->addMenu("Edit");
        QObject::connect(edit->addAction("Copy Commands"), &QAction::triggered, this, [this] { copy_commands(); });
        edit->addSeparator();
        QAction* find = edit->addAction("Find in Log");
        find->setShortcut(QKeySequence::Find);
        QObject::connect(find, &QAction::triggered, this, [this] {
            panel_->results()->setCurrentWidget(panel_->log());
            panel_->log_find()->setFocus();
            panel_->log_find()->selectAll();
        });
        QObject::connect(edit->addAction("Copy Log"), &QAction::triggered, this, [this] {
            QApplication::clipboard()->setText(panel_->log()->toPlainText());
            statusBar()->showMessage("the log is on the clipboard", 8000);
        });
        QAction* open_log = edit->addAction("Open Run Log");
        open_log->setToolTip("The newest run's full log file, beside its outputs");
        QObject::connect(open_log, &QAction::triggered, this, [this] {
            const std::string& p = panel_->last_log_path();
            if (!p.empty() && QFileInfo(QString::fromStdString(p)).isFile())
                QDesktopServices::openUrl(QUrl::fromLocalFile(QString::fromStdString(p)));
        });
        QObject::connect(edit, &QMenu::aboutToShow, this, [this, open_log] {
            const std::string& p = panel_->last_log_path();
            open_log->setEnabled(!p.empty() && QFileInfo(QString::fromStdString(p)).isFile());
        });

        build_view_menu();

        // the simulations made here (sim_window.h)
        QMenu* sims = bar->addMenu("Simulations");
        for (const auto& [text, what] : std::vector<std::pair<const char*, const char*>>{
                 {"Twin of a TNG Box…", "twin"}, {"1 Gpc Box…", "gpc"}, {"Set of Boxes…", "set"}, {"", ""}, {"Zoom In on a Cluster…", "zoom"}, {"", ""}, {"Quijote Box…", "quijote"}}) {
            if (!*text) {
                sims->addSeparator();
                continue;
            }
            QObject::connect(sims->addAction(QString::fromUtf8(text)), &QAction::triggered, this, [this, w = std::string(what)] {
                if (w == "zoom") run_zoom();
                else if (w == "quijote") run_quijote();
                else run_twin(w);
            });
        }

        QMenu* run = bar->addMenu("Run");
        struct Item {
            const char* text;
            const char* keys;
            std::function<QPushButton*()> button;
        };
        std::vector<std::pair<QAction*, std::function<QPushButton*()>>> run_items;
        for (const Item& it : std::vector<Item>{{"Run", "Ctrl+R", [this] { return panel_->run_button(); }},
                                                {"Add to Queue", "Ctrl+Shift+R", [this] { return panel_->queue_button(); }},
                                                {"Stop", "Ctrl+.", [this] { return panel_->stop_button(); }},
                                                {"Check Memory", "Ctrl+Shift+M", [this] { return panel_->memory_button(); }}}) {
            if (std::string(it.text) == "Check Memory") run->addSeparator();
            QAction* a = run->addAction(it.text);
            a->setShortcut(QKeySequence(it.keys));
            a->setEnabled(false);
            auto button = it.button;
            QObject::connect(a, &QAction::triggered, this, [button] {
                if (QPushButton* b = button(); b->isEnabled() && b->isVisible()) b->click();
            });
            run_items.emplace_back(a, it.button);
        }
        QAction* mem_action = run_items.back().first;
        // the Run menu follows the buttons below the checks (after each refresh)
        tabs_->on_refreshed = [this, run_items, mem_action] {
            for (const auto& [a, button] : run_items) a->setEnabled(button()->isEnabled() && !button()->isHidden());
            mem_action->setText(tabs_->checking() ? "Cancel Memory Check" : "Check Memory");
        };

        // Explore (app_menus._build_explore_menu): the launcher's items (and a folder of outputs to open); the
        // tessellation's stays off
        QMenu* xm = bar->addMenu("Explore");
        std::vector<std::pair<QAction*, std::string>> x_items;
        for (const auto& [text, keys, what] : std::vector<std::tuple<const char*, const char*, const char*>>{
                 {"Open Output\u2026", "Ctrl+O", "open"}, {"Open Output Folder\u2026", "", "open_folder"},
                 {"All Runs\u2026", "Ctrl+Shift+L", "runs"}, {"Look for Outputs Again", "", "find"},
                 {"Save Image\u2026", "Ctrl+S", "save"}, {"Save Options\u2026", "", "save_options"},
                 {"Magnify", "Ctrl+=", "magnify"}, {"Magnify Less", "Ctrl+-", "unmagnify"},
                 {"Zoom Out", "Ctrl+Shift+O", "zoom"}, {"Figure Grid", "Ctrl+G", "grid"},
                 {"Build Tessellation", "", "server"}}) {
            if (std::string(what) == "server") xm->addSeparator();
            QAction* a = xm->addAction(QString::fromUtf8(text));
            if (*keys) a->setShortcut(QKeySequence(keys));
            a->setEnabled(false);
            const std::string w = what;
            QObject::connect(a, &QAction::triggered, this, [this, w] {
                auto* canvas = explore_view_->canvas;
                if (w == "find") {
                    tabs_->set_current_tab(lamina::app::EXPLORE);
                    explore_->refresh_outputs();
                } else if (w == "open" || w == "open_folder") {
                    tabs_->set_current_tab(lamina::app::EXPLORE);
                    explore_->open_dialog(w == "open_folder");
                } else if (w == "runs") {
                    tabs_->set_current_tab(lamina::app::EXPLORE);
                    explore_->open_runs();
                } else if (w == "magnify") {
                    canvas->zoom_by(1.5);
                } else if (w == "unmagnify") {
                    canvas->zoom_by(1 / 1.5);
                } else if (w == "zoom") {
                    canvas->reset_view();
                } else if (w == "save") {
                    explore_->save_image();
                } else if (w == "save_options") {
                    explore_->open_save_options();
                } else if (w == "grid") {
                    tabs_->set_current_tab(lamina::app::EXPLORE);
                    if (auto* b = qobject_cast<QAbstractButton*>(explore_->widget("grid_toggle"))) b->toggle();
                }
            });
            x_items.emplace_back(a, w);
        }
        QObject::connect(xm, &QMenu::aboutToShow, this, [this, x_items] {
            const bool on = tabs_->current_tab() == lamina::app::EXPLORE;
            const auto v = explore_view_->canvas->view();
            const bool zoomed = v[0] > 0 || v[1] > 0 || v[2] < 1 || v[3] < 1;
            const bool grid = explore_->grid_on();
            for (const auto& [a, w] : x_items) {
                a->setEnabled(w == "find" || w == "open" || w == "open_folder" || w == "runs" ||
                              (w == "save" && on && explore_->can_save()) ||
                              (w == "save_options" && on) ||
                              (w == "magnify" && on && explore_->has_outputs() && !grid) ||
                              (w == "unmagnify" && on && zoomed && !grid) || (w == "zoom" && on && zoomed) ||
                              (w == "grid" && explore_->has_outputs()));
                if (w == "grid") a->setText(grid ? "Back to the Map" : "Figure Grid");
            }
        });

        QMenu* queue = bar->addMenu("Queue");
        std::vector<std::pair<QAction*, std::string>> q_items;
        for (const auto& [text, what] : std::vector<std::pair<const char*, const char*>>{
                 {"Start Queue", "start"}, {"", ""}, {"Move Job Up", "up"}, {"Move Job Down", "down"},
                 {"Remove Job", "remove"}, {"Clear Finished Jobs", "clear"}, {"", ""}}) {
            if (!*text) {
                queue->addSeparator();
                continue;
            }
            QAction* a = queue->addAction(text);
            const std::string w = what;
            QObject::connect(a, &QAction::triggered, this, [this, w] {
                if (w == "clear") panel_->results()->setCurrentWidget(panel_->queue_tab());
                if (QPushButton* b = panel_->queue_action_button(w); b->isEnabled()) b->click();
            });
            q_items.emplace_back(a, w);
        }
        for (const auto& [text, box] : std::vector<std::pair<const char*, QCheckBox*>>{
                 {"Stop the Queue When a Job Fails", panel_->stop_on_fail_box()},
                 {"Wait While Another DTFE Run Is Going", panel_->wait_box()},
                 {"Notify When a Job or the Queue Finishes", panel_->notify_box()}}) {
            QAction* a = queue->addAction(text);
            a->setCheckable(true);
            a->setChecked(box->isChecked());
            QObject::connect(a, &QAction::toggled, box, &QCheckBox::setChecked);
            QObject::connect(box, &QCheckBox::toggled, a, &QAction::setChecked);
        }
        QObject::connect(queue, &QMenu::aboutToShow, this, [this, q_items] {
            const bool shown = panel_->results()->currentWidget() == panel_->queue_tab();
            for (const auto& [a, w] : q_items) {
                QPushButton* b = panel_->queue_action_button(w);
                if (w == "start") a->setText(b->text() == "Resume queue" ? "Resume Queue" : "Start Queue");
                a->setEnabled(b->isEnabled() && (w == "start" || w == "clear" || shown));
            }
        });

        QMenu* figs = bar->addMenu("Figures");
#ifdef __APPLE__
        const char* fig_reveal = "Show in Finder";
#else
        const char* fig_reveal = "Show Folder";
#endif
        QAction* fig_refresh = figs->addAction("Refresh Figures");
        QObject::connect(fig_refresh, &QAction::triggered, this, [this] {
            panel_->results()->setCurrentWidget(figures_);
            figures_->refresh_button()->click();
        });
        figs->addSeparator();
        QAction* fig_open = figs->addAction("Open Figure");
        QObject::connect(fig_open, &QAction::triggered, this, [this] {
            if (figures_->open_button()->isEnabled()) figures_->open_button()->click();
        });
        QAction* fig_show = figs->addAction(fig_reveal);
        QObject::connect(fig_show, &QAction::triggered, this, [this] {
            if (figures_->reveal_button()->isEnabled()) figures_->reveal_button()->click();
        });
        QAction* fig_export = figs->addAction("Export Figure…");
        QObject::connect(fig_export, &QAction::triggered, this, [this] {
            if (figures_->export_button()->isEnabled()) figures_->export_button()->click();
        });
        QAction* fig_export_all = figs->addAction("Export All Figures…");
        QObject::connect(fig_export_all, &QAction::triggered, this, [this] {
            if (figures_->export_all_button()->isEnabled()) figures_->export_all_button()->click();
        });
        figs->addSeparator();
        auto* fig_modes = new QActionGroup(this);
        std::vector<QAction*> mode_actions;
        for (int i = 0; i < 2; i++) {
            QAction* a = figs->addAction(i == 0 ? "From the Last Run" : "All Figures");
            a->setCheckable(true);
            a->setChecked(i == 0);
            fig_modes->addAction(a);
            QObject::connect(a, &QAction::triggered, this, [this, i] {
                panel_->results()->setCurrentWidget(figures_);
                figures_->mode()->setCurrentIndex(i);
            });
            mode_actions.push_back(a);
        }
        QObject::connect(figs, &QMenu::aboutToShow, this, [this, fig_open, fig_show, fig_export, fig_export_all, mode_actions] {
            const bool shown = panel_->results()->currentWidget() == figures_;
            fig_open->setEnabled(shown && figures_->open_button()->isEnabled());
            fig_show->setEnabled(shown && figures_->reveal_button()->isEnabled());
            fig_export->setEnabled(shown && figures_->export_button()->isEnabled());
            fig_export_all->setEnabled(shown && figures_->export_all_button()->isEnabled());
            mode_actions[size_t(std::clamp(figures_->mode()->currentIndex(), 0, 1))]->setChecked(true);
        });

        QMenu* runs = bar->addMenu("Runs");
#ifdef __APPLE__
        const char* reveal = "Show in Finder";
#else
        const char* reveal = "Show Folder";
#endif
        std::vector<std::pair<QAction*, std::string>> r_items;
        for (const auto& [text, what] : std::vector<std::pair<const char*, const char*>>{
                 {"Refresh Runs", "refresh"}, {"", ""}, {"Open Log", "log"}, {"Load Settings", "load"},
                 {"Open in Explore", "explore"}, {"Build Void Catalogue", "voids"}, {"Write Mean-Field Grids", "meanfield"}, {"Make Fast-Read Copies", "copies"}, {reveal, "reveal"}, {"", ""}, {"Move to Trash\u2026", "trash"}}) {
            if (!*text) {
                runs->addSeparator();
                continue;
            }
            QAction* a = runs->addAction(QString::fromUtf8(text));
            const std::string w = what;
            QObject::connect(a, &QAction::triggered, this, [this, w] {
                if (w == "refresh" && panel_->results()->currentWidget() != runs_) {
                    panel_->results()->setCurrentWidget(runs_);
                    runs_->reload();
                    return;
                }
                if (QPushButton* b = runs_->button(w); b->isEnabled()) b->click();
            });
            r_items.emplace_back(a, w);
        }
        QObject::connect(runs, &QMenu::aboutToShow, this, [this, r_items] {
            const bool shown = panel_->results()->currentWidget() == runs_;
            for (const auto& [a, w] : r_items) a->setEnabled(w == "refresh" || (shown && runs_->button(w)->isEnabled()));
        });

        QMenu* help = bar->addMenu("Help");
        QAction* wt = QWhatsThis::createAction(this);
        wt->setText("What's This?");
        help->addAction(wt);
    }

    // Copy Commands: the active job's commands as a script's lines
    // Setup (setup_dialog.cc): the data folder, the programs, the API key, the demo; page 1 = the programs
public:
    bool run_setup(int page = 0) {
        SetupDialog dlg(this, tabs_->data_root_text());
        if (page) dlg.go(page);
        const bool ok = dlg.exec() == QDialog::Accepted;
        if (settings_) settings_->setValue("setup_done", 1);
        if (!ok) return false;
        const std::string root = dlg.data_root();
        if (root != tabs_->data_root_text()) tabs_->set_data_root(root);
        if (dlg.run_demo) start_demo();
        return true;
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
            return panel_->start(panel_->job_to_run(b));
        };
        w->queue_job = [this](const lamina::jobqueue::Built& b) {
            keep_programs(b);
            show_run_panel();
            panel_->enqueue(b);
        };
        w->busy = [this] { return panel_->running(); };
        w->going = [this](const std::string& folder) { return panel_->going(folder); };
        w->queue_button = [this] { return panel_->queue_running() ? QString() : panel_->queue_start_button()->text(); };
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
    // a simulation is done: what to do with it, under the run panel's buttons
    void offer_next(const json::object& spec, const std::string& kind) {
        namespace sj = lamina::simjobs;
        using Steps = std::vector<std::pair<QString, std::function<void()>>>;
        const auto job = sj::from_dict(kind, spec);
        const std::string folder = job->run_folder();
        const QString name = QString::fromStdString(std::filesystem::path(folder).filename().generic_string()).toHtmlEscaped();
        if (kind == "quijote") {
            const auto& q = static_cast<const sj::QuijoteSettings&>(*job);
            if (lamina::runlog::expand_user(q.data_root) != lamina::runlog::expand_user(tabs_->data_root_text()))      // (the Grids tab has only this one's)
                return panel_->show_next("<b>" + name + " is set up</b> in " + QString::fromStdString(q.data_root).toHtmlEscaped() + ", which is no longer the data folder.", Steps{});
            return panel_->show_next("<b>" + name + " is set up.</b>", Steps{{"Use on the Grids tab", [this, sim = q.sim()] { tabs_->use_simulation(sim); }}});
        }
        const auto* twin = kind == "twin" ? static_cast<const sj::TwinSettings*>(job.get()) : nullptr;
        if (twin && twin->set())
            return panel_->show_next("<b>" + name + " is done.</b> Its figures are a set on the Plots tab: Voids of a box set.",
                                     Steps{{"Open it on the Plots tab", [this, folder] { tabs_->use_box_set(folder); }}});
        const auto snaps = sj::run_snapshots(folder);
        if (snaps.empty() || (twin && twin->ics_only)) return;
        Steps steps;
        if (twin) {
            const std::string last = snaps.back();
            steps = {{"Use on the Grids tab", [this, last] { tabs_->use_twin_snapshot(last, lamina::runs::grids_folder_of(last)); }},
                     {"Zoom in on a cluster…", [this, folder] { run_zoom(folder); }}};
        } else {
            steps = {{"Use on the Grids tab", [this, folder] { tabs_->use_zoom(folder); }}};
        }
        panel_->show_next("<b>" + name + " is done</b>, with " + QString::number(snaps.size()) + (snaps.size() == 1 ? " snapshot." : " snapshots.") +
                              (twin ? "" : " The cluster's profile and map are in the Figures tab."),
                          steps);
    }

public:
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
        const auto demo = lamina::jobs::demo_spec();
        tabs_->load_demo(demo);
        if (panel_->running()) {
            statusBar()->showMessage("the demo is set up on the Grids tab (a snapshot file of your own): run it when the current job is done",
                                     8000);
            return;
        }
        const std::string root = demo.output_root();
        after_job_ = [this, root] { explore_output(root); };
        run_current(false);
    }

private:
    void copy_commands() {
        const auto b = current_job();
        if (!b) return;
        const auto steps = b->steps();
        if (steps.empty()) return;
        QApplication::clipboard()->setText(QString::fromStdString(lamina::jobs::script_text(steps)));
        statusBar()->showMessage(QString::fromStdString("copied " + std::to_string(steps.size()) + " command" +
                                                        (steps.size() != 1 ? "s" : "")),
                                 8000);
    }

    // Export Commands...: the active job as a bash script, or a SLURM batch job (e.g. for Hábrók)
    void export_job() {
        const auto b = current_job();
        if (!b) return;
        const auto steps = b->steps();
        if (steps.empty()) return;
        QDialog dlg(this);
        dlg.setWindowTitle("Export the commands");
        auto* f = new QFormLayout(&dlg);
        auto* kind = new QComboBox;
        kind->addItems({"bash script", "SLURM batch job (cluster)"});
        f->addRow("As", kind);
        auto* name = new QLineEdit("dtfe");
        auto* wall = new QLineEdit("24:00:00");
        auto* cpus = new QSpinBox;
        cpus->setRange(1, 256);
        cpus->setValue(16);
        auto* mem = new QLineEdit("64G");
        auto* part = new QLineEdit("regular");
        auto* mail = new QLineEdit;
        mail->setPlaceholderText("optional: mail me when it ends");
        const std::vector<std::pair<const char*, QWidget*>> rows{{"Job name", name}, {"Time limit", wall}, {"CPUs", cpus},
                                                                 {"Memory", mem},    {"Partition", part},   {"E-mail", mail}};
        for (const auto& [label, w] : rows) f->addRow(label, w);
        std::string note = "No GPU on a cluster: GPU options fall back to the CPU. Set REPO and the data paths in the "
                           "script.";
        if (const auto t = tabs_->cpu_time_estimate())
            note += " Earlier CPU runs: \u2248 " + lamina::runlog::format_duration(t->first) + " per snapshot.";
        f->addRow(lamina::app::note(QString::fromStdString(note)));
        auto sync = [rows](int i) {
            for (const auto& [label, w] : rows) w->setEnabled(i == 1);
        };
        QObject::connect(kind, qOverload<int>(&QComboBox::currentIndexChanged), &dlg, sync);
        sync(0);
        auto* bb = new QDialogButtonBox(QDialogButtonBox::Save | QDialogButtonBox::Cancel);
        QObject::connect(bb, &QDialogButtonBox::accepted, &dlg, &QDialog::accept);
        QObject::connect(bb, &QDialogButtonBox::rejected, &dlg, &QDialog::reject);
        f->addRow(bb);
        lamina::app::grow_fields(&dlg);
        dlg.resize(520, dlg.sizeHint().height());
        if (dlg.exec() != QDialog::Accepted) return;
        std::optional<json::object> slurm;
        if (kind->currentIndex() == 1)
            slurm = json::object{{"job_name", name->text().trimmed().toStdString()},
                                 {"time", wall->text().trimmed().toStdString()},
                                 {"cpus", cpus->value()},
                                 {"mem", mem->text().trimmed().toStdString()},
                                 {"partition", part->text().trimmed().toStdString()},
                                 {"mail", mail->text().trimmed().toStdString()}};
        const QString dflt = QDir::home().filePath(slurm ? "dtfe_job.slurm" : "dtfe_job.sh");
        const QString path = QFileDialog::getSaveFileName(this, "Save the script", dflt);
        if (path.isEmpty()) return;
        const std::string now = QDateTime::currentDateTime().toString("yyyy-MM-dd HH:mm").toStdString();
        const std::string text = lamina::jobs::export_script(steps, b->summary(), slurm ? &*slurm : nullptr, now);
        QFile out(path);
        if (!out.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
            statusBar()->showMessage("cannot write " + path, 8000);
            return;
        }
        out.write(QByteArray::fromStdString(text));
        out.close();
        out.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner |
                           QFileDevice::ReadGroup | QFileDevice::ExeGroup | QFileDevice::ReadOther |
                           QFileDevice::ExeOther);
        statusBar()->showMessage("saved " + path + (slurm ? "  (submit with: sbatch " + QFileInfo(path).fileName() + ")"
                                                          : QString()),
                                 8000);
    }

    // the active tab's job, built from its settings (nothing on Explore)
    std::optional<lamina::jobqueue::Built> current_job() {
        static const char* const kinds[] = {"data", "grids", "custom", "pipeline", "plots"};
        const int tab = tabs_->current_tab();
        if (tab < 0 || tab > 4) return std::nullopt;
        tabs_->read_widgets();
        const json::object d = tab == 0   ? tabs_->data.to_dict()
                               : tab == 1 ? tabs_->spec.to_dict()
                               : tab == 2 ? tabs_->custom.to_dict()
                               : tab == 3 ? tabs_->pipe.to_dict()
                                          : tabs_->plots.to_dict();
        try {
            return lamina::jobqueue::Built::of(kinds[tab], d);
        } catch (const std::exception&) {
            return std::nullopt;
        }
    }

    void build_view_menu() {
        QMenu* view = menuBar()->addMenu("View");
        auto* cmds = view->addAction("Show Commands");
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
        advanced_action_ = view->addAction("Advanced Settings");
        advanced_action_->setMenuRole(QAction::NoRole);     // (macOS would move a 'Settings' item into the app menu)
        advanced_action_->setCheckable(true);
        advanced_action_->setToolTip("An Advanced group on the Grids and Pipeline tabs: settings the code otherwise "
                                     "chooses");
        QObject::connect(advanced_action_, &QAction::toggled, this, [this](bool on) { tabs_->advanced_toggled(on); });
        tabs_->on_advanced_switched = [this](bool on) {
            if (advanced_action_->isChecked() == on) return;
            QSignalBlocker block(advanced_action_);
            advanced_action_->setChecked(on);
        };
    }
    // the Explore tab (app.py _build_explore): its controls in the tab, its map in place of the run panel, and its
    // arrow keys: left / right step through the slices (shift: 10 at a time), up / down through the fields, wherever
    // the focus is but in a number field or a table (those keep up / down; a text field takes left / right itself)
    void build_explore(bool test) {
        explore_view_ = new lamina::app::ExploreView;
        explore_ = new lamina::app::ExploreControls(explore_view_, [this] { return root(); }, [this] { return dirs(); },
                                                    test ? nullptr : settings_);
        explore_->status = runs_->on_message;
        explore_->queue_job = [this](const std::string& kind, const json::object& spec) {   // Make column copy
            try {
                const auto b = lamina::jobqueue::Built::of(kind, spec);
                panel_->enqueue(b);
                panel_->status()->setText(QString::fromStdString(
                    "Queued: " + b.summary() + (panel_->queue_running() ? "" : " (Start queue runs it)")));
            } catch (const std::exception& e) {
                runs_->on_message(std::string("Could not queue it: ") + e.what());
            }
        };
        tabs_->set_explore(explore_);
        tabs_->on_tab_view = [this](int tab) { explore_tab_view(tab); };
        tabs_->on_root_changed = [this] {
            if (explore_->has_outputs()) explore_->refresh_outputs();      // Explore lists this root's outputs: follow it
            for (auto* w : windows()) w->set_data_root(tabs_->data_root_text());
        };
        const std::pair<const char*, int> slice_keys[] = {{"Left", -1}, {"Right", 1}, {"Shift+Left", -10},
                                                          {"Shift+Right", 10}};
        for (const auto& [keys, delta] : slice_keys) {
            auto* sc = new QShortcut(QKeySequence(keys), this);
            sc->setEnabled(false);
            connect(sc, &QShortcut::activated, this, [this, d = delta] { explore_->step_slice(d); });
            slice_keys_.push_back(sc);
        }
        for (const auto& [keys, delta] : {std::pair<const char*, int>{"Up", -1}, {"Down", 1}}) {
            auto* sc = new QShortcut(QKeySequence(keys), this);
            sc->setEnabled(false);
            connect(sc, &QShortcut::activated, this, [this, d = delta] { explore_->step_field(d); });
            field_keys_.push_back(sc);
        }
        focus_conn_ = connect(qApp, &QApplication::focusChanged, this, [this] { explore_keys(-1); });
    }
    void explore_tab_view(int tab) {
        if (!right_) return;
        right_->setCurrentWidget(tab == lamina::app::EXPLORE ? static_cast<QWidget*>(explore_view_) : panel_);
        explore_keys(tab);
        if (tab == lamina::app::EXPLORE && !explore_->has_outputs()) {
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
            const json::value* r = saved.if_contains("root");
            explore_->remember_opened(saved);         // (the outputs opened by hand last time: listed again)
            explore_->refresh_outputs(r && r->is_string() ? std::string(r->as_string()) : std::string());
            if (!saved.empty()) explore_->restore_state(saved);
        }
    }
    void explore_keys(int tab) {
        if (!tabs_ || slice_keys_.empty()) return;
        const bool on = (tab < 0 ? tabs_->current_tab() : tab) == lamina::app::EXPLORE;
        for (auto* sc : slice_keys_) sc->setEnabled(on);
        QWidget* f = QApplication::focusWidget();
        const bool own = f && (qobject_cast<QAbstractSpinBox*>(f) || qobject_cast<QAbstractItemView*>(f) ||
                               (f->parentWidget() && qobject_cast<QAbstractSpinBox*>(f->parentWidget())));
        for (auto* sc : field_keys_) sc->setEnabled(on && !own);
    }
    // the Runs tab's Explore: that output on the Explore tab
    void explore_output(const std::string& root) {
        tabs_->set_current_tab(lamina::app::EXPLORE);
        explore_->select_root(root);
    }

    std::string root() const { return tabs_->spec.data_root; }
    // the custom-snapshot output folders: --dir, the remembered ones and the Custom tab's (those that are there)
    std::vector<std::string> dirs() const {
        std::vector<std::string> d = opts_.dirs;
        std::vector<std::string> mine = tabs_->custom_dirs;
        const std::string& od = tabs_->custom.output_dir;
        const std::string cur = od.empty() ? "" : lamina::py_path(lamina::runlog::expand_user(od));
        if (!cur.empty() && std::find(mine.begin(), mine.end(), cur) == mine.end()) mine.push_back(cur);
        if (const std::string all = lamina::jobs::custom_out_default(); std::find(mine.begin(), mine.end(), all) == mine.end())
            mine.push_back(all);                    // (what was written there without a data root)
        for (const auto& c : mine) {
            std::error_code ec;
            if (std::filesystem::is_directory(c, ec) && std::find(d.begin(), d.end(), c) == d.end()) d.push_back(c);
        }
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
            if (!out) why = "cannot write " + tmp;
        }
        if (why.empty()) {
            fs::rename(tmp, side, ec);              // never a truncated sidecar
            if (ec) why = ec.message();
        }
        if (!why.empty())
            panel_->log()->appendPlainText(QString::fromStdString("!! cannot write the settings sidecar " +
                                                                  fs::path(side).filename().generic_string() + ": " + why));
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
        if (auto d = get("spec")) tabs_->spec = jb::RunSpec::from_dict(*d);
        if (auto d = get("pipeline")) tabs_->pipe = jb::PipelineSpec::from_dict(*d);
        if (auto d = get("plots")) tabs_->plots = jb::PlotSpec::from_dict(*d);
        if (auto d = get("data")) tabs_->data = jb::DataSpec::from_dict(*d);
        if (auto d = get("custom")) tabs_->custom = jb::CustomSpec::from_dict(*d);
        if (auto d = get("presets")) tabs_->user_presets = *d;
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
        auto put = [&](const char* k, const json::object& d) {
            settings_->setValue(k, QString::fromStdString(lamina::py_json_dumps(d)));
        };
        put("spec", tabs_->spec.to_dict());
        put("pipeline", tabs_->pipe.to_dict());
        put("plots", tabs_->plots.to_dict());
        put("data", tabs_->data.to_dict());
        put("custom", tabs_->custom.to_dict());
        put("presets", tabs_->user_presets);
        json::array cd;
        for (const auto& d : tabs_->custom_dirs) cd.emplace_back(d);
        settings_->setValue("custom_dirs", QString::fromStdString(lamina::py_json_dumps(cd)));
        settings_->setValue("tab_name", lamina::app::kTabNames[tabs_->current_tab()]);
    }
    // Run / Add to queue: the active tab's job, as its settings stand
    void run_current(bool queue) {
        static const char* const kinds[] = {"data", "grids", "custom", "pipeline", "plots"};
        const int tab = tabs_->current_tab();
        if (tab < 0 || tab > 4) return;
        const json::object d = tab == 0   ? tabs_->data.to_dict()
                               : tab == 1 ? tabs_->spec.to_dict()
                               : tab == 2 ? tabs_->custom.to_dict()
                               : tab == 3 ? tabs_->pipe.to_dict()
                                          : tabs_->plots.to_dict();
        const lamina::jobqueue::Built b = lamina::jobqueue::Built::of(kinds[tab], d);
        for (const auto& p : b.problems())
            if (p.first == "error") return;
        if (queue) panel_->enqueue(b);
        else if (!panel_->running()) panel_->start(panel_->job_to_run(b));
        tabs_->refresh();
    }
    // the Runs tab's 'Build void catalogue': lamina voids on the run's density grid, into the cache Explore reads
    void queue_void_build(const lamina::runlog::RunRecord& r) {
        if (!lamina::runlog::void_candidate(r)) return;
        const json::object d{{"data_root", tabs_->spec.data_root},
                             {"sim", r.sim},
                             {"snap", *r.snap},
                             {"method", r.estimator()},
                             {"prefix", r.prefix},
                             {"density", lamina::runlog::density_output(r)},
                             {"cache_dir", lamina::jobs::void_cache_dir()}};
        const auto b = lamina::jobqueue::Built::of("voids", d);
        panel_->enqueue(b);
        panel_->status()->setText(QString::fromStdString("Queued: " + b.summary() +
                                                         (panel_->queue_running() ? "" : " (Start queue runs it)")));
    }
    // the Runs tab's 'Make fast-read copies': lamina coarse and lamina bricks on the run's output
    void queue_copies_build(const lamina::runlog::RunRecord& r) {
        if (!lamina::runlog::copies_candidate(r)) return;
        std::string title = r.sim.empty() ? r.prefix : r.sim;
        if (r.snap) {
            char b[24];
            std::snprintf(b, sizeof b, " snap %03lld", static_cast<long long>(*r.snap));
            title += b;
        }
        if (!r.sim.empty()) title += " (" + r.prefix + ")";
        const auto b = lamina::jobqueue::Built::of("copies", json::object{{"root", lamina::runlog::output_root(r)},
                                                                           {"title", title}});
        panel_->enqueue(b);
        panel_->status()->setText(QString::fromStdString("Queued: " + b.summary() +
                                                         (panel_->queue_running() ? "" : " (Start queue runs it)")));
    }
    // the Runs tab's 'Write mean-field grids': lamina meanfield on the run's output
    void queue_meanfield_build(const lamina::runlog::RunRecord& r) {
        if (!lamina::runlog::meanfield_candidate(r)) return;
        std::string title = r.sim.empty() ? r.prefix : r.sim;
        if (r.snap) {
            char b[24];
            std::snprintf(b, sizeof b, " snap %03lld", static_cast<long long>(*r.snap));
            title += b;
        }
        if (!r.sim.empty()) title += " (" + r.prefix + ")";
        // which fields: the default four (a PS-DTFE run's; standard DTFE stores its own) and the optional ones
        const bool ps = r.estimator() == "ps";
        QDialog dlg(this);
        dlg.setWindowTitle("Write mean-field grids");
        auto* lay = new QVBoxLayout(&dlg);
        auto* note = new QLabel(QString::fromStdString(
            title + ": the grids are written beside the run's velocity, each its own file in the run's precision (a "
                    "cube is 4.3 GB at 1024³ float32); only those not written yet."));
        note->setWordWrap(true);
        lay->addWidget(note);
        auto* defaults = new QCheckBox("Divergence, shear, vorticity and gradient (18 cubes)");
        defaults->setChecked(ps);
        defaults->setEnabled(ps);
        if (!ps) defaults->setToolTip("Standard DTFE stores the mean field itself");
        lay->addWidget(defaults);
        auto* box = new QGroupBox("Optional fields");
        auto* grid = new QGridLayout(box);
        std::vector<std::pair<std::string, QCheckBox*>> extras;
        int i = 0;
        for (const auto& x : lamina::app::kMeanFieldExtras) {
            auto* cb = new QCheckBox(QString::fromUtf8(x.label));
            cb->setToolTip(QString::fromUtf8(x.tip));
            grid->addWidget(cb, i / 3, i % 3);
            extras.emplace_back(x.option, cb);
            i++;
        }
        lay->addWidget(box);
        auto* bb = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
        bb->button(QDialogButtonBox::Ok)->setText("Queue");
        lay->addWidget(bb);
        connect(bb, &QDialogButtonBox::accepted, &dlg, &QDialog::accept);
        connect(bb, &QDialogButtonBox::rejected, &dlg, &QDialog::reject);
        auto any = [&] {
            bool on = defaults->isChecked();
            for (const auto& [_, cb] : extras) on = on || cb->isChecked();
            bb->button(QDialogButtonBox::Ok)->setEnabled(on);
        };
        connect(defaults, &QCheckBox::toggled, &dlg, any);
        for (const auto& [_, cb] : extras) connect(cb, &QCheckBox::toggled, &dlg, any);
        any();
        if (dlg.exec() != QDialog::Accepted) return;
        std::string extra;
        for (const auto& [opt, cb] : extras)
            if (cb->isChecked()) extra += (extra.empty() ? "" : " ") + opt;
        json::object spec{{"root", lamina::runlog::output_root(r)}, {"title", title}};
        if (!extra.empty()) spec["extra"] = extra;
        if (!defaults->isChecked()) spec["defaults"] = false;
        const auto b = lamina::jobqueue::Built::of("meanfield", spec);
        panel_->enqueue(b);
        panel_->status()->setText(QString::fromStdString("Queued: " + b.summary() +
                                                         (panel_->queue_running() ? "" : " (Start queue runs it)")));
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
    // Explore's state for the next session (app.py closeEvent), when Explore was shown in this one
    void closeEvent(QCloseEvent* e) override {
        if (settings_ && explore_ && explore_seen_)
            settings_->setValue("explore", QString::fromStdString(lamina::py_json_dumps(explore_->state())));
        QMainWindow::closeEvent(e);
    }

private:
    bool explore_seen_ = false;
    Options opts_;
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
    QMetaObject::Connection focus_conn_;
    std::vector<QShortcut*> slice_keys_, field_keys_;
    QTabWidget* results_;
    RunsTab* runs_;
    RunningTab* running_;
    QLabel* mem_strip_;
    QAction* advanced_action_ = nullptr;
    FiguresTab* figures_ = nullptr;
    double job_start_ = 0;
    bool was_running_ = false;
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
            if (c == lamina::app::kVoidsColumn && !voids) continue;     // (the launcher's own cache: not compared)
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

// --run-steps: one job through the run panel, its texts printed when it ends (tests/py_lamina_jobrun_test.py)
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
    RunPanel* p = w.panel();
    p->on_finished = [](const lamina::jobrun::Finish&) { QTimer::singleShot(0, [] { QApplication::exit(0); }); };
    QTimer poll;
    json::value then;                                    // (the texts while it still ran)
    if (!stop_when.isEmpty()) {
        QObject::connect(&poll, &QTimer::timeout, [&] {
            if (p->log()->toPlainText().contains(stop_when)) {
                poll.stop();
                if (const auto* v = spec.if_contains("then"); v && v->as_bool()) then = panel_texts(p);
                p->stop();
            }
        });
        poll.start(50);
    }
    if (!p->start(std::move(job))) return 2;
    QApplication::exec();
    json::object out = panel_texts(p);
    if (!then.is_null()) out["then"] = then;
    std::cout << lamina::py_json_dumps(out) << std::endl;
    return 0;
}

json::object panel_texts(RunPanel* p) {
    QProgressBar* b = p->bar();
    return {{"log", p->log()->toPlainText().toStdString()},
            {"status", p->status()->text().toStdString()},
            {"snap_label", p->snap_label()->text().toStdString()},
            {"eta", p->eta()->text().toStdString()},
            {"bar", json::array{b->minimum(), b->maximum(), b->value(), json::value(b->format().toStdString()),
                                json::value(b->text().toStdString())}},
            {"banner", p->banner()->isVisibleTo(p) ? p->banner_text()->text().toStdString() : ""},
            {"last_log_path", p->last_log_path()},
            {"clock", p->clock()->text().toStdString()}};
}

// the Queue tab as shown: each row's text, tooltip and details, the tab's title, the Start button
json::object queue_texts(RunPanel* p) {
    QListWidget* l = p->queue_list();
    json::array rows;
    const int keep = l->currentRow();
    for (int r = 0; r < l->count(); r++) {
        l->setCurrentRow(r);
        rows.push_back(json::object{{"text", l->item(r)->text().toStdString()},
                                    {"tip", l->item(r)->toolTip().toStdString()},
                                    {"color", l->item(r)->foreground().color().name().toStdString()},
                                    {"detail", p->queue_detail()->toPlainText().toStdString()}});
    }
    l->setCurrentRow(keep);
    return {{"rows", rows},
            {"tab", p->results()->tabText(p->results()->indexOf(p->queue_tab())).toStdString()},
            {"start", p->queue_start_button()->text().toStdString()},
            {"start_enabled", p->queue_start_button()->isEnabled()}};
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
    if (flag("start", true)) {
        p->start_queue();
        QTimer poll;
        int idle = 0;
        QObject::connect(&poll, &QTimer::timeout, [&] {
            idle = (!p->queue_running() && !p->running()) ? idle + 1 : 0;
            if (idle >= 4) QApplication::exit(0);
        });
        poll.start(50);
        QApplication::exec();
    }
    out["after"] = queue_texts(p);
    out["panel"] = panel_texts(p);
    std::cout << lamina::py_json_dumps(out) << std::endl;
    return 0;
}

// --dump-setup: the Setup dialog's widgets on each page asked for ({data_root, pages: [0..3], key: text to save,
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
    SetupDialog dlg(nullptr, str("data_root"));
    json::array pages;
    if (const json::value* pv = req.if_contains("pages"); pv && pv->is_array()) {
        for (const auto& p : pv->as_array()) {
            const int page = int(p.to_number<int64_t>());
            dlg.go(page - dlg.pages()->currentIndex());
            if (page == 1) dlg.programs_now();
            if (page == 2 && req.contains("key")) {
                for (QLineEdit* e : dlg.pages()->widget(2)->findChildren<QLineEdit*>()) e->setText(QString::fromStdString(str("key")));
                for (QPushButton* b : dlg.pages()->widget(2)->findChildren<QPushButton*>()) b->click();
            }
            pages.push_back(lamina::app::dump_widget(&dlg));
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
                     {"data_root", dlg.data_root()}};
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
    const json::value* queue = req.if_contains("queue_running");
    w.queue_button = [on = queue && queue->is_bool() && queue->as_bool()] { return QString(on ? "" : "Start queue"); };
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
    dlg.use_zoom = [&](const std::string& folder) { used = w.job_tabs()->use_zoom(folder); };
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
    if (str("make", s)) dlg.choose(s);
    const json::value* many = req.if_contains("boxes");
    if (many) dlg.choose(many->to_number<int64_t>() > 1 ? "set" : "twin");
    if (str("sim", s)) dlg.choose(s);
    for (const char* k : {"boxes", "code", "keep", "particles", "redshifts", "folder", "check", "monofonic", "gadget", "ics_only"})
        if (const json::value* v = req.if_contains(k); v && !(v == many && many->to_number<int64_t>() < 2)) fill(dlg, k, *v);
    later(dlg, req, out);
    if (flag("write")) dlg.write_settings();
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
    for (const char* k : {"snapdir_000", "snapdir_001", "snapdir_002", "snapdir_003", "snapdir_004", "ics", "delete_source"})
        if (const json::value* v = req.if_contains(k); v && v->is_bool()) dlg.findChild<QCheckBox*>(k)->setChecked(v->as_bool());
    QApplication::processEvents();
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
    if (const json::value* jv = req.if_contains("jobs"); jv && jv->is_object()) {
        const json::object& j = jv->as_object();
        auto obj = [&](const char* k) -> const json::object* {
            const json::value* v = j.if_contains(k);
            return v && v->is_object() ? &v->as_object() : nullptr;
        };
        if (auto* d = obj("spec")) t->spec = jb::RunSpec::from_dict(*d);
        if (auto* d = obj("pipeline")) t->pipe = jb::PipelineSpec::from_dict(*d);
        if (auto* d = obj("plots")) t->plots = jb::PlotSpec::from_dict(*d);
        if (auto* d = obj("data")) t->data = jb::DataSpec::from_dict(*d);
        if (auto* d = obj("custom")) t->custom = jb::CustomSpec::from_dict(*d);
        t->load_into_widgets();
        t->read_widgets();
        t->refresh();
    }
    if (const json::value* v = req.if_contains("advanced"); v && v->is_bool()) w.set_advanced(v->as_bool());
    if (const json::value* v = req.if_contains("click"); v && v->is_object()) {
        // {"tab": page, "text": a button's text}: that page shown, then its button (on the job tabs) clicked
        t->set_current_tab(int(v->as_object().at("tab").to_number<int64_t>()));
        QApplication::processEvents();
        const QString text = QString::fromStdString(std::string(v->as_object().at("text").as_string()));
        for (QPushButton* b : t->findChildren<QPushButton*>())
            if (b->text() == text) b->click();
        QApplication::processEvents();
    }
    json::array menus;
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
    }
    json::object figs;
    if (const json::value* v = req.if_contains("figures"); v && v->is_object()) {
        // the Figures tab after a run: {since, roots, filter, mode}: its list (text, path), the preview and the path line
        const json::object& fq = v->as_object();
        std::vector<std::string> roots;
        for (const auto& r : fq.at("roots").as_array()) roots.emplace_back(r.as_string());
        FiguresTab* f = w.figures();
        const int count = f->show_run(fq.at("since").to_number<double>(), roots);
        if (const json::value* fl = fq.if_contains("filter")) f->findChild<QLineEdit*>()->setText(QString::fromStdString(std::string(fl->as_string())));
        if (const json::value* m = fq.if_contains("mode")) f->mode()->setCurrentIndex(int(m->to_number<int64_t>()));
        json::array items;
        for (int i = 0; i < f->list()->count(); i++)
            items.push_back(json::array{json::value(f->list()->item(i)->text().toStdString()),
                                        json::value(f->list()->item(i)->data(Qt::UserRole).toString().toStdString())});
        figs = json::object{{"count", count}, {"items", items}, {"open", f->open_button()->isEnabled()}};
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
    std::string loaded;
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
    json::array tabs;
    std::vector<int> which = {0, 1, 2, 3, 4};
    if (const json::value* v = req.if_contains("tabs"); v && v->is_array()) {
        which.clear();
        for (const auto& x : v->as_array()) which.push_back(int(x.to_number<int64_t>()));
    }
    RunPanel* p = w.panel();
    // {"grab": "PREFIX"}: each tab's window drawn into PREFIX-<tab>.png too (a look at a layout change)
    const json::value* grab = req.if_contains("grab");
    if (grab && grab->is_string()) {
        w.resize(1400, 900);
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
        if (grab && grab->is_string())
            w.grab().save(QString::fromStdString(std::string(grab->as_string()) + "-" + std::to_string(i) + ".png"), "PNG");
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
        tabs.push_back(json::object{{"tab", i},
                                    {"bar", lamina::app::dump_widget(t->tab_bar())},
                                    {"data_panel", lamina::app::dump_widget(t->data_panel())},
                                    {"page", lamina::app::dump_widget(t->tabs()->widget(i))},
                                    {"panel", panel}});
    }
    t->read_widgets();
    json::object jobs{{"spec", t->spec.to_dict()},
                      {"pipeline", t->pipe.to_dict()},
                      {"plots", t->plots.to_dict()},
                      {"data", t->data.to_dict()},
                      {"custom", t->custom.to_dict()}};
    std::cout << lamina::py_json_dumps(json::object{{"tabs", tabs}, {"jobs", jobs}, {"check", check}, {"loaded", loaded}, {"menus", menus}, {"figures", figs}}) << std::endl;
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
    std::string asked_long;                 // an exact zoom's question (answered yes: the tests never wait on a dialog)
    x->zoom_panel()->confirm_long = [&asked_long](const std::string& t) {
        asked_long = t;
        return true;
    };
    std::string asked_heavy;                // heavy_ok's question beside a DTFE run (answered yes, noted on the step)
    lamina::app::heavy_ok_test_answer = [&asked_heavy](const std::string& title, const std::string& t) {
        asked_heavy += (asked_heavy.empty() ? "" : "\n") + title + ": " + t;
        return true;
    };
    auto wait = [&] {
        QApplication::processEvents();
        return x->wait_drawn(120000);
    };
    const json::value* sv = req.if_contains("steps");
    if (!sv || !sv->is_array()) {
        std::cerr << "lamina-app: " << path << ": no steps" << std::endl;
        return 2;
    }
    const bool step_times = std::getenv("LAMINA_STEP_TIMES") != nullptr;    // each step's wall time in its note
    for (const json::value& stv : sv->as_array()) {
        const json::object& st = stv.as_object();
        json::object note;
        QElapsedTimer step_clock;
        step_clock.start();
        const auto step_start = std::chrono::steady_clock::now();
        x->mark_first_look();
        static const bool step_log = std::getenv("LAMINA_STEP_LOG") != nullptr;    // (each step said as it starts)
        if (step_log) std::cerr << "step " << &stv - sv->as_array().data() << ": " << json::serialize(stv) << std::endl;
        if (const json::value* v = st.if_contains("tab")) {
            w.job_tabs()->set_current_tab(int(v->to_number<int64_t>()));
        } else if (const json::value* v = st.if_contains("window")) {     // the window's size [w, h]
            const auto& a = v->as_array();
            w.resize(int(a.at(0).to_number<int64_t>()), int(a.at(1).to_number<int64_t>()));
            QApplication::processEvents();
        } else if (const json::value* v = st.if_contains("refresh")) {
            (void)v;
            x->refresh_outputs();
        } else if (const json::value* v = st.if_contains("select")) {
            note["selected"] = x->select_root(std::string(v->as_string()));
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
        } else if (const json::value* v = st.if_contains("rescan")) {
            (void)v;                         // the Runs tab's Refresh (its rescan, then Explore's check)
            w.runs()->reload_now();
            note["rescanned"] = true;
        } else if (const json::value* v = st.if_contains("runs_explore")) {
            if (w.runs()->on_explore) w.runs()->on_explore(std::string(v->as_string()));
        } else if (const json::value* v = st.if_contains("set")) {
            for (const auto& [k, val] : v->as_object()) {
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
                for (QShortcut* s : wheel > 0 ? QList<QShortcut*>() : w.findChildren<QShortcut*>())
                    if (s->key() == seq && s->isEnabled()) emit s->activated();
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
            // {"sleep": ms}: the app left alone that long (its background loads go on), events served
            QElapsedTimer t;
            t.start();
            while (t.elapsed() < v->to_number<int64_t>()) {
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
            // {"zoom_view": factor}: the mouse wheel's view zoom about the map's centre (> 1 in, < 1 out), painted
            wait();
            w.explore_view()->canvas->zoom_by(v->to_number<double>());
            w.explore_view()->canvas->repaint();
        } else if (const json::value* v = st.if_contains("key")) {
            const QKeySequence seq(QString::fromStdString(std::string(v->as_string())));
            bool fired = false;
            for (QShortcut* sc : w.findChildren<QShortcut*>())
                if (sc->key() == seq && sc->isEnabled()) {
                    emit sc->activated();
                    fired = true;
                    break;
                }
            note["fired"] = fired;
        } else if (const json::value* v = st.if_contains("hover")) {
            const json::array& p = v->as_array();
            wait();
            if (auto& h = w.explore_view()->canvas->on_hover) h(int(p[0].to_number<int64_t>()), int(p[1].to_number<int64_t>()));
        } else if (const json::value* v = st.if_contains("click")) {
            const json::array& p = v->as_array();
            wait();
            if (auto& c = w.explore_view()->canvas->on_click_at) c(p[0].to_number<double>(), p[1].to_number<double>());
            // a click that loads the tessellation or asks it: its answer waited for (5 min)
            QElapsedTimer t;
            t.start();
            while ((x->server_panel()->phase() == "starting" || w.explore_view()->answer->text() == "asking…") &&
                   t.elapsed() < 300000) {
                QApplication::processEvents(QEventLoop::AllEvents, 50);
                QThread::msleep(5);
            }
            QApplication::processEvents();
        } else if (const json::value* v = st.if_contains("subtab")) {
            // {"subtab": "Compare"}: the Explore controls' own tab of that name shown (a look at its layout)
            const QString name = QString::fromStdString(std::string(v->as_string()));
            for (QTabWidget* tw : x->findChildren<QTabWidget*>())
                for (int i = 0; i < tw->count(); i++)
                    if (tw->tabText(i).remove('&') == name) tw->setCurrentIndex(i);
            QApplication::processEvents();
        } else if (const json::value* v = st.if_contains("drag")) {
            // [x0, y0, x1, y1] image pixels: a rectangle dragged on the map; an exact zoom waited for (5 min)
            const json::array& p = v->as_array();
            wait();
            if (auto& r = w.explore_view()->canvas->on_rect)
                r(p[0].to_number<double>(), p[1].to_number<double>(), p[2].to_number<double>(), p[3].to_number<double>());
            QElapsedTimer t;
            t.start();
            while ((x->zoom_panel()->running() || x->server_panel()->phase() == "starting") && t.elapsed() < 300000) {
                QApplication::processEvents(QEventLoop::AllEvents, 50);
                QThread::msleep(5);
            }
            QApplication::processEvents();
            note["drawn"] = wait();
            if (!asked_long.empty()) note["asked"] = asked_long;
            asked_long.clear();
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
            note["pressed"] = b && b->isEnabled();
            if (b && b->isEnabled()) b->click();
        } else if (const json::value* v = st.if_contains("save")) {
            // {"path", "how": ''|'screen'|'voids', "options": {...}}: the save, waited for
            const json::object& sv = v->as_object();
            wait();
            if (const json::value* o = sv.if_contains("options")) x->set_save_options(o->as_object(), false);
            bool finished = false, ok = false;
            std::string msg;
            const json::value* how = sv.if_contains("how");
            x->save_to(std::string(sv.at("path").as_string()), how ? std::string(how->as_string()) : "",
                       [&](bool k, const std::string& m) {
                           finished = true, ok = k, msg = m;
                       });
            QElapsedTimer t;
            t.start();
            while (!finished && t.elapsed() < 300000) {
                QApplication::processEvents(QEventLoop::AllEvents, 50);
                QThread::msleep(5);
            }
            note["saved"] = ok;
            note["message"] = msg;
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
                seen["preset"] = qobject_cast<QComboBox*>(d.widget("preset"))->currentData().toString().toStdString();
                seen["note"] = d.note_text();
                json::object en;
                for (const char* n : {"dpi", "match", "width", "pad", "title", "title_edit", "units", "colorbar_label",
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
        } else if (const json::value* v = st.if_contains("state")) {
            (void)v;                // what a closing window remembers of Explore
            wait();
            note["state"] = x->state();
        } else if (const json::value* v = st.if_contains("restore")) {
            // as the first show of Explore in a new session: its output listed and selected, then the rest
            const json::object& d = v->as_object();
            const json::value* r = d.if_contains("root");
            x->remember_opened(d);
            x->refresh_outputs(r && r->is_string() ? std::string(r->as_string()) : std::string());
            note["restored"] = x->restore_state(d);
            note["output"] = x->dump().at("output");
        } else if (const json::value* v = st.if_contains("runs")) {
            // All Runs…: {"filter": words, "sort": column, "descending": bool, "select": root, "show": bool, "grab": file}
            const json::object& d = v->as_object();
            auto* t = x->open_runs();
            QTableWidget* tab = t->table();
            if (const json::value* f = d.if_contains("filter")) t->filter()->setText(QString::fromStdString(std::string(f->as_string())));
            if (const json::value* c = d.if_contains("sort"))
                tab->sortByColumn(int(c->to_number<int64_t>()),
                                  d.if_contains("descending") && d.at("descending").as_bool() ? Qt::DescendingOrder : Qt::AscendingOrder);
            if (const json::value* s = d.if_contains("select"))
                for (int r = 0; r < tab->rowCount(); r++)
                    if (tab->item(r, 0)->data(Qt::UserRole + 2).toString().toStdString() == std::string(s->as_string())) tab->selectRow(r);
            json::array rows;
            for (int r = 0; r < tab->rowCount(); r++) {
                if (tab->isRowHidden(r)) continue;
                json::array cells;
                for (int c = 0; c < tab->columnCount(); c++) cells.emplace_back(tab->item(r, c)->text().toStdString());
                rows.push_back(cells);
            }
            note["rows"] = rows;
            note["selected"] = t->selected();
            note["summary"] = t->summary()->text().toStdString();
            QApplication::processEvents();
            if (const json::value* g = d.if_contains("grab")) t->grab().save(QString::fromStdString(std::string(g->as_string())), "PNG");
            if (d.if_contains("show")) {
                t->show_selected();
                wait();
                note["output"] = x->dump().at("output");
            }
            t->close();
        } else if (const json::value* v = st.if_contains("open")) {
            // Open Output…: a grid file, a sidecar or a folder (the dialog's choice)
            note["opened"] = x->open_path(std::string(v->as_string()));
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
        } else if (const json::value* v = st.if_contains("drag_left")) {
            // the left panel's edge dragged to that place, as the mouse does
            if (auto* sp = dynamic_cast<PanelSplitter*>(w.centralWidget())) sp->drag_to(int(v->to_number<int64_t>()));
        } else if (const json::value* v = st.if_contains("open_groups")) {
            // every folding group of the tabs opened or folded
            for (auto* g : w.findChildren<QGroupBox*>())
                if (auto* c = dynamic_cast<lamina::app::Collapsible*>(g)) c->set_open(v->as_bool());
            QApplication::processEvents();
        } else if (const json::value* v = st.if_contains("advanced")) {
            w.set_advanced(v->as_bool());
        } else if (const json::value* v = st.if_contains("figure_set")) {
            // the Plots tab's figure set of that row picked: its options shown
            QWidget* page = w.job_tabs()->tabs()->widget(lamina::app::PLOTS);
            page->findChild<QListWidget*>()->setCurrentRow(int(v->to_number<int64_t>()));
            QApplication::processEvents();
        } else if (const json::value* v = st.if_contains("popup")) {
            // a menu's open list as an image: {"popup": the widget, "to": file}
            auto* c = qobject_cast<QComboBox*>(x->widget(std::string(v->as_string())));
            c->showPopup();
            QApplication::processEvents();
            c->view()->window()->grab().save(QString::fromStdString(std::string(st.at("to").as_string())), "PNG");
            c->hidePopup();
        } else if (const json::value* v = st.if_contains("grab")) {
            wait();
            QApplication::processEvents();
            w.explore_view()->canvas->finish_strokes();     // (the canvas may have another size since the wait)
            const QString path = QString::fromStdString(std::string(v->as_string()));
            note["grabbed"] = w.grab().save(path, "PNG");
            int k = 0;              // the dialogs open over it (the critical points' distributions): beside it
            for (QWidget* t : QApplication::topLevelWidgets())
                if (t != &w && t->isVisible() && qobject_cast<QDialog*>(t))
                    t->grab().save(QString(path).replace(".png", QString("-%1.png").arg(++k)), "PNG");
        }
        const json::value* nw = st.if_contains("no_wait");   // (tests: what shows while a search still runs)
        if (!(nw && nw->is_bool() && nw->as_bool()) && !wait()) {
            std::cerr << "lamina-app: a map was not drawn within 2 minutes" << std::endl;
            return 1;
        }
        if (step_times) {                   // the map and its bar painted too: what the eye waits for
            w.explore_view()->canvas->finish_strokes();
            w.explore_view()->canvas->repaint();
            w.explore_view()->colorbar->repaint();
            note["ms"] = double(step_clock.elapsed());
            if (const auto f = x->first_look())   // first drawn in colours or with lines for now: when that showed
                note["first_ms"] = double(std::chrono::duration_cast<std::chrono::milliseconds>(*f - step_start).count());
        }
        if (!asked_heavy.empty()) note["asked_heavy"] = asked_heavy;      // (any step: a search, a load, a zoom)
        asked_heavy.clear();
        if (const json::value* v = st.if_contains("dump"); v && v->as_bool()) {
            json::object d = x->dump();
            d["tab"] = w.job_tabs()->current_tab();
            d["right"] = w.explore_view()->isVisible() ? "explore" : "panel";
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

int main(int argc, char** argv) {
    Options o;
    if (!parse(argc, argv, o)) {
        std::cerr << kUsage << std::endl;
        return 2;
    }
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
    // (its thread ended after the main window and before the application, whichever way main returns)
    struct StopGpuSums {
        ~StopGpuSums() { lamina::app::stop_gpu_sums(); }
    } stop_gpu_sums_at_end;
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
        places.python = lamina::jobs::find_analysis_python();
        lamina::jobs::set_places(places);
    }
    if (!o.draw_figure.empty()) return draw_figure(o.draw_figure, o.draw_figure_out);
    const bool test = !o.run_steps.empty() || !o.run_queue.empty() || !o.dump_tabs.empty() || o.dump_runs ||
                      o.dump_running || !o.screenshot.empty() || !o.dump_setup.empty() || !o.dump_twin.empty() || !o.dump_quijote.empty() ||
                      !o.explore_steps.empty();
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
    w.runs()->reload_now();
    w.running()->poll_now();
    if (!o.screenshot.empty()) {
        w.show();
        QTimer::singleShot(300, &w, [&] {
            const bool ok = w.grab().save(QString::fromStdString(o.screenshot), "PNG");
            QApplication::exit(ok ? 0 : 1);
        });
        return app.exec();
    }
    w.show();
    if (o.setup || w.first_run()) QTimer::singleShot(300, &w, [&w] { w.run_setup(); });
    return app.exec();
}
