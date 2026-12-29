// The window: see main_window.h.
#include "main_window.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <tuple>

#include <QAbstractItemView>
#include <QAbstractSpinBox>
#include <QAction>
#include <QApplication>
#include <QByteArray>
#include <QClipboard>
#include <QCloseEvent>
#include <QDateTime>
#include <QDialog>
#include <QDir>
#include <QFile>
#include <QFileDevice>
#include <QFileDialog>
#include <QFileInfo>
#include <QGuiApplication>
#include <QIODevice>
#include <QKeySequence>
#include <QLabel>
#include <QLocale>
#include <QMenu>
#include <QMenuBar>
#include <QObject>
#include <QPaintEvent>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QScreen>
#include <QSettings>
#include <QShortcut>
#include <QSize>
#include <QStackedWidget>
#include <QStatusBar>
#include <QString>
#include <QTabWidget>
#include <QTimer>
#include <QWidget>

#include "../analysis/explore/cache_memory.h"
#include "../analysis/explore/cube_cache.h"
#include "../analysis/base/free_later.h"
#include "../analysis/jobs/jobs.h"
#include "../analysis/base/json_get.h"
#include "../analysis/runs/run_layout.h"
#include "../analysis/runs/runlog.h"
#include "../analysis/jobs/sim_jobs.h"
#include "../analysis/base/util.h"
#include "../gb_units.h"
#include "../posix_compat.h"
#include "app_style.h"
#include "explore_caches.h"
#include "explore_canvas.h"
#include "explore_outputs.h"
#include "explore_saving.h"
#include "explore_tab.h"
#include "explore_zoom_steps.h"
#include "export_dialog.h"
#include "figures_tab.h"
#include "folders.h"
#include "help.h"
#include "job_strip.h"
#include "job_tabs.h"
#include "panel_splitter.h"
#include "quijote_dialog.h"
#include "running_tab.h"
#include "runs_tab.h"
#include "setup_dialog.h"
#include "sim_window.h"
#include "twin_dialog.h"
#include "widgets.h"
#include "zoom_dialog.h"

// the build's git revision and time (build_info.cc)
char const* dtfeBuildRevision();
char const* dtfeBuildTime();

namespace lamina::app {

std::string version_text() { return std::string("Lamina ") + dtfeBuildRevision() + " (built " + dtfeBuildTime() + ")"; }

MainWindow::MainWindow(const WindowOptions& o, bool test) : opts_(o) {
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
        mem_strip_->setStyleSheet(r.mem.pressure == P::critical ? AppStyle::words_sheet(colours::kWrong) : r.mem.pressure == P::high
                                  ? AppStyle::words_sheet(colours::kLookOut) : "color: gray");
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
        if (job.kind != "plots") explore_->outputs()->list_outputs(job_start_);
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
    stop_and_quit = [this] { return question(this, "Lamina", "A job is running. Stop it and quit?", "Stop and quit", Return::no); };
    auto* watch = new QTimer(this);
    connect(watch, &QTimer::timeout, this, [this] { watch_memory(); });
    watch->start(1500);
}

QSize MainWindow::first_size() {
    const QScreen* s = QGuiApplication::primaryScreen();
    const QSize room = s ? s->availableSize() - QSize(0, 32) : QSize(1400, 900);       // (32: the title bar)
    const int h = std::clamp(room.height() * 95 / 100, std::min(900, room.height()), 1200);
    return QSize(std::min(std::max(1400, PanelSplitter::kLeft + h - 224 + 87), room.width()), h);
}

MainWindow::~MainWindow() {
    disconnect(focus_conn_);
    for (auto* w : windows()) delete w;          // (they ask the run panel and Explore, which would go before them)
#ifdef __APPLE__
    if (pressure_) {
        dispatch_source_cancel(pressure_);
        dispatch_release(pressure_);
    }
#endif
}

void MainWindow::show_job() {
    if (!panel_->running()) return job_strip_->hide();
    job_strip_->show_job(QString::fromStdString(panel_->job_title()), *panel_->bar(),
                         panel_->stopping() ? QString::fromUtf8("Stopping\u2026") : QString::fromStdString(panel_->time_left()),
                         !panel_->stopping());
}

void MainWindow::job_memory(bool start) { job_memory(start, panel_->last_job().kind); }

int64_t MainWindow::job_memory(bool start, const std::string& kind) {
    if (start && kind != "data") figures_->let_go();
    if (!explore_) return 0;
    if (!start) {
        if (capped_) explore_->caches()->job_ended();
        capped_ = false;
        return 0;
    }
    if (kind == "data") return 0;
    capped_ = true;
    const bool heavy = kind == "grids" || kind == "custom" || kind == "pipeline" || kind == "voids" || kind == "tables" ||
                       kind == "meanfield" || kind == "twin" || kind == "zoom";          // (~17 GB at 1024^3: no void or critical-point search beside it)
    return explore_->caches()->job_started(heavy);
}

int64_t MainWindow::memory_short(bool critical) {
    figures_->let_go();
    if (!explore_) return 0;
    const int64_t freed = explore_->caches()->memory_pressure(critical);
    const int64_t mapped = critical ? lamina::explore::last_closed_mapped() : 0;
    if (freed >= kMuch || mapped >= (int64_t(1) << 30))
        statusBar()->showMessage("Memory is short: close other programs, or expect slower maps", 8000);
    return freed;
}

void MainWindow::watch_memory() {
    if (starting_ || lamina::freeing()) return;
    explore_->caches()->limit();
#ifndef __APPLE__
    using P = memory_now::Pressure;
    const P now = memory_now::pressure();
    const int64_t kept = explore_->caches()->bytes();
    if (now >= P::high && (now > memory_level_ || kept >= kept_then_ + kMuch)) {
        memory_short(now == P::critical);
        kept_then_ = explore_->caches()->bytes();
    }
    kept_then_ = std::min(kept_then_, kept);
    memory_level_ = now;
#endif
}

void MainWindow::start_up() {
    when_drawn_ = [this] {
        if (tabs_->current_tab() == lamina::app::EXPLORE) explore_tab_view(lamina::app::EXPLORE);
        runs_->reload();
        running_->poll();
    };
    show();
}

bool MainWindow::settled() const { return tabs_->settled() && panel_->settled() && figures_->settled() && runs_->settled(); }

void MainWindow::build_menus() {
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
    item(file, "Open grid file\u2026", "Ctrl+O", explore([this] { explore_->outputs()->open_dialog(false); }));
    item(file, "Open folder\u2026", "", explore([this] { explore_->outputs()->open_dialog(true); }));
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
    const auto show_page = [this](lamina::app::HelpWindow*& window, const char* title, const char* page) {
        if (!window) window = new lamina::app::HelpWindow(title, page, this);
        window->show();
        window->raise();
        window->activateWindow();
    };
    item(help, "Lamina help", "", [this, show_page] { show_page(help_, "Lamina help", "launcher.md"); })->setShortcut(QKeySequence::HelpContents);
    item(help, "About Lamina", "", [this, show_page] {
        tabs_->looks().ask("about", [this, show_page] {
            return [this, show_page, programs = lamina::app::AboutDialog::programs()] {
                if (lamina::app::AboutDialog(version_text(), programs, this).exec() == QDialog::Accepted) show_page(credits_, "Credits", "credits.md");
            };
        });
    })->setMenuRole(QAction::AboutRole);
}

void MainWindow::build_run_menu() {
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

void MainWindow::build_explore_menu() {
    QMenu* xm = menuBar()->addMenu("Explore");
    auto usable = [this](const std::string& w) {
        const bool on = tabs_->current_tab() == lamina::app::EXPLORE && explore_->outputs()->has_outputs();
        return w == "runs" || w == "refresh" || (w == "save" && on && explore_->saver()->can_save()) ||
               (w == "options" && on) || (w == "in" && on && explore_->steps()->can_magnify()) ||
               (w == "out" && on && explore_->steps()->can_zoom_out()) || (w == "whole" && on && explore_->steps()->zoomed_in()) ||
               (w == "slice-1" && on && explore_->can_step_slice(-1)) || (w == "slice1" && on && explore_->can_step_slice(1)) ||
               (w == "field-1" && on && explore_->can_step_field(-1)) || (w == "field1" && on && explore_->can_step_field(1)) ||
               (w == "zoom-1" && on && explore_->steps()->can_step_zoom(-1)) || (w == "zoom1" && on && explore_->steps()->can_step_zoom(1)) ||
               (w.rfind("view", 0) == 0 && on && explore_->steps()->picture_why(lamina::app::Picture(w.back() - '0')).empty());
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
        for (size_t k = 0; k < all.size(); k++) all[k]->setChecked(lamina::app::Picture(k) == explore_->steps()->picture());
    };
    for (size_t k = 0; k < lamina::app::kPictureNames.size(); k++) {
        const std::string keys = "Ctrl+" + std::to_string(k + 1);
        views.push_back(add(lamina::app::kPictureNames[k], keys.c_str(), "view" + std::to_string(k),
                            [this, k] { explore_->steps()->show_picture(lamina::app::Picture(k)); }));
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
    add("Whole slice", "Ctrl+Shift+O", "whole", [this] { explore_->steps()->whole_slice(); });
    add("Zoom back", "Ctrl+[", "zoom-1", [this] { explore_->steps()->step_zoom(-1); });
    add("Zoom forward", "Ctrl+]", "zoom1", [this] { explore_->steps()->step_zoom(1); });
    xm->addSeparator();
    add("Save image\u2026", "Ctrl+S", "save", [this] { explore_->saver()->save_image(); });
    add("Save options\u2026", "", "options", [this] { explore_->saver()->open_save_options(); });
    xm->addSeparator();
    add("Refresh", "", "refresh", [this] {
        tabs_->set_current_tab(lamina::app::EXPLORE);
        explore_->outputs()->refresh();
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
        if (!explore_->outputs()->has_outputs()) return;
        tabs_->set_current_tab(lamina::app::EXPLORE);
        using lamina::app::Picture;
        explore_->steps()->show_picture(explore_->steps()->picture() == Picture::grid ? Picture::map : Picture::grid);
    });
}

lamina::app::RunsWindow* MainWindow::open_runs() {
    if (!runs_window_) {
        runs_window_ = new lamina::app::RunsWindow(make_runs(), this);
        runs_window_->table()->show_rows_of(*runs_);
    }
    auto* t = runs_window_->table();
    runs_window_->show();
    runs_window_->raise();
    runs_window_->activateWindow();
    if (t->chosen().empty()) t->select({explore_->outputs()->shown_root()});
    return runs_window_;
}

void MainWindow::run_setup() {
    SetupDialog dlg(this, tabs_->data_root_text(), true);
    const bool ok = dlg.exec() == QDialog::Accepted;
    if (settings_) settings_->setValue("setup_done", 1);
    if (ok) apply_settings(dlg);
}

void MainWindow::open_settings(int page, const std::string& row) {
    lamina::app::AppSettings now{lamina::app::folders(), "", panel_->notify_on()};
    if (settings_) now.monofonic = settings_->value("monofonic").toString().toStdString();
    SetupDialog dlg(this, tabs_->data_root_text(), false, now);
    dlg.show_page(page);
    if (!row.empty()) dlg.focus_row(row);
    if (dlg.exec() == QDialog::Accepted) apply_settings(dlg);
}

void MainWindow::apply_settings(const SetupDialog& dlg) {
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

void MainWindow::run_twin(const std::string& what) {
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

void MainWindow::run_zoom(const std::string& twin) {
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

void MainWindow::run_quijote() {
    if (!quijote_window_) {
        auto* w = quijote_window_ = new lamina::app::QuijoteDialog(this, tabs_->data_root_text());
        connect_window(w);
        w->use_simulation = [this](const std::string& sim) { show_tab([&] { tabs_->use_simulation(sim); }); };
    }
    open_window(quijote_window_);
}

void MainWindow::connect_window(lamina::app::SimWindow* w) {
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

void MainWindow::open_window(lamina::app::SimWindow* w) {
    w->set_data_root(tabs_->data_root_text());
    w->show();
    w->raise();
    w->activateWindow();
}

void MainWindow::show_tab(const std::function<void()>& go) {
    go();
    raise();
    activateWindow();
}

void MainWindow::show_run_panel() {
    if (tabs_->current_tab() == lamina::app::EXPLORE) tabs_->set_current_tab(lamina::app::DATA);
}

void MainWindow::keep_programs(const lamina::jobqueue::Built& b) {
    if (!settings_ || b.kind() != "twin") return;
    const auto t = lamina::simjobs::TwinSettings::from_dict(b.to_dict());
    settings_->setValue("monofonic", QString::fromStdString(t.monofonic));
    settings_->setValue("gadget4", QString::fromStdString(t.gadget));
}

std::vector<lamina::app::SimWindow*> MainWindow::windows() const {
    std::vector<lamina::app::SimWindow*> out;
    for (lamina::app::SimWindow* w : std::initializer_list<lamina::app::SimWindow*>{twin_window_, zoom_window_, quijote_window_})
        if (w) out.push_back(w);
    return out;
}

void MainWindow::refresh_windows() {
    for (auto* w : windows())
        if (w->isVisible()) w->runs_changed();
}

std::vector<std::string> MainWindow::figure_folders() const {
    std::vector<std::string> out = {tabs_->plots.figures_root_, tabs_->pipe.figures_root_};
    const json::object& spec = panel_->last_job().spec;
    if (const json::value* r = spec.if_contains("figures_root"); r && r->is_string() && !r->as_string().empty()) out.emplace_back(r->as_string());
    return out;
}

struct MainWindow::Offer {
    QString text;
    RunPanel::Buttons steps;
};

MainWindow::Offer MainWindow::offer_grids(const json::object& spec, const std::string& kind, const Now& now) {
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

void MainWindow::offer_next(const json::object& spec, const std::string& kind) {
    const Now now{tabs_->data_root_text(), tabs_->spec.sim, tabs_->spec.snapshots};
    tabs_->looks().ask("offer", [this, spec, kind, now] {
        return [this, offer = offer_of(spec, kind, now)] {
            if (!offer.text.isEmpty() && !panel_->running()) panel_->show_next(offer.text, offer.steps);
        };
    });
}

MainWindow::Offer MainWindow::offer_of(const json::object& spec, const std::string& kind, const Now& now) {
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

std::unique_ptr<lamina::app::ExportDialog> MainWindow::export_dialog(QSettings* settings, const lamina::app::ShownJob& job, const lamina::app::JobNeeds& needs,
                                                                     const std::optional<lamina::times::Expected>& cpu) {
    std::string note = "Set the paths in the script";
    if (cpu) note += ". Earlier runs on the CPU: " + lamina::times::about(*cpu, "\u2248 ") + " per snapshot";
    return std::make_unique<lamina::app::ExportDialog>(job.script_kind(), job.script_name(), needs, QString::fromStdString(note),
                                                       settings, this);
}

bool MainWindow::first_run() const {
    if (!settings_ || settings_->value("setup_done").isValid()) return false;
    const bool working = settings_->contains("spec") && lamina::jobs::root_ok(tabs_->data_root_text()) &&
                         lamina::jobs::binary_built("ps");
    return !working;
}

void MainWindow::start_demo() {
    tabs_->looks().ask("demo", [this, root = tabs_->data_root_text()] {
        return [this, demo = lamina::jobs::demo_spec(lamina::jobs::own_files_folder(root) + "/demo")] { start_demo(demo); };
    });
}

void MainWindow::start_demo(const lamina::jobs::CustomSpec& demo) {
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

void MainWindow::look_at(const ShownPtr& taken, const LookAt& look, const None& none) {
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

void MainWindow::copy_commands() {
    if (tabs_->current_tab() == lamina::app::EXPLORE) return;
    look_at(std::make_shared<const Shown>(tabs_->take()), [this](const ShownPtr&, const lamina::jobqueue::Built& b) {
        return [this, steps = b.steps()] {
            if (steps.empty()) return say("Not copied: nothing to run");
            QApplication::clipboard()->setText(QString::fromStdString(lamina::jobs::script_text(steps)));
            say("Copied " + std::to_string(steps.size()) + " command" + (steps.size() != 1 ? "s" : ""));
        };
    }, [this](const Shown&, const std::string& why) { say("Not copied: " + why); });
}

void MainWindow::export_job() {
    if (tabs_->current_tab() == lamina::app::EXPLORE) return;
    look_at(std::make_shared<const Shown>(tabs_->take()), [this](const ShownPtr& job, const lamina::jobqueue::Built& b) {
        return [this, job, b, steps = b.steps(), needs = job->needs(), cpu = job->cpu_time()] {
            if (steps.empty()) return say("Not exported: nothing to run");
            export_job(*job, b, steps, needs, cpu);
        };
    }, [this](const Shown&, const std::string& why) { say("Not exported: " + why); });
}

void MainWindow::say(const std::string& text) { statusBar()->showMessage(QString::fromStdString(text), 8000); }

void MainWindow::export_job(const Shown& job, const lamina::jobqueue::Built& b, const std::vector<lamina::jobs::Step>& steps,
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

void MainWindow::build_view_menu() {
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

void MainWindow::build_explore(bool test) {
    explore_view_ = new lamina::app::ExploreView;
    explore_ = new lamina::app::ExploreControls(explore_view_, [this] { return root(); }, [this] { return dirs(); },
                                                test ? nullptr : settings_);
    explore_->status = runs_->on_message;
    explore_->outputs()->on_all_runs = [this] { open_runs(); };
    explore_->queue_job = [this](const std::string& kind, const json::object& spec) { queue_job(kind, spec); };
    explore_->run_again = [this](const std::string& at, const std::vector<std::string>& more) { return run_again(at, more); };
    tabs_->explore_slice = [this] { return explore_->shown_slice(); };
    tabs_->set_explore(explore_);
    tabs_->on_tab_view = [this](int tab) { explore_tab_view(tab); };
    tabs_->on_root_changed = [this] {
        if (explore_->outputs()->has_outputs() || explore_->outputs()->listing()) explore_->outputs()->refresh();      // (it lists this root's outputs)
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

void MainWindow::explore_tab_view(int tab) {
    if (!right_) return;
    right_->setCurrentWidget(tab == lamina::app::EXPLORE ? static_cast<QWidget*>(explore_view_) : panel_);
    explore_keys(tab);
    if (tab == lamina::app::EXPLORE && !explore_->outputs()->has_outputs() && !explore_->outputs()->listing()) {
        if (when_drawn_) return;                  // (start_up lists them)
        // the first time: the output, field, slice and range of last time
        json::object saved;
        if (settings_ && !explore_seen_) {
            try {
                const json::value v = lamina::parse_json(settings_->value("explore", "{}").toString().toStdString());
                if (v.is_object()) saved = v.as_object();
            } catch (const std::exception&) {
            }
        }
        explore_seen_ = true;
        explore_->outputs()->open_state(saved);
    }
}

void MainWindow::explore_keys(int tab) {
    if (!tabs_) return;
    const bool on = (tab < 0 ? tabs_->current_tab() : tab) == lamina::app::EXPLORE;
    for (auto* sc : far_keys_) sc->setEnabled(on);
    for (auto* a : slice_keys_) a->setEnabled(on);
    QWidget* f = QApplication::focusWidget();
    const bool own = f && (qobject_cast<QAbstractSpinBox*>(f) || qobject_cast<QAbstractItemView*>(f) ||
                           (f->parentWidget() && qobject_cast<QAbstractSpinBox*>(f->parentWidget())));
    for (auto* a : field_keys_) a->setEnabled(on && !own);
}

void MainWindow::explore_output(const std::string& root) {
    tabs_->set_current_tab(lamina::app::EXPLORE);
    explore_->outputs()->open_output(root);
}

RunsTab* MainWindow::make_runs() {
    auto* t = new RunsTab([this] { return root(); }, [this] { return dirs(); },
                          [this] { return explore_ ? explore_->outputs()->opened() : std::vector<std::string>{}; });
    t->on_message = [this](const std::string& m) { statusBar()->showMessage(QString::fromStdString(m), 8000); };
    t->on_load_settings = [this](const lamina::runlog::RunRecord& r) { tabs_->load_run_settings(r); };
    t->queue_job = [this](const std::string& kind, const json::object& spec) { queue_job(kind, spec); };
    t->on_explore = [this](const std::string& root) { explore_output(root); };
    // (Explore drops the outputs whose grids have left the disk, e.g. of a trashed run)
    t->on_rescanned = [this] {
        if (explore_) explore_->outputs()->refresh_if_vanished();
    };
    return t;
}

std::string MainWindow::root() const { return tabs_->spec.data_root; }

std::vector<std::string> MainWindow::dirs() const {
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

void MainWindow::register_custom_output(bool final) {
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

void MainWindow::restore_jobs() {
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

void MainWindow::save_jobs() {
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

void MainWindow::run_current(bool queue, bool dry, Said said) {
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

void MainWindow::queue_job(const std::string& kind, const json::object& spec) {
    try {
        const auto b = lamina::jobqueue::Built::of(kind, spec);
        panel_->enqueue(b);
        runs_->on_message((panel_->queue_paused() ? "Added to the queue, which is paused: " : "Added to the queue: ") + b.summary());
    } catch (const std::exception& e) {
        runs_->on_message(std::string("Could not queue it: ") + e.what());
    }
}

bool MainWindow::run_again(const std::string& at, const std::vector<std::string>& more) {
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

void MainWindow::restore_queue() {
    json::value q, opts;
    try {
        q = lamina::parse_json(settings_->value("queue", "[]").toString().toStdString());
        opts = lamina::parse_json(settings_->value("queue_options", "{}").toString().toStdString());
    } catch (const std::exception&) {
        return;
    }
    auto flag = [&](const char* k) { return !opts.is_object() || jget::flag(opts.as_object(), k, true); };
    panel_->set_queue(lamina::jobqueue::restore(q), flag("stop_on_fail"), flag("wait"), flag("notify"));
}

void MainWindow::paintEvent(QPaintEvent* e) {
    QMainWindow::paintEvent(e);
    if (when_drawn_) QTimer::singleShot(0, this, [this] {
        if (const auto then = std::exchange(when_drawn_, {})) then();
    });
}

void MainWindow::closeEvent(QCloseEvent* e) {
    if (panel_->running() && !stop_and_quit()) return e->ignore();
    panel_->stop_now();
    if (settings_) settings_->setValue("window", saveGeometry());
    if (settings_ && explore_ && explore_seen_)
        settings_->setValue("explore", QString::fromStdString(lamina::py_json_dumps(explore_->state())));
    QMainWindow::closeEvent(e);
}

}  // namespace lamina::app
