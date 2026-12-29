// Lamina's desktop app (Qt 6). It holds no analysis of its own: each screen draws what lamina's library reads or computes.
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
#include <fstream>
#include <iostream>
#include <string>

#include <QApplication>
#include <QCoreApplication>
#include <QElapsedTimer>
#include <QIcon>
#include <QLocale>
#include <QPixmap>
#include <QString>
#include <QTimer>

#include "../analysis/jobs/jobs.h"
#include "../analysis/runs/machine.h"
#include "../analysis/base/proc.h"
#include "../analysis/jobs/run_plan.h"
#include "../analysis/grids/spectral.h"
#include "../posix_compat.h"
#include "app_icon.h"
#include "app_style.h"
#include "drive/drive.h"
#include "drive/places.h"
#include "figure_draw.h"
#include "looks.h"
#include "main_window.h"
#include "running_tab.h"
#include "runs_tab.h"
#include "stroke_fill.h"
#include "volume_rhi.h"
#include "../env_knobs.h"

namespace {

namespace json = boost::json;

struct Options : lamina::app::WindowOptions {
    bool dump_runs = false, dump_voids = false;
    bool dump_running = false;
    std::string screenshot;
    std::string run_steps, run_queue, dump_tabs, dump_setup, dump_twin, dump_quijote, explore_steps, volume_check;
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
    "--stroke-check N            N pictures of random lines, Qt's and Lamina's own filler: how far apart\n"
    "--draw-figure FOLDER OUT    a figure's folder (the step save_bundle's) drawn into OUT: {status, text, note,\n"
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
            std::cout << lamina::app::version_text() << std::endl;
            std::exit(0);
        } else {
            return false;
        }
    }
    return true;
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

#ifdef __APPLE__
// The bundle that scripts/install_gui_app.sh makes for this program, opened by itself: from an icon kept in the Dock, which stands for it
// and not for Lamina in Applications. Its copy of lamina-app is then as old as the last start from there, and PATH, the settings and the
// access to files are not the ones of the login shell and of that app. So Lamina in Applications is opened, which starts this one again
// with all of it (launcher.sh and scripts/gui.sh, which sets LAMINA_REPO). False: there is none, and this one goes on.
bool started_from_applications(const std::string& self) {
    const std::string mac = "/Contents/MacOS/lamina-app";
    if (Env::value("LAMINA_REPO") || self.size() <= mac.size() || self.compare(self.size() - mac.size(), mac.size(), mac) != 0) return false;
    std::ifstream in(self.substr(0, self.size() - mac.size()) + "/Contents/Resources/repo-path");
    std::string repo;
    if (!std::getline(in, repo) || !lamina_is_abs(repo)) return false;                       // (the installer's own app is whole by itself)
    try {
        lamina::ChildSpec open;
        open.argv = {"/usr/bin/open", "-b", "local.dtfe.launcher"};
        open.stdout_devnull = open.stderr_devnull = true;
        return lamina::Child(open).wait() == 0;
    } catch (const std::runtime_error&) {
        return false;
    }
}
#endif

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

// --draw-figure: a figure's folder drawn (figure_draw.h), the answer as one JSON line
int draw_figure(const std::string& folder, const std::string& out) {
    namespace sv = lamina::app::save;
    QElapsedTimer t;
    t.start();
    sv::prepare_native_fonts();
    const sv::NativeResult r = sv::draw_native(folder, out);
    static const char* names[] = {"written", "failed", "too_large"};
    const json::object o{{"status", names[int(r.status)]}, {"text", r.text}, {"note", r.note},
                         {"seconds", double(t.nsecsElapsed()) * 1e-9}};
    std::cout << json::serialize(o) << std::endl;
    return r.status == sv::NativeResult::Status::written ? 0 : 1;
}

int run_app(int argc, char** argv) {
    lamina::ignore_sigpipe();               // (a write to a program that has gone fails, and is said)
    Options o;
    if (!parse(argc, argv, o)) {
        std::cerr << kUsage << std::endl;
        return 2;
    }
#ifdef __APPLE__
    if (argc == 1 && started_from_applications(lamina::self_exe_path())) return 0;
#endif
    lamina::fftw_shared();
    // spin boxes read and show '2.00', as every label does (not the system's '2,00'): before any widget exists
    QLocale::setDefault(QLocale::c());
    if ((!o.make_icon.empty() || !o.draw_figure.empty()) && !std::getenv("QT_QPA_PLATFORM"))
        setenv("QT_QPA_PLATFORM", "offscreen", 1);
    QApplication app(argc, argv);
    lamina::app::AppStyle::put_on(app);
    std::setlocale(LC_NUMERIC, "C");        // (Qt takes the user's: "0.5" is no number in one with a decimal comma)
    QCoreApplication::setOrganizationName("Lamina");
    QCoreApplication::setOrganizationDomain("lamina.local");
    QCoreApplication::setApplicationName("Lamina");
    if (!o.make_icon.empty()) return lamina::app::make_icon(o.make_icon, o.iconset);
    if (!o.volume_check.empty()) return lamina::app::volume_check(o.volume_check);
    if (!o.stroke_check.empty()) return lamina::app::stroke_check(std::atoi(o.stroke_check.c_str()));
    // (the 3D view's graphics objects freed after the main window and before the application, whichever way main
    // returns: freed after it, as statics are, OpenGL's crash)
    struct StopGpu {
        ~StopGpu() { lamina::app::VolumeGpu::shut(); }
    } stop_gpu_at_end;
    QApplication::setWindowIcon(QIcon(QPixmap::fromImage(lamina::app::draw_icon(256))));
    {
        lamina::jobs::Places places;
        if (const char* r = Env::value("LAMINA_REPO")) places.repo = r;
        else places.repo = repo_of_exe(lamina::self_exe_path());
        apply_package_env(places.repo);
        // the analysis Python the commands name: $PYTHON, else the python3 on PATH or the GUI venv that has the packages
        lamina::jobs::set_places(places);
        lamina::jobs::find_python_in_background();
    }
    if (!o.draw_figure.empty()) return draw_figure(o.draw_figure, o.draw_figure_out);
    const bool test = !o.run_steps.empty() || !o.run_queue.empty() || !o.dump_tabs.empty() || o.dump_runs ||
                      o.dump_running || !o.screenshot.empty() || !o.dump_setup.empty() || !o.dump_twin.empty() || !o.dump_quijote.empty() ||
                      !o.explore_steps.empty();
    // (these windows read what they ask for before they go on)
    lamina::app::Looks::at_once = test && o.explore_steps.empty();
    lamina::app::MainWindow w(o, test);
    namespace drive = lamina::app::drive;
    if (!o.explore_steps.empty()) return drive::explore_steps(w, o.explore_steps);
    if (!o.dump_tabs.empty()) return drive::dump_tabs(w, o.dump_tabs);
    if (!o.dump_setup.empty()) return drive::dump_setup(o.dump_setup);
    if (!o.dump_twin.empty()) return drive::dump_twin(w, o.dump_twin);
    if (!o.dump_quijote.empty()) return drive::dump_quijote(w, o.dump_quijote);
    if (!o.run_steps.empty()) return drive::run_steps(w, o.run_steps);
    if (!o.run_queue.empty()) return drive::run_queue(w, o.run_queue);
    if (o.dump_runs) return drive::dump_runs(w, o.dump_voids);
    if (o.dump_running) return drive::dump_running(w);
    if (!o.screenshot.empty()) {
        w.runs()->reload_now();
        w.running()->poll_now();
        w.show();
        QTimer::singleShot(300, &w, [&] {
            const bool ok = lamina::app::drive::take_picture(&w, QString::fromStdString(o.screenshot));
            QApplication::exit(ok ? 0 : 1);
        });
        return app.exec();
    }
    lamina::machine::processes_polled(6);                // (the Running now tab reads them every 5 s: the others take what it read)
    w.start_up();
    if (o.setup || w.first_run()) QTimer::singleShot(300, &w, [&w] { w.run_setup(); });
    return app.exec();
}

}  // namespace

// (left without destroying what is static: a search of the disk, in a thread of its own, may be under way and uses it)
int main(int argc, char** argv) {
    const int rc = run_app(argc, argv);
    std::cout.flush();
    std::fflush(nullptr);
    std::_Exit(rc);
}
