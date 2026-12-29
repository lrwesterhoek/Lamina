// --explore-steps: the Explore tab driven step by step.
#include "explore_steps.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <thread>
#include <utility>

#include <QApplication>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QMetaObject>
#include <QStatusBar>
#include <QThread>

#include "../../analysis/base/json_get.h"
#include "../../analysis/base/util.h"
#include "../explore_answers.h"
#include "../explore_canvas.h"
#include "../explore_colour_bar.h"
#include "../explore_server_ui.h"
#include "../explore_tab.h"
#include "../explore_voids_ui.h"
#include "../explore_zoom_steps.h"
#include "../explore_zoom_ui.h"
#include "../job_tabs.h"
#include "../main_window.h"
#include "drive.h"
#include "../../env_knobs.h"
#include "places.h"

namespace lamina::app::drive {

ExploreDrive::ExploreDrive(MainWindow& window) : w(window), x(window.explore()) {
    x->voids_panel()->confirm = [this](const std::string& t) {
        asked_long = t;
        return true;
    };
    heavy_ok_test_answer = [this](const std::string& title, const std::string& t) {
        asked_heavy += (asked_heavy.empty() ? "" : "\n") + title + ": " + t;
        QElapsedTimer open;
        open.start();
        while (open.elapsed() < heavy_open) QApplication::processEvents(QEventLoop::AllEvents, 20), QThread::msleep(5);
        return heavy_answer;
    };
}

void ExploreDrive::settle() {
    QApplication::processEvents();
    QElapsedTimer t;
    for (t.start(); !w.settled() && t.elapsed() < 120000; QThread::msleep(2)) QApplication::processEvents(QEventLoop::AllEvents, 20);
}

bool ExploreDrive::wait() {
    settle();
    return x->wait_drawn(120000);
}

void ExploreDrive::wait_server() {
    QElapsedTimer t;
    t.start();
    while ((x->server_panel()->looking() || x->server_panel()->phase() == "starting" || x->answers()->answering() || x->zoom_panel()->running()) && t.elapsed() < 300000) {
        QApplication::processEvents(QEventLoop::AllEvents, 50);
        QThread::msleep(5);
    }
    QApplication::processEvents();
}

void ExploreDrive::zoom_ended() {
    QElapsedTimer t;
    t.start();
    zoom_look.clear();
    while ((x->zoom_panel()->running() || x->server_panel()->phase() == "starting") && t.elapsed() < 300000) {
        QApplication::processEvents(QEventLoop::AllEvents, 50);
        if (json::object s = x->scroll_state(); s.at("previewing").as_bool()) zoom_look = std::move(s);
        QThread::msleep(5);
    }
    QApplication::processEvents();
}

void ExploreDrive::zoom_planned(const json::object& step) {
    const json::value* no_wait = step.if_contains("no_wait");
    while (!(no_wait && no_wait->is_string()) && !x->steps()->zoom_planned()) QApplication::processEvents(QEventLoop::AllEvents, 20);
}

namespace {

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
struct PulseEnd {
    std::shared_ptr<Pulse> p;
    ~PulseEnd() {
        p->stop = true;
        if (p->thread.joinable()) p->thread.join();
    }
};

double disk_mb() {             // read from the disks so far, background loads and all (Linux)
    std::ifstream io("/proc/self/io");
    for (std::string k; io >> k;)
        if (double v = 0; k == "read_bytes:" && io >> v) return v / 1e6;
    return 0;
}

// the kind of a step: the one whose name it holds, and with it nothing else than that kind takes. Null: none, a step that
// only waits and dumps
const StepKind* kind_of(const json::object& step) {
    const auto general = [](std::string_view k) { return k == "dump" || k == "no_wait"; };
    if (std::all_of(step.begin(), step.end(), [&](const auto& kv) { return general(kv.key()); })) return nullptr;
    for (const auto* kinds : {&map_steps(), &output_steps(), &window_steps()})
        for (const StepKind& kind : *kinds)
            if (step.contains(kind.name) && std::all_of(step.begin(), step.end(), [&](const auto& kv) {
                    const std::string_view k = kv.key();
                    return k == kind.name || general(k) || std::find(kind.with.begin(), kind.with.end(), k) != kind.with.end();
                }))
                return &kind;
    throw StepFault("no such step: " + json::serialize(step));
}

}  // namespace

// The Explore tab driven step by step (tests/py_lamina_explore_tab_test.py). Each step waits for the map it asks for;
// 'dump' appends the controls and the map (ExploreControls::dump) to the printed list. A 'key' step fires the window's
// shortcut for those keys when it is on (the focus rules of explore_keys), and says so.
static int run_explore_steps(MainWindow& w, const json::array& steps) {
    std::vector<const StepKind*> kinds;      // (every step's before the first is made: a wrong name fails at once)
    for (const json::value& step : steps) kinds.push_back(kind_of(step.as_object()));
    w.resize(1400, 900);
    w.show();
    ExploreDrive app(w);
    ExploreControls* const x = app.x;
    json::array out;
    const bool step_times = Env::flag("LAMINA_STEP_TIMES");    // each step's wall time in its note
    const bool step_log = Env::flag("LAMINA_STEP_LOG");        // each step said as it starts
    const auto pulse = std::make_shared<Pulse>();
    if (step_times) pulse->start();
    const PulseEnd pulse_end{pulse};
    app.settle();                           // (the job tabs know what is there before the first step)
    for (size_t i = 0; i < steps.size(); i++) {
        const json::object& step = steps[i].as_object();
        json::object note;
        QElapsedTimer step_clock;
        step_clock.start();
        const auto step_start = std::chrono::steady_clock::now();
        x->mark_first_look();
        pulse->restart();
        const double read_before = step_times ? disk_mb() : 0;
        if (step_log) std::cerr << "step " << i << ": " << json::serialize(step) << std::endl;
        const bool no_wait = jget::flag(step, "no_wait");
        if (const StepKind* kind = kinds[i]) kind->run(app, {step.at(kind->name), step, note, no_wait});
        if (!no_wait && !app.wait()) {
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
        if (const std::string asked = std::exchange(app.asked_long, {}); !asked.empty()) note["asked"] = asked;
        if (const std::string asked = std::exchange(app.asked_heavy, {}); !asked.empty()) note["asked_heavy"] = asked;      // (any step: a search, a load, a zoom)
        if (const json::value* v = step.if_contains("dump"); v && v->as_bool()) {
            lay_out();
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

int explore_steps(MainWindow& w, const std::string& path) {
    const auto req = read_request(path);
    if (!req) return 2;
    try {
        const json::value* steps = req->if_contains("steps");
        if (!steps || !steps->is_array()) throw StepFault(path + ": no steps");
        return run_explore_steps(w, steps->as_array());
    } catch (const StepFault& e) {
        std::cerr << "lamina-app: " << e.what() << std::endl;
        return 2;
    }
}

}  // namespace lamina::app::drive
