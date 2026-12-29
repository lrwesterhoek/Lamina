// --run-steps and --run-queue: a job, and a saved queue, run in the run panel.
#include "drive.h"
#include "places.h"

#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <utility>

#include <QAbstractItemView>
#include <QAction>
#include <QApplication>
#include <QKeySequence>
#include <QLabel>
#include <QListWidget>
#include <QObject>
#include <QPlainTextEdit>
#include <QProgressBar>
#include <QPushButton>
#include <QString>
#include <QTimer>

#include "../../analysis/jobs/jobqueue.h"
#include "../../analysis/base/json_get.h"
#include "../../analysis/base/util.h"
#include "../figures_tab.h"
#include "../job_strip.h"
#include "../job_tabs.h"
#include "../main_window.h"
#include "../run_panel.h"

namespace lamina::app::drive {

namespace {

json::object strip_texts(MainWindow& w) {
    const auto* s = w.job_strip();
    return {{"shown", s->isVisible()}, {"name", s->name()->full_text().toStdString()}, {"time", s->time()->text().toStdString()},
            {"bar", json::array{s->bar()->minimum(), s->bar()->maximum(), s->bar()->value()}}, {"stop", s->stop_button()->isEnabled()}};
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

}  // namespace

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
        st.label = jget::str(so, "label");
        for (const auto& a : so.at("argv").as_array()) st.argv.emplace_back(a.as_string());
        if (const auto* e = so.if_contains("env"))
            for (const auto& kv : e->as_object()) st.env.set(std::string(kv.key()), std::string(kv.value().as_string()));
        st.tee = jget::str(so, "tee");
        st.after = jget::str(so, "after");
        job.steps.push_back(std::move(st));
    }
    job.grids_sim = jget::str(spec, "grids_sim");
    if (const auto* v = spec.if_contains("total_snaps")) job.total_snaps = v->to_number<int64_t>();
    if (const auto* v = spec.if_contains("total_known")) job.total_known = v->as_bool();
    const QString stop_when = QString::fromStdString(jget::str(spec, "stop_when"));
    job.title = jget::str(spec, "title");
    const std::string stop_by = jget::str(spec, "stop_by");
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
                if (const std::string png = jget::str(spec, "grab"); !png.empty()) take_picture(&w, QString::fromStdString(png));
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
    if (const std::string png = jget::str(spec, "grab"); !png.empty() && stop_when.isEmpty()) take_picture(&w, QString::fromStdString(png));
    for (const auto& kv : more) out[kv.key()] = kv.value();
    std::cout << lamina::py_json_dumps(out) << std::endl;
    return 0;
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
    auto flag = [&](const char* k, bool dflt) { return jget::flag(spec, k, dflt); };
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
            if (const std::string text = jget::str(a, "press"); !text.empty())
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

}  // namespace lamina::app::drive
