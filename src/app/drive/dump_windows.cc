// --dump-setup, --dump-twin and --dump-quijote: the windows of the first start, the settings and the simulations.
#include "drive.h"
#include "places.h"

#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <utility>
#include <vector>

#include <QAbstractSpinBox>
#include <QApplication>
#include <QChar>
#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QElapsedTimer>
#include <QEvent>
#include <QEventLoop>
#include <QKeyEvent>
#include <QLabel>
#include <QLineEdit>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QSpinBox>
#include <QStackedWidget>
#include <QString>
#include <QTableWidget>
#include <QThread>
#include <QWidget>

#include "../../analysis/jobs/jobqueue.h"
#include "../../analysis/base/json_get.h"
#include "../../analysis/jobs/sim_jobs.h"
#include "../../analysis/base/util.h"
#include "../job_tabs.h"
#include "../main_window.h"
#include "../quijote_dialog.h"
#include "../setup_dialog.h"
#include "../twin_dialog.h"
#include "../widget_dump.h"
#include "../zoom_dialog.h"

namespace lamina::app::drive {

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
    auto str = [&](const char* k) { return jget::str(req, k); };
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
                take_picture(&dlg, QString::fromStdString(png + "-" + std::to_string(page) + ".png"));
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
            if (const std::string png = str("grab"); !png.empty()) {
                dlg.show();
                take_picture(&dlg, QString::fromStdString(png + "-" + std::to_string(page) + ".png"));
            }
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
            if (const std::string png = str("grab"); !png.empty()) take_picture(&dlg, QString::fromStdString(png));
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

namespace {

// what a simulation window has: its line, its buttons by name, and the job it hands the run panel or the queue (tests)
json::object window_state(const lamina::app::SimWindow& w) {
    json::object buttons;
    for (const QPushButton* b : w.findChildren<QPushButton*>())
        buttons[b->objectName().toStdString()] = json::object{{"text", b->text().toStdString()}, {"enabled", b->isEnabled()}, {"hidden", b->isHidden()}};
    const auto* line = w.findChild<QLabel*>("line");
    const auto* needs = w.findChild<QLabel*>("needs");
    return {{"title", w.windowTitle().toStdString()}, {"line", said(line).toStdString()}, {"needs", said(needs).toStdString()}, {"buttons", buttons}};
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
        lines.push_back(json::value(said(w.findChild<QLabel*>("line")).toStdString()));
    }
    if (steps) out["lines"] = lines;
}
// 'busy' and 'going' of the request stand for the run panel's; its Run and Add to queue buttons are pressed with "run" and
// "queue", and the job each one hands over is kept in 'out'
void drive_window(lamina::app::SimWindow& w, const json::object& req, json::object& out) {
    auto flag = [&](const char* k) { return jget::flag(req, k); };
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
        if (!take_picture(&w, QString::fromStdString(std::string(v->as_string())))) std::cerr << "lamina-app: cannot write " << v->as_string() << std::endl;
    }
    out["window"] = window_state(w);
    if (flag("run")) press("run");                   // (first: a job that waits in the queue is not run beside it)
    if (flag("queue")) press("queue");
    if (const json::value* v = req.if_contains("press"); v && v->is_string()) press(std::string(v->as_string()).c_str());     // (another button)
    if (flag("queue") || flag("run")) out["after"] = window_state(w);
}
void stand_in_panel(lamina::app::SimWindow& w, const json::object& req, json::object& out) {
    w.busy = [on = jget::flag(req, "busy")] { return on; };
    const auto folder = std::make_shared<std::string>();         // (of the job that was queued)
    w.going = [s = jget::str(req, "going"), folder](const std::string& f) {
        return s.empty() && !f.empty() && f == *folder ? std::string("waiting") : s;
    };
    w.start_job = [&out](const lamina::jobqueue::Built& b) {
        out["job"] = job_state(b);
        return true;
    };
    w.queue_job = [&out, folder](const lamina::jobqueue::Built& b) { out["queued"] = job_state(b), *folder = b.sim()->run_folder(); };
}

// --dump-twin with "zoom": the Zoom window (zoom_dialog.cc) filled the same way, its clusters found, what a zoom needs, its
// job and the Grids tab after its Use button (tests/py_lamina_new_methods_app_test.py)
int dump_zoom(MainWindow& w, const json::object& req) {
    auto str = [&](const char* k) { return jget::str(req, k); };
    auto flag = [&](const char* k) { return jget::flag(req, k); };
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

}  // namespace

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
    auto flag = [&](const char* k) { return jget::flag(req, k); };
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
    if (jget::flag(req, "use"))
        if (QPushButton* use = dlg.button("use"); use->isEnabled() && !use->isHidden()) use->click();
    if (used) {
        JobTabs* t = w.job_tabs();
        t->read_widgets();
        out["use"] = json::object{{"spec", t->spec.to_dict()}, {"tab", t->tabs()->currentIndex()}};
    }
    std::cout << lamina::py_json_dumps(out) << std::endl;
    return 0;
}

}  // namespace lamina::app::drive
