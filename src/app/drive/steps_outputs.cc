// The steps of --explore-steps on the outputs, their files and what is saved.
#include "../../analysis/explore/cache_memory.h"
#include "explore_steps.h"

#include <algorithm>
#include <exception>
#include <filesystem>
#include <iterator>
#include <memory>
#include <utility>

#include <QAbstractButton>
#include <QApplication>
#include <QByteArray>
#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QDir>
#include <QDoubleSpinBox>
#include <QElapsedTimer>
#include <QEvent>
#include <QEventLoop>
#include <QFileInfo>
#include <QLineEdit>
#include <QPlainTextEdit>
#include <QSpinBox>
#include <QString>
#include <QTableWidget>
#include <QThread>
#include <QWidget>

#include "../../analysis/explore/cube_cache.h"
#include "../../analysis/base/json_get.h"
#include "../../analysis/jobs/preset_needs.h"
#include "../../analysis/voids/void_tables.h"
#include "../explore_3d_ui.h"
#include "../explore_caches.h"
#include "../explore_missing.h"
#include "../explore_outputs.h"
#include "../explore_presets_ui.h"
#include "../explore_save.h"
#include "../explore_saving.h"
#include "../explore_server_ui.h"
#include "../explore_tab.h"
#include "../explore_tables.h"
#include "../folders.h"
#include "../job_tabs.h"
#include "../main_window.h"
#include "../run_panel.h"
#include "../runs_tab.h"
#include "../widget_dump.h"
#include "drive.h"
#include "places.h"

namespace lamina::app::drive {

namespace {

void refresh(ExploreDrive& app, const Ask& ask) {
    app.x->outputs()->refresh();
    if (!ask.no_wait) app.wait();
}

void select_output(ExploreDrive& app, const Ask& ask) {
    ask.note["selected"] = app.x->outputs()->select_root(std::string(ask.value.as_string()));
}

// Open in Explore; "maps": drawn until it is there
void open_in_explore(ExploreDrive& app, const Ask& ask) {
    const int64_t maps = app.x->drawn_count();
    app.x->outputs()->open_output(std::string(ask.value.as_string()));
    app.wait();
    ask.note["maps"] = app.x->drawn_count() - maps;
}

// tests: files to take away mid-run (a run trashed from outside); only under the temporary folder
void remove_files(ExploreDrive& app, const Ask& ask) {
    int n = 0;
    const std::string tmp = QDir::tempPath().toStdString() + "/";
    for (const auto& e : ask.value.as_array()) {
        const std::string path(e.as_string());
        std::error_code ec;
        if (path.rfind(tmp, 0) == 0 && std::filesystem::remove(path, ec)) n++;
    }
    ask.note["removed"] = n;
}

// tests: [from, to] pairs, a run's files written again mid-run; only under the temporary folder
// (compared by their real paths: macOS's temporary folder is a link)
void copy_files(ExploreDrive& app, const Ask& ask) {
    const auto real = [](const std::filesystem::path& p) { return std::filesystem::weakly_canonical(p).generic_string() + "/"; };
    const std::string tmp = real(QDir::tempPath().toStdString());
    for (const auto& e : ask.value.as_array()) {
        const std::string from(e.as_array().at(0).as_string()), to(e.as_array().at(1).as_string());
        if (real(std::filesystem::path(to).parent_path()).rfind(tmp, 0) == 0) std::filesystem::copy_file(from, to, std::filesystem::copy_options::overwrite_existing);
    }
}

// the Runs tab's Refresh (its rescan, then Explore's check); "voids": and what 'lamina voids --status' says of each run
void rescan(ExploreDrive& app, const Ask& ask) {
    app.w.runs()->reload_now();
    if (ask.value.is_string() && ask.value.as_string() == "voids") app.w.runs()->void_status_now();
    ask.note["rescanned"] = true;
}

void runs_explore(ExploreDrive& app, const Ask& ask) {
    if (app.w.runs()->on_explore) app.w.runs()->on_explore(std::string(ask.value.as_string()));
}

// Open Output…: a grid file, a sidecar or a folder (the dialog's choice); a list: one right after the other.
// "meanwhile": an output chosen while they are looked for
void open_paths(ExploreDrive& app, const Ask& ask) {
    bool opened = false;
    int left = 0;
    const auto open = [&](const json::value& path) {
        left++;
        app.x->outputs()->open_path(std::string(path.as_string()), [&](bool ok) { opened = ok, left--; });
    };
    if (ask.value.is_string()) open(ask.value);
    else for (const auto& path : ask.value.as_array()) open(path);
    if (const json::value* s = ask.step.if_contains("meanwhile")) app.x->outputs()->select_root(std::string(s->as_string()));
    while (left > 0) QApplication::processEvents(QEventLoop::AllEvents | QEventLoop::WaitForMoreEvents);
    ask.note["opened"] = opened;
    app.wait();
    ask.note["output"] = app.x->dump().at("output");
}

// All runs…: {"filter": words, "sort": column, "descending": bool, "select": root, "show": bool, "enter": bool (down
// from the filter into the table, then Enter), "grab": file}
void runs(ExploreDrive& app, const Ask& ask) {
    const json::object& d = ask.value.as_object();
    auto* window = app.w.open_runs();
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
    ask.note["rows"] = rows;
    ask.note["selected"] = t->selected() ? t->selected()->root : "";
    ask.note["detail"] = t->detail()->toPlainText().toStdString();
    ask.note["summary"] = t->summary()->text().toStdString();
    QApplication::processEvents();
    if (const json::value* g = d.if_contains("grab")) take_picture(window, QString::fromStdString(std::string(g->as_string())));
    if (d.if_contains("show") || d.if_contains("enter")) {
        if (d.if_contains("show")) t->button("explore")->click();
        else press_key(t->filter(), Qt::Key_Down), press_key(tab, Qt::Key_Return);
        app.wait();
        ask.note["output"] = app.x->dump().at("output");
    }
    window->close();
}

void state(ExploreDrive& app, const Ask& ask) {
    if (!ask.no_wait) app.wait();
    ask.note["state"] = app.x->state();
}

// as the first show of Explore in a new session: its output as it was ("maps": drawn for that); where outputs
// are listed already, that output selected, then the rest
void restore(ExploreDrive& app, const Ask& ask) {
    const json::object& d = ask.value.as_object();
    const std::string root = jget::str(d, "root");
    const int64_t maps = app.x->drawn_count();
    if (!app.x->outputs()->has_outputs()) {
        app.x->outputs()->open_state(d);
        if (ask.step.contains("no_wait")) return;
        app.wait();
        ask.note["restored"] = !root.empty() && app.x->outputs()->shown_root() == root;
    } else {
        app.x->outputs()->remember_opened(d);
        app.x->outputs()->refresh(root);
        app.wait();
        ask.note["restored"] = app.x->restore_state(d);
    }
    app.wait();
    ask.note["maps"] = app.x->drawn_count() - maps;
    ask.note["output"] = app.x->outputs()->has_outputs() ? json::value(app.x->outputs()->shown_root()) : json::value(nullptr);
}

// a file chosen by hand (Snapshot…, ICs…)
void choose_files(ExploreDrive& app, const Ask& ask) {
    if (const json::value* f = ask.step.if_contains("snapshot")) app.x->server_panel()->set_snapshot(std::string(f->as_string()));
    if (const json::value* f = ask.step.if_contains("ics")) app.x->server_panel()->set_ics(std::string(f->as_string()));
}

// the Settings window's
void folders(ExploreDrive& app, const Ask& ask) {
    const auto one = [&](const char* k) {
        const json::value* p = ask.value.as_object().if_contains(k);
        return p ? std::string(p->as_string()) : std::string();
    };
    set_folders({one("scratch"), one("tessellation"), one("figures")}, nullptr);
}

// {"memory": "job:<kind>" | "job_end" | "warn" | "critical"}: a job's start or end as the run panel says
// it, or macOS's memory-pressure event; the bytes let go and the cube cache's budget then. {"memory": {"ram_gb": x,
// "free_gb": y}}: the machine has that much from now on (nothing given: the bytes in the caches are told alone)
void memory(ExploreDrive& app, const Ask& ask) {
    if (const auto* o = ask.value.if_object()) {
        for (const auto& [k, name] : {std::pair{"ram_gb", "LAMINA_RAM_GB"}, std::pair{"free_gb", "LAMINA_FREE_GB"}})
            if (const json::value* gb = o->if_contains(k)) qputenv(name, QByteArray::number(gb->to_number<double>()));
        ask.note["kept"] = app.x->caches()->dump();
    } else {
        const std::string m(ask.value.as_string());
        int64_t freed = 0;
        if (m.rfind("job:", 0) == 0) freed = app.w.job_memory(true, m.substr(4));
        else if (m == "job_end") app.w.job_memory(false, "");
        else freed = app.w.memory_short(m == "critical");
        ask.note["freed"] = freed;
        ask.note["closed_mapped"] = lamina::explore::last_closed_mapped();
        ask.note["cube_budget"] = lamina::explore::cube_budget();
        ask.note["cube_room"] = lamina::explore::cube_room();
    }
}

// {"path", "how": ''|'screen'|'voids', "options": {...}}: the save, waited for ("no_wait" in the step: not)
void save(ExploreDrive& app, const Ask& ask) {
    const json::object& sv = ask.value.as_object();
    if (!ask.step.contains("no_wait")) app.wait();
    if (const json::value* o = sv.if_contains("options")) app.x->saver()->set_save_options(o->as_object(), false);
    struct Answer {
        bool finished = false, ok = false;
        std::string msg;
    };
    const auto said = std::make_shared<Answer>();
    const json::value* how = sv.if_contains("how");
    app.x->saver()->save_to(std::string(sv.at("path").as_string()), how ? std::string(how->as_string()) : "",
                            [said](bool k, const std::string& m) { *said = {true, k, m}; });
    QElapsedTimer t;
    t.start();
    while (!ask.step.contains("no_wait") && !said->finished && t.elapsed() < 300000) {
        QApplication::processEvents(QEventLoop::AllEvents, 50);
        QThread::msleep(5);
    }
    if (said->finished) {
        ask.note["saved"] = said->ok;
        ask.note["message"] = said->msg;
    }
}

void save_bundle(ExploreDrive& app, const Ask& ask) {
    const json::object& sv = ask.value.as_object();
    app.wait();
    try {
        app.x->finish_lines();
        app.x->saver()->write_bundle(std::string(sv.at("dir").as_string()),
                                     lamina::app::save::options(sv.contains("options") ? sv.at("options") : json::object()));
        ask.note["bundle"] = true;
    } catch (const std::exception& e) {
        ask.note["bundle"] = false;
        ask.note["error"] = e.what();
    }
}

// {"to": a path, "filter": words}: Save image…, its file dialog answered so ("to" a name: in the folder it opens on)
void save_image(ExploreDrive& app, const Ask& ask) {
    const json::object& sv = ask.value.as_object();
    app.wait();
    const QString to = QString::fromStdString(std::string(sv.at("to").as_string()));
    app.x->saver()->on_file_dialog = [&](const QString& start, const QString& filters, QString* chosen) {
        ask.note["start"] = start.toStdString();
        json::array f;
        for (const QString& t : filters.split(";;")) f.emplace_back(t.toStdString());
        ask.note["filters"] = f;
        if (chosen && sv.contains("filter"))
            *chosen = QString::fromStdString(std::string(sv.at("filter").as_string()));
        return to.isEmpty() ? QString() : QDir(QFileInfo(start).absolutePath()).filePath(to);
    };
    const auto say = app.x->status;
    app.x->status = [&](const std::string& m) { ask.note["message"] = m; };
    app.x->saver()->save_image();
    app.wait();
    app.x->status = say;
    app.x->saver()->on_file_dialog = nullptr;
}

// {"options": {...} (the options it opens with), "set": {widget: value}, "accept": bool}: the dialog's
// options, preset, note and which widgets are enabled
void save_dialog(ExploreDrive& app, const Ask& ask) {
    const json::object& sv = ask.value.as_object();
    app.wait();
    if (const json::value* o = sv.if_contains("options")) app.x->saver()->set_save_options(o->as_object(), false);
    const bool accept = !sv.contains("accept") || sv.at("accept").as_bool();
    json::object seen;
    app.x->saver()->on_options_dialog = [&](lamina::app::save::OptionsDialog& d) {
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
            take_picture(&d, QString::fromStdString(std::string(g->as_string())));
        return accept ? int(QDialog::Accepted) : int(QDialog::Rejected);
    };
    ask.note["accepted"] = app.x->saver()->open_save_options();
    app.x->saver()->on_options_dialog = nullptr;
    ask.note["dialog"] = seen;
    ask.note["save_options"] = app.x->saver()->save_options();
}

void save_info(ExploreDrive& app, const Ask& ask) {
    app.wait();
    ask.note["stem"] = app.x->saver()->save_stem();
    const auto c = app.x->saver()->save_context();
    ask.note["context"] = json::object{{"grid", c.grid},         {"arrows", c.arrows}, {"voids", c.voids},
                                       {"critical", c.critical}, {"box", c.box},
                                       {"hubble", c.hubble ? json::value(*c.hubble) : json::value(nullptr)},
                                       {"auto_title", c.auto_title},
                                       {"pixels", c.pixels ? json::value(json::array{c.pixels->first, c.pixels->second})
                                                           : json::value(nullptr)}};
    ask.note["describe"] = lamina::app::save::describe(app.x->saver()->save_options());
}

// {"path", "side"}: the 3D view's PNG (title, picture, colour bar)
void save3d(ExploreDrive& app, const Ask& ask) {
    const json::object& sv = ask.value.as_object();
    app.x->view3d_panel()->wait_settled(120000);
    const std::string path(sv.at("path").as_string());
    const json::value* side = sv.if_contains("side");
    app.x->view3d_panel()->save_png(path, side ? int(side->to_number<int64_t>()) : 0);
    ask.note["saved"] = std::filesystem::exists(path);
}

// {"add_preset": {"menu", "id", "name", "needs": [keys]}}: a preset that is grey while its output lacks one of them
void add_preset(ExploreDrive& app, const Ask& ask) {
    const auto& d = ask.value.as_object();
    ViewPreset p;
    p.id = jget::str(d, "id"), p.name = jget::str(d, "name"), p.menu = jget::str(d, "menu");
    for (const auto& k : d.at("needs").as_array()) p.needs.emplace_back(k.as_string());
    p.why = [x = app.x, needs = p.needs] {
        const auto s = x->presets()->missing_shown();
        std::vector<std::string> keys;
        std::copy_if(needs.begin(), needs.end(), std::back_inserter(keys), [&](const std::string& k) { return !s.out->has(k); });
        const auto lacks = lamina::explore::needs::missing(s.out, keys, s.all, s.at);
        return lacks.empty() ? std::string() : "needs: " + lacks.front().label;
    };
    app.x->presets()->add_preset(std::move(p));
}

// {"missing": the menu, "dialog": FILE.png, "tick": [texts], "make": true, "answer": to the question before grids are
// replaced}: the window of the button "Missing…" beside it
void missing(ExploreDrive& app, const Ask& ask) {
    auto* b = dynamic_cast<MissingPresets*>(app.x->widget("missing_" + std::string(ask.value.as_string())));
    app.w.panel()->pause_queue();
    b->click();
    if (QDialog* d = b->window()) {
        if (const json::value* t = ask.step.if_contains("tick"))
            for (const auto& name : t->as_array())
                for (auto* c : d->findChildren<QCheckBox*>())
                    if (c->text().toStdString() == name.as_string() && !c->isChecked()) c->click();
        QApplication::processEvents();
        ask.note["dialog"] = dump_widget(d);
        if (const std::string to = jget::str(ask.step, "dialog"); !to.empty()) take_picture(d, QString::fromStdString(to));
        app.w.job_tabs()->ask = [&](const QString& title, const QString& text, const QString& yes) {
            ask.note["asked"] = json::array{json::value(title.toStdString()), json::value(text.toStdString()), json::value(yes.toStdString())};
            return jget::flag(ask.step, "answer");
        };
        if (ask.step.contains("make")) d->accept();
        else d->reject();
        app.w.job_tabs()->ask = [](const QString&, const QString&, const QString&) { return false; };
        QApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
    }
    json::array jobs;
    for (const auto& j : app.w.panel()->queue()) jobs.push_back(json::object{{"title", j->title}, {"kind", j->kind}, {"spec", j->spec}});
    ask.note["queue"] = jobs;
}

// {"void_tables": 1}: the tree, the voids inside voids and the fates of the output shown, asked for as the presets do; nothing waits for them
void void_tables(ExploreDrive& app, const Ask& ask) {
    namespace tables = lamina::explore::tables;
    const auto s = app.x->presets()->missing_shown();
    const double box = s.out && s.out->box ? s.out->length()[0] : 0;
    json::array a;
    for (const auto& got : {app.x->void_tables()->tree(s.out, tables::tree_smoothing(box)), app.x->void_tables()->tree(s.out, tables::inside_smoothing(box), tables::kCells),
                            app.x->void_tables()->fates(lamina::explore::needs::run_of(s.out, s.all), tables::fates_smoothing(box), tables::kCells)})
        a.push_back(json::object{{"file", got.file}, {"ready", got.ready()}, {"why", got.why}});
    ask.note["void_tables"] = a;
    app.x->void_tables()->stop();
}

}  // namespace

const std::vector<StepKind>& output_steps() {
    static const std::vector<StepKind> all = {
        {"refresh", refresh},
        {"select", select_output},
        {"explore", open_in_explore},
        {"remove", remove_files},
        {"copy", copy_files},
        {"rescan", rescan},
        {"runs_explore", runs_explore},
        {"open", open_paths, {"meanwhile"}},
        {"runs", runs},
        {"state", state},
        {"restore", restore},
        {"snapshot", choose_files, {"ics"}},
        {"ics", choose_files, {"snapshot"}},
        {"folders", folders},
        {"memory", memory},
        {"save", save},
        {"save_bundle", save_bundle},
        {"save_image", save_image},
        {"save_dialog", save_dialog},
        {"save_info", save_info},
        {"save3d", save3d},
        {"add_preset", add_preset},
        {"missing", missing, {"dialog", "tick", "make", "answer"}},
        {"void_tables", void_tables},
    };
    return all;
}

}  // namespace lamina::app::drive
