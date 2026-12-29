// --dump-tabs: jobs loaded into the job tabs, and every tab's widgets.
#include "drive.h"
#include "places.h"

#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <set>
#include <vector>

#include <QAbstractScrollArea>
#include <QAction>
#include <QApplication>
#include <QCheckBox>
#include <QClipboard>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QElapsedTimer>
#include <QEvent>
#include <QEventLoop>
#include <QFile>
#include <QGroupBox>
#include <QLabel>
#include <QLineEdit>
#include <QList>
#include <QListWidget>
#include <QMenu>
#include <QMenuBar>
#include <QMouseEvent>
#include <QPlainTextEdit>
#include <QPoint>
#include <QPointF>
#include <QPushButton>
#include <QRect>
#include <QSettings>
#include <QSpinBox>
#include <QStackedWidget>
#include <QString>
#include <QThread>
#include <QToolButton>
#include <QWidget>

#include "../../analysis/jobs/jobs.h"
#include "../../analysis/base/json_get.h"
#include "../../analysis/base/util.h"
#include "../export_dialog.h"
#include "../figures_tab.h"
#include "../folders.h"
#include "../job_tabs.h"
#include "../main_window.h"
#include "../run_panel.h"
#include "../runs_tab.h"
#include "../widget_dump.h"
#include "../widgets.h"

namespace lamina::app::drive {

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
            return jget::flag(s, "answer");
        };
        if (const json::value* v = s.if_contains("rename"); v && v->is_array())
            QFile::rename(QString::fromStdString(std::string(v->as_array().at(0).as_string())), QString::fromStdString(std::string(v->as_array().at(1).as_string())));
        if (const json::value* v = s.if_contains("tab")) t->set_current_tab(int(v->to_number<int64_t>()));
        if (const std::string name = jget::str(s, "click"); !name.empty())
            for (QPushButton* b : t->findChildren<QPushButton*>(QString::fromStdString(name))) {
                now["button"] = json::object{{"enabled", b->isEnabled()}, {"tip", b->toolTip().toStdString()}};
                b->click();
            }
        if (const json::value* v = s.if_contains("set"); v && v->is_array()) set_rows(*t, v->as_array());
        if (const std::string text = jget::str(s, "menu"); !text.empty())
            for (QAction* m : w.menuBar()->actions())
                for (QAction* a : m->menu() ? m->menu()->actions() : QList<QAction*>())
                    if (a->text().toStdString() == text) now["enabled"] = a->isEnabled(), a->trigger();
        auto* list = t->findChild<QListWidget*>("snapshots");
        if (const std::string n = jget::str(s, "tick"); !n.empty()) {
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
        if (const std::string title = jget::str(s, "header"); !title.empty())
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
        const auto at = [&](const char* k) { return jget::str(v->as_object(), k); };
        lamina::app::set_folders({at("scratch"), at("tessellation"), at("figures")}, w.kept_settings());
    }
    if (const json::value* jv = req.if_contains("jobs"); jv && jv->is_object()) {
        const json::object& j = jv->as_object();
        auto obj = [&](const char* k) { return jget::obj(j, k); };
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
    if (const std::string root = jget::str(req, "data_root"); !root.empty()) t->set_data_root(root);      // chosen in Settings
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
        if (const std::string to = jget::str(v->as_object(), "grab"); !to.empty()) take_picture(&w, QString::fromStdString(to));
        const std::string want = jget::str(v->as_object(), "link");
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
    if (jget::flag(req, "menus")) {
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
                auto on = [&](const char* k) { return jget::flag(e, k); };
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
            take_picture(&w, QString::fromStdString(std::string(grab->as_string()) + "-" + std::to_string(i) + ".png"));
        tabs.push_back(page_state(w, i));
    }
    // {"new_root": folder}: the Runs tab's logs, those once that is the data folder while the tab is hidden and still scans the
    // one before, and those when it is shown again
    json::array runs;
    if (const std::string root = jget::str(req, "new_root"); !root.empty()) {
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
    if (jget::flag(req, "cpu_time")) {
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
        QSettings kept(QString::fromStdString(jget::str(e, "settings")), QSettings::IniFormat);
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
        if (const std::string to = jget::str(e, "grab"); !to.empty()) {
            QApplication::processEvents();
            take_picture(dlg.get(), QString::fromStdString(to));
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

}  // namespace lamina::app::drive
