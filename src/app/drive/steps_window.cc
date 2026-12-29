// The steps of --explore-steps on the rest of the window: the job tabs, the run panel, its layout.
#include "explore_steps.h"

#include <algorithm>
#include <functional>
#include <memory>
#include <set>
#include <utility>

#include <QAbstractButton>
#include <QAbstractScrollArea>
#include <QAbstractSpinBox>
#include <QAction>
#include <QApplication>
#include <QBoxLayout>
#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QFileDialog>
#include <QFileInfo>
#include <QGroupBox>
#include <QItemSelectionModel>
#include <QLabel>
#include <QLayout>
#include <QLineEdit>
#include <QListWidget>
#include <QMenu>
#include <QMenuBar>
#include <QMessageBox>
#include <QObject>
#include <QPixmap>
#include <QPoint>
#include <QPushButton>
#include <QScrollArea>
#include <QSplitter>
#include <QString>
#include <QTabWidget>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QThread>
#include <QTimer>
#include <QWidget>

#include "../../analysis/jobs/jobqueue.h"
#include "../../analysis/base/json_get.h"
#include "../explore_canvas.h"
#include "../explore_outputs.h"
#include "../explore_tab.h"
#include "../figures_tab.h"
#include "../job_tabs.h"
#include "../main_window.h"
#include "../panel_splitter.h"
#include "../quiet_work.h"
#include "../run_panel.h"
#include "../runs_tab.h"
#include "../widget_dump.h"
#include "../widgets.h"
#include "drive.h"
#include "places.h"

namespace lamina::app::drive {

namespace {

// (a number past the last page: Explore)
void tab(ExploreDrive& app, const Ask& ask) {
    app.w.job_tabs()->set_current_tab(int(std::min<int64_t>(ask.value.to_number<int64_t>(), EXPLORE)));
}

// the window's size [w, h]
void window(ExploreDrive& app, const Ask& ask) {
    const auto& a = ask.value.as_array();
    app.w.resize(int(a.at(0).to_number<int64_t>()), int(a.at(1).to_number<int64_t>()));
    QApplication::processEvents();
}

// the answer to heavy_ok's questions from here on
void heavy(ExploreDrive& app, const Ask& ask) {
    app.heavy_answer = ask.value.as_bool();
    app.heavy_open = ask.step.contains("open") ? ask.step.at("open").to_number<int64_t>() : 0;
}

// the Explore menu opened: its items that are on, those marked
void menu(ExploreDrive& app, const Ask& ask) {
    json::array on, marked;
    for (QAction* m : app.w.menuBar()->actions())
        if (m->menu() && m->text().remove('&') == "Explore") {
            emit m->menu()->aboutToShow();
            for (QAction* a : m->menu()->actions()) {
                if (a->isEnabled() && !a->isSeparator()) on.push_back(json::value(a->text().toStdString()));
                if (a->isChecked()) marked.push_back(json::value(a->text().toStdString()));
            }
            emit m->menu()->aboutToHide();
        }
    ask.note["menu"] = on, ask.note["marked"] = marked;
}

// {"item": of a menu, "picture": FILE.png}: the window that it opens
void item(ExploreDrive& app, const Ask& ask) {
    const QString png = QString::fromStdString(jget::str(ask.step, "picture"));
    bool seen = false;
    QTimer eyes;
    QObject::connect(&eyes, &QTimer::timeout, &app.w, [&] {
        for (QWidget* t : QApplication::topLevelWidgets()) {
            auto* d = t->isVisible() ? qobject_cast<QDialog*>(t) : nullptr;
            if (seen || !d) continue;
            seen = take_picture(d, png);
            d->close();
        }
    });
    eyes.start(50);
    for (QAction* m : app.w.menuBar()->actions())
        for (QAction* a : m->menu()->actions())
            if (a->text().toStdString() == ask.value.as_string()) a->trigger();
    QElapsedTimer clock;
    for (clock.start(); !seen && clock.elapsed() < 20000;) QApplication::processEvents(QEventLoop::AllEvents, 50);
    ask.note["item"] = seen;
}

void queued(ExploreDrive& app, const Ask& ask) {
    if (ask.value.is_string()) app.w.panel()->pause_queue();        // "paused": the jobs of the later steps stay in it
    json::array q;                                       // the jobs in the run queue, as kept
    for (const auto& j : app.w.panel()->queue()) q.push_back(j->to_dict());
    ask.note["queue"] = q;
}

// a control's or a label's words, the long ones cut short
QString words_of(const QWidget* c) {
    if (auto* b = qobject_cast<const QAbstractButton*>(c)) return b->text();
    if (auto* l = qobject_cast<const QLabel*>(c)) return l->text().left(40);
    if (auto* cb = qobject_cast<const QComboBox*>(c)) return cb->currentText().left(40);
    return {};
}
// its class, with the first words of a button or a label
QString class_of(const QWidget* c, int label) {
    QString t = c->metaObject()->className();
    if (auto* b = qobject_cast<const QAbstractButton*>(c)) t += ":" + b->text().left(20);
    else if (auto* l = qobject_cast<const QLabel*>(c)) t += ":" + l->text().left(label);
    return t;
}

// a page scroll area's widths, each widget that reaches past its viewport, and what holds the page wide
json::object page_widths(const QScrollArea* sa) {
    QWidget* in = sa->widget();
    const int vp = sa->viewport()->width();
    json::array past;
    for (QWidget* c : in->findChildren<QWidget*>()) {
        if (!c->isVisible() || c->width() <= 0) continue;
        const int right = c->mapTo(in, QPoint(c->width(), 0)).x();
        if (right <= vp + 1) continue;
        past.push_back(json::object{{"class", c->metaObject()->className()}, {"text", words_of(c).toStdString()},
                                    {"right", right}, {"width", c->width()},
                                    {"min_hint", c->minimumSizeHint().width()},
                                    {"hint", c->sizeHint().width()},
                                    {"parent", std::string(c->parentWidget() ? c->parentWidget()->metaObject()->className() : "")}});
    }
    std::vector<std::pair<int, QWidget*>> wide;        // the widest minimums
    for (QWidget* c : in->findChildren<QWidget*>())
        if (!c->isWindow()) wide.emplace_back(c->minimumSizeHint().width(), c);
    std::sort(wide.begin(), wide.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    json::array widest;
    for (size_t k = 0; k < wide.size() && k < 25; k++) {
        QWidget* c = wide[k].second;
        const auto* box = qobject_cast<QGroupBox*>(c);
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
                                      {"name", c->objectName().toStdString()}, {"text", (box ? box->title() : words_of(c)).toStdString()}});
    }
    json::array rows;               // the widest rows (box layouts) and what they hold
    for (QBoxLayout* L : in->findChildren<QBoxLayout*>()) {
        if (L->minimumSize().width() < 330 || L->direction() > QBoxLayout::RightToLeft) continue;
        QString what;
        for (int k = 0; k < L->count(); k++)
            if (QWidget* c = L->itemAt(k)->widget()) what += class_of(c, 20) + QString("(%1) ").arg(c->minimumSizeHint().width());
        rows.push_back(json::object{{"min", L->minimumSize().width()}, {"what", what.toStdString()}});
    }
    return {{"rows", rows}, {"widest", widest}, {"scroll_width", sa->width()}, {"scroll_min_hint", sa->minimumSizeHint().width()},
            {"viewport", vp}, {"page_width", in->width()}, {"page_min_hint", in->minimumSizeHint().width()}, {"past", past}};
}

// a panel's controls and texts given less height than they need
json::array cut_off(const QWidget* panel) {
    json::array cut;
    for (QWidget* c : panel->findChildren<QWidget*>()) {
        if (!c->isVisible() || qobject_cast<QComboBox*>(c->parentWidget()) || qobject_cast<QAbstractSpinBox*>(c->parentWidget())) continue;
        if (!qobject_cast<QAbstractButton*>(c) && !qobject_cast<QLabel*>(c) && !qobject_cast<QComboBox*>(c) && !qobject_cast<QLineEdit*>(c) &&
            !qobject_cast<QAbstractSpinBox*>(c))
            continue;
        // (says nothing; left out by its form, beside controls that are hidden)
        if (auto* l = qobject_cast<QLabel*>(c); l && ((l->text().isEmpty() && l->pixmap().isNull()) || (l->width() <= 0 && l->height() <= 0))) continue;
        const int need = c->hasHeightForWidth() ? c->heightForWidth(c->width()) : c->minimumSizeHint().height();
        if (c->height() < need)
            cut.push_back(json::array{c->metaObject()->className(), words_of(c).toStdString(), c->height(), need});
    }
    return cut;
}

// the widest minimums of a side of the window: its layouts' and widgets'
json::array widest_in(const QWidget* side) {
    std::vector<std::pair<int, QString>> rw;
    for (QWidget* c : side->findChildren<QWidget*>())
        if (c->isVisible()) rw.emplace_back(std::max(c->minimumSizeHint().width(), c->minimumWidth()), class_of(c, 30));
    for (QLayout* L : side->findChildren<QLayout*>()) {
        QString what;
        for (int k = 0; k < L->count() && k < 8; k++)
            if (QWidget* c = L->itemAt(k)->widget()) what += QString(c->metaObject()->className()) + QString("(%1) ").arg(c->minimumSizeHint().width());
        rw.emplace_back(L->minimumSize().width(), "layout " + what);
    }
    std::sort(rw.begin(), rw.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    json::array out;
    for (size_t k = 0; k < rw.size() && k < 14; k++)
        out.push_back(json::array{json::value(rw[k].first), json::value(rw[k].second.toStdString())});
    return out;
}

// the layout check: every visible page's widths, what the left panel cuts off, and the widths of the window's two sides
void overflow(ExploreDrive& app, const Ask& ask) {
    app.wait();
    QApplication::processEvents();
    lay_out();
    json::array areas;
    for (const QScrollArea* sa : app.w.findChildren<QScrollArea*>())
        if (sa->isVisible() && sa->widget()) areas.push_back(page_widths(sa));
    ask.note["cut"] = cut_off(app.w.job_tabs());
    ask.note["window"] = json::array{app.w.width(), app.w.minimumSizeHint().width()};
    if (auto* sp = qobject_cast<QSplitter*>(app.w.centralWidget())) {
        json::array sizes;
        for (int s : sp->sizes()) sizes.emplace_back(s);
        ask.note["split"] = sizes;
        ask.note["split_min"] = json::array{sp->widget(0)->minimumSizeHint().width(), sp->widget(1)->minimumSizeHint().width()};
        ask.note["right_widest"] = widest_in(sp->widget(1));
    }
    ask.note["overflow"] = areas;
}

void fields(ExploreDrive& app, const Ask& ask) {
    set_rows(app.w, ask.value.as_array());        // the rows of any tab
}

void job_tabs(ExploreDrive& app, const Ask& ask) {
    ask.note["job_tabs"] = do_steps(app.w, ask.value.as_array());
}

// Explore's controls, its map's side and the run panel with its tabs, as widget dumps
void widgets(ExploreDrive& app, const Ask& ask) {
    app.wait();
    ask.note["controls"] = dump_widget(app.x);
    ask.note["view"] = dump_widget(app.w.explore_view());
    ask.note["panel"] = dump_widget(app.w.panel());
}

// {"results": "Runs", "row": n, "enter": true, "button": its text, "dialog": FILE.png}: that tab of the run panel, a
// row of its table ("rows": several), Enter there, its button; "dialog": the window the button opens, drawn and dumped, then
// cancelled, or accepted with the ticks of these texts, "tick": [texts] (the queue is paused before)
void results(ExploreDrive& app, const Ask& ask) {
    QTabWidget* r = app.w.panel()->results();
    for (int i = 0; i < r->count(); i++)
        if (r->tabText(i).startsWith(QString::fromStdString(std::string(ask.value.as_string())))) r->setCurrentIndex(i);
    auto* table = r->currentWidget()->findChild<QTableWidget*>();
    if (const json::value* k = ask.step.if_contains("row"); k && table) table->selectRow(int(k->to_number<int64_t>()));
    if (const json::value* k = ask.step.if_contains("rows"); k && table) {
        table->clearSelection();
        for (const auto& n : k->as_array())
            table->selectionModel()->select(table->model()->index(int(n.to_number<int64_t>()), 0), QItemSelectionModel::Select | QItemSelectionModel::Rows);
    }
    app.wait();                                 // (which buttons these rows have)
    if (r->currentWidget() == app.w.runs()) {
        json::array status;
        for (int i = 0; i < table->rowCount(); i++)
            if (const auto* it = table->item(i, C_STATUS))
                status.push_back(json::array{json::value(it->text().toStdString()), json::value(it->toolTip().toStdString())});
        ask.note["status"] = status;
    }
    if (ask.step.contains("enter") && table) {
        press_key(table, Qt::Key_Return);
        app.wait();
        ask.note["tab"] = app.w.job_tabs()->current_tab();
        ask.note["output"] = app.x->dump().at("output");
    }
    std::vector<std::string> ticks;
    if (const json::value* k = ask.step.if_contains("tick")) {
        for (const auto& t : k->as_array()) ticks.emplace_back(t.as_string());
        app.w.panel()->pause_queue();
    }
    const std::string to = jget::str(ask.step, "dialog"), button = jget::str(ask.step, "button");
    auto dialog = std::make_shared<json::value>();
    QTimer answer;
    answer.setInterval(200);
    if (!to.empty()) {
        QObject::connect(&answer, &QTimer::timeout, &app.w, [dialog, to, ticks, &answer] {
            auto* d = qobject_cast<QDialog*>(QApplication::activeModalWidget());
            if (!d) return;
            answer.stop();
            for (auto* b : d->findChildren<QCheckBox*>())
                if (std::find(ticks.begin(), ticks.end(), b->text().toStdString()) != ticks.end()) b->setChecked(true);
            *dialog = dump_widget(d);
            take_picture(d, QString::fromStdString(to));
            if (ticks.empty()) d->close();
            else d->accept();
        });
        answer.start();
    }
    for (auto* b : r->currentWidget()->findChildren<QPushButton*>())
        if (!button.empty() && b->text().toStdString() == button) b->click();
    app.wait();                                 // (what the window says is looked up first)
    if (!dialog->is_null()) ask.note["dialog"] = *dialog;
    if (!ticks.empty()) {
        json::array jobs;
        for (const auto& j : app.w.panel()->queue()) jobs.emplace_back(j->title);
        ask.note["queue"] = jobs;
    }
    QApplication::processEvents();
}

// {"job": {"kind", "spec"}, "next": a button of the green box}: run to its end, Explore's menus filled again
void job(ExploreDrive& app, const Ask& ask) {
    RunPanel* p = app.w.panel();
    const auto wait_for = [](const std::function<bool()>& busy) {
        while (busy()) QApplication::processEvents(QEventLoop::AllEvents, 20), QThread::msleep(5);
    };
    if (ask.value.is_object()) {
        p->start(RunPanel::job_to_run(lamina::jobqueue::Built::of(jget::str(ask.value.as_object(), "kind"), ask.value.as_object().at("spec").as_object())));
        ask.note["red_while_running"] = p->failure_text().toStdString();
        wait_for([&] { return p->running() || app.x->outputs()->listing() || !app.w.settled(); });
    }
    ask.note["red"] = p->failure_text().toStdString();
    ask.note["green"] = p->next_text().toStdString();
    json::array listed;
    const auto* snaps = qobject_cast<QComboBox*>(app.x->widget("snap"));
    for (int i = 0; snaps && i < snaps->count(); i++) listed.push_back(json::value(snaps->itemText(i).toStdString()));
    ask.note["listed"] = listed;
    if (const std::string g = jget::str(ask.step, "grab"); !g.empty()) take_picture(&app.w, QString::fromStdString(g));
    const std::string next = jget::str(ask.step, "next");
    for (auto* b : p->findChildren<QPushButton*>())
        if (!next.empty() && b->isVisibleTo(p) && b->text().toStdString() == next) {
            b->click();
            break;
        }
    ask.note["job_tab"] = app.w.job_tabs()->current_tab();
    ask.note["job_snapshots"] = json::value_from(app.w.job_tabs()->spec.snapshots);
}

// {"job_pages": [page, ...]}: these pages of the job tabs once all is there that they ask for, as --dump-tabs has them
void job_pages(ExploreDrive& app, const Ask& ask) {
    json::array pages;
    for (const auto& i : ask.value.as_array()) {
        app.w.job_tabs()->set_current_tab(int(i.to_number<int64_t>()));
        do app.wait();
        while (app.w.job_tabs()->planning() && (QThread::msleep(5), true));
        pages.push_back(page_state(app.w, int(i.to_number<int64_t>())));
    }
    ask.note["job_pages"] = pages;
}

// {"runs_tab": filter}: the Runs tab after a scan: its rows, and how many of them it had already (tests)
void runs_tab(ExploreDrive& app, const Ask& ask) {
    RunsTab* t = app.w.runs();
    t->void_status = false;
    app.w.panel()->results()->setCurrentWidget(t);
    t->filter()->setText(QString::fromStdString(std::string(ask.value.as_string())));
    std::set<const QTableWidgetItem*> had;
    for (int r = 0; r < t->table()->rowCount(); r++) had.insert(t->table()->item(r, 0));
    t->reload();
    app.wait();
    json::array rows;
    int64_t kept = 0;
    for (int r = 0; r < t->table()->rowCount(); r++) {
        json::array cells;
        for (int c = 0; c < t->table()->columnCount(); c++) cells.emplace_back(t->table()->item(r, c)->text().toStdString());
        rows.push_back(cells);
        kept += int64_t(had.count(t->table()->item(r, 0)));
    }
    ask.note["rows"] = rows, ask.note["kept"] = kept;
}

// {"figures_tab": filter, "roots": [folder, ...], "row": n}: the Figures tab with all figures of these folders:
// its list, and the figure in that row with the size of its picture
void figures_tab(ExploreDrive& app, const Ask& ask) {
    FiguresTab* f = app.w.figures();
    app.w.panel()->results()->setCurrentWidget(f);
    if (ask.step.contains("roots")) {
        f->show_run(0, json::value_to<std::vector<std::string>>(ask.step.at("roots")));
        app.wait();
    }
    f->findChild<QLineEdit*>()->setText(QString::fromStdString(std::string(ask.value.as_string())));
    if (const json::value* r = ask.step.if_contains("row")) f->list()->setCurrentRow(int(r->to_number<int64_t>()));
    app.wait();
    json::array names;
    for (int i = 0; i < f->list()->count(); i++) names.emplace_back(f->list()->item(i)->text().toStdString());
    const QPixmap shown = f->preview()->pixmap();
    ask.note["figures"] = names;
    ask.note["preview"] = shown.isNull() ? json::value(f->preview()->text().toStdString()) : json::array{shown.width(), shown.height()};
}

// {"export_to": folder, "what": "figures" | "all figures" | "commands" | "asked", what an earlier step asked for}: the file
// dialog's folder, then this one chosen
void export_to(ExploreDrive& app, const Ask& ask) {
    const QString to = QString::fromStdString(std::string(ask.value.as_string()));
    const std::string what = jget::str(ask.step, "what");
    auto starts = std::make_shared<json::array>();
    auto* answer = new QTimer(&app.w);
    QObject::connect(answer, &QTimer::timeout, &app.w, [starts, to] {
        auto* d = qobject_cast<QDialog*>(QApplication::activeModalWidget());
        if (auto* f = qobject_cast<QFileDialog*>(d)) {
            starts->push_back(json::value(f->directory().absolutePath().toStdString()));
            const QString name = QFileInfo(f->selectedFiles().value(0)).fileName();
            f->setDirectory(to);
            if (f->fileMode() != QFileDialog::Directory) f->selectFile(to + "/" + name);
        }
        if (d) QTimer::singleShot(0, d, [d] {       // (a question that it asks in turn: at the next tick)
            auto* box = qobject_cast<QMessageBox*>(d);                  // (Qt's own file dialog: a file that is there)
            if (box && box->button(QMessageBox::Yes)) box->button(QMessageBox::Yes)->click();
            else d->accept();
        });
    });
    answer->start(300);
    if (what == "commands") app.w.export_job();
    else if (what != "asked") app.w.figures()->export_figures(what == "all figures");
    app.wait();                                 // (the commands are worked out before they are asked about)
    delete answer;
    ask.note["starts"] = *starts;
}

// {"quiet": milliseconds at most}: until nothing is left to make ahead (quiet_work.h); what was made so far
void quiet(ExploreDrive& app, const Ask& ask) {
    auto& quiet = QuietWork::app();
    QElapsedTimer clock;
    for (clock.start(); clock.elapsed() < ask.value.to_number<int64_t>() && !quiet.idle();)
        QApplication::processEvents(QEventLoop::AllEvents, 20), QThread::msleep(2);
    ask.note["quiet_idle"] = quiet.idle();
    ask.note["quiet_made"] = json::value_from(quiet.made());
}

// the left panel's edge dragged to that place, as the mouse does
void drag_left(ExploreDrive& app, const Ask& ask) {
    if (auto* sp = dynamic_cast<PanelSplitter*>(app.w.centralWidget())) sp->drag_to(int(ask.value.to_number<int64_t>()));
}

// every folding group of the tabs opened or folded
void open_groups(ExploreDrive& app, const Ask& ask) {
    for (auto* g : app.w.findChildren<QGroupBox*>())
        if (auto* c = dynamic_cast<Collapsible*>(g)) c->set_open(ask.value.as_bool());
    QApplication::processEvents();
}

// {"figure_set": its options shown}, {"figure_set": [those ticked]}
void figure_set(ExploreDrive& app, const Ask& ask) {
    const auto* list = app.w.job_tabs()->findChild<QListWidget*>("figure_sets");
    const auto item = [list](const json::value& key) {
        for (int i = 0; i < list->count(); i++)
            if (list->item(i)->data(Qt::UserRole).toString().toStdString() == key.as_string()) return list->item(i);
        throw StepFault("no figure set " + json::serialize(key));
    };
    if (ask.value.is_array())
        for (const auto& key : ask.value.as_array()) item(key)->setCheckState(Qt::Checked);
    else
        item(ask.value), app.w.job_tabs()->show_figure_set(std::string(ask.value.as_string()));
    QApplication::processEvents();
}

void grab(ExploreDrive& app, const Ask& ask) {
    if (!ask.no_wait) app.wait();
    QApplication::processEvents();
    app.w.explore_view()->canvas->finish_strokes();     // (the canvas may have another size since the wait)
    const QString path = QString::fromStdString(std::string(ask.value.as_string()));
    ask.note["grabbed"] = take_picture(&app.w, path);
    int k = 0;              // the dialogs open over it (the critical points' distributions): beside it
    for (QWidget* t : QApplication::topLevelWidgets())
        if (t != &app.w && t->isVisible() && qobject_cast<QDialog*>(t))
            take_picture(t, QString(path).replace(".png", QString("-%1.png").arg(++k)));
}

}  // namespace

const std::vector<StepKind>& window_steps() {
    static const std::vector<StepKind> all = {
        {"tab", tab},
        {"window", window},
        {"heavy", heavy, {"open"}},
        {"menu", menu},
        {"item", item, {"picture"}},
        {"queued", queued},
        {"overflow", overflow},
        {"fields", fields},
        {"job_tabs", job_tabs},
        {"widgets", widgets},
        {"results", results, {"row", "rows", "enter", "tick", "dialog", "button"}},
        {"job", job, {"next", "grab"}},
        {"job_pages", job_pages},
        {"runs_tab", runs_tab},
        {"figures_tab", figures_tab, {"roots", "row"}},
        {"export_to", export_to, {"what"}},
        {"quiet", quiet},
        {"drag_left", drag_left},
        {"open_groups", open_groups},
        {"figure_set", figure_set},
        {"grab", grab},
    };
    return all;
}

}  // namespace lamina::app::drive
