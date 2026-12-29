// The steps of --explore-steps on the controls and the pictures: the map, the 3D view.
#include "explore_steps.h"

#include <cmath>

#include <QAbstractButton>
#include <QAbstractSlider>
#include <QAbstractSpinBox>
#include <QApplication>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QElapsedTimer>
#include <QEvent>
#include <QEventLoop>
#include <QKeySequence>
#include <QLabel>
#include <QLineEdit>
#include <QMouseEvent>
#include <QNativeGestureEvent>
#include <QPoint>
#include <QPointF>
#include <QPointingDevice>
#include <QRectF>
#include <QSpinBox>
#include <QString>
#include <QTabWidget>
#include <QThread>
#include <QVariant>
#include <QWheelEvent>
#include <QWidget>

#include "../explore_3d_ui.h"
#include "../explore_canvas.h"
#include "../explore_server_ui.h"
#include "../explore_tab.h"
#include "../explore_zoom_steps.h"
#include "../main_window.h"
#include "../view3d_ui.h"
#include "drive.h"
#include "places.h"

namespace lamina::app::drive {

namespace {

void set_widgets(ExploreDrive& app, const Ask& ask) {
    for (const auto& [k, val] : ask.value.as_object()) {
        if (k == "view") {               // the button over the picture: map, nested, grid, 3d
            for (size_t i = 0; i < kPictureKeys.size(); i++)
                if (val.as_string() == kPictureKeys[i]) app.x->steps()->show_picture(Picture(i));
            continue;
        }
        if (k == "grid_toggle" || k == "view3d_toggle") {      // (that view, or the map again)
            const Picture p = k == "grid_toggle" ? Picture::grid : Picture::d3;
            if (val.as_bool() || app.x->steps()->picture() == p) app.x->steps()->show_picture(val.as_bool() ? p : Picture::map);
            continue;
        }
        QWidget* wd = app.x->widget(std::string(k));
        if (!wd) throw StepFault("no Explore widget '" + std::string(k) + "'");
        if (auto* c = qobject_cast<QComboBox*>(wd)) {
            if (val.is_string()) {
                int i = c->findData(QString::fromStdString(std::string(val.as_string())));
                if (i < 0) i = c->findText(QString::fromStdString(std::string(val.as_string())));
                if (i < 0) throw StepFault("'" + std::string(k) + "' has no " + json::serialize(val));
                c->setCurrentIndex(i);
            } else if (val.is_object()) {          // {"data": n}: the item whose data is the number n
                const int i = c->findData(QVariant(qlonglong(val.as_object().at("data").to_number<int64_t>())));
                if (i < 0) throw StepFault("'" + std::string(k) + "' has no " + json::serialize(val));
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
            throw StepFault("can't set '" + std::string(k) + "'");
        }
    }
}

// {"step": {number box: n}}: its arrows pressed
void step(ExploreDrive& app, const Ask& ask) {
    for (const auto& [k, n] : ask.value.as_object())
        if (auto* box = qobject_cast<QAbstractSpinBox*>(app.x->widget(std::string(k)))) box->stepBy(int(n.to_number<int64_t>()));
}

// {"widget": name, "to": [values], "every": ms}: a slider, spin box or menu stepped as a user scrolls, events
// served meanwhile (no waiting for the maps); each change of the picture on screen noted with its time
void scroll(ExploreDrive& app, const Ask& ask) {
    const json::object& d = ask.value.as_object();
    QWidget* wd = app.x->widget(std::string(d.at("widget").as_string()));
    const int every = d.contains("every") ? int(d.at("every").to_number<int64_t>()) : 50;
    json::array seen;
    json::object last;
    QElapsedTimer t;
    t.start();
    auto look = [&] {
        json::object s = app.x->scroll_state();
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
    while (!app.x->wait_drawn(0) || app.x->scroll_state().at("previewing").as_bool()) {
        if (t.elapsed() > 120000) break;
        idle(20);
    }
    look();
    ask.note["scroll"] = seen;
    ask.note["scroll_ms"] = t.elapsed();
}

void focus(ExploreDrive& app, const Ask& ask) {
    if (QWidget* wd = app.x->widget(std::string(ask.value.as_string()))) wd->setFocus();
    else app.w.explore_view()->setFocus();
    QApplication::processEvents();
}

// {"keys": "Right", "count": n, "every_ms": t}: a held key, its shortcut fired every t ms without waiting for
// the maps; then how many maps were drawn on the way and how many had their contour lines ({"zoom": f} in
// place of the keys: a turned mouse wheel, the view zoomed by f each time)
void hold(ExploreDrive& app, const Ask& ask) {
    const json::object& sc = ask.value.as_object();
    const double wheel = sc.contains("zoom") ? sc.at("zoom").to_number<double>() : 0.0;
    const QKeySequence seq(wheel > 0 ? QString() : QString::fromStdString(std::string(sc.at("keys").as_string())));
    const int count = int(sc.at("count").to_number<int64_t>()), every = int(sc.at("every_ms").to_number<int64_t>());
    app.wait();
    const int64_t d0 = app.x->drawn_count(), l0 = app.x->lines_count();
    QElapsedTimer t;
    t.start();
    for (int k = 0; k < count; k++) {
        if (wheel > 0) app.w.explore_view()->canvas->zoom_by(wheel);
        if (wheel <= 0) press_keys(app.w, seq);
        QElapsedTimer step;
        step.start();
        while (step.elapsed() < every) {
            QApplication::processEvents(QEventLoop::AllEvents, 5);
            QThread::msleep(1);
        }
    }
    const int64_t during = app.x->drawn_count() - d0, lines_during = app.x->lines_count() - l0;
    const double ms = double(t.elapsed());
    QElapsedTimer settle;              // the last map and its lines (by the worker, not finish_lines)
    settle.start();
    while (settle.elapsed() < 30000 && (app.x->drawn_serial() < app.x->serial() || app.x->lines_pending())) {
        QApplication::processEvents(QEventLoop::AllEvents, 5);
        QThread::msleep(1);
    }
    ask.note["hold"] = json::object{{"asked", count}, {"drawn", during}, {"lines", lines_during},
                                    {"ms", ms}, {"settle_ms", double(settle.elapsed())}};
}

// {"sleep": ms}: the app left alone that long (its background loads go on), events served; "until": no longer than
// till the map's title holds this text
void sleep(ExploreDrive& app, const Ask& ask) {
    const json::value* un = ask.step.if_contains("until");
    const QString until = un ? QString::fromStdString(std::string(un->as_string())) : QString();
    QElapsedTimer t;
    t.start();
    while (t.elapsed() < ask.value.to_number<int64_t>() && !(un && app.w.explore_view()->title->text().contains(until))) {
        QApplication::processEvents(QEventLoop::AllEvents, 20);
        QThread::msleep(5);
    }
    if (const json::value* pk = ask.step.if_contains("peek")) {   // labels read then, without waiting
        json::object seen;
        for (const auto& nm : pk->as_array()) {
            const std::string k(nm.as_string());
            const auto* lb = qobject_cast<const QLabel*>(app.x->widget(k));
            seen[k] = lb ? json::value(lb->text().toStdString()) : json::value(nullptr);
        }
        ask.note["peek"] = seen;
    }
}

// {"zoom_view": factor}: the mouse wheel's view zoom about the map's centre (> 1 in, < 1 out), painted; "at_once":
// FILE.png, the window then, before its lines and marks are made for that view
void zoom_view(ExploreDrive& app, const Ask& ask) {
    if (!ask.step.contains("no_wait")) app.wait();
    app.w.explore_view()->canvas->zoom_by(ask.value.to_number<double>());
    app.w.explore_view()->canvas->repaint();
    if (const json::value* g = ask.step.if_contains("at_once")) take_picture(&app.w, QString::fromStdString(std::string(g->as_string())));
}

// on the map's middle
void double_click(ExploreDrive& app, const Ask& ask) {
    app.wait();
    auto* c = app.w.explore_view()->canvas;
    QMouseEvent e(QEvent::MouseButtonDblClick, QPointF(c->rect().center()), c->mapToGlobal(QPointF(c->rect().center())),
                  Qt::LeftButton, Qt::LeftButton, Qt::NoModifier);
    QApplication::sendEvent(c, &e);
}

void key(ExploreDrive& app, const Ask& ask) {
    ask.note["fired"] = press_keys(app.w, QKeySequence(QString::fromStdString(std::string(ask.value.as_string()))));
}

void hover(ExploreDrive& app, const Ask& ask) {
    const json::array& p = ask.value.as_array();
    app.wait();
    if (auto& h = app.w.explore_view()->canvas->on_hover) h(int(p[0].to_number<int64_t>()), int(p[1].to_number<int64_t>()));
}

void click(ExploreDrive& app, const Ask& ask) {
    const json::array& p = ask.value.as_array();
    app.wait();
    if (auto& c = app.w.explore_view()->canvas->on_click_at) c(p[0].to_number<double>(), p[1].to_number<double>());
    app.wait_server();
}

void wait_server(ExploreDrive& app, const Ask& ask) {
    app.wait_server();
}

// {"subtab": "Compare"}: the Explore controls' own page of that object name shown (a look at its layout)
void subtab(ExploreDrive& app, const Ask& ask) {
    const QString name = QString::fromStdString(std::string(ask.value.as_string())).toLower();
    for (QTabWidget* tw : app.x->findChildren<QTabWidget*>())
        for (int i = 0; i < tw->count(); i++)
            if (tw->widget(i)->objectName() == name) tw->setCurrentIndex(i);
    QApplication::processEvents();
}

// [x0, y0, x1, y1] image pixels: a rectangle dragged on the map; an exact zoom waited for (5 min)
void drag(ExploreDrive& app, const Ask& ask) {
    const json::array& p = ask.value.as_array();
    app.wait();
    if (auto& r = app.w.explore_view()->canvas->on_rect)
        r(p[0].to_number<double>(), p[1].to_number<double>(), p[2].to_number<double>(), p[3].to_number<double>());
    if (!ask.step.contains("no_wait")) app.zoom_ended(), ask.note["look"] = app.zoom_look;
    else QApplication::processEvents(), app.zoom_planned(ask.step);          // (tests: what shows meanwhile)
    ask.note["drawn"] = app.wait();
}

// the 3D view's request served and its picture settled (the volume's full picture, or the planes)
void wait3d(ExploreDrive& app, const Ask& ask) {
    QElapsedTimer t;
    t.start();
    ask.note["settled"] = app.x->view3d_panel()->wait_settled(int(ask.value.is_number() ? ask.value.to_number<int64_t>() : 120000));
    ask.note["waited_ms"] = int64_t(t.elapsed());
}

// [dx, dy] as a mouse drag of that many pixels (the view turns), then settled again
void turn3d(ExploreDrive& app, const Ask& ask) {
    const json::array& p = ask.value.as_array();
    View3D* v3 = app.x->view3d_panel()->view();
    v3->cam.turn(p[0].to_number<double>(), p[1].to_number<double>());
    v3->update();
    ask.note["settled"] = app.x->view3d_panel()->wait_settled(120000);
}

// {"on": "map" | "3d", "scroll": [dx, dy] a trackpad's two fingers | "wheel": notches | "pinch": the change,
// "ctrl": bool, "at": [x, y]} | "mouse": [["press" | "move" | "release" | "double", x, y], ..]: the events
// themselves, sent to the picture
void gesture(ExploreDrive& app, const Ask& ask) {
    const json::object& g = ask.value.as_object();
    const bool on3d = g.at("on").as_string() == "3d";
    QWidget* to = on3d ? static_cast<QWidget*>(app.x->view3d_panel()->view()) : app.w.explore_view()->canvas;
    const auto two = [&](const char* k) {
        const json::array& a = g.at(k).as_array();
        return QPointF(a.at(0).to_number<double>(), a.at(1).to_number<double>());
    };
    const QPointF at = g.contains("at") ? two("at") : QRectF(to->rect()).center(), there = to->mapToGlobal(at);
    const QPointF in_window = to->mapTo(to->window(), at);
    ask.note["in_window"] = json::array{in_window.x(), in_window.y()};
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
        QNativeGestureEvent e(Qt::ZoomNativeGesture, QPointingDevice::primaryPointingDevice(), 2, in_window, in_window, there,
                              p->to_number<double>(), QPointF());        // (Qt gives a widget the window's own event)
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
    if (on3d) ask.note["settled"] = app.x->view3d_panel()->wait_settled(120000);
}

void press(ExploreDrive& app, const Ask& ask) {
    auto* b = qobject_cast<QAbstractButton*>(app.x->widget(std::string(ask.value.as_string())));
    auto* menu = qobject_cast<QComboBox*>(app.x->widget(std::string(ask.value.as_string())));     // (the entry shown, chosen again)
    ask.note["pressed"] = menu || (b && b->isEnabled());
    if (b && b->isEnabled()) b->click();
    if (menu) emit menu->activated(menu->currentIndex());
    while ((app.x->server_panel()->looking() || app.x->server_panel()->checking()) && !ask.step.contains("no_wait")) QApplication::processEvents(QEventLoop::AllEvents, 20);     // (its question)
    if (ask.value.as_string() == "zoom_run") ask.step.contains("no_wait") ? app.zoom_planned(ask.step) : app.zoom_ended();
}

// a menu's open list as an image: {"popup": the widget, "to": file}; "items": its lines as the Mac's own menus ask
// for them (Qt::EditRole)
void popup(ExploreDrive& app, const Ask& ask) {
    auto* c = qobject_cast<QComboBox*>(app.x->widget(std::string(ask.value.as_string())));
    json::array items;
    for (int i = 0; i < c->count(); i++) items.emplace_back(c->itemData(i, Qt::EditRole).toString().toStdString());
    ask.note["items"] = items;
    if (const json::value* to = ask.step.if_contains("to")) {
        c->showPopup();
        QApplication::processEvents();
        take_picture(c->view()->window(), QString::fromStdString(std::string(to->as_string())));
        c->hidePopup();
    }
}

}  // namespace

const std::vector<StepKind>& map_steps() {
    static const std::vector<StepKind> all = {
        {"set", set_widgets},
        {"step", step},
        {"scroll", scroll},
        {"focus", focus},
        {"hold", hold},
        {"sleep", sleep, {"until", "peek"}},
        {"zoom_view", zoom_view, {"at_once"}},
        {"double_click", double_click},
        {"key", key},
        {"hover", hover},
        {"click", click},
        {"wait_server", wait_server},
        {"subtab", subtab},
        {"drag", drag},
        {"wait3d", wait3d},
        {"turn3d", turn3d},
        {"gesture", gesture},
        {"press", press},
        {"popup", popup, {"to"}},
    };
    return all;
}

}  // namespace lamina::app::drive
