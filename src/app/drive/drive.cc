// What several of the tests' drivers do: see drive.h.
#include "drive.h"

#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>

#include <QAction>
#include <QApplication>
#include <QEvent>
#include <QKeyEvent>
#include <QKeySequence>
#include <QMenu>
#include <QMenuBar>
#include <QShortcut>
#include <QWidget>

#include "../../analysis/base/util.h"
#include "../main_window.h"

namespace lamina::app::drive {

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

QAction* action_of(MainWindow& w, const QKeySequence& keys) {
    for (QAction* m : w.menuBar()->actions())
        for (QAction* a : m->menu()->actions())
            if (!a->isSeparator() && a->shortcut() == keys && a->isEnabled()) return a;
    return nullptr;
}

bool press_keys(MainWindow& w, const QKeySequence& keys) {
    for (QShortcut* sc : w.findChildren<QShortcut*>())
        if (sc->key() == keys && sc->isEnabled()) {
            emit sc->activated();
            return true;
        }
    QAction* a = action_of(w, keys);
    if (a) a->trigger();
    return a != nullptr;
}

void press_key(QWidget* w, int key) {
    for (const auto t : {QEvent::KeyPress, QEvent::KeyRelease}) {
        QKeyEvent e(t, key, Qt::NoModifier);
        QApplication::sendEvent(w, &e);
    }
}

}  // namespace lamina::app::drive
