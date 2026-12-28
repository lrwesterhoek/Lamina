// Texts in Explore's rows
#pragma once
#include <string>

#include <QVariant>
#include <QWidget>

namespace lamina::app {

// a text with a capital at its front
inline std::string sentence(std::string t) {
    if (!t.empty() && t[0] >= 'a' && t[0] <= 'z') t[0] = char(t[0] - 'a' + 'A');
    return t;
}

// a control that has no effect now: greyed, the reason (with a capital) as its tooltip; its own tooltip comes back with its effect
inline void set_use(QWidget* w, bool on, const std::string& why_not = "") {
    const QVariant own = w->property("own_tip");
    if (!why_not.empty()) {
        if (!own.isValid()) w->setProperty("own_tip", w->toolTip());
        QString t = QString::fromStdString(why_not);
        t[0] = t[0].toUpper();
        w->setToolTip(t);
    } else if (own.isValid()) {
        w->setToolTip(own.toString());
        w->setProperty("own_tip", QVariant());
    }
    w->setEnabled(on && why_not.empty());
}

}  // namespace lamina::app
