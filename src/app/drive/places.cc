// Where every control shown in a window stands (places.h).
#include "places.h"

#include <algorithm>
#include <fstream>
#include <optional>
#include <string>

#include <QAbstractSpinBox>
#include <QCheckBox>
#include <QComboBox>
#include <QCoreApplication>
#include <QEvent>
#include <QFormLayout>
#include <QGroupBox>
#include <QHeaderView>
#include <QLabel>
#include <QLayout>
#include <QLineEdit>
#include <QListWidget>
#include <QPixmap>
#include <QPlainTextEdit>
#include <QProgressBar>
#include <QPushButton>
#include <QRadioButton>
#include <QSlider>
#include <QTabBar>
#include <QTabWidget>
#include <QTableView>
#include <QToolButton>

#include "../../env_knobs.h"
#include "../sign_text.h"

namespace lamina::app::drive {

namespace json = boost::json;

namespace {

// the rectangle that layouts line up
QRect placed(const QWidget* w, const QWidget* window) {
    const QRect r = w->isWindow() ? w->rect() : QWidgetItem(const_cast<QWidget*>(w)).geometry();
    return w == window ? r : QRect(w->parentWidget()->mapTo(window, r.topLeft()), r.size());
}

const char* kind_of(const QWidget* w) {
    if (qobject_cast<const QCheckBox*>(w)) return "check";
    if (qobject_cast<const QRadioButton*>(w)) return "radio";
    if (qobject_cast<const QPushButton*>(w)) return "push";
    if (auto* t = qobject_cast<const QToolButton*>(w)) return t->autoRaise() ? "flat" : "tool";
    if (qobject_cast<const QComboBox*>(w)) return "combo";
    if (qobject_cast<const QAbstractSpinBox*>(w)) return "spin";
    if (qobject_cast<const QLineEdit*>(w)) return "edit";
    if (qobject_cast<const QLabel*>(w)) return "label";
    if (qobject_cast<const QSlider*>(w)) return "slider";
    if (qobject_cast<const QProgressBar*>(w)) return "progress";
    if (qobject_cast<const QTabBar*>(w)) return "tabs";
    if (qobject_cast<const QAbstractItemView*>(w)) return "list";
    if (qobject_cast<const QPlainTextEdit*>(w)) return "text";
    if (qobject_cast<const QGroupBox*>(w)) return "group";
    return nullptr;
}

QString text_of(const QWidget* w) {
    if (auto* b = qobject_cast<const QAbstractButton*>(w)) return b->text();
    if (auto* l = qobject_cast<const QLabel*>(w)) return said(l);
    if (auto* c = qobject_cast<const QComboBox*>(w)) return c->currentText();
    if (auto* g = qobject_cast<const QGroupBox*>(w)) return g->title();
    if (auto* e = qobject_cast<const QLineEdit*>(w)) return e->text();
    return {};
}

// in sight: not scrolled away or on a page behind (a window that is drawn without being shown counts too)
bool in_sight(const QWidget* w, const QWidget* window) {
    if (!w->isVisibleTo(window) || w->window() != window) return false;
    QRect r = w->rect();
    for (; w != window; w = w->parentWidget()) r = r.translated(w->pos()) & w->parentWidget()->rect();
    return !r.isEmpty();
}

// a part of another control (a combo box's or a spin box's own field, a field's clear button, a table's header, a scroll bar)
bool part_of_another(const QWidget* w) {
    for (const QWidget* p = w->parentWidget(); p && !p->isWindow(); p = p->parentWidget())
        if (qobject_cast<const QComboBox*>(p) || qobject_cast<const QAbstractSpinBox*>(p) || qobject_cast<const QAbstractItemView*>(p) ||
            qobject_cast<const QTabBar*>(p) || qobject_cast<const QPlainTextEdit*>(p) || qobject_cast<const QLineEdit*>(p))
            return true;
    return false;
}

json::array around(const QWidget* w) {
    json::array in;
    for (const QWidget* p = w->parentWidget(); p; p = p->parentWidget()) {
        if (auto* g = qobject_cast<const QGroupBox*>(p); g && !g->title().isEmpty()) in.insert(in.begin(), json::value(g->title().toStdString()));
        const QWidget* two = p->parentWidget() ? p->parentWidget()->parentWidget() : nullptr;
        if (auto* t = qobject_cast<const QTabWidget*>(two); t && t->indexOf(p) >= 0)
            in.insert(in.begin(), json::value("[" + t->tabText(t->indexOf(p)).toStdString() + "]"));
    }
    return in;
}

// the middle of the first line of a control's text
double text_middle(const QWidget* w, const QRect& at) {
    const double line = w->fontMetrics().height();
    if (auto* l = qobject_cast<const QLabel*>(w)) {
        const QRect c = l->contentsRect();
        const double top = at.y() + c.y(), all = std::max(line, double(l->heightForWidth(l->width())));
        if (l->alignment() & Qt::AlignTop) return top + line / 2;
        if (l->alignment() & Qt::AlignBottom) return top + c.height() - all + line / 2;
        return top + (l->wordWrap() ? std::max(0.0, (c.height() - all) / 2) + line / 2 : c.height() / 2.0);
    }
    if (qobject_cast<const QCheckBox*>(w) || qobject_cast<const QRadioButton*>(w))
        if (w->hasHeightForWidth() && w->width() < w->sizeHint().width()) return at.y() + (at.height() - w->heightForWidth(w->width()) + w->sizeHint().height()) / 2.0;
    if (auto* t = qobject_cast<const QTableView*>(w); t && !t->horizontalHeader()->isHidden())
        return at.y() + t->frameWidth() + t->horizontalHeader()->height() / 2.0;
    if (auto* v = qobject_cast<const QAbstractItemView*>(w); v && v->model() && v->model()->rowCount() > 0)
        return at.y() + v->frameWidth() + v->visualRect(v->model()->index(0, 0)).height() / 2.0;
    if (qobject_cast<const QAbstractItemView*>(w) || qobject_cast<const QPlainTextEdit*>(w) || qobject_cast<const QGroupBox*>(w)) return at.y() + line / 2;
    return at.y() + at.height() / 2.0;
}

bool cut(const QWidget* w) {
    if (qobject_cast<const QPushButton*>(w) || qobject_cast<const QToolButton*>(w)) {
        const auto* b = qobject_cast<const QAbstractButton*>(w);
        const auto *push = qobject_cast<const QPushButton*>(w);
        const auto *tool = qobject_cast<const QToolButton*>(w);
        const bool menu = (push && push->menu()) || (tool && tool->menu());
        return w->fontMetrics().size(Qt::TextShowMnemonic, b->text()).width() > w->width() - (menu ? sizes::kChevron - 2 : 2);
    }
    if (qobject_cast<const QCheckBox*>(w) || qobject_cast<const QRadioButton*>(w))
        return w->hasHeightForWidth() ? w->heightForWidth(w->width()) > w->height() : w->width() < w->sizeHint().width();
    if (auto* m = qobject_cast<const QComboBox*>(w)) return m->width() < m->minimumSizeHint().width();
    if (qobject_cast<const QAbstractSpinBox*>(w) || qobject_cast<const QLineEdit*>(w)) return w->width() < w->minimumSizeHint().width();
    if (auto* l = qobject_cast<const QLabel*>(w); l && l->wordWrap()) return l->heightForWidth(l->width()) > l->height();
    if (auto* l = qobject_cast<const QLabel*>(w); l && !l->wordWrap() && l->sizePolicy().horizontalPolicy() != QSizePolicy::Ignored)
        return l->width() < l->minimumSizeHint().width();
    return false;
}

const QWidget* only_control(QLayoutItem* it) {          // a field: the control, or the first one of its row
    if (!it) return nullptr;
    if (const QWidget* w = it->widget()) {
        if (kind_of(w) || !w->layout()) return w->isHidden() ? nullptr : w;
        for (int i = 0; i < w->layout()->count(); i++)
            if (const QWidget* c = only_control(w->layout()->itemAt(i))) return c;
        return nullptr;
    }
    if (const QLayout* l = it->layout())
        for (int i = 0; i < l->count(); i++)
            if (const QWidget* c = only_control(l->itemAt(i))) return c;
    return nullptr;
}

// whether a control of a form's row can be used; nothing: it has none
std::optional<bool> usable(QLayoutItem* it) {
    QWidget* w = it ? it->widget() : nullptr;
    if (!it || (w && (w->isHidden() || qobject_cast<QLabel*>(w)))) return std::nullopt;
    const QLayout* inside = w ? w->layout() : it->layout();
    if (!inside) return w ? std::optional(w->isEnabled()) : std::nullopt;
    std::optional<bool> any;
    for (int i = 0; i < inside->count(); i++)
        if (const auto one = usable(inside->itemAt(i))) any = any.value_or(false) || *one;
    return any;
}

}  // namespace

json::object widget_places(const QWidget* window) {
    json::array controls, forms;
    for (const QWidget* w : window->findChildren<QWidget*>()) {
        const char* kind = kind_of(w);
        if (!kind || !in_sight(w, window) || part_of_another(w)) continue;
        const QRect r = placed(w, window);
        json::object o{{"kind", kind}, {"text", text_of(w).left(60).toStdString()}, {"at", json::array{r.x(), r.y(), r.width(), r.height()}},
                       {"mid", text_middle(w, r)}, {"in", around(w)}, {"font", w->font().pointSizeF()}};
        if (const QString id = w->objectName(); !id.isEmpty() && !id.startsWith("qt_")) o["id"] = id.toStdString();
        if (!w->isEnabled()) o["off"] = true;
        if (cut(w)) o["cut"] = true;
        if (auto* c = qobject_cast<const QComboBox*>(w); c && c->isEditable()) o["typed"] = true;
        if (auto* b = qobject_cast<const QPushButton*>(w); b && (b->isDefault() || b->property(AppStyle::kMain).toBool())) o["main"] = true;
        // ("menus": its cells hold some, which are higher than words)
        if (auto* t = qobject_cast<const QTableView*>(w)) {
            const bool any = t->model()->rowCount() > 0;
            o["table"] = json::object{{"row", any ? t->rowHeight(0) : t->verticalHeader()->defaultSectionSize()}, {"striped", t->alternatingRowColors()},
                                      {"menus", any && t->indexWidget(t->model()->index(0, 0))}};
        } else if (auto* l = qobject_cast<const QListWidget*>(w); l && l->count() > 0) {
            o["row"] = l->visualItemRect(l->item(0)).height();
        }
        controls.push_back(o);
    }
    for (const QFormLayout* f : window->findChildren<QFormLayout*>()) {
        const QWidget* home = f->parentWidget();
        if (!home || !in_sight(home, window)) continue;
        json::array rows;
        int label = 1 << 20, field = 1 << 20, right = 0;
        for (int i = 0; i < f->rowCount(); i++) {
            const QWidget *l = only_control(f->itemAt(i, QFormLayout::LabelRole)), *c = only_control(f->itemAt(i, QFormLayout::FieldRole));
            if (!l || !c) continue;
            const QRect a = placed(l, window), b = placed(c, window);
            if (a.isEmpty()) continue;                                           // (left out: its text says nothing now)
            label = std::min(label, a.x()), right = std::max(right, b.right() + 1);
            const bool under = b.top() >= a.bottom();                            // (too wide to stand beside its label)
            if (!under) field = std::min(field, b.x());
            rows.push_back(json::object{{"text", text_of(l).toStdString()}, {"label", text_middle(l, a)}, {"field", text_middle(c, b)}, {"x", b.x()}, {"under", under}});
            if (const auto can = usable(f->itemAt(i, QFormLayout::FieldRole)); can && qobject_cast<const QLabel*>(l))
                rows.back().as_object()["off"] = json::array{!l->isEnabled(), !*can};       // (the label, its controls)
        }
        if (rows.empty()) continue;
        json::array in = around(home);
        if (auto* g = qobject_cast<const QGroupBox*>(home); g && !g->title().isEmpty()) in.push_back(json::value(g->title().toStdString()));
        forms.push_back(json::object{{"in", in}, {"label", label}, {"field", field == 1 << 20 ? json::value(nullptr) : json::value(field)}, {"right", right}, {"rows", rows}});
    }
    return {{"size", json::array{window->width(), window->height()}}, {"controls", controls}, {"forms", forms}};
}

void lay_out() {
    struct Count : QObject {
        int asked = 0;
        bool eventFilter(QObject*, QEvent* e) override {
            asked += e->type() == QEvent::LayoutRequest;
            return false;
        }
    } count;
    qApp->installEventFilter(&count);
    for (int round = 0; round < 50; round++) {       // (a layout asks the one around it for room in the next round)
        count.asked = 0;
        QCoreApplication::sendPostedEvents(nullptr, QEvent::LayoutRequest);
        if (!count.asked) break;
    }
}

bool take_picture(QWidget* window, const QString& png) {
    lay_out();
    const bool ok = window->grab().save(png, "PNG");
    if (Env::flag("LAMINA_PLACES"))
        std::ofstream((png.endsWith(".png") ? png.chopped(4) : png).toStdString() + ".json") << widget_places(window);
    return ok;
}

}  // namespace lamina::app::drive
