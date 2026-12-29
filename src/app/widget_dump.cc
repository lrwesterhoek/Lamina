// A widget tree as JSON (widget_dump.h).
#include "widget_dump.h"

#include "sign_text.h"
#include "widgets.h"

#include <algorithm>
#include <tuple>

#include <QAbstractButton>
#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QGridLayout>
#include <QGroupBox>
#include <QHeaderView>
#include <QLabel>
#include <QLayout>
#include <QLineEdit>
#include <QListWidget>
#include <QMenu>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QRadioButton>
#include <QScrollArea>
#include <QSlider>
#include <QSpinBox>
#include <QSplitter>
#include <QStackedLayout>
#include <QStackedWidget>
#include <QTabBar>
#include <QTabWidget>
#include <QTableWidget>
#include <QToolButton>

namespace lamina::app {

namespace json = boost::json;

namespace {

json::value str(const QString& s) { return json::value(s.toStdString()); }

json::value variant(const QVariant& v) {
    if (!v.isValid() || v.isNull()) return nullptr;
    switch (v.typeId()) {
        case QMetaType::Bool: return v.toBool();
        case QMetaType::Int:
        case QMetaType::LongLong:
        case QMetaType::UInt:
        case QMetaType::ULongLong: return int64_t(v.toLongLong());
        case QMetaType::Double: return v.toDouble();
        default: return str(v.toString());
    }
}

json::value color_of(const QVariant& v) {
    if (!v.isValid()) return nullptr;
    return str(v.value<QBrush>().color().name());
}

json::array dump_layout(const QLayout* l);

json::value dump_item(QLayoutItem* it) {
    if (!it) return nullptr;
    if (QWidget* w = it->widget()) return dump_widget(w);
    if (QLayout* l = it->layout()) return json::object{{"layout", dump_layout(l)}};
    return nullptr;     // a spacer
}

json::array dump_layout(const QLayout* l) {
    json::array out;
    if (auto* f = qobject_cast<const QFormLayout*>(l)) {
        for (int r = 0; r < f->rowCount(); r++) {
            json::object row;
            if (QLayoutItem* it = f->itemAt(r, QFormLayout::LabelRole)) row["label"] = dump_item(it);
            if (QLayoutItem* it = f->itemAt(r, QFormLayout::FieldRole)) row["field"] = dump_item(it);
            if (QLayoutItem* it = f->itemAt(r, QFormLayout::SpanningRole)) row["span"] = dump_item(it);
            row["visible"] = f->isRowVisible(r);
            out.push_back(row);
        }
        return out;
    }
    if (auto* g = qobject_cast<const QGridLayout*>(l)) {
        std::vector<std::tuple<int, int, int>> cells;
        for (int i = 0; i < g->count(); i++) {
            int r, c, rs, cs;
            g->getItemPosition(i, &r, &c, &rs, &cs);
            cells.emplace_back(r, c, i);
        }
        std::sort(cells.begin(), cells.end());
        for (const auto& [r, c, i] : cells) {
            json::value v = dump_item(g->itemAt(i));
            if (v.is_null()) continue;
            out.push_back(json::object{{"at", json::array{r, c}}, {"item", v}});
        }
        return out;
    }
    for (int i = 0; i < l->count(); i++) {
        json::value v = dump_item(l->itemAt(i));
        if (!v.is_null()) out.push_back(v);
    }
    return out;
}

}  // namespace

json::object dump_widget(const QWidget* w) {
    json::object o{{"hidden", w->isHidden()}, {"enabled", w->isEnabled()}, {"tip", str(w->toolTip())},
                   {"whats", str(w->whatsThis())}};
    if (!w->styleSheet().isEmpty()) o["style"] = str(w->styleSheet());
    if (const QString id = w->objectName(); !id.isEmpty() && !id.startsWith("qt_")) o["id"] = str(id);
    if (auto* s = qobject_cast<const QScrollArea*>(w)) {
        o["kind"] = "scroll";
        if (s->widget()) o["inner"] = dump_widget(s->widget());
        return o;
    }
    if (auto* g = qobject_cast<const QGroupBox*>(w); g && !dynamic_cast<const Collapsible*>(w->parentWidget())) {
        o["kind"] = "group";
        o["title"] = str(g->title());
        if (g->isCheckable()) o["checked"] = g->isChecked();
    } else if (auto* b = qobject_cast<const QAbstractButton*>(w)) {
        o["kind"] = qobject_cast<const QRadioButton*>(w)  ? "radio"
                    : qobject_cast<const QCheckBox*>(w)   ? "check"
                    : qobject_cast<const QToolButton*>(w) ? "tool"
                                                          : "button";
        o["text"] = str(b->text());
        if (b->isCheckable()) o["checked"] = b->isChecked();
        if (auto* t = qobject_cast<const QToolButton*>(w); t && t->arrowType() != Qt::NoArrow)
            o["arrow"] = int(t->arrowType());
        const auto* pb = qobject_cast<const QPushButton*>(w);
        const auto* tb = qobject_cast<const QToolButton*>(w);
        if (const QMenu* m = pb ? pb->menu() : tb ? tb->menu() : nullptr) {
            json::array items;
            for (const QAction* a : m->actions()) items.push_back(a->isSeparator() ? json::value("-") : str(a->text()));
            o["menu"] = items;
        }
        return o;
    } else if (auto* lab = qobject_cast<const QLabel*>(w)) {
        o["kind"] = "label";
        // (a label that cuts its text to its width: the whole text, which is its tooltip only where it is cut)
        const auto* cut = dynamic_cast<const ElidedLabel*>(lab);
        o["text"] = str(cut ? cut->full_text() : said(lab));
        if (cut && cut->toolTip() == cut->full_text()) o["tip"] = "";
        o["wrap"] = lab->wordWrap();
        return o;
    } else if (auto* e = qobject_cast<const QLineEdit*>(w)) {
        o["kind"] = "edit";
        o["text"] = str(e->text());
        o["placeholder"] = str(e->placeholderText());
        return o;
    } else if (auto* c = qobject_cast<const QComboBox*>(w)) {
        o["kind"] = "combo";
        json::array items;
        for (int i = 0; i < c->count(); i++)
            items.push_back(json::array{str(c->itemText(i)), variant(c->itemData(i)),
                                        str(c->itemData(i, Qt::ToolTipRole).toString())});
        o["items"] = items;
        o["current"] = c->currentIndex();
        o["editable"] = c->isEditable();
        o["text"] = str(c->currentText());
        return o;
    } else if (auto* d = qobject_cast<const QDoubleSpinBox*>(w)) {
        o["kind"] = "double";
        o["value"] = d->value();
        o["range"] = json::array{d->minimum(), d->maximum(), d->decimals(), d->singleStep()};
        o["suffix"] = str(d->suffix());
        o["special"] = str(d->specialValueText());
        return o;
    } else if (auto* sb = qobject_cast<const QSpinBox*>(w)) {
        o["kind"] = "int";
        o["value"] = sb->value();
        o["range"] = json::array{sb->minimum(), sb->maximum(), sb->singleStep()};
        o["suffix"] = str(sb->suffix());
        o["special"] = str(sb->specialValueText());
        return o;
    } else if (auto* lw = qobject_cast<const QListWidget*>(w)) {
        o["kind"] = "list";
        json::array items;
        for (int i = 0; i < lw->count(); i++) {
            const QListWidgetItem* it = lw->item(i);
            json::object io{{"text", str(it->text())}, {"data", variant(it->data(Qt::UserRole))},
                            {"color", color_of(it->data(Qt::ForegroundRole))}};
            if (it->flags() & Qt::ItemIsUserCheckable) io["check"] = int(it->checkState());
            if (!(it->flags() & Qt::ItemIsEnabled)) io["enabled"] = false;
            if (it->isHidden()) io["hidden"] = true;
            if (!it->toolTip().isEmpty()) io["tip"] = str(it->toolTip());
            items.push_back(io);
        }
        o["items"] = items;
        o["current"] = lw->currentRow();
        return o;
    } else if (auto* tw = qobject_cast<const QTableWidget*>(w)) {
        o["kind"] = "table";
        json::array head, rows;
        for (int c = 0; c < tw->columnCount(); c++)
            head.push_back(tw->horizontalHeaderItem(c) ? str(tw->horizontalHeaderItem(c)->text()) : json::value(""));
        for (int r = 0; r < tw->rowCount(); r++) {
            json::array row;
            for (int c = 0; c < tw->columnCount(); c++) {
                const QTableWidgetItem* it = tw->item(r, c);
                if (!it) {
                    row.push_back(nullptr);
                    continue;
                }
                json::object io{{"text", str(it->text())}, {"color", color_of(it->data(Qt::ForegroundRole))}};
                if (it->flags() & Qt::ItemIsUserCheckable) io["check"] = int(it->checkState());
                if (it->data(Qt::UserRole).isValid()) io["data"] = variant(it->data(Qt::UserRole));
                if (!it->toolTip().isEmpty()) io["tip"] = str(it->toolTip());
                row.push_back(io);
            }
            rows.push_back(row);
        }
        o["head"] = head;
        o["rows"] = rows;
        return o;
    } else if (auto* pt = qobject_cast<const QPlainTextEdit*>(w)) {
        o["kind"] = "text";
        o["text"] = str(pt->toPlainText());
        return o;
    } else if (auto* st = qobject_cast<const QStackedWidget*>(w)) {
        o["kind"] = "stack";
        o["current"] = st->currentIndex();
        json::array pages;
        for (int i = 0; i < st->count(); i++) pages.push_back(dump_widget(st->widget(i)));
        o["pages"] = pages;
        return o;
    } else if (auto* ps = dynamic_cast<const PageStack*>(w)) {     // (pages in a column, the others hidden)
        o["kind"] = "stack";
        o["current"] = ps->currentIndex();
        json::array pages;
        for (int i = 0; i < ps->count(); i++) pages.push_back(dump_widget(ps->widget(i)));
        o["pages"] = pages;
        return o;
    } else if (auto* tb = qobject_cast<const QTabBar*>(w)) {
        o["kind"] = "tabbar";
        json::array tabs;
        for (int i = 0; i < tb->count(); i++) tabs.push_back(json::array{str(tb->tabText(i)), str(tb->tabToolTip(i))});
        o["tabs"] = tabs;
        o["current"] = tb->currentIndex();
        return o;
    } else if (auto* tabs = qobject_cast<const QTabWidget*>(w)) {
        o["kind"] = "tabs";
        json::array pages;
        for (int i = 0; i < tabs->count(); i++)
            pages.push_back(json::object{{"text", str(tabs->tabText(i))}, {"tip", str(tabs->tabToolTip(i))},
                                         {"page", dump_widget(tabs->widget(i))}});
        o["pages"] = pages;
        o["current"] = tabs->currentIndex();
        if (const QWidget* c = tabs->cornerWidget()) o["corner"] = dump_widget(c);
        return o;
    } else if (qobject_cast<const QSlider*>(w)) {
        o["kind"] = "slider";
        return o;
    } else if (auto* sp = qobject_cast<const QSplitter*>(w)) {     // (its parts, as a layout's)
        o["kind"] = "widget";
        json::array parts;
        for (int i = 0; i < sp->count(); i++) parts.push_back(dump_widget(sp->widget(i)));
        o["layout"] = parts;
        return o;
    } else {
        o["kind"] = "widget";
    }
    if (w->layout()) o["layout"] = dump_layout(w->layout());
    return o;
}

}  // namespace lamina::app
