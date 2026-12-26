// The Checks list. A line that tells to do something elsewhere has one link, on the words that say it: check_link finds
// them in the line's text, which stays plain (it is copied, and read by the tests), and the window opens the place
// (JobTabs::open_place).
#pragma once
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <QApplication>
#include <QKeyEvent>
#include <QListWidget>
#include <QMouseEvent>
#include <QPainter>
#include <QRegularExpression>
#include <QStyledItemDelegate>
#include <QTextLayout>

namespace lamina::app {

struct CheckLink {
    int at = 0, length = 0;             // the words
    std::string to;                     // where they lead: 'settings:<page or row>', 'data[:<tick>]', 'grids[:<row>]', 'plots:slices', 'prefix', 'zoom'
};

inline std::optional<CheckLink> check_link(const QString& line) {
    // (the words in the brackets; the first that fits)
    static const std::vector<std::pair<QRegularExpression, const char*>> kPlaces = [] {
        std::vector<std::pair<QRegularExpression, const char*>> out;
        for (const auto& [words, to] : std::initializer_list<std::pair<const char*, const char*>>{
                 {"(enter it in Settings)", "settings:key"},
                 {"data folder: (choose one in Settings)", "settings:data_folder"},
                 {"Scratch folder .*(Choose another in Settings)", "settings:scratch_folder"},
                 {"scratch folder is on iCloud Drive: (choose a folder on a local disk)", "settings:scratch_folder"},
                 {"tessellation folder is on iCloud Drive: (choose a folder on a local disk)", "settings:tessellation_folder"},
                 {"(tessellation folder) does not exist", "settings:tessellation_folder"},
                 {"(a scratch folder \\(Settings\\))", "settings:scratch_folder"},
                 {"Not enough disk for the (scratch folder)", "settings:scratch_folder"},
                 {"(open Settings)", "settings:programs"},
                 {"(get (?:it|one) on the Data tab)", "data"},
                 {"(merge (?:it|them) on the Data tab)", "data:particles"},
                 {"(download the initial conditions)", "data:ics"},
                 {"initial conditions missing, (see the Data tab)", "data:ics"},
                 {"merger trees missing, (see the Data tab)", "data:trees"},
                 {"group catalogue.*(see the Data tab)", "data:groups"},
                 {"particles.*(see the Data tab)", "data:particles"},
                 {"rids for [\\d ]+: (run (?:it|these)) first", "grids"},
                 {"(make a hi-res slice of [\\d ]*\\d)", "grids:slice"},
                 {"(run [\\d ]*\\d with caustics) first", "grids:caustics"},
                 {"(tick a field on the Plots tab)", "plots:slices"},
                 {"the run (overwrites .+)", "prefix"},
                 {"(unload it on Explore's Zoom page)", "zoom"},
             })
            out.emplace_back(QRegularExpression(words, QRegularExpression::CaseInsensitiveOption), to);
        return out;
    }();
    for (const auto& [words, to] : kPlaces)
        if (const auto m = words.match(line); m.hasMatch()) return CheckLink{int(m.capturedStart(1)), int(m.capturedLength(1)), to};
    return std::nullopt;
}

class CheckList : public QListWidget {
public:
    std::function<void(const std::string& to, const std::string& line)> on_link;

    CheckList() {
        setItemDelegate(new Lines(this));
        viewport()->setMouseTracking(true);
    }
    void add(const QString& text, const QColor& color, const std::optional<CheckLink>& link = std::nullopt) {
        auto* it = new QListWidgetItem(text);
        it->setForeground(color);
        if (link) {
            it->setData(kAt, link->at);
            it->setData(kLength, link->length);
            it->setData(kTo, QString::fromStdString(link->to));
        }
        addItem(it);
    }
    static std::string link_of(const QListWidgetItem* it) { return it ? it->data(kTo).toString().toStdString() : ""; }
    static QString words_of(const QListWidgetItem* it) { return it->text().mid(it->data(kAt).toInt(), it->data(kLength).toInt()); }
    void follow(const QListWidgetItem* it) {
        const std::string to = link_of(it), line = it ? it->text().toStdString() : "";       // (the place opened fills the list again)
        if (!to.empty() && on_link) on_link(to, line);
    }
    // the item whose link is under this point of the viewport (nullptr: none)
    QListWidgetItem* link_at(const QPoint& p) const {
        QListWidgetItem* it = itemAt(p);
        if (link_of(it).empty()) return nullptr;
        QStyleOptionViewItem o;
        initViewItemOption(&o);
        o.rect = visualItemRect(it);
        const Laid l(static_cast<const Lines*>(itemDelegate())->ready(o, indexFromItem(it)));
        const QPointF at = QPointF(p) - l.at;
        const int first = it->data(kAt).toInt(), last = first + it->data(kLength).toInt();
        for (int i = 0; i < l.text.lineCount(); i++) {
            const QTextLine line = l.text.lineAt(i);
            const int a = std::max(first, line.textStart()), b = std::min(last, line.textStart() + line.textLength());
            if (a < b && at.y() >= line.y() && at.y() < line.y() + line.height() && at.x() >= line.cursorToX(a) && at.x() < line.cursorToX(b)) return it;
        }
        return nullptr;
    }

protected:
    void mousePressEvent(QMouseEvent* e) override {
        pressed_ = e->button() == Qt::LeftButton ? link_at(e->position().toPoint()) : nullptr;
        QListWidget::mousePressEvent(e);
    }
    void mouseReleaseEvent(QMouseEvent* e) override {
        const QListWidgetItem* it = e->button() == Qt::LeftButton ? link_at(e->position().toPoint()) : nullptr;
        const bool same = it && it == pressed_;
        pressed_ = nullptr;
        QListWidget::mouseReleaseEvent(e);
        if (same) follow(it);
    }
    void mouseMoveEvent(QMouseEvent* e) override {
        link_at(e->position().toPoint()) ? viewport()->setCursor(Qt::PointingHandCursor) : viewport()->unsetCursor();
        QListWidget::mouseMoveEvent(e);
    }
    void keyPressEvent(QKeyEvent* e) override {
        if (const auto* it = currentItem(); (e->key() == Qt::Key_Return || e->key() == Qt::Key_Enter) && !link_of(it).empty()) return follow(it);
        QListWidget::keyPressEvent(e);
    }

private:
    static constexpr int kAt = Qt::UserRole, kLength = Qt::UserRole + 1, kTo = Qt::UserRole + 2;

    // a line laid out as the style lays out an item's text
    struct Laid {
        QTextLayout text;
        QPointF at;
        explicit Laid(const QStyleOptionViewItem& o) : text(o.text, o.font) {
            const QWidget* w = o.widget;
            const QStyle* style = w ? w->style() : QApplication::style();
            const int margin = style->pixelMetric(QStyle::PM_FocusFrameHMargin, nullptr, w) + 1;
            const QRectF room = style->subElementRect(QStyle::SE_ItemViewItemText, &o, w).adjusted(margin, 0, -margin, 0);
            QTextOption opt(Qt::AlignLeft);
            opt.setWrapMode(o.features & QStyleOptionViewItem::WrapText ? QTextOption::WordWrap : QTextOption::ManualWrap);
            text.setTextOption(opt);
            text.beginLayout();
            double y = 0;
            for (QTextLine line = text.createLine(); line.isValid(); line = text.createLine()) {
                line.setLineWidth(room.width());
                line.setPosition({0, y});
                y += line.height();
            }
            text.endLayout();
            at = {room.left(), room.top() + std::max(0.0, (room.height() - y) / 2)};
        }
    };

    class Lines : public QStyledItemDelegate {
    public:
        using QStyledItemDelegate::QStyledItemDelegate;
        QStyleOptionViewItem ready(const QStyleOptionViewItem& option, const QModelIndex& ix) const {
            QStyleOptionViewItem o = option;
            initStyleOption(&o, ix);
            return o;
        }
        void paint(QPainter* p, const QStyleOptionViewItem& option, const QModelIndex& ix) const override {
            if (ix.data(kTo).toString().isEmpty()) return QStyledItemDelegate::paint(p, option, ix);
            QStyleOptionViewItem o = ready(option, ix);
            const Laid l(o);
            o.text.clear();                                  // (the row's own look: selected, focused)
            (o.widget ? o.widget->style() : QApplication::style())->drawControl(QStyle::CE_ItemViewItem, &o, p, o.widget);
            const auto group = o.widget && !o.widget->isActiveWindow() ? QPalette::Inactive : QPalette::Normal;
            QTextLayout::FormatRange link;
            link.start = ix.data(kAt).toInt(), link.length = ix.data(kLength).toInt();
            link.format.setFontUnderline(true);
            const bool chosen = o.state & QStyle::State_Selected;
            if (!chosen) link.format.setForeground(o.palette.brush(group, QPalette::Link));
            p->save();
            p->setPen(o.palette.color(group, chosen ? QPalette::HighlightedText : QPalette::Text));
            l.text.draw(p, l.at, {link});
            p->restore();
        }
    };

    const QListWidgetItem* pressed_ = nullptr;
};

}  // namespace lamina::app
