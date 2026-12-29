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
#include <QRegularExpression>

#include "sign_text.h"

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
        setItemDelegate(new SignRows(this));
        viewport()->setMouseTracking(true);
    }
    void add(const QString& text, const QColor& color, const std::optional<CheckLink>& link = std::nullopt) {
        auto* it = new QListWidgetItem(text);
        it->setForeground(color);
        if (link) {
            it->setData(SignRows::kLinkAt, link->at);
            it->setData(SignRows::kLinkLength, link->length);
            it->setData(SignRows::kLinkTo, QString::fromStdString(link->to));
        }
        addItem(it);
    }
    static std::string link_of(const QListWidgetItem* it) { return it ? it->data(SignRows::kLinkTo).toString().toStdString() : ""; }
    static QString words_of(const QListWidgetItem* it) { return it->text().mid(it->data(SignRows::kLinkAt).toInt(), it->data(SignRows::kLinkLength).toInt()); }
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
        const SignRows::Laid l(static_cast<const SignRows*>(itemDelegate())->ready(o, indexFromItem(it)));
        const QPointF at = QPointF(p) - l.at;
        const int first = it->data(SignRows::kLinkAt).toInt() - l.sign, last = first + it->data(SignRows::kLinkLength).toInt();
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
    const QListWidgetItem* pressed_ = nullptr;
};

}  // namespace lamina::app
