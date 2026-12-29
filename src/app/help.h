// The Help menu's windows: a page of docs/ with those it links to (the guide, the credits) and the versions of the programs.
#pragma once
#include <QAbstractTextDocumentLayout>
#include <QDesktopServices>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QGridLayout>
#include <QLabel>
#include <QListWidget>
#include <QPushButton>
#include <QRegularExpression>
#include <QScrollBar>
#include <QSplitter>
#include <QTextBlock>
#include <QTextBrowser>
#include <QTextCursor>
#include <QUrl>
#include <QVBoxLayout>

#include "../analysis/jobs/jobs.h"
#include "../analysis/base/proc.h"
#include "app_style.h"
#include "widgets.h"

namespace lamina::app {

class HelpWindow : public QDialog {
public:
    // page: the file in docs/ to begin with
    HelpWindow(const QString& title, const QString& page, QWidget* parent) : QDialog(parent) {
        setWindowTitle(title);
        auto* v = boxes(this);
        auto* split = new QSplitter;
        parts_ = new QListWidget;
        text_ = new QTextBrowser;
        text_->setOpenLinks(false);
        split->addWidget(parts_);
        split->addWidget(text_);
        split->setStretchFactor(1, 1);
        split->setSizes({290, 710});
        split->setHandleWidth(sizes::kBeside);
        v->addWidget(split, 1);
        auto* buttons = new QDialogButtonBox(QDialogButtonBox::Close);
        back_ = buttons->addButton("Back", QDialogButtonBox::ActionRole);
        v->addWidget(buttons);
        connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
        connect(back_, &QPushButton::clicked, this, [this] {
            const auto [file, at] = seen_.takeLast();
            show_file(file);
            text_->verticalScrollBar()->setValue(at);
        });
        connect(parts_, &QListWidget::itemClicked, this, [this](QListWidgetItem* it) { go_to(it->data(Qt::UserRole).toInt()); });
        connect(text_, &QTextBrowser::anchorClicked, this, [this](const QUrl& to) { follow(to); });
        resize(1000, 700);
        show_file(QString::fromStdString(jobs::places().repo + "/docs/") + page);
    }

private:
    void show_file(const QString& file) {
        back_->setEnabled(!seen_.isEmpty());
        if (file == file_) return;
        file_ = file;
        QFile f(file);
        if (!f.open(QIODevice::ReadOnly)) return text_->setPlainText("Not found: " + file);
        text_->document()->setMarkdown(QString::fromUtf8(f.readAll()));
        underline_links();
        parts_->clear();
        for (QTextBlock b = text_->document()->begin(); b.isValid(); b = b.next()) {
            const int level = b.blockFormat().headingLevel();
            if (!level) continue;
            auto* it = new QListWidgetItem(QString(2 * (level - 1), ' ') + b.text(), parts_);
            it->setData(Qt::UserRole, b.position());
        }
        text_->moveCursor(QTextCursor::Start);
    }
    void underline_links() {                              // (as everywhere; a page read from Markdown has only their colour)
        std::vector<std::pair<int, int>> links;
        for (QTextBlock b = text_->document()->begin(); b.isValid(); b = b.next())
            for (auto it = b.begin(); !it.atEnd(); ++it)
                if (it.fragment().charFormat().isAnchor()) links.emplace_back(it.fragment().position(), it.fragment().length());
        QTextCharFormat line;
        line.setFontUnderline(true);
        for (const auto& [at, length] : links) {
            QTextCursor c(text_->document());
            c.setPosition(at), c.setPosition(at + length, QTextCursor::KeepAnchor);
            c.mergeCharFormat(line);
        }
    }
    void go_to(int position) {
        QTextDocument* d = text_->document();
        text_->verticalScrollBar()->setValue(int(d->documentLayout()->blockBoundingRect(d->findBlock(position)).top()));
    }
    // a page beside this one, at a heading ('tng.md#slice-stacks', named as GitHub names them); any other link outside
    void follow(const QUrl& to) {
        const QString file = to.path().isEmpty() ? file_ : QFileInfo(file_).dir().absoluteFilePath(to.path());
        if (!to.scheme().isEmpty() || !file.endsWith(".md") || !QFile::exists(file)) {
            QDesktopServices::openUrl(to.scheme().isEmpty() ? QUrl::fromLocalFile(file) : to);
            return;
        }
        seen_.append({file_, text_->verticalScrollBar()->value()});
        show_file(QDir::cleanPath(file));
        for (int i = 0; i < parts_->count() && to.hasFragment(); i++) {
            QString name = parts_->item(i)->text().trimmed().toLower();
            name.remove(QRegularExpression("[^\\w\\s-]", QRegularExpression::UseUnicodePropertiesOption)).replace(' ', '-');
            if (name == to.fragment()) return go_to(parts_->item(i)->data(Qt::UserRole).toInt());
        }
    }

    QString file_;
    QList<std::pair<QString, int>> seen_;                 // the pages before, with their places
    QListWidget* parts_;
    QTextBrowser* text_;
    QPushButton* back_;
};

// Each program with its git revision and the time it was built; app: what 'lamina-app --version' says.
// Accepted: Credits was pressed
class AboutDialog : public QDialog {
public:
    using Programs = std::vector<std::pair<const char*, std::string>>;
    // what each says of itself (a thread's work)
    static Programs programs() {
        Programs out;
        for (const char* name : {"lamina", "PS-DTFE", "DTFE"}) {
            const std::string exe = jobs::places().repo + "/" + name;
            out.emplace_back(name, QFile::exists(QString::fromStdString(exe)) ? run_capture({exe, "--version"}, 10.0, true).value_or("") : "not built");
        }
        return out;
    }
    AboutDialog(const std::string& app, const Programs& others, QWidget* parent) : QDialog(parent) {
        setWindowTitle("About Lamina");
        auto* v = boxes(this);
        auto* grid = new QGridLayout;
        grid->setHorizontalSpacing(24), grid->setVerticalSpacing(sizes::kRow);
        const char* const heads[] = {"Program", "Revision", "Built (UTC)"};
        for (int c = 0; c < 3; c++) {
            auto* l = new QLabel(heads[c]);
            l->setFont(AppStyle::title_font());
            grid->addWidget(l, 0, c);
        }
        add(grid, "Lamina (app)", app);
        for (const auto& [name, said] : others) add(grid, name, said);
        v->addLayout(grid);
        auto* buttons = new QDialogButtonBox(QDialogButtonBox::Close);
        connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
        auto* credits = buttons->addButton("Credits", QDialogButtonBox::ActionRole);
        credits->setAutoDefault(false);
        connect(credits, &QPushButton::clicked, this, &QDialog::accept);
        v->addWidget(buttons);
        buttons->button(QDialogButtonBox::Close)->setFocus();   // (Space closes, as Return does)
    }

private:
    // said: "PS-DTFE 0bd0d89b2c (built 2026-12-24T05:22:24Z)"
    static void add(QGridLayout* grid, const QString& name, const std::string& said) {
        static const QRegularExpression form("(\\S+) \\(built (\\d{4}-\\d\\d-\\d\\d)T(\\d\\d:\\d\\d)");
        const auto m = form.match(QString::fromStdString(said));
        const int row = grid->rowCount();
        const QString texts[] = {name, m.hasMatch() ? m.captured(1) : said == "not built" ? "not built" : "unknown",
                                 m.hasMatch() ? m.captured(2) + " " + m.captured(3) : QString()};
        for (int c = 0; c < 3; c++) {
            auto* l = new QLabel(texts[c]);
            l->setTextInteractionFlags(Qt::TextSelectableByMouse);
            grid->addWidget(l, row, c);
        }
    }
};

}  // namespace lamina::app
