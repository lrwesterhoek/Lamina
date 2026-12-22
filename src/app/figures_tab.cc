// The Figures tab (figures_tab.h).
#include "figures_tab.h"

#include <ctime>
#include <filesystem>
#include <set>

#include <QComboBox>
#include <QDesktopServices>
#include <QDir>
#include <QFileDialog>
#include <QGuiApplication>
#include <QHBoxLayout>
#include <QImageReader>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMessageBox>
#include <QPixmap>
#include <QProcess>
#include <QPushButton>
#include <QSplitter>
#include <QTimer>
#include <QUrl>
#include <QVBoxLayout>

#include "../analysis/jobs.h"
#include "figure_export.h"
#include "widgets.h"

namespace lamina::app {

namespace fs = std::filesystem;

namespace {
std::string lower_text(std::string s) {
    for (auto& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
std::string suffix_upper(const std::string& p) {
    std::string e = fs::path(p).extension().generic_string();
    if (!e.empty()) e.erase(0, 1);
    for (auto& c : e) c = char(std::toupper(static_cast<unsigned char>(c)));
    return e;
}
}  // namespace

FiguresTab::FiguresTab(QWidget* parent) : QWidget(parent) {
    QImageReader::setAllocationLimit(4096);
    roots_ = {jobs::figures_root()};
    auto* top = new QHBoxLayout;
    mode_ = new QComboBox;
    mode_->addItems({"From the last run", "All figures"});
    connect(mode_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int) { reload(); });
    filter_ = new QLineEdit;
    filter_->setPlaceholderText("filter: words in the path, e.g. TNG100 snap099 density");
    connect(filter_, &QLineEdit::textChanged, this, [this] { reload(); });
    refresh_btn_ = new QPushButton("Refresh");
    connect(refresh_btn_, &QPushButton::clicked, this, [this] { reload(); });
    top->addWidget(mode_);
    top->addWidget(filter_, 1);
    top->addWidget(refresh_btn_);

    list_ = new QListWidget;
    list_->setTextElideMode(Qt::ElideMiddle);
    list_->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    connect(list_, &QListWidget::currentItemChanged, this, [this](QListWidgetItem* cur, QListWidgetItem*) { show_item(cur); });
    list_->setSelectionMode(QAbstractItemView::ExtendedSelection);
    connect(list_, &QListWidget::itemSelectionChanged, this, [this] {
        const auto n = list_->selectedItems().size();
        export_btn_->setText(n > 1 ? QString("Export %1…").arg(n) : QString("Export…"));
    });
    connect(list_, &QListWidget::itemDoubleClicked, this, [this] { open_current(); });
    preview_ = new QLabel;
    preview_->setAlignment(Qt::AlignCenter);
    preview_->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Ignored);
    preview_->setMinimumSize(200, 200);
    path_label_ = note();
    path_label_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    auto* btns = new QHBoxLayout;
    open_btn_ = new QPushButton("Open");
    connect(open_btn_, &QPushButton::clicked, this, [this] { open_current(); });
    reveal_btn_ = new QPushButton("Show in Finder");
    connect(reveal_btn_, &QPushButton::clicked, this, [this] { reveal_current(); });
    btns->addWidget(open_btn_);
    btns->addWidget(reveal_btn_);
    btns->addStretch(1);
    export_btn_ = new QPushButton("Export…");
    export_btn_->setToolTip("Save a copy of the selected figure where you like; of several selected ones, into one folder");
    connect(export_btn_, &QPushButton::clicked, this, [this] { export_figures(false); });
    export_all_btn_ = new QPushButton("Export all…");
    export_all_btn_->setToolTip("Every figure in the list, each as its own file, into one folder");
    connect(export_all_btn_, &QPushButton::clicked, this, [this] { export_figures(true); });
    format_ = new QComboBox;
    format_->addItems({"PNG", "PDF", "PNG and PDF"});
    format_->setToolTip("What the copies are. A figure that was saved as an image only becomes a PDF that holds the image");
    btns->addWidget(export_btn_);
    btns->addWidget(export_all_btn_);
    btns->addWidget(format_);
    auto* right = new QWidget;
    auto* rv = new QVBoxLayout(right);
    flush(rv);
    rv->addWidget(preview_, 1);
    rv->addWidget(path_label_);
    rv->addLayout(btns);
    export_note_ = note();
    export_note_->setVisible(false);
    rv->addWidget(export_note_);
    auto* split = new QSplitter;
    split->addWidget(list_);
    split->addWidget(right);
    split->setStretchFactor(0, 2);
    split->setStretchFactor(1, 3);
    auto* v = new QVBoxLayout(this);
    v->addLayout(top);
    v->addWidget(split, 1);
    show_item(nullptr);
}

int FiguresTab::show_run(double since, const std::vector<std::string>& extra_roots) {
    since_ = since;
    const std::string main_root = jobs::figures_root();
    roots_ = {main_root};
    for (const auto& r : extra_roots)
        if (!r.empty() && fs::path(r) != fs::path(main_root)) roots_.push_back(r);
    mode_->blockSignals(true);
    mode_->setCurrentIndex(0);
    mode_->blockSignals(false);
    return reload();
}

int FiguresTab::reload() {
    const bool from_run = mode_->currentIndex() == 0;
    std::vector<std::pair<std::string, double>> files;
    if (!(from_run && !since_)) files = jobs::figures(roots_, from_run ? since_ : std::nullopt);
    std::vector<std::string> words;
    {
        std::string w;
        for (char c : lower_text(filter_->text().toStdString()) + " ") {
            if (std::isspace(static_cast<unsigned char>(c))) {
                if (!w.empty()) words.push_back(w);
                w.clear();
            } else {
                w += c;
            }
        }
    }
    // a figure saved as a PNG and a PDF: one line, the PNG's
    std::set<std::string> have;
    for (const auto& f : files) have.insert(f.first);
    std::erase_if(files, [&](const auto& f) {
        const fs::path p(f.first);
        const std::string png = fs::path(p).replace_extension(".png").generic_string();
        return lower_text(p.extension().generic_string()) == ".pdf" && have.count(png) && saved_together(png, f.first);
    });
    const std::string keep = current_;
    list_->blockSignals(true);
    list_->clear();
    int n = 0;
    for (const auto& [p, mtime] : files) {
        const std::string low = lower_text(p);
        bool ok = true;
        for (const auto& w : words) ok = ok && low.find(w) != std::string::npos;
        if (!ok) continue;
        n++;
        std::string rel = p;
        for (const auto& r : roots_) {
            std::error_code ec;
            const fs::path root = fs::weakly_canonical(r, ec);
            const fs::path rp = fs::path(p).lexically_relative(root);
            if (!rp.empty() && *rp.begin() != "..") {
                rel = rp.generic_string();
                break;
            }
        }
        auto* it = new QListWidgetItem(QString::fromStdString(rel));
        it->setData(Qt::UserRole, QString::fromStdString(p));
        char when[64];
        const std::time_t t = std::time_t(mtime);
        std::strftime(when, sizeof when, "%Y-%m-%d %H:%M:%S", std::localtime(&t));
        it->setToolTip(QString::fromStdString(p + "\n" + when));
        list_->addItem(it);
    }
    list_->blockSignals(false);
    int row = 0;
    for (int i = 0; i < list_->count(); i++)
        if (list_->item(i)->data(Qt::UserRole).toString().toStdString() == keep) row = i;
    if (list_->count()) {
        list_->setCurrentRow(row);
        show_item(list_->currentItem());
    } else {
        show_item(nullptr);
    }
    return n;
}

void FiguresTab::show_item(QListWidgetItem* item) {
    current_ = item ? item->data(Qt::UserRole).toString().toStdString() : "";
    open_btn_->setEnabled(!current_.empty());
    reveal_btn_->setEnabled(!current_.empty());
    export_btn_->setEnabled(!current_.empty());
    export_all_btn_->setEnabled(list_->count() > 0);
    emit_all(on_changed);
    if (current_.empty()) {
        preview_->setText(mode_->currentIndex() == 0 ? "No figures from the last run yet." : "No figures found.");
        preview_->setPixmap(QPixmap());
        path_label_->setText("");
        return;
    }
    path_label_->setText(QString::fromStdString(current_));
    render_preview();
}

void FiguresTab::render_preview() {
    if (current_.empty()) return;
    QImageReader reader(QString::fromStdString(current_));
    const QSize size = reader.size();
    const QSize box = preview_->size();
    if (!reader.canRead() || !size.isValid()) {
        preview_->setPixmap(QPixmap());
        preview_->setText(QString::fromStdString(suffix_upper(current_) + ": no preview (Open shows it)"));
        return;
    }
    reader.setScaledSize(size.scaled(QSize(std::max(box.width(), 50), std::max(box.height(), 50)), Qt::KeepAspectRatio));
    const QImage img = reader.read();
    preview_->setPixmap(img.isNull() ? QPixmap() : QPixmap::fromImage(img));
    if (img.isNull()) preview_->setText("could not read: " + reader.errorString());
}

void FiguresTab::resizeEvent(QResizeEvent* e) {
    QWidget::resizeEvent(e);
    QTimer::singleShot(0, this, [this] { render_preview(); });
}

void FiguresTab::open_current() {
    if (!current_.empty()) QDesktopServices::openUrl(QUrl::fromLocalFile(QString::fromStdString(current_)));
}

std::vector<std::string> FiguresTab::chosen(bool all) const {
    std::vector<std::string> out;
    for (int i = 0; i < list_->count(); i++)
        if (all || list_->item(i)->isSelected()) out.push_back(list_->item(i)->data(Qt::UserRole).toString().toStdString());
    if (out.empty() && !current_.empty()) out.push_back(current_);
    return out;
}

std::string FiguresTab::export_to(const std::vector<std::string>& figures, const std::string& to, bool one_file, bool replace) {
    QGuiApplication::setOverrideCursor(Qt::WaitCursor);
    const ExportFormat f = ExportFormat(std::clamp(format_->currentIndex(), 0, 2));
    const ExportResult r = one_file ? export_figure(figures.at(0), to, replace) : lamina::app::export_figures(figures, to, f, replace);
    QGuiApplication::restoreOverrideCursor();
    const auto files = [](size_t n) { return std::to_string(n) + (n == 1 ? " file" : " files"); };
    std::string s = "Exported " + files(r.written.size()) + " to " + (one_file ? fs::path(to).parent_path().generic_string() : to) + ".";
    if (!r.there.empty()) s += " Left alone, already there: " + files(r.there.size()) + ".";
    if (r.images_in_pdf) s += " " + files(size_t(r.images_in_pdf)) + " had no PDF of their own: the PDF holds the image.";
    if (r.no_png) s += " Only there as a PDF, exported as that: " + files(size_t(r.no_png)) + ".";
    if (!r.failed.empty()) s += " Not written: " + files(r.failed.size()) + ", first " + r.failed[0] + ".";
    export_note_->setText(QString::fromStdString(s));
    export_note_->setVisible(true);
    return s;
}

void FiguresTab::export_figures(bool all) {
    const std::vector<std::string> figs = chosen(all);
    if (figs.empty()) return;
    const QString start = QDir::homePath();
    if (!all && figs.size() == 1 && format_->currentIndex() != 2) {
        const bool pdf = format_->currentIndex() == 1;
        const QString name = QString::fromStdString(fs::path(figs[0]).stem().generic_string()) + (pdf ? ".pdf" : ".png");
        const QString to = QFileDialog::getSaveFileName(this, "Export the figure", start + "/" + name, "Figures (*.png *.pdf)");
        if (!to.isEmpty()) export_to(figs, to.toStdString(), true, true);      // (the dialog has asked about replacing)
        return;
    }
    const QString dir = QFileDialog::getExistingDirectory(this, figs.size() == 1 ? QString("Export the figure to a folder")
                                                                                 : QString("Export %1 figures to a folder").arg(figs.size()), start);
    if (dir.isEmpty()) return;
    bool replace = false;
    if (!QDir(dir).isEmpty())
        replace = QMessageBox::question(this, "Export figures", "This folder is not empty. Replace figures of the same name in it?",
                                        QMessageBox::Yes | QMessageBox::No, QMessageBox::No) == QMessageBox::Yes;
    export_to(figs, dir.toStdString(), false, replace);
}

void FiguresTab::reveal_current() {
    if (current_.empty()) return;
#ifdef __APPLE__
    QProcess::startDetached("open", {"-R", QString::fromStdString(current_)});
#else
    QDesktopServices::openUrl(QUrl::fromLocalFile(QString::fromStdString(fs::path(current_).parent_path().generic_string())));
#endif
}

}  // namespace lamina::app
