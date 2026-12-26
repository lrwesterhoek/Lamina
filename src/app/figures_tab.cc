// The Figures tab (figures_tab.h).
#include "figures_tab.h"

#include <ctime>
#include <filesystem>
#include <set>
#include <thread>

#include <QApplication>
#include <QComboBox>
#include <QDesktopServices>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QGuiApplication>
#include <QHBoxLayout>
#include <QImageReader>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMessageBox>
#include <QPixmap>
#include <QPointer>
#include <QProcess>
#include <QPushButton>
#include <QScrollBar>
#include <QSplitter>
#include <QTimer>
#include <QUrl>
#include <QVBoxLayout>

#include "../analysis/ascii.h"
#include "../analysis/jobs.h"
#include "../analysis/jobs_detail.h"
#include "figure_export.h"
#include "folders.h"
#include "widgets.h"
#include "wrap_row.h"

namespace lamina::app {

namespace fs = std::filesystem;

FiguresTab::FiguresTab(QSettings* settings, QWidget* parent) : QWidget(parent), export_folder_(settings, "folders/export_figures") {
    QImageReader::setAllocationLimit(4096);
    auto* top = new QHBoxLayout;
    mode_ = new QComboBox;
    mode_->addItems({"From the last run", "All figures"});
    mode_->setObjectName("figures_mode");
    connect(mode_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int) { reload(); });
    filter_ = new QLineEdit;
    filter_->setPlaceholderText("Filter");
    connect(filter_, &QLineEdit::textChanged, this, [this] { reload(); });
    top->addWidget(mode_);
    top->addWidget(filter_, 1);

    list_ = new QListWidget;
    list_->setTextElideMode(Qt::ElideLeft);     // (the file's name tells them apart)
    list_->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    connect(list_, &QListWidget::currentItemChanged, this, [this](QListWidgetItem* cur, QListWidgetItem*) { show_item(cur); });
    list_->setSelectionMode(QAbstractItemView::ExtendedSelection);
    connect(list_, &QListWidget::itemSelectionChanged, this, [this] { show_chosen_count(); });
    connect(list_, &QListWidget::itemDoubleClicked, this, [this] { open_current(); });
    preview_ = new QLabel;
    preview_->setAlignment(Qt::AlignCenter);
    preview_->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Ignored);
    preview_->setMinimumSize(200, 200);
    path_label_ = note();
    path_label_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    auto* btns = new WrapRow;
    open_btn_ = new QPushButton("Open");
    connect(open_btn_, &QPushButton::clicked, this, [this] { open_current(); });
#ifdef __APPLE__
    reveal_btn_ = new QPushButton("Show in Finder");
#else
    reveal_btn_ = new QPushButton("Show folder");
#endif
    connect(reveal_btn_, &QPushButton::clicked, this, [this] { reveal_current(); });
    btns->addWidget(open_btn_);
    btns->addWidget(reveal_btn_);
    export_btn_ = new QPushButton("Export…");
    connect(export_btn_, &QPushButton::clicked, this, [this] { export_figures(false); });
    export_all_btn_ = new QPushButton("Export all…");
    connect(export_all_btn_, &QPushButton::clicked, this, [this] { export_figures(true); });
    format_ = new QComboBox;
    format_->addItems({"PNG", "PDF", "PNG and PDF"});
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
    timer_ = new QTimer(this);
    timer_->setInterval(3000);
    connect(timer_, &QTimer::timeout, this, [this] { look(); });
    show_item(nullptr);
    on_folders_changed([self = QPointer<FiguresTab>(this)] {
        if (self && self->isVisible()) self->reload();
    });
}

void FiguresTab::follow_run(double since, const std::vector<std::string>& extra_roots) {
    running_ = Run{since, extra_roots};
    timer_->start();
}

void FiguresTab::look_every(int ms) { timer_->setInterval(ms); }

int FiguresTab::show_run(double since, const std::vector<std::string>& extra_roots) {
    running_.reset();
    timer_->stop();
    since_ = since;
    extra_roots_ = extra_roots;
    mode_->blockSignals(true);
    mode_->setCurrentIndex(0);
    mode_->blockSignals(false);
    return reload();
}

std::vector<std::string> FiguresTab::roots(const std::vector<std::string>& extra) const {
    const std::string main_root = jobs::detail::expanded(figures_folder());
    std::vector<std::string> out = {main_root};
    for (const auto& r : extra)
        if (!r.empty() && fs::path(r) != fs::path(main_root)) out.push_back(r);
    return out;
}

std::vector<FiguresTab::Figure> FiguresTab::find(const std::vector<std::string>& roots, std::optional<double> since) {
    auto files = jobs::figures(roots, since);
    // a figure saved as a PNG and a PDF: one line, the PNG's
    std::set<std::string> have;
    for (const auto& f : files) have.insert(f.first);
    std::erase_if(files, [&](const auto& f) {
        const fs::path p(f.first);
        const std::string png = fs::path(p).replace_extension(".png").generic_string();
        return ascii::lower(p.extension().generic_string()) == ".pdf" && have.count(png) && saved_together(png, f.first);
    });
    std::vector<fs::path> tops;
    for (const auto& r : roots) {
        std::error_code ec;
        tops.push_back(fs::weakly_canonical(r, ec));
    }
    std::vector<Figure> out;
    for (const auto& [p, mtime] : files) {
        Figure f{p, p, mtime};
        for (const auto& top : tops) {
            const fs::path rp = fs::path(p).lexically_relative(top);
            if (!rp.empty() && *rp.begin() != "..") {
                f.name = rp.generic_string();
                break;
            }
        }
        out.push_back(std::move(f));
    }
    return out;
}

int FiguresTab::reload() {
    ++generation_;
    const bool from_run = mode_->currentIndex() == 0;
    return fill(from_run && !since_ ? std::vector<Figure>{} : find(roots(extra_roots_), from_run ? since_ : std::nullopt));
}

void FiguresTab::look() {
    if (!running_ || looking_ || !isVisible()) return;
    looking_ = true;
    const bool from_run = mode_->currentIndex() == 0;
    const auto where = roots(running_->extra_roots);
    const std::optional<double> since = from_run ? std::optional(running_->since) : std::nullopt;
    QPointer<FiguresTab> self(this);
    std::thread([self, where, since, gen = generation_] {
        auto figures = find(where, since);
        QMetaObject::invokeMethod(
            qApp,
            [self, gen, figures = std::move(figures)]() mutable {
                if (!self) return;
                self->looking_ = false;
                if (gen == self->generation_ && self->running_) self->found(std::move(figures));
            },
            Qt::QueuedConnection);
    }).detach();
}

void FiguresTab::found(std::vector<Figure> figures) {
    if (mode_->currentIndex() == 0) {
        if (figures.empty()) return;                // (the last run's stay until this one has drawn its first)
        since_ = running_->since;
    }
    extra_roots_ = running_->extra_roots;
    if (figures != figures_) fill(std::move(figures));
}

int FiguresTab::fill(std::vector<Figure> figures) {
    figures_ = std::move(figures);
    std::vector<std::string> words;
    {
        std::string w;
        for (char c : ascii::lower(filter_->text().toStdString()) + " ") {
            if (ascii::space(c)) {
                if (!w.empty()) words.push_back(w);
                w.clear();
            } else {
                w += c;
            }
        }
    }
    const auto path_of = [](const QListWidgetItem* it) { return it->data(Qt::UserRole).toString().toStdString(); };
    const std::string keep = current_;
    std::set<std::string> selected;
    for (const auto* it : list_->selectedItems()) selected.insert(path_of(it));
    const QListWidgetItem* top = list_->verticalScrollBar()->value() > list_->verticalScrollBar()->minimum() ? list_->itemAt(1, 1) : nullptr;
    const std::string at = top ? path_of(top) : "";       // (at the list's start: what is new shows there)
    list_->blockSignals(true);
    list_->clear();
    int n = 0;
    double time = 0;
    QListWidgetItem *current = nullptr, *place = nullptr;
    for (const auto& f : figures_) {
        const std::string low = ascii::lower(f.path);
        bool ok = true;
        for (const auto& w : words) ok = ok && low.find(w) != std::string::npos;
        if (!ok) continue;
        n++;
        auto* it = new QListWidgetItem(QString::fromStdString(f.name));
        it->setData(Qt::UserRole, QString::fromStdString(f.path));
        char when[64];
        const std::time_t t = std::time_t(f.time);
        std::strftime(when, sizeof when, "%Y-%m-%d %H:%M:%S", std::localtime(&t));
        it->setToolTip(QString::fromStdString(f.path + "\n" + when));
        list_->addItem(it);
        if (f.path == keep) current = it, time = f.time;
        if (f.path == at) place = it;
    }
    const bool same = current && time == current_time_;
    if (!current) current = list_->item(0);
    if (current) list_->setCurrentItem(current);
    for (int i = 0; i < list_->count(); i++)
        if (selected.count(path_of(list_->item(i)))) list_->item(i)->setSelected(true);
    list_->blockSignals(false);
    show_chosen_count();
    if (place) list_->scrollToItem(place, QAbstractItemView::PositionAtTop);
    if (same) export_all_btn_->setEnabled(true);          // (its picture stands)
    else show_item(current);
    return n;
}

void FiguresTab::show_chosen_count() {
    const auto n = list_->selectedItems().size();
    export_btn_->setText(n > 1 ? QString("Export %1…").arg(n) : QString("Export…"));
}

void FiguresTab::show_item(QListWidgetItem* item) {
    current_ = item ? item->data(Qt::UserRole).toString().toStdString() : "";
    current_time_ = 0;
    for (const auto& f : figures_)
        if (f.path == current_) current_time_ = f.time;
    open_btn_->setEnabled(!current_.empty());
    reveal_btn_->setEnabled(!current_.empty());
    export_btn_->setEnabled(!current_.empty());
    export_all_btn_->setEnabled(list_->count() > 0);
    emit_all(on_changed);
    if (current_.empty()) {
        preview_->setPixmap(QPixmap());          // (clears the text)
        preview_->setText(mode_->currentIndex() == 0 ? "No new figures" : "No figures found");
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
        preview_->setText("No preview");
        return;
    }
    reader.setScaledSize(size.scaled(QSize(std::max(box.width(), 50), std::max(box.height(), 50)), Qt::KeepAspectRatio));
    const QImage img = reader.read();
    preview_->setPixmap(img.isNull() ? QPixmap() : QPixmap::fromImage(img));
    if (img.isNull()) preview_->setText("Could not read it: " + reader.errorString());
}

void FiguresTab::showEvent(QShowEvent* e) {
    QWidget::showEvent(e);
    reload();
    look();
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
    std::string s = "Exported " + files(r.written.size()) + " to " + (one_file ? fs::path(to).parent_path().generic_string() : to);
    if (!r.there.empty()) s += "; already there, left alone: " + files(r.there.size());
    if (r.images_in_pdf) s += "; " + std::to_string(r.images_in_pdf) + (r.images_in_pdf == 1 ? " PDF holds an image" : " PDFs hold an image");
    if (r.no_png) s += "; " + files(size_t(r.no_png)) + (r.no_png == 1 ? " exists" : " exist") + " only as a PDF";
    if (!r.failed.empty()) s += "; not written: " + files(r.failed.size()) + ", first " + r.failed[0];
    export_note_->setText(QString::fromStdString(s));
    export_note_->setVisible(true);
    return s;
}

void FiguresTab::export_figures(bool all) {
    const std::vector<std::string> figs = chosen(all);
    if (figs.empty()) return;
    const QString start = export_folder_.get();
    if (!all && figs.size() == 1 && format_->currentIndex() != 2) {
        const bool pdf = format_->currentIndex() == 1;
        const QString name = QString::fromStdString(fs::path(figs[0]).stem().generic_string()) + (pdf ? ".pdf" : ".png");
        const QString to = QFileDialog::getSaveFileName(this, "Export the figure", start + "/" + name, "Figures (*.png *.pdf)");
        if (to.isEmpty()) return;
        export_folder_.set(QFileInfo(to).path());
        export_to(figs, to.toStdString(), true, true);      // (the dialog has asked about replacing)
        return;
    }
    const QString dir = QFileDialog::getExistingDirectory(this, figs.size() == 1 ? QString("Export the figure to a folder")
                                                                                 : QString("Export %1 figures to a folder").arg(figs.size()), start);
    if (dir.isEmpty()) return;
    export_folder_.set(dir);
    bool replace = false;
    if (!QDir(dir).isEmpty())
        replace = QMessageBox::question(this, "Export figures", "Replace figures of the same name in this folder?",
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
