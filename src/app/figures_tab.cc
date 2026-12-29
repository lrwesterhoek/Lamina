// The Figures tab (figures_tab.h).
#include "figures_tab.h"

#include <algorithm>
#include <ctime>
#include <filesystem>
#include <memory>
#include <set>
#include <utility>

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
#include <QPixmap>
#include <QPointer>
#include <QProcess>
#include <QPushButton>
#include <QScrollBar>
#include <QSplitter>
#include <QTimer>
#include <QUrl>
#include <QVBoxLayout>

#include "../analysis/base/ascii.h"
#include "../analysis/explore/grid_reads.h"
#include "../analysis/jobs/jobs.h"
#include "../analysis/jobs/jobs_detail.h"
#include "app_style.h"
#include "figure_export.h"
#include "folders.h"
#include "quiet_work.h"
#include "widgets.h"
#include "wrap_row.h"

namespace lamina::app {

namespace fs = std::filesystem;

FiguresTab::FiguresTab(QSettings* settings, QWidget* parent) : QWidget(parent), export_folder_(settings, "folders/export_figures") {
    QImageReader::setAllocationLimit(4096);
    auto* top = beside();
    mode_ = new QComboBox;
    mode_->addItems({"From the last run", "All figures"});
    mode_->setObjectName("figures_mode");
    connect(mode_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int) { reload(); });
    filter_ = new QLineEdit;
    filter_->setPlaceholderText("Filter");
    filter_->setClearButtonEnabled(true);
    connect(filter_, &QLineEdit::textChanged, this, [this] { fill(std::move(figures_)); });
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
    preview_->setStyleSheet("color: gray");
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
    format_->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);           // (not on to the end of its row, as a menu in a form)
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
    split->setHandleWidth(sizes::kBeside);
    auto* v = new QVBoxLayout(this);
    v->addLayout(top);
    v->addWidget(split, 1);
    timer_ = new QTimer(this);
    timer_->setInterval(3000);
    connect(timer_, &QTimer::timeout, this, [this] { look(); });
    resized_ = new QTimer(this);
    resized_->setSingleShot(true);
    resized_->setInterval(Looks::at_once ? 0 : 120);
    connect(resized_, &QTimer::timeout, this, [this] { render_preview(); });
    blank_ = new QTimer(this);
    blank_->setSingleShot(true);
    blank_->setInterval(100);
    connect(blank_, &QTimer::timeout, this, [this] {
        shown_ = {};
        preview_->setPixmap(QPixmap());
    });
    show_item(nullptr);
    on_folders_changed([self = QPointer<FiguresTab>(this)] {
        if (self && self->isVisible()) self->reload();
    });
}

FiguresTab::~FiguresTab() {
    if (export_.joinable()) export_.join();
}

void FiguresTab::follow_run(double since, const std::vector<std::string>& extra_roots) {
    running_ = Run{since, extra_roots};
    timer_->start();
}

void FiguresTab::look_every(int ms) { timer_->setInterval(ms); }

void FiguresTab::show_run(double since, const std::vector<std::string>& extra_roots, std::function<void(int)> said) {
    running_.reset();
    timer_->stop();
    since_ = since;
    extra_roots_ = extra_roots;
    mode_->blockSignals(true);
    mode_->setCurrentIndex(0);
    mode_->blockSignals(false);
    finds_.drop("look");
    finds_.drop("find");
    finds_.ask("run", [this, where = roots(extra_roots_), since, said = std::move(said)]() -> Looks::Then {
        const auto figures = std::make_shared<std::vector<Figure>>(find(where, since));
        return [this, figures, said] {
            const auto w = words();
            const int n = int(std::count_if(figures->begin(), figures->end(), [&](const Figure& f) { return fits(f, w); }));
            if (mode_->currentIndex() == 0) fill(std::move(*figures));     // (else the person looks at all of them by now)
            if (said) said(n);
        };
    });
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

void FiguresTab::reload() {
    finds_.drop("look");
    const bool from_run = mode_->currentIndex() == 0;
    if (from_run && !since_) {
        finds_.drop("find");
        return fill({});
    }
    finds_.ask("find", [this, where = roots(extra_roots_), since = from_run ? since_ : std::nullopt]() -> Looks::Then {
        const auto figures = std::make_shared<std::vector<Figure>>(find(where, since));
        return [this, figures] { fill(std::move(*figures)); };
    });
}

void FiguresTab::look() {
    if (!running_ || finds_.asked("look") || !isVisible()) return;
    const std::optional<double> since = mode_->currentIndex() == 0 ? std::optional(running_->since) : std::nullopt;
    finds_.ask("look", [this, where = roots(running_->extra_roots), since]() -> Looks::Then {
        const auto figures = std::make_shared<std::vector<Figure>>(find(where, since));
        return [this, figures] {
            if (running_) found(std::move(*figures));
        };
    });
}

void FiguresTab::found(std::vector<Figure> figures) {
    if (mode_->currentIndex() == 0) {
        if (figures.empty()) return;                // (the last run's stay until this one has drawn its first)
        since_ = running_->since;
    }
    extra_roots_ = running_->extra_roots;
    if (figures != figures_) fill(std::move(figures));
}

std::vector<std::string> FiguresTab::words() const {
    std::vector<std::string> out;
    std::string w;
    for (char c : ascii::lower(filter_->text().toStdString()) + " ") {
        if (ascii::space(c)) {
            if (!w.empty()) out.push_back(w);
            w.clear();
        } else {
            w += c;
        }
    }
    return out;
}

bool FiguresTab::fits(const Figure& f, const std::vector<std::string>& words) {
    const std::string low = ascii::lower(f.path);
    return std::all_of(words.begin(), words.end(), [&](const std::string& w) { return low.find(w) != std::string::npos; });
}

void FiguresTab::fill(std::vector<Figure> figures) {
    figures_ = std::move(figures);
    const auto looked_for = words();
    const auto path_of = [](const QListWidgetItem* it) { return it->data(Qt::UserRole).toString().toStdString(); };
    const std::string keep = current_;
    std::set<std::string> selected;
    for (const auto* it : list_->selectedItems()) selected.insert(path_of(it));
    const QListWidgetItem* top = list_->verticalScrollBar()->value() > list_->verticalScrollBar()->minimum() ? list_->itemAt(1, 1) : nullptr;
    const std::string at = top ? path_of(top) : "";       // (at the list's start: what is new shows there)
    list_->blockSignals(true);
    list_->clear();
    double time = 0;
    QListWidgetItem *current = nullptr, *place = nullptr;
    for (const auto& f : figures_) {
        if (!fits(f, looked_for)) continue;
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
    if (!same) return show_item(current);
    allow_export();                                       // (its picture stands)
    neighbours_ahead();
}

void FiguresTab::show_chosen_count() {
    const auto n = list_->selectedItems().size();
    export_btn_->setText(n > 1 ? QString("Export %1…").arg(n) : QString("Export…"));
}

void FiguresTab::allow_export() {
    export_btn_->setEnabled(!current_.empty() && !exporting_);
    export_all_btn_->setEnabled(list_->count() > 0 && !exporting_);
}

void FiguresTab::show_item(QListWidgetItem* item) {
    current_ = item ? item->data(Qt::UserRole).toString().toStdString() : "";
    current_time_ = 0;
    for (const auto& f : figures_)
        if (f.path == current_) current_time_ = f.time;
    open_btn_->setEnabled(!current_.empty());
    reveal_btn_->setEnabled(!current_.empty());
    allow_export();
    emit_all(on_changed);
    if (current_.empty()) {
        decodes_.drop("picture");
        blank_->stop();
        shown_ = {};
        preview_->setPixmap(QPixmap());          // (clears the text)
        preview_->setText(mode_->currentIndex() == 0 ? "No new figures" : "No figures found");
        path_label_->setText("");
        return;
    }
    path_label_->setText(QString::fromStdString(current_));
    render_preview();
}

QSize FiguresTab::box() const { return {std::max(preview_->width(), 50), std::max(preview_->height(), 50)}; }

FiguresTab::Picture FiguresTab::decoded(const std::string& path, QSize box) {
    Picture p{path, explore::file_identity(path).value_or(""), box, {}, {}};
    QImageReader reader(QString::fromStdString(path));
    const QSize size = reader.size();
    if (!reader.canRead() || !size.isValid()) {
        p.text = "No preview";
        return p;
    }
    reader.setScaledSize(size.scaled(box, Qt::KeepAspectRatio));
    p.image = reader.read();
    if (p.image.isNull()) p.text = "Could not read it: " + reader.errorString();
    return p;
}

const FiguresTab::Picture* FiguresTab::kept(const std::string& path) {
    const auto it = std::find_if(pictures_.begin(), pictures_.end(), [&](const Picture& p) { return p.path == path && p.box == box(); });
    if (it == pictures_.end()) return nullptr;
    pictures_.splice(pictures_.begin(), pictures_, it);
    return &pictures_.front();
}

void FiguresTab::keep(Picture p) {
    constexpr size_t kPictures = 8;
    constexpr qsizetype kBytes = qsizetype(64) << 20;
    std::erase_if(pictures_, [&](const Picture& o) { return o.path == p.path; });
    pictures_.push_front(std::move(p));
    qsizetype bytes = 0;
    for (const Picture& o : pictures_) bytes += o.image.sizeInBytes();
    for (; pictures_.size() > kPictures || (pictures_.size() > 4 && bytes > kBytes); pictures_.pop_back())
        bytes -= pictures_.back().image.sizeInBytes();
}

void FiguresTab::let_go() {
    QuietWork::app().want("figures", {});
    pictures_.clear();
}

// The picture kept is shown at once; the file is looked at all the same, and read again when it was written since.
void FiguresTab::render_preview() {
    if (current_.empty()) return;
    const Picture* have = kept(current_);
    const std::optional<std::string> read = have ? std::optional(have->stamp) : std::nullopt;
    if (have) show_picture(*have);
    else if (shown_.path != current_ && !Looks::at_once) blank_->start();       // (another figure's picture does not stay under this name)
    decodes_.ask("picture", [this, path = current_, at = box(), read]() -> Looks::Then {
        if (read && explore::file_identity(path).value_or("") == *read) return {};
        const auto p = std::make_shared<Picture>(decoded(path, at));
        return [this, p] {
            show_picture(*p);
            keep(std::move(*p));
            neighbours_ahead();
        };
    });
}

void FiguresTab::show_picture(const Picture& p) {
    blank_->stop();
    shown_ = p;
    preview_->setPixmap(p.image.isNull() ? QPixmap() : QPixmap::fromImage(p.image));
    if (p.image.isNull()) preview_->setText(p.text);
}

void FiguresTab::neighbours_ahead() {
    std::vector<QuietWork::Job> jobs;
    const QSize at = box();
    const int row = list_->currentRow();
    for (const int step : {1, -1, 2}) {
        const auto* it = isVisible() && !Looks::at_once && row >= 0 ? list_->item(row + step) : nullptr;
        if (!it) continue;
        const std::string path = it->data(Qt::UserRole).toString().toStdString();
        if (std::any_of(pictures_.begin(), pictures_.end(), [&](const Picture& p) { return p.path == path && p.box == at; })) continue;
        const std::string key = path + " " + std::to_string(at.width()) + " " + std::to_string(at.height());
        jobs.push_back({key, [self = QPointer<FiguresTab>(this), path, at](const std::atomic<bool>&) {
            const auto p = std::make_shared<Picture>(decoded(path, at));
            QMetaObject::invokeMethod(qApp, [self, p] {
                if (self && self->isVisible() && p->box == self->box()) self->keep(std::move(*p));
            }, Qt::QueuedConnection);
        }});
    }
    QuietWork::app().want("figures", std::move(jobs), 2);
}

void FiguresTab::showEvent(QShowEvent* e) {
    QWidget::showEvent(e);
    reload();
    look();
}

void FiguresTab::hideEvent(QHideEvent* e) {
    QWidget::hideEvent(e);
    let_go();
}

// While the size changes the picture there is is stretched; it is read again at the size that stays.
void FiguresTab::resizeEvent(QResizeEvent* e) {
    QWidget::resizeEvent(e);
    resized_->start();
    if (!shown_.image.isNull() && !Looks::at_once)
        QTimer::singleShot(0, this, [this] {
            if (shown_.image.isNull()) return;
            preview_->setPixmap(QPixmap::fromImage(shown_.image.scaled(shown_.image.size().scaled(box(), Qt::KeepAspectRatio))));
        });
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

namespace {

// what an export did, in one line
std::string exported(const std::vector<std::string>& figures, const std::string& to, bool one_file, ExportFormat format, bool replace) {
    const ExportResult r = one_file ? export_figure(figures.at(0), to, replace) : lamina::app::export_figures(figures, to, format, replace);
    const auto files = [](size_t n) { return std::to_string(n) + (n == 1 ? " file" : " files"); };
    std::string s = "Exported " + files(r.written.size()) + " to " + (one_file ? fs::path(to).parent_path().generic_string() : to);
    if (!r.there.empty()) s += "; already there, left alone: " + files(r.there.size());
    if (r.images_in_pdf) s += "; " + std::to_string(r.images_in_pdf) + (r.images_in_pdf == 1 ? " PDF holds an image" : " PDFs hold an image");
    if (r.no_png) s += "; " + files(size_t(r.no_png)) + (r.no_png == 1 ? " exists" : " exist") + " only as a PDF";
    if (!r.failed.empty()) s += "; not written: " + files(r.failed.size()) + ", first " + r.failed[0];
    return s;
}

}  // namespace

ExportFormat FiguresTab::chosen_format() const { return ExportFormat(std::clamp(format_->currentIndex(), 0, 2)); }

void FiguresTab::say_export(const std::string& s) {
    export_note_->setText(QString::fromStdString(s));
    export_note_->setVisible(true);
}

std::string FiguresTab::export_to(const std::vector<std::string>& figures, const std::string& to, bool one_file, bool replace) {
    const std::string s = exported(figures, to, one_file, chosen_format(), replace);
    say_export(s);
    return s;
}

void FiguresTab::start_export(const std::vector<std::string>& figures, const std::string& to, bool one_file, bool replace) {
    if (export_.joinable()) export_.join();                // (the one before, at its end)
    exporting_ = true;
    allow_export();
    say_export(figures.size() == 1 ? "Exporting…" : "Exporting " + std::to_string(figures.size()) + " figures…");
    export_ = std::thread([this, figures, to, one_file, format = chosen_format(), replace] {
        std::string s;
        try {
            s = exported(figures, to, one_file, format, replace);
        } catch (const std::exception& e) {
            s = std::string("Not exported: ") + e.what();
        }
        QMetaObject::invokeMethod(this, [this, s] {
            exporting_ = false;
            allow_export();
            say_export(s);
        }, Qt::QueuedConnection);
    });
}

void FiguresTab::export_figures(bool all) {
    const std::vector<std::string> figs = chosen(all);
    if (figs.empty() || exporting_) return;
    const QString start = export_folder_.get();
    if (!all && figs.size() == 1 && format_->currentIndex() != 2) {
        const bool pdf = format_->currentIndex() == 1;
        const QString name = QString::fromStdString(fs::path(figs[0]).stem().generic_string()) + (pdf ? ".pdf" : ".png");
        const QString to = QFileDialog::getSaveFileName(this, "Export the figure", start + "/" + name, "Figures (*.png *.pdf)");
        if (to.isEmpty()) return;
        export_folder_.set(QFileInfo(to).path());
        start_export(figs, to.toStdString(), true, true);      // (the dialog has asked about replacing)
        return;
    }
    const QString dir = QFileDialog::getExistingDirectory(this, figs.size() == 1 ? QString("Export the figure to a folder")
                                                                                 : QString("Export %1 figures to a folder").arg(figs.size()), start);
    if (dir.isEmpty()) return;
    export_folder_.set(dir);
    std::optional<bool> replace = false;
    if (!QDir(dir).isEmpty())
        replace = question_or_cancel(this, "Export figures", "Replace figures of the same name in this folder?", "Replace", Return::no, "Leave them");
    if (replace) start_export(figs, dir.toStdString(), false, *replace);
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
