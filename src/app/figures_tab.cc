// The Figures tab (figures_tab.h).
#include "figures_tab.h"

#include <ctime>
#include <filesystem>

#include <QComboBox>
#include <QDesktopServices>
#include <QHBoxLayout>
#include <QImageReader>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QPixmap>
#include <QProcess>
#include <QPushButton>
#include <QSplitter>
#include <QTimer>
#include <QUrl>
#include <QVBoxLayout>

#include "../analysis/jobs.h"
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
    auto* right = new QWidget;
    auto* rv = new QVBoxLayout(right);
    flush(rv);
    rv->addWidget(preview_, 1);
    rv->addWidget(path_label_);
    rv->addLayout(btns);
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

void FiguresTab::reveal_current() {
    if (current_.empty()) return;
#ifdef __APPLE__
    QProcess::startDetached("open", {"-R", QString::fromStdString(current_)});
#else
    QDesktopServices::openUrl(QUrl::fromLocalFile(QString::fromStdString(fs::path(current_).parent_path().generic_string())));
#endif
}

}  // namespace lamina::app
